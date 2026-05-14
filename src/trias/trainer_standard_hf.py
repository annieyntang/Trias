import os

import numpy as np
# from transformers import Seq2SeqTrainer, get_cosine_schedule_with_warmup
from transformers import Seq2SeqTrainer, get_constant_schedule_with_warmup
from transformers.trainer import TRAINER_STATE_NAME
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
import torch



class CustomTrainer(Seq2SeqTrainer):
    def __init__(self, train_len, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_len = train_len
        self._grad_norm_sum = 0.0
        self._grad_norm_count = 0

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )

        num_warmup_steps = self.args.get_warmup_steps(num_training_steps)

        self.lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            # num_training_steps=num_training_steps,
        )
    
    def _compute_grad_norm(self):
        norms = [
            p.grad.detach().float().norm(2)
            for p in self.model.parameters()
            if p.grad is not None
        ]
        if not norms:
            return None
        return torch.stack(norms).norm(2)

    def training_step(self, model, inputs):
        loss = super().training_step(model, inputs)

        grad_norm = self._compute_grad_norm()
        if grad_norm is not None:
            grad_norm = grad_norm.detach()
            scaler = getattr(self.accelerator, "scaler", None)
            if scaler is not None:
                grad_norm = grad_norm / scaler.get_scale()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(grad_norm, op=torch.distributed.ReduceOp.MAX)

            self._grad_norm_sum += grad_norm.float().item()
            self._grad_norm_count += 1

        return loss

    def log(self, logs):
        if "loss" in logs and self._grad_norm_count > 0:
            logs["grad_norm"] = self._grad_norm_sum / self._grad_norm_count
            self._grad_norm_sum = 0.0
            self._grad_norm_count = 0
        super().log(logs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        debug_indices = inputs.pop("debug_indices", None)
        attention_mask = inputs.get("attention_mask")
        labels = inputs.get("labels")

        outputs = model(**inputs)
        loss = outputs.loss
        loss_is_finite = torch.isfinite(loss.detach())

        global_loss_is_finite = loss_is_finite.to(dtype=torch.int, device=loss.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(global_loss_is_finite, op=torch.distributed.ReduceOp.MIN)

        local_nonfinite = not bool(loss_is_finite.item())
        global_nonfinite = not bool(global_loss_is_finite.item())

        threshold = os.environ.get("TRIAS_LOSS_DEBUG_THRESHOLD")
        should_print = local_nonfinite
        if threshold is not None:
            min_step = int(os.environ.get("TRIAS_LOSS_DEBUG_MIN_STEP", "0"))
            should_print = should_print or (
                self.state.global_step >= min_step
                and bool(loss_is_finite.item())
                and loss.detach().float().item() >= float(threshold)
            )

        if should_print and (self.is_world_process_zero() or local_nonfinite):
            rank = os.environ.get("RANK", os.environ.get("PMI_RANK", "0"))
            title = "NON-FINITE LOSS DEBUG" if local_nonfinite else "HIGH LOSS DEBUG"
            print(f"\n===== {title} rank {rank} =====", flush=True)
            print("global_step:", self.state.global_step, flush=True)
            print("loss:", loss.detach().float().item(), flush=True)
            if debug_indices is not None:
                print("debug_indices:", debug_indices.detach().cpu().tolist(), flush=True)
            if attention_mask is not None:
                print(
                    "input_lengths:",
                    attention_mask.detach().sum(dim=1).cpu().tolist(),
                    flush=True,
                )
            if labels is not None:
                print(
                    "label_lengths:",
                    (labels.detach() != -100).sum(dim=1).cpu().tolist(),
                    flush=True,
                )

        abort_on_nonfinite = os.environ.get("TRIAS_ABORT_ON_NONFINITE_LOSS", "1") != "0"
        if global_nonfinite and abort_on_nonfinite:
            raise FloatingPointError(
                f"Non-finite loss detected at global_step {self.state.global_step}; "
                "aborting instead of continuing with corrupted weights."
            )

        return (loss, outputs) if return_outputs else loss

    # added: aviod multi-node checkpointing
    def _is_env_global_zero(self):
        return int(os.environ.get("RANK", os.environ.get("PMI_RANK", "0"))) == 0

    def _checkpoint_barrier(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def _save_checkpoint(self, model, trial, metrics=None):
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

        if self.hp_search_backend is None and trial is None:
            self.store_flos()

        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        staging_output_dir = os.path.join(run_dir, f"tmp-{checkpoint_folder}")

        if self._is_env_global_zero():
            if os.path.exists(output_dir) and len(os.listdir(output_dir)) > 0:
                print(
                    f"Checkpoint destination directory {output_dir} already exists "
                    "and is non-empty. Saving will proceed but saved results may be invalid."
                )
                staging_output_dir = output_dir

            self.save_model(staging_output_dir, _internal_call=True)

            if not self.args.save_only_model:
                self._save_optimizer_and_scheduler(staging_output_dir)
                self._save_rng_state(staging_output_dir)

        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"
            metric_value = metrics[metric_to_check]

            operator = np.greater if self.args.greater_is_better else np.less
            if (
                self.state.best_metric is None
                or self.state.best_model_checkpoint is None
                or operator(metric_value, self.state.best_metric)
            ):
                self.state.best_metric = metric_value
                self.state.best_model_checkpoint = output_dir

        self._checkpoint_barrier()

        if self._is_env_global_zero():
            self.state.save_to_json(os.path.join(staging_output_dir, TRAINER_STATE_NAME))

            if self.args.push_to_hub:
                self._push_from_checkpoint(staging_output_dir)

            if staging_output_dir != output_dir and os.path.exists(staging_output_dir):
                os.rename(staging_output_dir, output_dir)

            self._rotate_checkpoints(use_mtime=True, output_dir=run_dir)

        self._checkpoint_barrier()

    # added: override to skip RNG state restore for PyTorch 2.6+ compatibility
    def _load_rng_state(self, checkpoint):
        if self._is_env_global_zero():
            print(f"Warning: skipping RNG state restore from {checkpoint} due to PyTorch 2.6+ compatibility")
        return
            
    # override compute_loss for reweighing isoforms
    # def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    #     example_weight = inputs.pop("example_weight", None)

    #     outputs = model(**inputs)
    #     # builtin_loss = outputs.loss

    #     labels = inputs["labels"]
    #     logits = outputs.logits

    #     loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    #     token_loss = loss_fct(
    #         logits.view(-1, logits.size(-1)),
    #         labels.view(-1)
    #     ).view(labels.size())

    #     valid_mask = (labels != -100).float()
    #     per_example_loss = (token_loss * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)

    #     if example_weight is None:
    #         loss = per_example_loss.mean()
    #     else:
    #         example_weight = example_weight.to(per_example_loss.device)
    #         loss = (per_example_loss * example_weight).sum() / example_weight.sum().clamp_min(1e-8)

    #     # print("builtin_loss =", float(builtin_loss.detach().cpu()))
    #     # print("custom_loss  =", float(custom_loss.detach().cpu()))

    #     return (loss, outputs) if return_outputs else loss
