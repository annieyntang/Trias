# from transformers import Seq2SeqTrainer, Trainer, get_cosine_schedule_with_warmup
# import torch
# import torch.nn as nn


# class CustomTrainer(Seq2SeqTrainer):
#     """
#     Trainer class for training models with custom settings.

#     Args:
#         train_len (int): Length of the training dataset.
#     """

#     def __init__(self, train_len, *args, **kwargs):
#         super().__init__(*args, **kwargs)

#         if self.args.max_steps > 0:
#             self.max_epochs = (self.args.per_device_train_batch_size * self.args.max_steps) // train_len + 1
#             self.max_steps = self.args.max_steps
#         else:
#             self.max_epochs = self.args.num_train_epochs
#             self.max_steps = (self.max_epochs * train_len) // self.args.per_device_train_batch_size + 1
    
#         self.t_initial = int((train_len / self.args.per_device_train_batch_size) * self.max_epochs)
#         self.warmup_t = int(0.01 * self.t_initial) 

#     def create_optimizer_and_scheduler(self, num_training_steps: int):
#         self.optimizer = torch.optim.AdamW(self.model.parameters(),
#                                             lr=self.args.learning_rate,
#                                             weight_decay=self.args.weight_decay)

#         self.lr_scheduler = get_cosine_schedule_with_warmup(optimizer = self.optimizer,
#                                                             num_warmup_steps = self.warmup_t,
#                                                             num_training_steps = self.max_steps)
        
from transformers import Seq2SeqTrainer, get_cosine_schedule_with_warmup
import torch


class CustomTrainer(Seq2SeqTrainer):
    def __init__(self, train_len, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_len = train_len

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )

        num_warmup_steps = self.args.get_warmup_steps(num_training_steps)

        self.lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    # added: override to skip RNG state restore for PyTorch 2.6+ compatibility
    def _load_rng_state(self, checkpoint):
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
