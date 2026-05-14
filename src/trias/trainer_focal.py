from transformers import Seq2SeqTrainer, get_cosine_schedule_with_warmup
import torch
import torch.nn.functional as F
import json


def is_codon_token(token: str) -> bool:
    """
    Return True only for standard DNA codon tokens like ATG, GCT, TAA.
    """
    if token is None or len(token) != 3:
        return False
    return all(ch in {"A", "C", "G", "T"} for ch in token)


def load_codon_weight_map(json_path):
    """
    Load JSON like:
    {
      "Homo sapiens": {"GCT": 1.0, "GCC": 0.8, ...},
      "Mus musculus": {...}
    }
    """
    if json_path is None:
        return None
    with open(json_path, "r") as f:
        return json.load(f)


def build_species_vocab_weight_matrix(tokenizer, species_to_id, codon_weight_map, device):
    """
    Build a matrix of shape [num_species, vocab_size]
    where entry [species_id, token_id] = weight for that codon token in that species.

    Non-codon tokens default to 1.0.
    """
    vocab_size = len(tokenizer.get_vocab())
    num_species = len(species_to_id)

    weight_matrix = torch.ones(num_species, vocab_size, dtype=torch.float)

    # target-side vocab lookup
    id_to_token = tokenizer.output_decoder if hasattr(tokenizer, "output_decoder") else None
    if id_to_token is None:
        raise ValueError("Tokenizer does not have output_decoder; cannot map target token ids to codons.")

    for species, sid in species_to_id.items():
        species_weights = codon_weight_map.get(species, {})
        for token_id in range(vocab_size):
            token = id_to_token.get(token_id, None)
            if is_codon_token(token):
                weight_matrix[sid, token_id] = float(species_weights.get(token, 1.0))

    return weight_matrix.to(device)


class CustomTrainer(Seq2SeqTrainer):
    """
    Trainer with:
    - original cosine scheduler
    - optional focal loss
    - optional species/codon rarity weighting
    - optional per-example weighting (e.g. isoform weighting)
    """

    def __init__(
        self,
        train_len,
        *args,
        focal_gamma=0.0,
        codon_weight_map=None,
        species_list=None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        if self.args.max_steps > 0:
            self.max_epochs = (self.args.per_device_train_batch_size * self.args.max_steps) // train_len + 1
            self.max_steps = self.args.max_steps
        else:
            self.max_epochs = self.args.num_train_epochs
            self.max_steps = (self.max_epochs * train_len) // self.args.per_device_train_batch_size + 1

        self.t_initial = int((train_len / self.args.per_device_train_batch_size) * self.max_epochs)
        self.warmup_t = int(0.01 * self.t_initial)

        self.focal_gamma = float(focal_gamma)
        self.codon_weight_map = codon_weight_map or {}
        self.species_list = species_list or sorted(self.codon_weight_map.keys())
        self.species_to_id = {s: i for i, s in enumerate(self.species_list)}
        self._species_vocab_weight_matrix = None

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )

        self.lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=self.warmup_t,
            num_training_steps=self.max_steps
        )

    def _get_species_vocab_weight_matrix(self, device):
        if not self.codon_weight_map:
            return None

        if self._species_vocab_weight_matrix is None or self._species_vocab_weight_matrix.device != device:
            self._species_vocab_weight_matrix = build_species_vocab_weight_matrix(
                tokenizer=self.tokenizer,
                species_to_id=self.species_to_id,
                codon_weight_map=self.codon_weight_map,
                device=device,
            )
        return self._species_vocab_weight_matrix

    def _build_token_weights(self, labels, species_names, device):
        """
        Build token-level weights [B, T] from species_name + target token id.
        Non-codon and unknown species -> weight 1.0
        """
        B, T = labels.shape
        token_weights = torch.ones((B, T), dtype=torch.float, device=device)

        species_vocab_weight_matrix = self._get_species_vocab_weight_matrix(device)
        if species_vocab_weight_matrix is None:
            return token_weights

        species_ids = [self.species_to_id.get(s, -1) for s in species_names]
        species_ids = torch.tensor(species_ids, dtype=torch.long, device=device)

        labels_safe = labels.clone()
        labels_safe[labels_safe < 0] = 0

        valid_species_mask = species_ids >= 0
        for b in torch.where(valid_species_mask)[0].tolist():
            sid = species_ids[b].item()
            token_weights[b] = species_vocab_weight_matrix[sid][labels_safe[b]]

        return token_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        example_weight = inputs.pop("example_weight", None)
        species_names = inputs.pop("species_name", None)

        labels = inputs["labels"]

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask", None),
            decoder_input_ids=inputs.get("decoder_input_ids", None),
            labels=None,  # custom loss below
        )

        logits = outputs.logits  # [B, T, V]
        B, T, V = logits.shape

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        labels_safe = labels.clone()
        valid_mask = (labels != -100)

        labels_safe[~valid_mask] = 0

        true_log_probs = log_probs.gather(2, labels_safe.unsqueeze(-1)).squeeze(-1)  # [B, T]
        true_probs = probs.gather(2, labels_safe.unsqueeze(-1)).squeeze(-1)          # [B, T]

        ce_loss = -true_log_probs  # [B, T]

        # focal factor
        if self.focal_gamma > 0:
            focal_factor = (1.0 - true_probs).pow(self.focal_gamma)
        else:
            focal_factor = torch.ones_like(ce_loss)

        # codon rarity token weights
        if species_names is not None and self.codon_weight_map:
            token_weights = self._build_token_weights(labels, species_names, logits.device)
        else:
            token_weights = torch.ones_like(ce_loss)

        token_loss = ce_loss * focal_factor * token_weights
        token_loss = token_loss * valid_mask.float()

        per_example_loss = token_loss.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)

        # optional example-level weighting (e.g. isoform weighting)
        if example_weight is None:
            loss = per_example_loss.mean()
        else:
            if not torch.is_tensor(example_weight):
                example_weight = torch.tensor(example_weight, dtype=per_example_loss.dtype, device=per_example_loss.device)
            else:
                example_weight = example_weight.to(per_example_loss.device, dtype=per_example_loss.dtype)
            loss = (per_example_loss * example_weight).sum() / example_weight.sum().clamp_min(1e-8)

        return (loss, outputs) if return_outputs else loss