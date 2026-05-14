import torch
from transformers import DataCollatorForSeq2Seq


def mask_tokens(inputs, tokenizer, mlm_probability=0.15, num_prefix_tokens=1):
    """
    Randomly mask encoder-side input tokens, excluding:
    - the prefix species token region
    - tokenizer special tokens
    """
    probability_matrix = torch.full(inputs.shape, mlm_probability)

    special_tokens_mask = [
        [1] * num_prefix_tokens + tokenizer.get_special_tokens_mask(
            val[num_prefix_tokens:], already_has_special_tokens=True
        )
        for val in inputs.tolist()
    ]
    probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    inputs[masked_indices] = tokenizer.mask_token_id
    return inputs


class DataCollatorForBART(DataCollatorForSeq2Seq):
    def __init__(self, tokenizer, model, mlm_probability=0.15, num_prefix_tokens=1):
        super().__init__(tokenizer=tokenizer, model=model)
        self.mlm_probability = mlm_probability
        self.tokenizer = tokenizer
        self.num_prefix_tokens = num_prefix_tokens

    def __call__(self, features):
        # preserve non-tensor metadata for custom loss
        species_names = None
        example_weights = None

        if "species_name" in features[0]:
            species_names = [f["species_name"] for f in features]

        if "example_weight" in features[0]:
            example_weights = [f["example_weight"] for f in features]

        # remove metadata before parent collator tensorizes batch
        clean_features = []
        for f in features:
            clean_f = {k: v for k, v in f.items() if k not in {"species_name", "example_weight"}}
            clean_features.append(clean_f)

        batch = super().__call__(clean_features)

        # apply encoder-side masking
        batch["input_ids"] = mask_tokens(
            batch["input_ids"],
            self.tokenizer,
            self.mlm_probability,
            self.num_prefix_tokens,
        )

        # re-attach metadata
        if species_names is not None:
            batch["species_name"] = species_names

        if example_weights is not None:
            batch["example_weight"] = torch.tensor(example_weights, dtype=torch.float)

        return batch