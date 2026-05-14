import os

import torch
from transformers import DataCollatorForSeq2Seq


def is_global_zero():
    return int(os.environ.get("RANK", os.environ.get("PMI_RANK", "0"))) == 0


def debug_enabled():
    return os.environ.get("TRIAS_DEBUG_PRINT", "0") == "1"


def mask_tokens(inputs, tokenizer, mlm_probability=0.15, num_prefix_tokens=1):
    """ Prepare masked tokens inputs for masked language modeling """
    probability_matrix = torch.full(inputs.shape, mlm_probability)
    
    # Ensure that the first `num_prefix_tokens` tokens are not masked
    special_tokens_mask = [
        [1] * num_prefix_tokens + tokenizer.get_special_tokens_mask(val[num_prefix_tokens:], already_has_special_tokens=True) 
        for val in inputs.tolist()
    ]
    probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)
    masked_indices = torch.bernoulli(probability_matrix).bool()

    inputs[masked_indices] = tokenizer.mask_token_id

    return inputs


# class DataCollatorForBART(DataCollatorForSeq2Seq):    
#     def __init__(self, tokenizer, model, mlm_probability=0.15, num_prefix_tokens=1):
#         super().__init__(tokenizer, model)
#         self.mlm_probability = mlm_probability
#         self.tokenizer = tokenizer
#         self.num_prefix_tokens = num_prefix_tokens

#     # def __call__(self, features):
#     #     batch = super().__call__(features)
#     #     batch['input_ids'] = mask_tokens(batch['input_ids'], self.tokenizer, self.mlm_probability, self.num_prefix_tokens)
#     #     return batch
    
#     # add reweighting tensor
#     def __call__(self, features):
#         example_weights = [f.pop("example_weight", 1.0) for f in features]

#         batch = super().__call__(features)
#         batch["input_ids"] = mask_tokens(
#             batch["input_ids"],
#             self.tokenizer,
#             self.mlm_probability,
#             self.num_prefix_tokens,
#         )
#         batch["example_weight"] = torch.tensor(example_weights, dtype=torch.float)

#         return batch


class DataCollatorForBART(DataCollatorForSeq2Seq):
    def __init__(self, tokenizer, model, mlm_probability=0.15, num_prefix_tokens=1):
        super().__init__(tokenizer, model)
        self.mlm_probability = mlm_probability
        self.tokenizer = tokenizer
        self.num_prefix_tokens = num_prefix_tokens
        self._debug_printed = not (is_global_zero() and debug_enabled())

    def __call__(self, features):
        debug_indices = [f.pop("debug_indices", -1) for f in features]
        for f in features:
            f.pop("example_weight", None)

        batch = super().__call__(features)
        batch["debug_indices"] = torch.tensor(debug_indices, dtype=torch.long)

        input_ids_before_mask = batch["input_ids"].clone()

        batch["input_ids"] = mask_tokens(
            batch["input_ids"],
            self.tokenizer,
            self.mlm_probability,
            self.num_prefix_tokens,
        )

        if not self._debug_printed:
            n = min(3, batch["input_ids"].size(0))

            print("\n===== COLLATOR DEBUG: FIRST BATCH =====", flush=True)
            print("input_ids shape:", tuple(batch["input_ids"].shape))
            print("attention_mask shape:", tuple(batch["attention_mask"].shape))
            print("labels shape:", tuple(batch["labels"].shape))
            print("pad_token_id:", self.tokenizer.pad_token_id)
            print("mask_token_id:", self.tokenizer.mask_token_id)

            total_input_pad = (batch["input_ids"] == self.tokenizer.pad_token_id).sum().item()
            total_label_ignored = (batch["labels"] == -100).sum().item()
            total_masked = (batch["input_ids"] == self.tokenizer.mask_token_id).sum().item()

            print("total input pad tokens:", total_input_pad)
            print("total label -100 tokens:", total_label_ignored)
            print("total masked input tokens:", total_masked)

            for i in range(n):
                print(f"\n--- batch example {i} ---")
                print("input_ids before mask [:50]:", input_ids_before_mask[i][:50].tolist())
                print("input_ids after  mask [:50]:", batch["input_ids"][i][:50].tolist())
                print("attention_mask      [:50]:", batch["attention_mask"][i][:50].tolist())
                print("labels              [:50]:", batch["labels"][i][:50].tolist())

                input_len = batch["attention_mask"][i].sum().item()
                label_valid_len = (batch["labels"][i] != -100).sum().item()
                num_input_pad = (batch["input_ids"][i] == self.tokenizer.pad_token_id).sum().item()
                num_label_ignored = (batch["labels"][i] == -100).sum().item()
                num_masked = (batch["input_ids"][i] == self.tokenizer.mask_token_id).sum().item()

                print("input valid len:", input_len)
                print("label valid len:", label_valid_len)
                print("num input pad:", num_input_pad)
                print("num label -100:", num_label_ignored)
                print("num masked tokens:", num_masked)

                print("decoded input BEFORE mask:")
                print(self.tokenizer.decode(input_ids_before_mask[i], skip_special_tokens=False))

                print("decoded input AFTER mask:")
                print(self.tokenizer.decode(batch["input_ids"][i], skip_special_tokens=False))

                label_ids = batch["labels"][i][batch["labels"][i] != -100].tolist()
                print("decoded labels:")
                print(self.tokenizer.decode(label_ids, skip_special_tokens=False))

            self._debug_printed = True

        return batch
