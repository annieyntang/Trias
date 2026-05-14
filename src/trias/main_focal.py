from transformers import (
    Seq2SeqTrainingArguments,
    HfArgumentParser,
    BartForConditionalGeneration,
    AutoTokenizer,
    AutoConfig,
)

from argument_class import DatasetArguments, ModelArguments
from trainer import CustomTrainer, load_codon_weight_map
from datacollator import DataCollatorForBART
from utils import *
from trias import *

import warnings
warnings.filterwarnings("ignore")


def main():
    # -----------------------------
    # Load arguments
    # -----------------------------
    parser = HfArgumentParser((DatasetArguments, ModelArguments, Seq2SeqTrainingArguments))
    data_args, model_args, training_args = parser.parse_args_into_dataclasses()

    # -----------------------------
    # Load config / tokenizer / model
    # -----------------------------
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        use_fast=False,
        trust_remote_code=True,
    )

    model = BartForConditionalGeneration(config=config)

    # -----------------------------
    # Load dataset
    # -----------------------------
    dataset = custom_load_dataset(data_args.dataset_name, streaming=False)

    # -----------------------------
    # Loss experiment config
    # -----------------------------
    # Choose ONE of the following:

    # Experiment 1: weighted CE only
    # focal_gamma = 0.0
    # codon_weight_json = "/projects/u6fc/annieyntang/Trias/weights/codon_weights.json"

    # Experiment 2: focal only
    # focal_gamma = 2.0
    # codon_weight_json = None

    # Experiment 3: weighted focal
    focal_gamma = 2.0
    codon_weight_json = "/projects/u6fc/annieyntang/Trias/weights/codon_weights.json"

    codon_weight_map = load_codon_weight_map(codon_weight_json)
    species_list = sorted(codon_weight_map.keys()) if codon_weight_map is not None else None

    # -----------------------------
    # Tokenization
    # -----------------------------
    def tokenize(element):
        protein_with_species_tag = [
            f">>{species}<< {protein}"
            for species, protein in zip(element["species_name"], element["protein"])
        ]

        cds = element["cds"]

        tokenized = tokenizer(
            protein_with_species_tag,
            text_target=cds,
            truncation=True,
            padding=True,
            max_length=data_args.max_seq_len,
        )

        # keep species for species-specific codon weighting
        tokenized["species_name"] = element["species_name"]

        # keep optional example-level weight
        # alpha=0 means all examples get weight 1.0
        alpha = 0
        tokenized["example_weight"] = [
            1.0 / (max(int(n), 1) ** alpha)
            for n in element["iso_count"]
        ]

        return tokenized

    # remove original columns; tokenized outputs remain
    train_dataset = dataset["train"].shuffle(seed=training_args.seed).map(
        tokenize,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    val_dataset = None
    if "val" in dataset:
        val_dataset = dataset["val"].map(
            tokenize,
            batched=True,
            remove_columns=dataset["val"].column_names,
        )

    # -----------------------------
    # Data collator
    # -----------------------------
    data_collator = DataCollatorForBART(
        tokenizer=tokenizer,
        model=model,
        mlm_probability=0.15,
    )

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = CustomTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        train_len=data_args.train_len,
        focal_gamma=focal_gamma,
        codon_weight_map=codon_weight_map,
        species_list=species_list,
    )

    # -----------------------------
    # Train
    # -----------------------------
    if training_args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        trainer.train()


if __name__ == "__main__":
    main()