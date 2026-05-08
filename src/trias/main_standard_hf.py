import os

from transformers import (
    Seq2SeqTrainingArguments,
    HfArgumentParser,
    BartForConditionalGeneration,
    AutoTokenizer,
    AutoConfig, # use my config
)
import torch

# from configuration import BartConfig
from argument_class import DatasetArguments, ModelArguments
from trainer_standard_hf import CustomTrainer
from datacollator import DataCollatorForBART
from utils import *
from trias import *

import warnings
warnings.filterwarnings("ignore")


def is_global_zero():
    return int(os.environ.get("RANK", os.environ.get("PMI_RANK", "0"))) == 0


def debug_enabled():
    return os.environ.get("TRIAS_DEBUG_PRINT", "0") == "1"


def print_model_stats(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total params:     {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"Model size (params only): {total_bytes / 1024**2:.2f} MB")



def main():
    ### Load arguments 
    parser = HfArgumentParser((DatasetArguments, ModelArguments, Seq2SeqTrainingArguments))
    data_args, model_args, training_args = parser.parse_args_into_dataclasses()

    ### Load the configuration
    # config = BartConfig()
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)  # use my config
    # filtered_model_args = {k: v for k, v in vars(model_args).items() if v is not None}
    # config.update(filtered_model_args)

    ### Initialize the tokenizer
    # tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=False, trust_remote_code=True)  # use my tokenizer

    
    ## Load the model from a checkpoint if given, otherwise initialize a new model
    if training_args.resume_from_checkpoint:
        model = BartForConditionalGeneration.from_pretrained(training_args.resume_from_checkpoint, config=config)
    else:
        model = BartForConditionalGeneration(config=config)
    
    
    if is_global_zero():
        print_model_stats(model)
        print("model vocab_size:", model.config.vocab_size)
        print("pad_token_id:", model.config.pad_token_id)
        print("decoder_start_token_id:", model.config.decoder_start_token_id)
        print("eos_token_id:", model.config.eos_token_id)
    
    ### Load and tokenize data 
    dataset = custom_load_dataset(
        data_args.dataset_name,
        streaming=False,
        train_files=data_args.train_files,
    )
    # dataset = custom_load_dataset(data_args.dataset_name, streaming=False)
    # shuffled_dataset = dataset.shuffle(seed=training_args.seed)
    
    debug_printed = not (is_global_zero() and debug_enabled())

    def tokenize(element):
        nonlocal debug_printed

        # Create protein strings with species tags
        protein_with_species_tag = [
            f">>{species}<< {protein}"
            for species, protein in zip(element["species_name"], element["protein"])
        ]
        # extract CDS from mRNA
        # cds = [
        #     mrna[start:end]
        #     for mrna, start, end in zip(element["mrna"], element["codon_start"], element["codon_end"])
        # ]
        cds = element["cds"]
        # toknize
        tokenized_input = tokenizer(protein_with_species_tag, 
                                    text_target=cds, 
                                    truncation=True,
                                    # padding=True,
                                    max_length=data_args.max_seq_len,
                                    )
        # add reweighting for isoforms
        # alpha = 0
        # tokenized_input["example_weight"] = [
        #     1.0 / (max(int(n), 1) ** alpha)
        #     for n in element["iso_count"]
        # ]
        
        if not debug_printed:
            n = min(2, len(protein_with_species_tag))
            print("\n===== FIRST TOKENIZED EXAMPLES =====")
            for i in range(n):
                print(f"\n--- example {i} ---")
                print("species_name:", element["species_name"][i])
                if "id" in element:
                    print("id:", element["id"][i])
                elif "gene_id" in element:
                    print("gene_id:", element["gene_id"][i])
                elif "transcript_id" in element:
                    print("transcript_id:", element["transcript_id"][i])

                print("raw input:", protein_with_species_tag[i][:200])
                print("raw cds:", cds[i][:200])

                print("input_ids[:50]:", tokenized_input["input_ids"][i][:50])
                print("labels[:50]:", tokenized_input["labels"][i][:50])

                print("input len:", len(tokenized_input["input_ids"][i]))
                print("label len:", len(tokenized_input["labels"][i]))

                print("decoded input:")
                print(tokenizer.decode(tokenized_input["input_ids"][i], skip_special_tokens=False))

                label_ids = [x for x in tokenized_input["labels"][i] if x != -100]
                print("decoded labels:")
                print(tokenizer.decode(label_ids, skip_special_tokens=False))

            debug_printed = True

        return tokenized_input

    # train_dataset = shuffled_dataset["train"].map(tokenize, batched=True, remove_columns=shuffled_dataset["train"].column_names)
    # val_dataset = None
    # if "val" in shuffled_dataset:
    #     val_dataset = shuffled_dataset["val"].map(tokenize, batched=True, remove_columns=shuffled_dataset["val"].column_names)

    # Avoid global preprocessing barriers here: tokenizing millions of rows on
    # only rank 0 can exceed NCCL's 30 minute collective watchdog timeout.
    train_dataset = dataset["train"].shuffle(seed=training_args.seed).map(
        tokenize,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    val_dataset = None
    if "val" in dataset:
        val_dataset = dataset["val"].map(
            tokenize,
            batched=True,
            remove_columns=dataset["val"].column_names
        )
    
    data_collator = DataCollatorForBART(tokenizer, model, mlm_probability=0.15)

    ### Train model    
    trainer = CustomTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        train_len=data_args.train_len        
    )

    if training_args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
