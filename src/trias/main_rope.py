from datasets import load_dataset
from transformers import (
    Seq2SeqTrainingArguments,
    HfArgumentParser,
    # BartForConditionalGeneration,
    AutoTokenizer,
    AutoConfig, # use my config
)
import torch

# from configuration import BartConfig
from argument_class import DatasetArguments, ModelArguments
from trainer import CustomTrainer
from datacollator import DataCollatorForBART
from utils import *
from trias import *

import warnings
warnings.filterwarnings("ignore")

# added for rope
from modeling_bart_rope import BartForConditionalGeneration


def main():
    ### Load arguments 
    parser = HfArgumentParser((DatasetArguments, ModelArguments, Seq2SeqTrainingArguments))
    data_args, model_args, training_args = parser.parse_args_into_dataclasses()

    ### Load the configuration
    # config = BartConfig()
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)  # use my config
    # filtered_model_args = {k: v for k, v in vars(model_args).items() if v is not None}
    # config.update(filtered_model_args)

    # added rope
    config.use_rope = True
    config.use_cache = False

    ### Initialize the tokenizer
    # tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=False, trust_remote_code=True)  # use my tokenizer

    
    ### Load the model from a checkpoint if given, otherwise initialize a new model
    # if training_args.resume_from_checkpoint:
    #     model = BartForConditionalGeneration.from_pretrained(training_args.resume_from_checkpoint, config=config)
    # else:
    #     model = BartForConditionalGeneration(config=config)
    
    # modified: load model or resume from checkpoint
    model = BartForConditionalGeneration(config=config)
    
    ### Load and tokenize data 
    dataset = custom_load_dataset(data_args.dataset_name, streaming=False)
    # dataset = custom_load_dataset(data_args.dataset_name, streaming=True)
    # shuffled_dataset = dataset.shuffle(seed=training_args.seed)

    def tokenize(element):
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
                                    padding=True,
                                    max_length=data_args.max_seq_len,
                                    )
        # add reweighting scale
        alpha = 0
        tokenized_input["example_weight"] = [
            1.0 / (max(int(n), 1) ** alpha)
            for n in element["iso_count"]
        ]
        
        return tokenized_input

    # train_dataset = shuffled_dataset["train"].map(tokenize, batched=True, remove_columns=shuffled_dataset["train"].column_names)
    # val_dataset = None
    # if "val" in shuffled_dataset:
    #     val_dataset = shuffled_dataset["val"].map(tokenize, batched=True, remove_columns=shuffled_dataset["val"].column_names)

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
