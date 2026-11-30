import torch
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from ..config import HFModelConfig

special_tokens = {'additional_special_tokens': [
    '<EMOJI>', '</EMOJI>'
]}


def build_tokenizer(cfg: HFModelConfig):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    tokenizer.add_special_tokens(special_tokens)
    
    return tokenizer


def build_model(cfg: HFModelConfig, tokenizer):
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_id, num_labels=1, 
        ignore_mismatched_sizes=True, problem_type='multi_label_classification', dtype=torch.float32,                   
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    return model
