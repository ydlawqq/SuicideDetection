from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import DataCollatorWithPadding

from .data import get_splits
from .dataset import MyDataset
from ..config import Config


@dataclass
class Loaders:
    train: DataLoader
    valid: DataLoader
    test: DataLoader
    y_train: pd.Series


def make_sampler(y_train):
    weights = 1.0 / np.bincount(y_train)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights[y_train]).double(),
        num_samples=len(y_train),
        replacement=True,
    )


def build_dataloaders(cfg: Config, tokenizer) -> Loaders:
    splits = get_splits(cfg.data)

    collate = DataCollatorWithPadding(tokenizer=tokenizer)
    sampler = make_sampler(splits.y_train) if cfg.training.class_imbalance == 'sampler' else None
    batch_size = cfg.training.batch_size

    train = MyDataset(splits.X_train['text'], splits.y_train, tokenizer, cfg.data.max_length)
    valid = MyDataset(splits.X_valid['text'], splits.y_valid, tokenizer, cfg.data.max_length)
    test = MyDataset(splits.X_test['text'], splits.y_test, tokenizer, cfg.data.max_length)

    return Loaders(
        train=DataLoader(train, batch_size=batch_size, collate_fn=collate,
                         sampler=sampler, shuffle=sampler is None),
        valid=DataLoader(valid, batch_size=batch_size, collate_fn=collate),
        test=DataLoader(test, batch_size=batch_size, collate_fn=collate),
        y_train=splits.y_train,
    )
