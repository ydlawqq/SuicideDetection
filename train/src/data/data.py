from dataclasses import dataclass

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from ..config import DataConfig
from .utils import process_emoji


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


def get_splits(cfg: DataConfig) -> Splits:
    dataset = load_dataset('astromis/presuicidal_signals')
    df_train = dataset['train'].to_pandas()
    df_test = dataset['test'].to_pandas()

    df_train['text'] = df_train['text'].apply(process_emoji)
    df_test['text'] = df_test['text'].apply(process_emoji)
    df_train = df_train[df_train['text'].str.len() > 2]
    df_test = df_test[df_test['text'].str.len() > 1]

    y_test = df_test['label']
    X_test = df_test.drop(columns=['label'])

    y = df_train['label']
    X = df_train.drop(columns=['label'])

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )

    return Splits(X_train, X_valid, X_test, y_train, y_valid, y_test)


