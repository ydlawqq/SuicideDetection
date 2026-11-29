from datasets import load_dataset
from train.src.data.utils import process_emoji
from train.src.data._dataset import MyDataset
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
import pandas as pd

dataset = load_dataset('astromis/presuicidal_signals')

df_train = dataset['train'].to_pandas()
df_test = dataset['test'].to_pandas()


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_valid: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_valid: pd.Series

def get_splits(test_size=0.15)-> Splits:

    df_train['text'] = df_train['text'].apply(process_emoji)
    df_test['text'] = df_test['text'].apply(process_emoji)
    df_train = df_train[df_train['text'].str.len() > 2]
    df_test = df_test[df_test['text'].str.len() >1]

    y_test = df_test['label']
    X_test = df_test.drop(columns=['label'])

    y = df_train['label']
    X = df_train.drop(columns=['label'])

    X_train, X_valid, y_train, y_valid = train_test_split(X,  y, test_size=test_size, stratify=y, random_state=42)

    return Splits(X_train, X_valid, X_test, y_train, y_valid, y_test)


def make_datasets(splits: Splits, tokenizer):

    return (
        MyDataset(splits.X_train, splits.y_train, tokenizer=tokenizer),
        MyDataset(splits.X_valid, splits.y_valid, tokenizer=tokenizer),
        MyDataset(splits.X_test, splits.y_test, tokenizer=tokenizer)
    )

