import torch
from torch.utils.data import Dataset


class MyDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.text = texts.tolist()
        self.enc = tokenizer(self.text, padding=False, truncation=True,
                             max_length=max_length, return_tensors=None)
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {k: torch.tensor(v[index], dtype=torch.long) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item
