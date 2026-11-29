import torch
from torch.utils.data import Dataset



class MyDataset(Dataset):

    def __init__(self, input, tokenizer, labels, attention_mask=True):

        self.text = input.tolist()
        tokenized_text = tokenizer(self.text, padding=False, truncation=True, max_length=128, return_tensors=None)

        self.enc = tokenized_text
        
        self.labels = labels.tolist()
        
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {k: torch.tensor(v[index], dtype=torch.long) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item

