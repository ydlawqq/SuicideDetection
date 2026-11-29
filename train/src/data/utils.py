import json
import re
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
import torch

with open("emoji_mapping_ru.json", encoding='utf-8') as f:
    emoji_mapping = json.load(f)


def process_emoji(text):
    pattern = r"<emoji>(.*?)</emoji>"

    def replace(match):
        description = match.group(1)
        translated = emoji_mapping.get(description, description)
        return f" <EMOJI>{translated}</EMOJI>"

    return re.sub(pattern, replace, text).strip()


def collate_fn(batch, pad_value):
    padding_value = pad_value

    sequences = [item["ids"] for item in batch]
    labels    = [item["labels"]    for item in batch]


    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=padding_value)
    labels = torch.stack(labels)
    return {
        'ids' : padded_sequences, 'labels': labels
    }
    

