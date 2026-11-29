from collections import Counter

import numpy as np
import torch
from mawo_razdel import tokenize
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..config import RNNModelConfig


class RNNTokenizer:
    def __init__(self, tokenize_fn=None, min_freq=2, max_len=None, lowercase=True):
        self.tokenize_fn = tokenize_fn or razdel_tokenize
        self.min_freq = min_freq
        self.max_len = max_len
        self.lowercase = lowercase

        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        self.pad_token_id = 0
        self.unk_token_id = 1

    def fit(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(self._tokenize(text))
        for token, freq in counter.most_common():
            if freq >= self.min_freq:
                self.vocab[token] = len(self.vocab)
        return self

    def fit_max_len(self, texts, pct=99):
        lengths = np.array([len(self._tokenize(t)) for t in texts])
        self.max_len = int(np.percentile(lengths, pct))
        return self.max_len, lengths.mean(), np.percentile(lengths, pct)

    def encode(self, texts, **kwargs):
        output = {'input_ids': []}
        for t in texts:
            tokens = self._tokenize(t)
            ids = [self.vocab.get(tok, self.unk_token_id) for tok in tokens]
            if self.max_len is not None:
                ids = ids[:self.max_len]
            output['input_ids'].append(ids)
        return output

    def __call__(self, texts, **kwargs):
        return self.encode(texts, **kwargs)

    def _tokenize(self, text):
        tokens = self.tokenize_fn(text)
        words = [getattr(t, 'text', t) for t in tokens]
        return [w.lower() for w in words] if self.lowercase else words

    def __len__(self):
        return len(self.vocab)


class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_index=0):
        super().__init__()

        self.embeddings = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_index,  
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,  
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.pad_index = pad_index

    def forward(self, input_ids):
        lengths = (input_ids != self.pad_index).sum(dim=-1)  

        embeds = self.embeddings(input_ids)  # [batch, seq, embed]

        
        packed = pack_padded_sequence(embeds, lengths.cpu(), batch_first=True, enforce_sorted=False)

        _, (h_n, _) = self.lstm(packed)

        h = torch.cat([h_n[-2], h_n[-1]], dim=-1)  

        logits = self.fc(self.dropout(h))  # [batch, 1]
        
        return logits.squeeze(-1)


def build_tokenizer(cfg: RNNModelConfig, train_texts: list[str]):
    tokenizer = RNNTokenizer(tokenize_fn=tokenize, min_freq=cfg.min_freq)
    tokenizer.fit_max_len(train_texts, pct=cfg.max_len_pct)
    tokenizer.fit(train_texts)
    
    return tokenizer


def build_model(cfg: RNNModelConfig, tokenizer: RNNTokenizer):
    return RNNClassifier(
        vocab_size=len(tokenizer),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )
