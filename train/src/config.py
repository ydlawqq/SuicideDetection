from dataclasses import dataclass
from typing import Literal


@dataclass
class HFModelConfig:
    kind: Literal['hf'] = 'hf'
    model_id: str 


@dataclass
class RNNModelConfig:
    kind: Literal['rnn'] = 'rnn'
    min_freq: int
    max_len_pct: int
    embed_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float



ModelConfig = RNNModelConfig | HFModelConfig
