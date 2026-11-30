from dataclasses import dataclass, field
from typing import Literal, Optional

import logging

import yaml

logger = logging.getLogger(__name__)


@dataclass
class HFModelConfig:
    model_id: str


@dataclass
class DataConfig:
    test_size: float = 0.15
    seed: int = 42
    max_length: int = 128


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 16
    lr: float = 5.2549280438836236e-06
    weight_decay: float = 0.00021374329468565795
    beta1: float = 0.9137069805515656
    min_recall: float = 0.95
    patience: int = 2
    class_imbalance: Literal['none', 'pos_weight', 'sampler'] = 'pos_weight'


@dataclass
class TuningConfig:
    n_trials: int = 10
    epochs: int = 3


@dataclass
class Config:
    name: str
    model: HFModelConfig
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)


def load_config(path: Optional[str] = None) -> Config:
    if path is None:
        logger.error('Нет путя к конфигу')
        raise ValueError('Не указан путь конфига к модели')

    with open(path, 'r') as f:
        data = yaml.safe_load(f)

    return Config(
        name=data['name'],
        model=HFModelConfig(**data['model']),
        data=DataConfig(**data.get('data', {})),
        training=TrainConfig(**data.get('training', {})),
        tuning=TuningConfig(**data.get('tuning', {})),
    )
