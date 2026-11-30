import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch

from .config import load_config
from .data.loaders import build_dataloaders
from .models.hf import build_tokenizer, build_model
from .trainers.trainer import MyTrainer
from .trainers.tuner import run_tuning

TRAIN_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger(__name__)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_logging(loop_log: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(loop_log, mode="w", encoding="utf-8"),
        ],
        force=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--params_search', action='store_true',
                        help='Нужно ли подбирать параметры, перед обучением'
    )

    args = parser.parse_args()

    cfg = load_config(str(TRAIN_ROOT / "config.yaml"))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    log_dir = TRAIN_ROOT / 'logs'
    log_dir.mkdir(exist_ok=True)
    run_tag = f'{cfg.name}_{datetime.now():%Y%m%d_%H%M%S}'

    setup_logging(log_dir / f'{run_tag}_loop.log')
    run_log = (log_dir / f'{run_tag}.log').open('w', encoding='utf-8', buffering=1)
    sys.stdout = Tee(sys.__stdout__, run_log)

    tokenizer = build_tokenizer(cfg.model)
    loaders = build_dataloaders(cfg, tokenizer)

    if args.params_search:
        study = run_tuning(cfg, tokenizer, loaders, loaders.y_train, device)
        cfg.training.lr = study.best_params['lr']
        cfg.training.weight_decay = study.best_params['weight_decay']
        cfg.training.beta1 = study.best_params['beta1']

    model = build_model(cfg.model, tokenizer)

    pos_weight = torch.tensor([(1 - loaders.y_train.mean()) / loaders.y_train.mean()],
                              device=device) if cfg.training.class_imbalance == 'pos_weight' else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, eps=1e-8,
                                  weight_decay=cfg.training.weight_decay,
                                  betas=(cfg.training.beta1, 0.999))
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.3, end_factor=1.0,
                                                  total_iters=len(loaders.train))

    trainer = MyTrainer(model=model, name=cfg.name,
                        criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight),
                        val_criterion=torch.nn.BCEWithLogitsLoss(),
                        train_loader=loaders.train, valid_loader=loaders.valid,
                        test_loader=loaders.test, optimizer=optimizer,
                        scheduler=scheduler, device=device,
                        min_recall=cfg.training.min_recall)

    trainer.fit(epochs=cfg.training.epochs, patience=cfg.training.patience, plot_pr=True)

    trainer.run_test()


if __name__ == "__main__":
    main()
