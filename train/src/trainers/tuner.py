import optuna
import gc
import torch

from ..config import Config
from ..models.hf import build_model
from .trainer import MyTrainer


def run_tuning(cfg: Config, tokenizer, loaders, y_train, device):

    def objective(trial):

        lr = trial.suggest_float(
            "lr", 3e-6, 1e-5, log=True
        )

        weight_decay = trial.suggest_float(
            "weight_decay", 1e-5, 0.1, log=True
        )

        beta1 = trial.suggest_float(
            "beta1", 0.85, 0.95
        )

        print(f'--- Trial {trial.number}: lr={lr:.2e}, weight_decay={weight_decay:.2e}, beta1={beta1:.3f} ---')

        gc.collect()


        model = build_model(cfg.model, tokenizer)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8, weight_decay=weight_decay, betas=(beta1, 0.999))
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.3, end_factor=1.0, total_iters=len(loaders.train))


        pos_weight = torch.tensor([(1 - y_train.mean()) / y_train.mean()],
                                  device=device) if cfg.training.class_imbalance == 'pos_weight' else None

        trainer = MyTrainer(model=model, name=f'{cfg.name}_trial_{trial.number}',
                            criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight),
                            val_criterion=torch.nn.BCEWithLogitsLoss(),
                            train_loader=loaders.train, valid_loader=loaders.valid,
                            test_loader=loaders.test, optimizer=optimizer,
                            scheduler=scheduler, device=device,
                            min_recall=cfg.training.min_recall)

        trainer.fit(epochs=cfg.tuning.epochs, trial=trial, plot_pr=False)


        return trainer.best_f1_with_pass_recall

    study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5, n_warmup_steps=1, interval_steps=1, n_min_trials=3
    )
)
    study.optimize(objective, n_trials=cfg.tuning.n_trials)

    return study
