import copy

import logging
from tqdm.auto import tqdm

import torch
import numpy as np

import optuna
from sklearn.metrics import f1_score, precision_score, accuracy_score, precision_recall_curve, average_precision_score, recall_score
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class MyTrainer:
    def __init__(
        self, model, name,
        criterion, train_loader, min_recall,
        valid_loader, test_loader, optimizer, val_criterion,
        scheduler=None, device=None, save=False,
        early_stopping=None
    ):
        self.model = model
        self.val_criterion = val_criterion
        self.name = name
        self.min_recall = min_recall
        self.criterion = criterion
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.early_stopping = early_stopping

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.history = []

        self.best_state = None
        self.best_valid_loss = float("inf")
        self.best_f1_with_pass_recall = float("-inf")
        self.best_ap = float('-inf')

    def train_epoch(self):
        self.model.train()
        train_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc="Training")

        for batch in progress_bar:
            batch = {k: v.to(self.device) for k, v in batch.items()}

            labels = batch["labels"].float()

            self.optimizer.zero_grad(set_to_none=True)

            logits = self.model(input_ids=batch['input_ids'],
                                attention_mask=batch['attention_mask']).logits.float().squeeze(1)

            assert torch.isfinite(logits).all(), 'Nan logits'

            loss = self.criterion(logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        return train_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch, plot_pr=True, loader=None):
        if loader is None:
            loader = self.valid_loader
        self.model.eval()

        valid_loss = 0.0
        all_probs = []
        all_labels = []

        for batch in tqdm(loader, desc="Validation"):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            labels = batch["labels"].float()

            logits = self.model(input_ids=batch['input_ids'],
                                attention_mask=batch['attention_mask']).logits.float().squeeze(1)

            assert torch.isfinite(logits).all(), 'Nan logits'


            loss = self.val_criterion(logits, labels)
            valid_loss += loss.item()

            probs = torch.sigmoid(logits)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

        valid_loss/=len(loader)

        all_probs = torch.cat(all_probs).numpy()
        all_labels = torch.cat(all_labels).numpy()
        ap = average_precision_score(all_labels, all_probs)
        precision, recall, thresholds = precision_recall_curve(all_labels, all_probs)
        f1 = 2.0*precision * recall / (precision + recall + 1e-12)

        ok = recall>=self.min_recall
        f1_masked = np.where(ok, f1, -np.inf)

        i = np.argmax(f1) if not ok.any() else np.argmax(f1_masked)

        best_f1 = f1[i]

        logger.info(f"Name: {self.name} | Threshold: {thresholds[i]:.3f} | "
            f"Precision: {precision[i]:.3f} | Recall: {recall[i]:.3f} | F1: {f1[i]:.3f}")

        if plot_pr:
            plt.figure(figsize=(6, 5))
            plt.plot(recall, precision, label=f"AP = {ap:.3f}")
            plt.axhline(y=all_labels.mean(), color="gray", linestyle="--", label=f"Baseline = {all_labels.mean():.3f}")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall curve")
            plt.legend()
            plt.grid(True)
            plt.show()

        print(f'Лучший результат: f1: {best_f1}, recall: {recall[i]} threshold: {thresholds[i]}, ap: {ap}')

        return {
            "best_f1_and_pass_recall": best_f1,
            "recall": recall[i],
            "threshold": thresholds[i],
            "epoch": epoch,
            "valid_loss": valid_loss,
            "average_precision": ap,
        }


    @torch.no_grad()
    def run_test(self):
        all_preds = []
        all_labels = []
        all_probs = []
        for batch in tqdm(self.test_loader, desc="Testing"):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            labels = batch["labels"].float()

            logits = self.model(input_ids=batch['input_ids'],
                                attention_mask=batch['attention_mask']).logits.float().squeeze(1)

            assert torch.isfinite(logits).all(), 'Nan logits'

            probs = torch.sigmoid(logits)

            preds = (probs >= self.threshold).long()

            all_preds.append(preds.cpu())

            all_labels.append(labels.cpu())

            all_probs.append(probs.cpu())

        all_labels = torch.cat(all_labels).numpy()

        all_preds = torch.cat(all_preds).numpy()

        all_probs = torch.cat(all_probs).numpy()

        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        acc = accuracy_score(all_labels, all_preds)

        logger.critical(f'TEST RESULT: precision: {precision:.3f} | recall: {recall:.4f} | f1: {f1:.3f} | accuracy: {acc:.3f}')

        return {
        "threshold": self.threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        }

    def fit(self, epochs,
        plot_pr=True,
        restore_best=True, patience=2, trial=None
    ):
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self.train_epoch()
            val_metrics = self.validate(epoch=epoch, plot_pr=plot_pr)
            logger.warning(f'Name: {self.name} | Epoch: {epoch} | Validation loss: {val_metrics['valid_loss']:.3f} | Validation ap: {val_metrics['average_precision']}')

            if self.best_f1_with_pass_recall < val_metrics['best_f1_and_pass_recall']:
                self.threshold = val_metrics['threshold']
                self.best_f1_with_pass_recall = val_metrics['best_f1_and_pass_recall']
                self.best_state = copy.deepcopy(
                    self.model.state_dict()
                )
                patience_counter=0
            else:
                patience_counter+=1

            if val_metrics['average_precision'] > self.best_ap:
                self.best_ap = val_metrics['average_precision']

            if patience_counter >= patience:
                print(f'Early stop triggered after {epoch} epoch')
                break

            self.history.append({'validate_metrics': val_metrics, 'train_loss': train_loss, 'epoch': epoch})

            if trial is not None:
                trial.report(val_metrics['average_precision'], epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        if restore_best and self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            print(f"Restored best model by constrained F1 (recall >= {self.min_recall})")
            print(f'Best F1 with recall >= {self.min_recall}: {self.best_f1_with_pass_recall:.3f}')

        if self.save:
            torch.save(self.model.state_dict(), "/home/ydlawq/SuicideDetection/app/weights/best_model_weights.pth")


        return self.history
