import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Tuple


class Trainer:
    """Manages the training and validation loop."""

    def __init__(self, model: nn.Module, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_accuracies: List[float] = []
        self.val_accuracies: List[float] = []

    def _run_epoch(self, loader: DataLoader, criterion: nn.Module,
                   optimizer=None) -> Tuple[float, float]:
        """Run one epoch. Pass optimizer=None for validation."""
        training = optimizer is not None
        self.model.train() if training else self.model.eval()

        total_loss, correct, total = 0.0, 0, 0

        with torch.set_grad_enabled(training):
            for signals, labels in loader:
                signals, labels = signals.to(self.device), labels.to(self.device)
                outputs = self.model(signals)
                loss = criterion(outputs, labels)

                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

        return total_loss / len(loader), correct / total

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 30, lr: float = 0.001) -> None:
        """Full training run with validation and learning rate scheduling."""
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        print(f"Training on: {self.device.upper()}")
        print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | "
              f"{'Val Loss':>8} | {'Val Acc':>7}")
        print("─" * 56)

        for epoch in range(1, epochs + 1):
            t_loss, t_acc = self._run_epoch(train_loader, criterion, optimizer)
            v_loss, v_acc = self._run_epoch(val_loader, criterion)
            scheduler.step()

            self.train_losses.append(t_loss)
            self.val_losses.append(v_loss)
            self.train_accuracies.append(t_acc)
            self.val_accuracies.append(v_acc)

            if epoch % 5 == 0 or epoch == 1:
                print(f"{epoch:>6} | {t_loss:>10.4f} | {t_acc:>8.1%} | "
                      f"{v_loss:>8.4f} | {v_acc:>6.1%}")
