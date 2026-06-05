import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

CLASS_NAMES = ['Valid Frame', 'Parity Error', 'Framing Error', 'Noise Burst']


class Evaluator:
    """Handles model evaluation, metrics, and result visualisation."""

    def __init__(self, model, device: str = 'cpu', output_dir: str = 'results'):
        self.model = model
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def get_predictions(self, loader: DataLoader):
        """Run inference and collect predictions and true labels."""
        self.model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for signals, labels in loader:
                signals = signals.to(self.device)
                outputs = self.model(signals)
                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())

        return np.array(all_preds), np.array(all_labels)

    def plot_training_curves(self, train_losses, val_losses,
                             train_accs, val_accs) -> None:
        """Save loss and accuracy curves side by side."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(train_losses) + 1)

        ax1.plot(epochs, train_losses, 'b-', label='Train')
        ax1.plot(epochs, val_losses, 'r--', label='Validation')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Curves')
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(epochs, [a * 100 for a in train_accs], 'b-', label='Train')
        ax2.plot(epochs, [a * 100 for a in val_accs], 'r--', label='Validation')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Accuracy Curves')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.suptitle('UART Frame Classifier — Training Progress', fontsize=13)
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'training_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved → {path}")

    def plot_confusion_matrix(self, preds, labels) -> None:
        """Save normalised confusion matrix."""
        cm = confusion_matrix(labels, preds)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Normalised Count')

        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right')
        ax.set_yticklabels(CLASS_NAMES)

        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{cm[i,j]}\n({cm_norm[i,j]:.0%})',
                        ha='center', va='center', fontsize=9,
                        color='white' if cm_norm[i, j] > 0.55 else 'black')

        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix — UART Frame Classification')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved → {path}")

    def print_report(self, preds, labels) -> None:
        print("\nPer-class Classification Report:")
        print(classification_report(labels, preds, target_names=CLASS_NAMES))
