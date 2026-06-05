import torch
import numpy as np
from torch.utils.data import DataLoader, random_split

from src.data_generator import UARTSignalGenerator
from src.dataset import UARTDataset
from src.model import UARTClassifier
from src.trainer import Trainer
from src.evaluator import Evaluator

# ── Config ─────────────────────────────────────────────────────────────────────
SEED         = 42
N_SAMPLES    = 4000
BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 0.001
TRAIN_SPLIT  = 0.70
VAL_SPLIT    = 0.15
# test split  = 0.15 (remainder)
# ──────────────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ── 1. Generate data ───────────────────────────────────────────
    print("=" * 56)
    print("  UART Frame Classifier")
    print("=" * 56)
    print("\n[1/4] Generating synthetic UART signal dataset...")

    gen = UARTSignalGenerator(baud_rate=2400, sample_rate=38400, noise_std=0.12)
    signals, labels = gen.generate_dataset(n_samples=N_SAMPLES)

    unique, counts = np.unique(labels, return_counts=True)
    print(f"  Samples : {N_SAMPLES}  |  Signal length : {signals.shape[1]} pts")
    print(f"  Classes : {dict(zip(unique, counts))}")

    # ── 2. Build DataLoaders ───────────────────────────────────────
    print("\n[2/4] Splitting dataset...")
    dataset = UARTDataset(signals, labels)
    n_train = int(len(dataset) * TRAIN_SPLIT)
    n_val   = int(len(dataset) * VAL_SPLIT)
    n_test  = len(dataset) - n_train - n_val

    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(SEED)
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE)
    print(f"  Train: {n_train}  |  Val: {n_val}  |  Test: {n_test}")

    # ── 3. Train ───────────────────────────────────────────────────
    print("\n[3/4] Training...\n")
    model   = UARTClassifier(num_classes=4)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: UARTClassifier  |  Parameters: {n_params:,}\n")

    trainer = Trainer(model, device=device)
    trainer.train(train_loader, val_loader, epochs=EPOCHS, lr=LR)

    # ── 4. Evaluate ────────────────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")
    evaluator = Evaluator(model, device=device, output_dir='results')
    preds, true_labels = evaluator.get_predictions(test_loader)

    evaluator.print_report(preds, true_labels)

    print("Saving plots...")
    evaluator.plot_training_curves(
        trainer.train_losses, trainer.val_losses,
        trainer.train_accuracies, trainer.val_accuracies
    )
    evaluator.plot_confusion_matrix(preds, true_labels)

    print("\nAll done! Results saved to results/")


if __name__ == '__main__':
    main()
