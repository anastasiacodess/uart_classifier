import torch
import numpy as np
from torch.utils.data import Dataset


class UARTDataset(Dataset):
    """
    PyTorch Dataset wrapping synthetic UART signals.
    Signals are shaped (1, L) to match Conv1d input expectations.
    """

    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        # Add channel dimension: (N, L) → (N, 1, L)
        self.signals = torch.FloatTensor(signals).unsqueeze(1)
        self.labels = torch.LongTensor(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.signals[idx], self.labels[idx]
