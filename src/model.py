import torch
import torch.nn as nn


class UARTClassifier(nn.Module):
    """
    1D Convolutional Neural Network for UART frame classification.

    Architecture rationale:
    - Conv1d layers learn temporal patterns in the oversampled signal
      (e.g. transitions at bit boundaries, parity position, stop bit)
    - BatchNorm stabilises training across varied noise levels
    - AdaptiveAvgPool makes the model input-length agnostic
    - Dropout reduces overfitting on the small synthetic dataset
    """

    def __init__(self, num_classes: int = 4):
        super(UARTClassifier, self).__init__()

        self.features = nn.Sequential(
            # Block 1 — captures bit-level transitions (kernel ~ 1 bit width)
            nn.Conv1d(1, 16, kernel_size=16, stride=1, padding=8),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Block 2 — captures multi-bit patterns (parity region, stop bit)
            nn.Conv1d(16, 32, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Block 3 — frame-level abstraction
            nn.Conv1d(32, 64, kernel_size=4, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
