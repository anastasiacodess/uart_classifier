import numpy as np
from typing import Tuple


class UARTSignalGenerator:
    """
    Generates synthetic UART signals with configurable parameters.
    Simulates the ATmega8515 USART setup: 2400 baud, 8 data bits,
    even parity, 1 stop bit — matching real coursework parameters.
    """

    def __init__(self, baud_rate: int = 2400, sample_rate: int = 38400,
                 noise_std: float = 0.12):
        self.baud_rate = baud_rate
        self.sample_rate = sample_rate
        self.samples_per_bit = sample_rate // baud_rate  # 16 samples per bit
        self.noise_std = noise_std

    def _byte_to_bits(self, byte: int) -> list:
        """Convert byte to list of bits, LSB first (UART convention)."""
        return [(byte >> i) & 1 for i in range(8)]

    def _calculate_parity(self, data_bits: list) -> int:
        """Calculate even parity bit."""
        return 0 if sum(data_bits) % 2 == 0 else 1

    def _bits_to_signal(self, bits: list, noise_scale: float = 1.0) -> np.ndarray:
        """Convert bit sequence to oversampled noisy signal."""
        signal = np.repeat(bits, self.samples_per_bit).astype(float)
        noise = np.random.normal(0, self.noise_std * noise_scale, len(signal))
        return signal + noise

    def generate_valid_frame(self, data_byte: int = None) -> np.ndarray:
        """Generate a correctly formed UART frame."""
        if data_byte is None:
            data_byte = np.random.randint(0, 256)
        data_bits = self._byte_to_bits(data_byte)
        parity = self._calculate_parity(data_bits)
        frame = [0] + data_bits + [parity] + [1]  # start + data + parity + stop
        return self._bits_to_signal(frame)

    def generate_parity_error(self, data_byte: int = None) -> np.ndarray:
        """Generate a frame with a deliberately flipped parity bit."""
        if data_byte is None:
            data_byte = np.random.randint(0, 256)
        data_bits = self._byte_to_bits(data_byte)
        wrong_parity = 1 - self._calculate_parity(data_bits)
        frame = [0] + data_bits + [wrong_parity] + [1]
        return self._bits_to_signal(frame)

    def generate_framing_error(self, data_byte: int = None) -> np.ndarray:
        """Generate a frame with an invalid stop bit (0 instead of 1)."""
        if data_byte is None:
            data_byte = np.random.randint(0, 256)
        data_bits = self._byte_to_bits(data_byte)
        parity = self._calculate_parity(data_bits)
        frame = [0] + data_bits + [parity] + [0]  # stop bit forced to 0
        return self._bits_to_signal(frame)

    def generate_noise_burst(self) -> np.ndarray:
        """Generate a heavily corrupted signal simulating line noise."""
        frame = [np.random.randint(0, 2) for _ in range(11)]
        return self._bits_to_signal(frame, noise_scale=3.5)

    def generate_dataset(self, n_samples: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate balanced dataset with 4 classes:
          0 — Valid frame
          1 — Parity error
          2 — Framing error
          3 — Noise burst
        """
        per_class = n_samples // 4
        generators = [
            (self.generate_valid_frame, 0),
            (self.generate_parity_error, 1),
            (self.generate_framing_error, 2),
            (self.generate_noise_burst, 3),
        ]

        signals, labels = [], []
        for fn, label in generators:
            for _ in range(per_class):
                signals.append(fn())
                labels.append(label)

        signals = np.array(signals)
        labels = np.array(labels)

        idx = np.random.permutation(len(labels))
        return signals[idx], labels[idx]
