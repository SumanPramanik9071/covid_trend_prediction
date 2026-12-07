from __future__ import annotations

import numpy as np
import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Univariate LSTM that predicts the next smoothed daily case count."""

    def __init__(self, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(inputs)
        last_hidden = sequence_output[:, -1, :]
        return self.output(self.dropout(last_hidden))


def create_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create rolling windows and the index of each target value."""
    X, y, target_indices = [], [], []
    for target_idx in range(lookback, len(values)):
        X.append(values[target_idx - lookback:target_idx])
        y.append(values[target_idx])
        target_indices.append(target_idx)
    return (
        np.asarray(X, dtype=np.float32).reshape(-1, lookback, 1),
        np.asarray(y, dtype=np.float32).reshape(-1, 1),
        np.asarray(target_indices, dtype=np.int64),
    )
