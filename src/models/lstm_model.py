"""Compact LSTM model: 60-day lookback of feature vectors -> 5-day forward return.

Per-symbol sequence batching. Trained on cross-sectional pooled data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:
    raise SystemExit("torch not installed. pip install torch") from e


LOOKBACK = 60


class _SeqDataset(Dataset):
    """Build (lookback, features) sequences per symbol from a long panel."""

    def __init__(self, panel: pd.DataFrame, feature_cols: list[str], target_col: str,
                 lookback: int = LOOKBACK):
        self.samples: list[tuple[np.ndarray, float]] = []
        self.feature_cols = feature_cols
        panel = panel.sort_values(["symbol", "date"]).copy()
        for sym, g in panel.groupby("symbol"):
            g = g.reset_index(drop=True)
            arr = g[feature_cols].to_numpy(dtype=np.float32)
            tgt = g[target_col].to_numpy(dtype=np.float32)
            for i in range(lookback, len(g)):
                x = arr[i - lookback : i]
                y = tgt[i]
                if np.isnan(x).any() or np.isnan(y):
                    continue
                self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMModel:
    def __init__(self, hidden_size: int = 64, epochs: int = 10, batch_size: int = 256,
                 lr: float = 1e-3, device: str | None = None):
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _LSTMNet | None = None
        self.feature_cols: list[str] = []

    def fit(self, panel: pd.DataFrame, feature_cols: list[str], target_col: str = "target") -> "LSTMModel":
        self.feature_cols = feature_cols
        ds = _SeqDataset(panel, feature_cols, target_col)
        if len(ds) == 0:
            raise RuntimeError("No training sequences (dataset empty after NaN filtering).")
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)

        self.net = _LSTMNet(input_size=len(feature_cols), hidden_size=self.hidden_size).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        for epoch in range(self.epochs):
            total = 0.0
            n = 0
            self.net.train()
            for x, y in dl:
                x = x.to(self.device)
                y = y.to(self.device)
                opt.zero_grad()
                pred = self.net(x)
                loss = loss_fn(pred, y)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(y)
                n += len(y)
            print(f"  LSTM epoch {epoch + 1}/{self.epochs}: train_mse={total / max(n, 1):.6f}")
        return self

    def predict(self, panel: pd.DataFrame, feature_cols: list[str] | None = None,
                batch_size: int = 512) -> np.ndarray:
        """Predict one value per row of `panel` (aligned with panel.index).

        Panel must be sorted by (symbol, date). Rows without enough history return 0.
        Vectorized: builds all valid sequences per symbol then batches through the network.
        """
        if self.net is None:
            raise RuntimeError("Model not fit yet.")
        cols = feature_cols or self.feature_cols
        panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
        preds = np.zeros(len(panel))
        self.net.eval()
        with torch.no_grad():
            for sym, g in panel.groupby("symbol"):
                arr = g[cols].to_numpy(dtype=np.float32)
                idx = g.index.to_numpy()
                if len(arr) <= LOOKBACK:
                    continue
                # Build stacked sequences
                seqs = []
                out_indices = []
                for i in range(LOOKBACK, len(arr)):
                    x = arr[i - LOOKBACK : i]
                    if not np.isnan(x).any():
                        seqs.append(x)
                        out_indices.append(idx[i])
                if not seqs:
                    continue
                X = np.stack(seqs)
                X_t = torch.from_numpy(X).to(self.device)
                outs = []
                for j in range(0, len(X_t), batch_size):
                    outs.append(self.net(X_t[j : j + batch_size]).cpu().numpy())
                y = np.concatenate(outs).astype(np.float64)
                preds[out_indices] = y
        return preds
