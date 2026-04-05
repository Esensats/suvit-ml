"""
MLP churn classifier.

Takes the concatenation of:
  - static features       (from StaticFeatureExtractor + TemporalFeatureExtractor)
  - VAE μ vectors         (learned temporal pattern)
  - VAE σ vectors         (behavioural uncertainty)

Outputs a 3-class softmax: [not_churned, vol_churn, invol_churn].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from churn.config import MLPConfig
from churn.domain import ChurnLabel


_LABEL_TO_IDX = {
    ChurnLabel.NOT_CHURNED: 0,
    ChurnLabel.VOL_CHURN:   1,
    ChurnLabel.INVOL_CHURN: 2,
}
_IDX_TO_LABEL = {v: k for k, v in _LABEL_TO_IDX.items()}


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], n_classes: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPClassifier:
    """
    sklearn-style wrapper. Accepts string labels matching ChurnLabel values.
    """

    N_CLASSES = 3

    def __init__(self, input_dim: int | None = None, config: MLPConfig | None = None) -> None:
        self._cfg    = config or MLPConfig()
        self._dim    = input_dim        # resolved from data on first fit() if None
        self._device = torch.device(self._cfg.device)
        self._model: _MLP | None = None

    # ------------------------------------------------------------------
    # ChurnClassifier protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPClassifier:
        """y: array of ChurnLabel string values."""
        if self._dim is None:
            self._dim = X.shape[1]
        y_idx = np.array([_LABEL_TO_IDX[ChurnLabel(v)] for v in y], dtype=np.int64)
        self._model = _MLP(
            self._dim, self._cfg.hidden_dims, self.N_CLASSES, self._cfg.dropout
        ).to(self._device)

        optimiser = torch.optim.AdamW(self._model.parameters(), lr=self._cfg.lr)
        # Inverse-frequency class weights so the loss doesn't over-optimise
        # for the majority class (not_churned = 50% of training data).
        counts = np.bincount(y_idx, minlength=self.N_CLASSES).astype(float)
        counts = np.where(counts == 0, 1.0, counts)   # avoid div-by-zero for absent classes
        weights = torch.tensor(counts.sum() / (self.N_CLASSES * counts), dtype=torch.float32).to(self._device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y_idx, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=self._cfg.batch_size,
            shuffle=True,
        )

        self._model.train()
        for epoch in range(self._cfg.epochs):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self._device), yb.to(self._device)
                logits = self._model(xb)
                loss   = criterion(logits, yb)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(X_t)
                print(f"  MLP epoch {epoch+1}/{self._cfg.epochs}  loss={avg:.4f}")

        self._model.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (N, 3) array: columns are [not_churned, vol_churn, invol_churn]."""
        assert self._model is not None, "Call fit() first"
        with torch.no_grad():
            tensor = torch.tensor(X, dtype=torch.float32).to(self._device)
            logits = self._model(tensor)
            proba  = torch.softmax(logits, dim=1)
        return proba.cpu().numpy()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), path / "model.pt")
        torch.save({"input_dim": self._dim, "config": self._cfg}, path / "meta.pt")

    @classmethod
    def load(cls, path: str | Path) -> MLPClassifier:
        path = Path(path)
        meta = torch.load(path / "meta.pt", weights_only=False)
        obj  = cls(input_dim=meta["input_dim"], config=meta["config"])
        obj._model = _MLP(
            meta["input_dim"], meta["config"].hidden_dims,
            cls.N_CLASSES, meta["config"].dropout,
        ).to(obj._device)
        obj._model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
        obj._model.eval()
        return obj
