"""
β-VAE temporal encoder.

Takes a (N, N_days, N_features) matrix — the stacked daily event streams —
and encodes each user into a (μ, σ) pair in latent space.

Both μ (mean) and σ (uncertainty) are exposed as features:
  - μ captures the learned temporal pattern
  - σ captures behavioural uncertainty, which correlates with churn risk

The β parameter controls KL regularisation strength. β < 1 prevents
posterior collapse on short sequences (14 days).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from churn.config import VAEConfig


class _Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU()]
            prev = h
        self.net = nn.Sequential(*layers)
        self.mu      = nn.Linear(prev, latent_dim)
        self.log_var = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), self.log_var(h)


class _Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dims: list[int], output_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU()]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class BetaVAE:
    """
    sklearn-style wrapper around a β-VAE.

    Input X: (N, N_days * N_features) — caller flattens the 3-D matrix.
    """

    def __init__(self, input_dim: int | None = None, config: VAEConfig | None = None) -> None:
        self._cfg  = config or VAEConfig()
        self._dim  = input_dim          # resolved from data on first fit() if None
        self._device = torch.device(self._cfg.device)
        self._encoder: _Encoder | None = None
        self._decoder: _Decoder | None = None

    # ------------------------------------------------------------------
    # TemporalEncoder protocol
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> BetaVAE:
        if self._dim is None:
            self._dim = X.shape[1]
        self._build_model()
        assert self._encoder is not None
        assert self._decoder is not None

        optimiser = torch.optim.Adam(
            list(self._encoder.parameters()) + list(self._decoder.parameters()),
            lr=self._cfg.lr,
        )

        tensor = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=self._cfg.batch_size,
            shuffle=True,
        )

        self._encoder.train()
        self._decoder.train()

        for epoch in range(self._cfg.epochs):
            total_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self._device)
                mu, log_var = self._encoder(batch)
                z    = self._reparameterise(mu, log_var)
                recon = self._decoder(z)

                recon_loss = nn.functional.mse_loss(recon, batch, reduction="sum")
                kl_loss    = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
                loss       = recon_loss + self._cfg.beta * kl_loss

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(tensor)
                print(f"  VAE epoch {epoch+1}/{self._cfg.epochs}  loss={avg:.4f}")

        self._encoder.eval()
        self._decoder.eval()
        return self

    def encode(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (mu, sigma) each of shape (N, latent_dim)."""
        assert self._encoder is not None, "Call fit() first"
        with torch.no_grad():
            tensor = torch.tensor(X, dtype=torch.float32).to(self._device)
            mu, log_var = self._encoder(tensor)
            sigma = torch.exp(0.5 * log_var)
        return mu.cpu().numpy(), sigma.cpu().numpy()

    def decode(self, z: np.ndarray) -> np.ndarray:
        assert self._decoder is not None, "Call fit() first"
        with torch.no_grad():
            tensor = torch.tensor(z, dtype=torch.float32).to(self._device)
            out = self._decoder(tensor)
        return out.cpu().numpy()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._encoder.state_dict(), path / "encoder.pt")
        torch.save(self._decoder.state_dict(), path / "decoder.pt")
        torch.save({"input_dim": self._dim, "config": self._cfg}, path / "meta.pt")

    @classmethod
    def load(cls, path: str | Path) -> BetaVAE:
        path = Path(path)
        meta = torch.load(path / "meta.pt", weights_only=False)
        obj  = cls(input_dim=meta["input_dim"], config=meta["config"])
        obj._build_model()
        assert obj._encoder is not None
        assert obj._decoder is not None
        obj._encoder.load_state_dict(torch.load(path / "encoder.pt", weights_only=True))
        obj._decoder.load_state_dict(torch.load(path / "decoder.pt", weights_only=True))
        obj._encoder.eval()
        obj._decoder.eval()
        return obj

    # ------------------------------------------------------------------

    def _build_model(self) -> None:
        self._encoder = _Encoder(self._dim, self._cfg.hidden_dims, self._cfg.latent_dim).to(self._device)
        self._decoder = _Decoder(self._cfg.latent_dim, self._cfg.hidden_dims, self._dim).to(self._device)

    @staticmethod
    def _reparameterise(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
