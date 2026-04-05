"""
Dataclass configuration objects for every pipeline component.

Using dataclasses (not pydantic) here — configs are internal, not serialised
over the wire. Instantiate with defaults and override specific fields as needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VAEConfig:
    latent_dim: int = 32
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    beta: float = 0.5           # KL weight; <1 prevents posterior collapse on short sequences
    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 512
    device: str = "cpu"         # "cuda" if available


@dataclass
class UMAPConfig:
    n_components: int = 2
    n_neighbors: int = 30
    min_dist: float = 0.1
    metric: str = "cosine"      # cosine works well for latent vectors
    random_state: int = 42


@dataclass
class HDBSCANConfig:
    min_cluster_size: int = 150
    min_samples: int = 20
    metric: str = "euclidean"
    cluster_selection_method: str = "eom"   # excess of mass; more stable than leaf


@dataclass
class MLPConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.3
    lr: float = 1e-3
    epochs: int = 60
    batch_size: int = 512
    device: str = "cpu"


@dataclass
class TemporalConfig:
    n_days: int = 14


@dataclass
class PipelineConfig:
    vae: VAEConfig = field(default_factory=VAEConfig)
    umap: UMAPConfig = field(default_factory=UMAPConfig)
    hdbscan: HDBSCANConfig = field(default_factory=HDBSCANConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    artifacts_dir: str = "artifacts"
