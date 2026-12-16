"""Neural network prediction heads for OrbDOS."""

from __future__ import annotations

import torch
from torch import nn

from orbdos.config import LDOSConfig

DEFAULT_LDOS_BINS: int = 256


class ResidualBlock(nn.Module):
    """Pre-norm linear residual block with SiLU activation and optional dropout.

    Args:
        dim: Feature width of the residual stream.
        dropout: Dropout probability.
    """

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual transformation to tensor ``[N, dim]``."""
        return x + self.block(x)


class LDOSHead(nn.Module):
    """Atomic Local Density of States (LDOS) prediction head.

    Maps per-atom GNN node embeddings ``[N_nodes, latent_dim]`` (optionally
    concatenated with learned atomic-number embeddings) to strictly
    non-negative continuous LDOS curves ``[N_nodes, num_bins]`` (states/eV)
    via a residual MLP and Softplus activation.

    Args:
        latent_dim: Input node embedding dimension.
        num_bins: Number of continuous energy grid points.
        hidden_dim: Hidden MLP width.
        dropout: Dropout probability.
        beta: Softplus sharpness parameter.
        element_embed_dim: Optional atomic-number embedding width (``0`` disables).
        num_elements: Maximum atomic number table size (default: 119 for Z=0..118).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        num_bins: int = DEFAULT_LDOS_BINS,
        hidden_dim: int = 1024,
        dropout: float = 0.0,
        beta: float = 2.0,
        element_embed_dim: int = 0,
        num_elements: int = 119,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_bins = num_bins
        self.hidden_dim = hidden_dim
        self.element_embed_dim = element_embed_dim
        self.node_norm = nn.LayerNorm(latent_dim)
        self.element_embed: nn.Embedding | None = (
            nn.Embedding(num_elements, element_embed_dim) if element_embed_dim > 0 else None
        )
        in_dim = latent_dim + element_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_bins),
        )
        self.act = nn.Softplus(beta=beta)

    def forward(
        self,
        node_features: torch.Tensor,
        atomic_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict strictly non-negative per-atom LDOS curves.

        Args:
            node_features: Node embeddings of shape ``[N_nodes, latent_dim]``.
            atomic_numbers: Optional integer atomic numbers ``[N_nodes]`` (required when
                ``element_embed_dim > 0``).

        Returns:
            Predicted LDOS tensor of shape ``[N_nodes, num_bins]``.
        """
        if node_features.ndim != 2 or node_features.size(-1) != self.latent_dim:
            raise ValueError(
                f"Expected node_features [N_nodes, {self.latent_dim}], got {tuple(node_features.shape)}"
            )
        x = self.node_norm(node_features)
        if self.element_embed is not None:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers must be provided when element_embed_dim > 0")
            z = atomic_numbers.to(device=x.device, dtype=torch.long).clamp(0, self.element_embed.num_embeddings - 1)
            x = torch.cat([x, self.element_embed(z)], dim=-1)
        return self.act(self.mlp(x))


def build_heads(
    latent_dim: int = 256,
    device: torch.device | str = "cpu",
    ldos_cfg: LDOSConfig | None = None,
    dropout: float | None = None,
    num_bins: int | None = None,
    hidden_dim: int | None = None,
    beta: float | None = None,
    element_embed_dim: int | None = None,
) -> LDOSHead | None:
    """Instantiate an ``LDOSHead`` from ``LDOSConfig`` (or return ``None`` if disabled)."""
    cfg = ldos_cfg or LDOSConfig()
    if not cfg.enabled:
        return None
    head = LDOSHead(
        latent_dim=latent_dim,
        num_bins=num_bins if num_bins is not None else cfg.num_bins,
        hidden_dim=hidden_dim if hidden_dim is not None else cfg.hidden_dim,
        dropout=dropout if dropout is not None else cfg.dropout,
        beta=beta if beta is not None else cfg.beta,
        element_embed_dim=element_embed_dim if element_embed_dim is not None else cfg.element_embed_dim,
    )
    return head.to(device)
