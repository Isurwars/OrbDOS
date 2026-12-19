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


class OddResidualBlock(nn.Module):
    """Zero-bias residual block with Tanh activation preserving strict odd parity ``f(-x) = -f(x)``.

    Args:
        dim: Feature width of the odd-parity stream.
        dropout: Dropout probability.
    """

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.act = nn.Tanh()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply odd-parity residual transformation to tensor ``[N, dim]``."""
        return x + self.drop(self.act(self.linear(x)))


class SpinConditioningAdapter(nn.Module):
    """Zero-initialized spin-conditioning residual adapter around Orb v3 node embeddings.

    Fuses per-atom scalar magnetic moments ``m_i`` and pairwise exchange couplings
    ``m_i * m_j`` into Orb v3 representations while preserving 100% of pretrained
    backbone weights and guaranteeing:
      - Exact non-magnetic fallback: ``m_i = 0`` yields ``h_even == node_features``,
        ``h_odd == 0``, and ``delta_e_per_atom == 0``.
      - Exact time-reversal symmetry under global spin flip ``m -> -m``:
        ``h_even(-m) == h_even(m)``, ``delta_e_per_atom(-m) == delta_e_per_atom(m)``,
        and ``h_odd(-m) == -h_odd(m)``.

    Args:
        latent_dim: Node embedding dimension (default: 256).
        hidden_dim: Hidden width for spin-conditioning projections.
        decay_length: Exponential distance decay length (Å) for edge coupling weights.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 128,
        decay_length: float = 3.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.decay_length = float(decay_length)

        # Even-parity branch: [m_i^2, log(1 + m_i^2), mean(m_i*m_j), mean(max(m_i*m_j, 0)), mean(min(m_i*m_j, 0))]
        self.even_in = nn.Linear(5, hidden_dim, bias=False)
        self.even_out = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.even_node_gate = nn.Linear(latent_dim, latent_dim)
        self.even_energy_head = nn.Linear(hidden_dim, 1, bias=False)

        # Zero-initialize residual outputs for exact pretrained fallback at step 0
        nn.init.zeros_(self.even_out.weight)
        nn.init.zeros_(self.even_energy_head.weight)

        # Odd-parity branch: [m_i, tanh(m_i), mean(m_j), m_i - mean(m_j)] -> zero-bias tanh MLP
        self.odd_in = nn.Linear(4, hidden_dim, bias=False)
        self.odd_hidden = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.odd_out = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.odd_context_gate = nn.Linear(latent_dim, latent_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        magmoms: torch.Tensor | None = None,
        senders: torch.Tensor | None = None,
        receivers: torch.Tensor | None = None,
        edge_distances: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute even/odd spin-conditioned node features and magnetic energy residual.

        Args:
            node_features: Orb v3 node embeddings ``[N_nodes, latent_dim]``.
            magmoms: Optional per-atom scalar magnetic moments ``[N_nodes]`` in Bohr magnetons.
            senders: Optional edge source indices ``[E]``.
            receivers: Optional edge receiver indices ``[E]``.
            edge_distances: Optional edge lengths ``[E]`` in Å.

        Returns:
            Tuple ``(h_even, h_odd, delta_e_per_atom)`` of shapes
            ``([N_nodes, latent_dim], [N_nodes, latent_dim], [N_nodes])``.
        """
        n_nodes = node_features.size(0)
        if magmoms is None:
            h_odd = torch.zeros_like(node_features)
            delta_e = node_features.new_zeros((n_nodes,))
            return node_features, h_odd, delta_e

        m = magmoms.to(device=node_features.device, dtype=node_features.dtype).reshape(n_nodes)

        # Pairwise m_i * m_j (even) and neighbor m_j (odd) aggregation
        if senders is not None and receivers is not None and senders.numel() > 0:
            s_idx = senders.to(device=node_features.device, dtype=torch.long)
            r_idx = receivers.to(device=node_features.device, dtype=torch.long)
            if edge_distances is not None:
                d = edge_distances.to(device=node_features.device, dtype=node_features.dtype).reshape(-1)
                w = torch.exp(-d / self.decay_length)
            else:
                w = torch.ones_like(s_idx, dtype=node_features.dtype)

            m_s = m[s_idx]
            m_r = m[r_idx]
            mm = m_s * m_r
            mm_pos = torch.clamp(mm, min=0.0)
            mm_neg = torch.clamp(mm, max=0.0)

            w_sum = node_features.new_zeros((n_nodes,))
            w_sum.index_add_(0, r_idx, w)
            denom = w_sum + 1e-6

            c_all = node_features.new_zeros((n_nodes,))
            c_all.index_add_(0, r_idx, w * mm)
            c_all = c_all / denom

            c_pos = node_features.new_zeros((n_nodes,))
            c_pos.index_add_(0, r_idx, w * mm_pos)
            c_pos = c_pos / denom

            c_neg = node_features.new_zeros((n_nodes,))
            c_neg.index_add_(0, r_idx, w * mm_neg)
            c_neg = c_neg / denom

            m_nbr = node_features.new_zeros((n_nodes,))
            m_nbr.index_add_(0, r_idx, w * m_s)
            m_nbr = m_nbr / denom
        else:
            c_all = node_features.new_zeros((n_nodes,))
            c_pos = node_features.new_zeros((n_nodes,))
            c_neg = node_features.new_zeros((n_nodes,))
            m_nbr = node_features.new_zeros((n_nodes,))

        m_sq = m * m
        even_raw = torch.stack([m_sq, torch.log1p(m_sq), c_all, c_pos, c_neg], dim=-1)
        even_hid = torch.tanh(self.even_in(even_raw))
        even_gate = torch.sigmoid(self.even_node_gate(node_features))
        delta_h_even = self.even_out(even_hid) * even_gate
        h_even = node_features + delta_h_even
        delta_e = self.even_energy_head(even_hid).squeeze(-1)

        odd_raw = torch.stack([m, torch.tanh(m), m_nbr, m - m_nbr], dim=-1)
        odd_hid = torch.tanh(self.odd_in(odd_raw))
        odd_hid = torch.tanh(self.odd_hidden(odd_hid))
        odd_gate = torch.sigmoid(self.odd_context_gate(h_even))
        h_odd = self.odd_out(odd_hid) * odd_gate

        return h_even, h_odd, delta_e


class MagmomHead(nn.Module):
    """Per-atom scalar collinear magnetic moment readout head.

    Preserves strict odd parity under global spin flip (``m -> -m => m_pred -> -m_pred``)
    and exact zero output for non-magnetic inputs (``h_odd == 0 => m_pred == 0``).

    Args:
        latent_dim: Input node embedding dimension.
        hidden_dim: Hidden MLP width.
        element_embed_dim: Optional atomic-number embedding width for context gating.
        num_elements: Maximum atomic number table size.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 128,
        element_embed_dim: int = 0,
        num_elements: int = 119,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.element_embed_dim = element_embed_dim
        self.element_embed: nn.Embedding | None = (
            nn.Embedding(num_elements, element_embed_dim) if element_embed_dim > 0 else None
        )
        ctx_in = latent_dim + element_embed_dim
        self.context_gate = nn.Sequential(
            nn.LayerNorm(ctx_in),
            nn.Linear(ctx_in, hidden_dim),
            nn.Sigmoid(),
        )
        self.odd_proj = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.odd_out = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        h_odd: torch.Tensor,
        h_even: torch.Tensor,
        atomic_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict per-atom scalar magnetic moments ``[N_nodes]`` in Bohr magnetons."""
        ctx = h_even
        if self.element_embed is not None:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers must be provided when element_embed_dim > 0")
            z = atomic_numbers.to(device=ctx.device, dtype=torch.long).clamp(0, self.element_embed.num_embeddings - 1)
            ctx = torch.cat([ctx, self.element_embed(z)], dim=-1)
        gate = self.context_gate(ctx)
        odd_feat = torch.tanh(self.odd_proj(h_odd)) * gate
        return self.odd_out(odd_feat).squeeze(-1)


class LDOSHead(nn.Module):
    """Atomic Local Density of States (LDOS) prediction head.

    Maps per-atom GNN node embeddings ``[N_nodes, latent_dim]`` (optionally
    concatenated with learned atomic-number embeddings) to strictly
    non-negative continuous LDOS curves:
      - Unpolarized (``spin_polarized=False``): ``[N_nodes, num_bins]`` (states/eV).
      - Spin-polarized (``spin_polarized=True``): ``[N_nodes, 2, num_bins]`` in
        ``total_diff`` basis ``[N_tot(E), delta_N(E)]`` where
        ``N_tot = softplus(u) >= 0`` and ``delta_N = N_tot * tanh(v)``,
        guaranteeing ``N_up >= 0``, ``N_dn >= 0``, and exact time-reversal
        antisymmetry ``delta_N(-m) = -delta_N(m)``.

    Args:
        latent_dim: Input node embedding dimension.
        num_bins: Number of continuous energy grid points.
        hidden_dim: Hidden MLP width.
        dropout: Dropout probability.
        beta: Softplus sharpness parameter.
        element_embed_dim: Optional atomic-number embedding width (``0`` disables).
        num_elements: Maximum atomic number table size (default: 119 for Z=0..118).
        spin_polarized: Enable 2-channel ``(N_tot, delta_N)`` spin-resolved head.
        spin_hidden_dim: Hidden width for the odd-parity spin-difference branch.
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
        spin_polarized: bool = False,
        spin_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_bins = num_bins
        self.hidden_dim = hidden_dim
        self.element_embed_dim = element_embed_dim
        self.spin_polarized = spin_polarized
        self.spin_hidden_dim = spin_hidden_dim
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

        if self.spin_polarized:
            self.spin_context_gate = nn.Sequential(
                nn.Linear(in_dim, spin_hidden_dim),
                nn.Sigmoid(),
            )
            self.spin_in = nn.Linear(latent_dim, spin_hidden_dim, bias=False)
            self.spin_res1 = OddResidualBlock(spin_hidden_dim, dropout)
            self.spin_res2 = OddResidualBlock(spin_hidden_dim, dropout)
            self.spin_out = nn.Linear(spin_hidden_dim, num_bins, bias=False)
        else:
            self.spin_context_gate = None
            self.spin_in = None
            self.spin_res1 = None
            self.spin_res2 = None
            self.spin_out = None

    @staticmethod
    def total_diff_to_up_down(ldos_total_diff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ``[N, 2, num_bins]`` ``(N_tot, delta_N)`` into ``(N_up, N_dn)``."""
        n_tot = ldos_total_diff[:, 0, :]
        delta_n = ldos_total_diff[:, 1, :]
        return 0.5 * (n_tot + delta_n), 0.5 * (n_tot - delta_n)

    def forward(
        self,
        node_features: torch.Tensor,
        atomic_numbers: torch.Tensor | None = None,
        spin_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict per-atom LDOS curves.

        Args:
            node_features: Even-parity node embeddings of shape ``[N_nodes, latent_dim]``.
            atomic_numbers: Optional integer atomic numbers ``[N_nodes]`` (required when
                ``element_embed_dim > 0``).
            spin_features: Optional odd-parity spin embeddings ``[N_nodes, latent_dim]``
                used when ``spin_polarized=True`` (zeros if omitted, yielding ``delta_N == 0``).

        Returns:
            Tensor of shape ``[N_nodes, num_bins]`` when unpolarized, or
            ``[N_nodes, 2, num_bins]`` ``(N_tot, delta_N)`` when ``spin_polarized=True``.
        """
        if node_features.ndim != 2 or node_features.size(-1) != self.latent_dim:
            raise ValueError(
                f"Expected node_features [N_nodes, {self.latent_dim}], got shape {node_features.shape}"
            )
        x = self.node_norm(node_features)
        if self.element_embed is not None:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers must be provided when element_embed_dim > 0")
            z = atomic_numbers.to(device=x.device, dtype=torch.long).clamp(0, self.element_embed.num_embeddings - 1)
            x = torch.cat([x, self.element_embed(z)], dim=-1)

        n_tot = self.act(self.mlp(x))
        if not self.spin_polarized:
            return n_tot

        assert self.spin_in is not None and self.spin_context_gate is not None
        assert self.spin_res1 is not None and self.spin_res2 is not None and self.spin_out is not None
        if spin_features is None:
            delta_n = torch.zeros_like(n_tot)
            return torch.stack([n_tot, delta_n], dim=1)

        gate = self.spin_context_gate(x)
        v = torch.tanh(self.spin_in(spin_features)) * gate
        v = self.spin_res1(v)
        v = self.spin_res2(v)
        v = self.spin_out(v)
        delta_n = n_tot * torch.tanh(v)
        return torch.stack([n_tot, delta_n], dim=1)


def build_heads(
    latent_dim: int = 256,
    device: torch.device | str = "cpu",
    ldos_cfg: LDOSConfig | None = None,
    dropout: float | None = None,
    num_bins: int | None = None,
    hidden_dim: int | None = None,
    beta: float | None = None,
    element_embed_dim: int | None = None,
    spin_polarized: bool | None = None,
    spin_hidden_dim: int | None = None,
) -> LDOSHead | None:
    """Instantiate an ``LDOSHead`` from ``LDOSConfig`` (or return ``None`` if disabled)."""
    cfg = ldos_cfg or LDOSConfig()
    if not cfg.enabled:
        return None
    use_spin = spin_polarized if spin_polarized is not None else getattr(cfg, "spin_polarized", False)
    s_hidden = spin_hidden_dim if spin_hidden_dim is not None else getattr(cfg, "spin_hidden_dim", 512)
    head = LDOSHead(
        latent_dim=latent_dim,
        num_bins=num_bins if num_bins is not None else cfg.num_bins,
        hidden_dim=hidden_dim if hidden_dim is not None else cfg.hidden_dim,
        dropout=dropout if dropout is not None else cfg.dropout,
        beta=beta if beta is not None else cfg.beta,
        element_embed_dim=element_embed_dim if element_embed_dim is not None else cfg.element_embed_dim,
        spin_polarized=use_spin,
        spin_hidden_dim=s_hidden,
    )
    return head.to(device)


def build_spin_modules(
    latent_dim: int = 256,
    device: torch.device | str = "cpu",
    ldos_cfg: LDOSConfig | None = None,
) -> tuple[SpinConditioningAdapter | None, MagmomHead | None]:
    """Instantiate optional ``SpinConditioningAdapter`` and ``MagmomHead`` from ``LDOSConfig``."""
    cfg = ldos_cfg or LDOSConfig()
    if not getattr(cfg, "spin_polarized", False):
        return None, None
    adapter = SpinConditioningAdapter(
        latent_dim=latent_dim,
        hidden_dim=getattr(cfg, "spin_adapter_dim", 128),
    ).to(device)
    magmom_head: MagmomHead | None = None
    if getattr(cfg, "magmom_head", True):
        magmom_head = MagmomHead(
            latent_dim=latent_dim,
            hidden_dim=getattr(cfg, "spin_adapter_dim", 128),
            element_embed_dim=cfg.element_embed_dim,
        ).to(device)
    return adapter, magmom_head
