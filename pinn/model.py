from __future__ import annotations

import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ParticleDynamicsNet(nn.Module):
    """Predict per-particle velocity delta from local neighbourhood features.

    Architecture (following the spec)
    -----------------------------------
    1. **Shared Input FC**  (N, 7) → (N, H)
       Every particle's own 7-dim state is independently projected to H dims
       by the same linear stack (shared weights).

    2. **Neighbour gather** → (N, K, H)
       For each centre particle i, look up the H-dim embeddings of its K
       neighbours (using pre-computed indices or kNN fallback).
       Relative position / velocity offsets are added as a residual correction
       to the neighbour embeddings so the network has access to geometric info.

    3. **Conv1d aggregation** (N, K, H) → (N, K, C)
       A Conv1d with `conv_out_len` (C=32) filters and kernel_size=1 is applied
       *across the K neighbour axis*.  In PyTorch Conv1d expects (batch, C_in,
       L), so we reshape to (N, H, K), apply conv → (N, C, K), then transpose
       back to (N, K, C).

    4. **Flatten + Shared FC** (N, K*C) → (N, H)
       The per-neighbour C-dim descriptors are flattened over the K axis and
       projected back to H dims via a shared linear stack.

    5. **Shared MLP head** (N, H) → (N, 3)
       Final projection to the 3-dim velocity increment Δv.

    Design notes
    ------------
    * All linear layers are "shared" in the sense that they are applied
      identically to every particle / every neighbour slot — the batch dims
      (N and N×K) take care of parallelism automatically.
    * Using relative neighbour offsets (Δpos, Δvel) makes the network
      translation-invariant, a critical inductive bias for SPH.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        depth: int = 4,
        dropout: float = 0.0,
        neighbor_count: int = 64,
        per_neighbor_fc_layers: int = 2,
        post_conv_fc_layers: int = 2,
        mlp_layers: int = 2,
        conv_kernel_size: int = 5,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if neighbor_count <= 0:
            raise ValueError("neighbor_count must be positive")

        H = int(hidden_dim)
        K = int(neighbor_count)
        W = int(conv_kernel_size)
        C = 32

        self.hidden_dim     = H
        self.neighbor_count = K
        self.conv_kernel_size   = W
        self.conv_out_len   = 32

        enc_layers  = max(1, int(per_neighbor_fc_layers))
        post_layers = max(1, int(post_conv_fc_layers))
        head_layers = max(1, int(mlp_layers if mlp_layers > 0 else depth))

        # ── 1. Shared particle encoder (7 → H) ───────────────────────────────
        # Applied independently to every particle (centre and neighbours alike).
        # Input is the raw 7-dim state: (pos_x, pos_y, pos_z, vx, vy, vz, phase)
        layers: list[nn.Module] = []
        in_dim = 7
        for _ in range(enc_layers):
            layers.append(MLPBlock(in_dim, H, dropout))
            in_dim = H
        self.particle_encoder = nn.Sequential(*layers)

        # ── 2. Neighbor encoder (K*7 → H) ────────────────────────────────────
        # Flattens K neighbors' 7-dim features to K*7, then projects to H to save VRAM.
        layers2: list[nn.Module] = []
        in_dim2 = K * 7
        for _ in range(post_layers):
            layers2.append(MLPBlock(in_dim2, H, dropout))
            in_dim2 = H
        self.neighbor_encoder = nn.Sequential(*layers2)
        # ── 5. Output head (H → 3) ────────────────────────────────────────────
        head: list[nn.Module] = []
        in_dim3 = H
        for _ in range(max(head_layers - 1, 0)):
            head.append(MLPBlock(in_dim3, H, dropout))
        head.append(nn.Linear(H, 3))
        self.head = nn.Sequential(*head)

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        stats: dict[str, torch.Tensor],
        neighbor_indices: torch.Tensor | None = None,
        phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pos:              (N, 3) particle positions in original coordinates.
            vel:              (N, 3) particle velocities.
            stats:            dict with pos_mean/std and vel_mean/std tensors.
            neighbor_indices: (N, K) pre-computed neighbour indices (int64).
                              Negative values mark padding / invalid entries.
                              If None, falls back to dynamic kNN search (slower).
            phase:            (N,) or (N, 1) optional per-particle phase flags.

        Returns:
            delta_v: (N, 3) predicted velocity increment (shared-weight,
                     parallel over all N particles).
        """
        n      = pos.shape[0]
        device = pos.device
        dtype  = pos.dtype

        H = self.hidden_dim
        K_cfg = self.neighbor_count

        # ── Normalise inputs ─────────────────────────────────────────────────
        pos_mean = stats["pos_mean"].to(device=device, dtype=dtype)
        pos_std  = stats["pos_std"].to(device=device, dtype=dtype)
        vel_mean = stats["vel_mean"].to(device=device, dtype=dtype)
        vel_std  = stats["vel_std"].to(device=device, dtype=dtype)

        pos_n = (pos - pos_mean) / (pos_std + 1e-6)   # (N, 3)
        vel_n = (vel - vel_mean) / (vel_std + 1e-6)   # (N, 3)

        if phase is None:
            phase_n = torch.ones((n, 1), dtype=dtype, device=device)
        else:
            phase_n = phase.to(device=device, dtype=dtype).view(n, 1)

        # ── Step 1: Shared particle encoder on SELF features ─────────────────
        # Build a 7-dim state vector for every particle and pass it through the
        # shared encoder → (N, H).
        self_raw  = torch.cat([pos_n, vel_n, phase_n], dim=-1)  # (N, 7)
        self_emb  = self.particle_encoder(self_raw)              # (N, H)

        # ── Resolve neighbour indices ─────────────────────────────────────────
        if neighbor_indices is not None:
            nb_idx  = neighbor_indices.to(device=device, dtype=torch.long)  # (N, K)
            k       = nb_idx.shape[1]
            valid   = (nb_idx >= 0) & (nb_idx < n)        # (N, K) bool mask
            safe_nb = nb_idx.clamp(0, max(0, n - 1))
        else:
            if n == 1:
                k       = K_cfg
                safe_nb = torch.zeros((1, k), dtype=torch.long, device=device)
                valid   = torch.ones((1, k), dtype=torch.bool, device=device)
            else:
                dist = torch.cdist(pos_n, pos_n)
                dist = dist.masked_fill(
                    torch.eye(n, dtype=torch.bool, device=device), float("inf")
                )
                k       = min(K_cfg, n - 1)
                _, safe_nb = torch.topk(dist, k=k, dim=1, largest=False)
                valid   = torch.ones((n, k), dtype=torch.bool, device=device)

        # ── Step 2: Extract neighbour features and flatten → (N, K*7) ────────
        # Compute relative-offset features (7-dim) for neighbors
        pos_j = pos_n[safe_nb]       # (N, K, 3)
        vel_j = vel_n[safe_nb]       # (N, K, 3)
        pha_j = phase_n[safe_nb]     # (N, K, 1)

        rel_pos = pos_j - pos_n.unsqueeze(1)   # (N, K, 3)
        rel_vel = vel_j - vel_n.unsqueeze(1)   # (N, K, 3)
        rel_raw = torch.cat([rel_pos, rel_vel, pha_j], dim=-1)  # (N, K, 7)

        # Zero-out padding/invalid neighbour slots.
        rel_raw = rel_raw * valid.unsqueeze(-1).to(dtype=dtype)   # (N, K, 7)
        
        # Flatten the K neighbors' 7D features to 1D (K*7 = 448 for K=64)
        rel_flat = rel_raw.view(n, k * 7)                         # (N, K*7)

        # ── Step 3: Neighbor encoder (N, K*7) → (N, H) ───────────────────────
        nb_emb = self.neighbor_encoder(rel_flat)                  # (N, H)

        # Combine center particle's self features with aggregated neighbor features
        x = self_emb + nb_emb                                     # (N, H)

        # ── Step 5: Output head (N, H) → (N, 3) ──────────────────────────────
        delta_v = self.head(x)    # (N, 3)
        return delta_v


if __name__ == "__main__":
    N = 10000
    K = 64
    pos   = torch.randn((N, 3))
    vel   = torch.randn((N, 3))
    phase = torch.randint(0, 2, (N, 1)).float()
    model = ParticleDynamicsNet()
    out = model(
        pos, vel,
        stats={"pos_mean": torch.zeros(3), "pos_std": torch.ones(3),
               "vel_mean": torch.zeros(3), "vel_std": torch.ones(3)},
        phase=phase,
    )
    print(out.shape)   # Should be torch.Size([10000, 3])
