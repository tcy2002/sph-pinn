from __future__ import annotations

import itertools
import math

import torch

from pinn.physics import kernel_cubic_spline


class DynamicHashGridDensity:
    """Hash-grid based SPH density estimator with delta-position updates.

    Positions are assumed to be in normalised [0, 1]^D space. The grid cell
    size is set to the cubic-spline support radius (2h), so density queries
    only need same-cell and adjacent-cell checks.
    """

    def __init__(self, h: float, dim: int = 3) -> None:
        if h <= 0.0:
            raise ValueError("h must be positive")

        self.h = float(h)
        self.support_radius = float(2.0 * h)
        self.cell_size = self.support_radius
        self.dim = int(dim)
        self._neighbor_offsets = self._build_half_offsets(self.dim)

        self.positions: torch.Tensor | None = None
        self.coords: torch.Tensor | None = None
        self.linear_ids: torch.Tensor | None = None
        self.sorted_particle_idx: torch.Tensor | None = None
        self._cell_ranges: dict[int, tuple[int, int]] = {}

        # Linear-id encoding bases for each dimension.
        cells_per_axis = int(math.floor(1.0 / self.cell_size)) + 1
        self._cells_per_axis = max(1, cells_per_axis)
        self._strides: list[int] = [1]
        for _ in range(1, self.dim):
            self._strides.append(self._strides[-1] * self._cells_per_axis)

    @staticmethod
    def _build_half_offsets(dim: int) -> list[tuple[int, ...]]:
        offsets: list[tuple[int, ...]] = []
        for off in itertools.product((-1, 0, 1), repeat=dim):
            if all(v == 0 for v in off):
                continue
            keep = False
            for axis in range(dim - 1, -1, -1):
                v = off[axis]
                if v > 0:
                    keep = True
                    break
                if v < 0:
                    keep = False
                    break
            if keep:
                offsets.append(off)
        return offsets

    def _encode_coords(self, coords: torch.Tensor) -> torch.Tensor:
        linear = torch.zeros((coords.shape[0],), dtype=torch.long, device=coords.device)
        for axis, stride in enumerate(self._strides):
            linear = linear + coords[:, axis] * stride
        return linear

    def _decode_linear_id(self, linear_id: int) -> tuple[int, ...]:
        rem = int(linear_id)
        out = []
        base = self._cells_per_axis
        for _ in range(self.dim):
            out.append(rem % base)
            rem //= base
        return tuple(out)

    def build(self, pos_norm: torch.Tensor) -> "DynamicHashGridDensity":
        if pos_norm.ndim != 2:
            raise ValueError(f"Expected pos_norm shape (N, D), got {tuple(pos_norm.shape)}")
        if int(pos_norm.shape[1]) != self.dim:
            raise ValueError(f"Expected D={self.dim}, got D={int(pos_norm.shape[1])}")

        self.positions = torch.clamp(pos_norm, 0.0, 1.0)
        index_pos = self.positions.detach()
        max_cell = self._cells_per_axis - 1
        coords = torch.floor(index_pos / self.cell_size).to(dtype=torch.long)
        self.coords = coords.clamp_(0, max_cell)

        linear_ids = self._encode_coords(self.coords)
        self.linear_ids = linear_ids

        sorted_ids, sorted_idx = torch.sort(linear_ids)
        self.sorted_particle_idx = sorted_idx

        self._cell_ranges.clear()
        if sorted_ids.numel() == 0:
            return self

        uniq, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        starts = torch.cumsum(counts, dim=0) - counts
        for cell_id, st, ct in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
            self._cell_ranges[int(cell_id)] = (int(st), int(st + ct))
        return self

    def update_with_delta(self, delta_pos_norm: torch.Tensor) -> "DynamicHashGridDensity":
        if self.positions is None:
            raise RuntimeError("Hash grid must be built before update_with_delta")
        if delta_pos_norm.shape != self.positions.shape:
            raise ValueError(
                f"delta_pos_norm shape {tuple(delta_pos_norm.shape)} does not match current positions "
                f"shape {tuple(self.positions.shape)}"
            )
        return self.build(self.positions + delta_pos_norm)

    def _collect_unique_pairs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collect unordered neighbor pairs (i<j) within support radius."""
        if self.positions is None or self.sorted_particle_idx is None:
            raise RuntimeError("Hash grid must be built before collecting neighbors")

        pos = self.positions
        device = pos.device
        support = self.support_radius

        pair_i: list[torch.Tensor] = []
        pair_j: list[torch.Tensor] = []
        pair_r: list[torch.Tensor] = []

        for cell_id, (start, end) in self._cell_ranges.items():
            idx_a = self.sorted_particle_idx[start:end]
            if idx_a.numel() == 0:
                continue

            pos_a = pos[idx_a]

            if idx_a.numel() > 1:
                tri = torch.triu_indices(idx_a.numel(), idx_a.numel(), offset=1, device=device)
                ia = idx_a[tri[0]]
                ja = idx_a[tri[1]]
                r_same = torch.linalg.norm(pos[ia] - pos[ja], dim=-1)
                valid_same = r_same < support
                if torch.any(valid_same):
                    pair_i.append(ia[valid_same])
                    pair_j.append(ja[valid_same])
                    pair_r.append(r_same[valid_same])

            cell_coord = self._decode_linear_id(cell_id)
            for off in self._neighbor_offsets:
                nb_coord = tuple(cell_coord[d] + off[d] for d in range(self.dim))
                if any(c < 0 or c >= self._cells_per_axis for c in nb_coord):
                    continue

                nb_id = 0
                for axis, stride in enumerate(self._strides):
                    nb_id += int(nb_coord[axis]) * stride

                nb_range = self._cell_ranges.get(nb_id)
                if nb_range is None:
                    continue

                nb_start, nb_end = nb_range
                idx_b = self.sorted_particle_idx[nb_start:nb_end]
                if idx_b.numel() == 0:
                    continue

                pos_b = pos[idx_b]
                r_ab = torch.cdist(pos_a, pos_b)
                valid_ab = r_ab < support
                if torch.any(valid_ab):
                    pair_ids = valid_ab.nonzero(as_tuple=False)
                    pair_i.append(idx_a[pair_ids[:, 0]])
                    pair_j.append(idx_b[pair_ids[:, 1]])
                    pair_r.append(r_ab[pair_ids[:, 0], pair_ids[:, 1]])

        if not pair_i:
            empty = torch.empty((0,), dtype=torch.long, device=device)
            empty_r = torch.empty((0,), dtype=pos.dtype, device=device)
            return empty, empty, empty_r

        return torch.cat(pair_i, dim=0), torch.cat(pair_j, dim=0), torch.cat(pair_r, dim=0)

    def build_neighbor_indices(self, max_neighbors: int) -> torch.Tensor:
        """Build directed neighbor table (N, K) from current hash-grid state.

        For each particle i, keeps up to K nearest neighbors within kernel support.
        Invalid slots are filled with -1.
        """
        if self.positions is None:
            raise RuntimeError("Hash grid must be built before building neighbor indices")

        n = int(self.positions.shape[0])
        k = int(max_neighbors)
        device = self.positions.device
        if n == 0:
            return torch.empty((0, max(k, 0)), dtype=torch.long, device=device)
        if k <= 0:
            return torch.empty((n, 0), dtype=torch.long, device=device)

        pi, pj, pr = self._collect_unique_pairs()
        if pi.numel() == 0:
            return torch.full((n, k), -1, dtype=torch.long, device=device)

        src = torch.cat([pi, pj], dim=0)
        dst = torch.cat([pj, pi], dim=0)
        dist = torch.cat([pr, pr], dim=0)

        # Sort by source-id first, then by distance to keep closest neighbors.
        key_scale = max(self.support_radius * 2.0, 1.0)
        key = src.to(dtype=torch.float64) * key_scale + dist.to(dtype=torch.float64)
        order = torch.argsort(key, dim=0)

        src = src[order]
        dst = dst[order]

        edge_count = int(src.numel())
        edge_idx = torch.arange(edge_count, device=device, dtype=torch.long)
        is_group_start = torch.ones_like(src, dtype=torch.bool)
        is_group_start[1:] = src[1:] != src[:-1]
        group_starts = edge_idx[is_group_start]
        group_ids = torch.cumsum(is_group_start.to(dtype=torch.long), dim=0) - 1
        rank_in_group = edge_idx - group_starts[group_ids]

        keep = rank_in_group < k
        if not torch.any(keep):
            return torch.full((n, k), -1, dtype=torch.long, device=device)

        rows = src[keep]
        cols = rank_in_group[keep]
        vals = dst[keep]

        out = torch.full((n, k), -1, dtype=torch.long, device=device)
        out[rows, cols] = vals
        return out

    def estimate_density(self, particle_mass: float) -> torch.Tensor:
        if self.positions is None or self.sorted_particle_idx is None:
            raise RuntimeError("Hash grid must be built before density estimation")

        pos = self.positions
        n = int(pos.shape[0])
        dtype = pos.dtype
        device = pos.device

        if n == 0:
            return torch.zeros((0,), dtype=dtype, device=device)

        self_w = kernel_cubic_spline(torch.zeros((n,), dtype=dtype, device=device), self.h)
        rho = self_w.clone()

        pi, pj, pr = self._collect_unique_pairs()
        if pi.numel() > 0:
            pw = kernel_cubic_spline(pr, self.h).to(dtype=dtype)
            rho.index_add_(0, pi, pw)
            rho.index_add_(0, pj, pw)

        return float(particle_mass) * rho
