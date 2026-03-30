from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import build_datasets, collate_single
from pinn.config import load_merged_config
from pinn.losses import compute_loss
from pinn.model import ParticleDynamicsNet
from pinn.physics import integrate_semi_implicit, kernel_cubic_spline
from pinn.utils import load_checkpoint, resolve_device


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_base = project_root / "pinn" / "configs" / "base.yaml"
    default_ckpt = project_root / "output" / "pinn" / "baseline_medium_physics" / "checkpoints" / "best.pt"

    parser = argparse.ArgumentParser(description="Evaluate PINN checkpoint on test split")
    parser.add_argument("--base-config", type=Path, default=default_base)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def _neighbor_npy_path(data_root: Path, dataset_name: str, frame_idx: int) -> Path:
    return data_root / dataset_name / f"particles_{frame_idx:05d}_neighbors.npy"


def _load_neighbor_indices(
    data_root: Path,
    dataset_name: str,
    frame_idx: int,
    device: torch.device,
    cache: dict[tuple[str, int], torch.Tensor],
) -> torch.Tensor:
    key = (dataset_name, int(frame_idx))
    cached = cache.get(key)
    if cached is not None:
        return cached

    path = _neighbor_npy_path(data_root, dataset_name, int(frame_idx))
    if not path.exists():
        raise FileNotFoundError(f"Neighbor table not found: {path}")

    arr = torch.from_numpy(np.load(path)).to(dtype=torch.long, device=device)
    cache[key] = arr
    return arr


def _normalize_positions(pos: torch.Tensor, min_bound: torch.Tensor, max_bound: torch.Tensor) -> torch.Tensor:
    min_b = min_bound.to(device=pos.device, dtype=pos.dtype)
    max_b = max_bound.to(device=pos.device, dtype=pos.dtype)
    denom = torch.clamp(max_b - min_b, min=1e-6)
    return torch.clamp((pos - min_b) / denom, 0.0, 1.0)


def _estimate_density(
    pos_norm: torch.Tensor,
    neighbor_indices: torch.Tensor,
    h: float,
    particle_mass: float,
) -> torch.Tensor:
    n = int(pos_norm.shape[0])
    k = int(neighbor_indices.shape[1]) if neighbor_indices.ndim == 2 else 0
    if n == 0:
        return torch.zeros((0,), dtype=pos_norm.dtype, device=pos_norm.device)

    if k == 0:
        self_w = kernel_cubic_spline(torch.zeros((n,), device=pos_norm.device, dtype=pos_norm.dtype), h)
        return float(particle_mass) * self_w

    i_idx = torch.arange(n, device=pos_norm.device, dtype=torch.long).unsqueeze(1).expand(n, k)
    j_idx = neighbor_indices.to(device=pos_norm.device, dtype=torch.long)
    valid = (j_idx >= 0) & (j_idx < n)
    safe_j_idx = j_idx.clamp(min=0, max=max(0, n - 1))

    delta = pos_norm[i_idx] - pos_norm[safe_j_idx]
    r = torch.linalg.norm(delta, dim=-1)
    w = kernel_cubic_spline(r, h)
    w = torch.where(valid, w, torch.zeros_like(w))

    self_w = kernel_cubic_spline(torch.zeros((n,), device=pos_norm.device, dtype=pos_norm.dtype), h)
    return float(particle_mass) * (w.sum(dim=1) + self_w)


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_merged_config(args.base_config, args.config)
    device = resolve_device(cfg.train.device)

    _, _, test_ds, split_info = build_datasets(cfg, project_root)
    print("[Data Split]", split_info)
    print(f"Test={len(test_ds)}")

    loader = DataLoader(
        test_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_single,
    )

    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    stats = {k: v.to(device) for k, v in ckpt["stats"].items()}
    if "vel_mean" not in stats:
        stats["vel_mean"] = torch.zeros_like(stats["pos_mean"])
    if "vel_std" not in stats:
        stats["vel_std"] = torch.ones_like(stats["pos_std"])

    model = ParticleDynamicsNet(
        hidden_dim=cfg.model.hidden_dim,
        depth=cfg.model.depth,
        dropout=cfg.model.dropout,
        neighbor_count=cfg.model.neighbor_count,
        per_neighbor_fc_layers=cfg.model.per_neighbor_fc_layers,
        post_conv_fc_layers=cfg.model.post_conv_fc_layers,
        mlp_layers=cfg.model.mlp_layers,
        conv_out_len=cfg.model.conv_out_len,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    one_step_mse = 0.0
    rollout_mse = 0.0
    physics_total = 0.0
    physics_vel = 0.0
    physics_viscosity = 0.0
    physics_incompressibility = 0.0
    physics_barrier = 0.0
    n = 0

    data_root = project_root / cfg.paths.data_root
    neighbor_cache: dict[tuple[str, int], torch.Tensor] = {}
    h = float(getattr(cfg.physics, "h", 0.04))
    viscosity_coeff = float(getattr(cfg.physics, "viscosity_coeff", 0.01))
    rest_density = float(getattr(cfg.physics, "rest_density", 1000.0))
    particle_mass = float(getattr(cfg.physics, "particle_mass", 1.0))

    with torch.no_grad():
        for batch in loader:
            dataset_name = str(batch["dataset"])
            start_idx = int(batch["start_idx"])
            target_seq = batch["pos_seq"].to(device)
            dt = batch["dt"].to(device)

            prev_pos = target_seq[0]
            curr_pos = target_seq[1]
            curr_vel = (curr_pos - prev_pos) / dt

            sample_rollout = 0.0
            sample_one_step = 0.0
            sample_phy_total = 0.0
            sample_phy_vel = 0.0
            sample_phy_vis = 0.0
            sample_phy_inc = 0.0
            sample_phy_bar = 0.0

            for k in range(target_seq.shape[0] - 2):
                gt_curr_pos = target_seq[k + 1]
                gt_next_pos = target_seq[k + 2]
                gt_next_vel = (gt_next_pos - gt_curr_pos) / dt

                frame_idx = start_idx + 1 + k
                neighbor_indices = _load_neighbor_indices(
                    data_root=data_root,
                    dataset_name=dataset_name,
                    frame_idx=frame_idx,
                    device=device,
                    cache=neighbor_cache,
                )
                # Fix 3: load the NEXT frame's neighbour table for density
                # estimation of the predicted t+1 positions.
                try:
                    next_neighbor_indices = _load_neighbor_indices(
                        data_root=data_root,
                        dataset_name=dataset_name,
                        frame_idx=frame_idx + 1,
                        device=device,
                        cache=neighbor_cache,
                    )
                except FileNotFoundError:
                    next_neighbor_indices = neighbor_indices  # graceful fallback

                delta_v = model(curr_pos, curr_vel, stats, neighbor_indices=neighbor_indices)
                acc = delta_v / (dt + 1e-12)
                step = integrate_semi_implicit(curr_pos, curr_vel, acc, dt)

                err = torch.mean((step.next_pos - gt_next_pos) ** 2).item()
                sample_rollout += err
                if k == 0:
                    sample_one_step = err

                next_pos_norm = _normalize_positions(step.next_pos, stats["min_bound"], stats["max_bound"])
                # h is defined in normalised [0,1] space, so density estimation
                # must also use normalised positions.
                rho_next = _estimate_density(
                    pos_norm=next_pos_norm,
                    neighbor_indices=next_neighbor_indices,
                    h=h,
                    particle_mass=particle_mass,
                )
                terms = compute_loss(
                    vel_pred=step.next_vel,
                    vel_gt=gt_next_vel,
                    pos_pred=next_pos_norm,
                    rho=rho_next,
                    dt=float(dt.detach().item()),
                    stats={
                        "particle_mass": torch.tensor(particle_mass, dtype=step.next_pos.dtype, device=device),
                        "neighbor_indices": next_neighbor_indices,
                        "h": h,
                        "viscosity_coeff": viscosity_coeff,
                        "dim": int(step.next_pos.shape[-1]),
                        "rest_density": rest_density,
                        "min_bound": torch.zeros_like(stats["min_bound"]),
                        "max_bound": torch.ones_like(stats["max_bound"]),
                        "domain_extent": (stats["max_bound"] - stats["min_bound"]).clamp(min=1e-6),
                    },
                )

                total_phy = (
                    float(getattr(cfg.loss, "w_vel", 1.0)) * float(terms["velocity"].item())
                    + float(getattr(cfg.loss, "w_viscosity", 1.0)) * float(terms["viscosity"].item())
                    + float(getattr(cfg.loss, "w_incompressibility", 1.0)) * float(terms["incompressibility"].item())
                    + float(getattr(cfg.loss, "w_barrier", 1.0)) * float(terms["barrier"].item())
                )
                sample_phy_total += total_phy
                sample_phy_vel += float(terms["velocity"].item())
                sample_phy_vis += float(terms["viscosity"].item())
                sample_phy_inc += float(terms["incompressibility"].item())
                sample_phy_bar += float(terms["barrier"].item())

                curr_pos = step.next_pos
                curr_vel = step.next_vel

            one_step_mse += sample_one_step
            rollout_mse += sample_rollout / float(max(target_seq.shape[0] - 2, 1))  # Fix: was shape[0]
            denom = float(max(target_seq.shape[0] - 2, 1))
            physics_total += sample_phy_total / denom
            physics_vel += sample_phy_vel / denom
            physics_viscosity += sample_phy_vis / denom
            physics_incompressibility += sample_phy_inc / denom
            physics_barrier += sample_phy_bar / denom
            n += 1

    if n == 0:
        print("No test samples available.")
        return 0

    one_step_mse /= n
    rollout_mse /= n
    physics_total /= n
    physics_vel /= n
    physics_viscosity /= n
    physics_incompressibility /= n
    physics_barrier /= n

    print(f"One-step MSE: {one_step_mse:.8f}")
    print(f"Rollout MSE: {rollout_mse:.8f}")
    print(f"Physics Total: {physics_total:.8f}")
    print(f"Physics Velocity: {physics_vel:.8f}")
    print(f"Physics Viscosity: {physics_viscosity:.8f}")
    print(f"Physics Incompressibility: {physics_incompressibility:.8f}")
    print(f"Physics Barrier: {physics_barrier:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
