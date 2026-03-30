from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from pinn.config import Config, load_merged_config
from data.dataset import build_datasets, collate_single, compute_bounds_and_scales
from pinn.losses import LossWeights, compute_loss, scheduled_weights
from pinn.model import ParticleDynamicsNet
from pinn.physics import integrate_semi_implicit, kernel_cubic_spline
from pinn.utils import (
    append_csv_row,
    ensure_dirs,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
)


# ── DDP helpers ───────────────────────────────────────────────────────────────

def _is_ddp_available() -> bool:
    """True when torchrun set the necessary env-vars for DDP."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def _setup_ddp() -> tuple[int, int, int]:
    """Initialise the NCCL process group and return (rank, local_rank, world_size)."""
    rank       = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def _cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_base = project_root / "pinn" / "configs" / "base.yaml"

    parser = argparse.ArgumentParser(description="Train PINN for WCSPH next-frame prediction")
    parser.add_argument("--base-config", type=Path, default=default_base)
    parser.add_argument("--config", type=Path, default=None, help="Optional override config")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to checkpoint for resuming training",
    )
    # torchrun injects LOCAL_RANK via env-var; keep as fallback CLI arg so
    # the script also works when launched with python directly (single-GPU).
    parser.add_argument("--local-rank", type=int, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def _loss_weights_from_cfg(cfg_loss: object) -> LossWeights:
    return LossWeights(
        w_vel=float(getattr(cfg_loss, "w_vel", 1.0)),
        w_viscosity=float(getattr(cfg_loss, "w_viscosity", 1.0)),
        w_incompressibility=float(getattr(cfg_loss, "w_incompressibility", 1.0)),
        w_barrier=float(getattr(cfg_loss, "w_barrier", 1.0)),
    )


def _to_device_stats(stats: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in stats.items()}


def _compute_vel_stats(dataset, max_samples: int = 256) -> dict[str, torch.Tensor]:
    count = min(len(dataset), max_samples)
    if count == 0:
        return {
            "vel_mean": torch.zeros(3, dtype=torch.float32),
            "vel_std": torch.ones(3, dtype=torch.float32),
        }

    vel_sum = torch.zeros(3, dtype=torch.float32)
    vel_sq_sum = torch.zeros(3, dtype=torch.float32)
    n_rows = 0

    for i in range(count):
        item = dataset[i]
        seq = item["pos_seq"]
        dt = float(item["dt"].item())
        if seq.shape[0] < 2:
            continue
        vel = (seq[1] - seq[0]) / max(dt, 1e-12)
        vel_sum += vel.sum(dim=0)
        vel_sq_sum += (vel * vel).sum(dim=0)
        n_rows += int(vel.shape[0])

    if n_rows <= 0:
        return {
            "vel_mean": torch.zeros(3, dtype=torch.float32),
            "vel_std": torch.ones(3, dtype=torch.float32),
        }

    denom = float(n_rows)
    vel_mean = vel_sum / denom
    vel_var = torch.clamp(vel_sq_sum / denom - vel_mean * vel_mean, min=1e-8)
    return {
        "vel_mean": vel_mean,
        "vel_std": torch.sqrt(vel_var),
    }


def _compute_rest_density(
    dataset,
    stats: dict[str, torch.Tensor],
    h: float,
    particle_mass: float,
    max_samples: int = 16,
) -> float:
    """Estimate the SPH rest density rho_0 from the first frame of training data.

    Because positions are normalised to [0,1]^3 and h is also in that space,
    the kernel-computed density is in *normalised kernel units* — not kg/m³.
    Its value depends on h, particle_mass, and the actual particle spacing, so
    it cannot be set correctly by hand in the config file.

    Speed: uses scipy.cKDTree.query_pairs for O(N log N + N·K) neighbour search
    (K = avg neighbours ≤ ~64) instead of the naive O(N²) all-pairs cdist.
    Falls back to chunked torch.cdist if scipy is unavailable.
    """
    try:
        from scipy.spatial import cKDTree  # type: ignore
        _has_scipy = True
    except ImportError:
        _has_scipy = False

    min_b = stats["min_bound"].float().numpy()
    max_b = stats["max_bound"].float().numpy()
    extent = np.maximum(max_b - min_b, 1e-6)

    sigma = 1.0 / (np.pi * h ** 3)  # 3-D cubic spline normalisation constant

    def _cubic_np(r: np.ndarray) -> np.ndarray:
        """Numpy vectorised cubic spline kernel (r in normalised units)."""
        q = r / h
        w = np.zeros_like(q, dtype=np.float64)
        m1 = q < 1.0
        m2 = (q >= 1.0) & (q < 2.0)
        w[m1] = sigma * (1.0 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
        w[m2] = sigma * 0.25 * (2.0 - q[m2]) ** 3
        return w

    w_self = float(sigma)  # W(r=0, h) = sigma (self-contribution)

    count = min(len(dataset), max_samples)
    if count == 0:
        return 1000.0  # safe fallback

    rho_means: list[float] = []
    for i in range(count):
        item = dataset[i]
        pos = item["pos_seq"][0].float()            # first frame, (N, D)
        pos_norm_np = np.clip(
            (pos.numpy() - min_b) / extent, 0.0, 1.0
        ).astype(np.float64)
        n = len(pos_norm_np)

        if _has_scipy:
            # ── Fast path: spatial hash via cKDTree ──────────────────────────
            # query_pairs returns all unordered pairs (i,j) with dist < 2h.
            # Cubic spline support radius is 2h, so this captures all non-zero W.
            tree = cKDTree(pos_norm_np)
            pairs = tree.query_pairs(r=2.0 * h, output_type="ndarray")  # (M, 2)

            rho = np.full(n, w_self, dtype=np.float64)  # initialise with self-W
            if len(pairs) > 0:
                ii, jj = pairs[:, 0], pairs[:, 1]
                dr = pos_norm_np[ii] - pos_norm_np[jj]
                r_vals = np.linalg.norm(dr, axis=1)
                w_vals = _cubic_np(r_vals)
                np.add.at(rho, ii, w_vals)   # pair is symmetric
                np.add.at(rho, jj, w_vals)
            rho *= float(particle_mass)

        else:
            # ── Fallback: chunked torch.cdist (avoids peak-memory O(N²)) ────
            CHUNK = 512
            pos_t = torch.from_numpy(pos_norm_np).float()
            rho_t = torch.zeros(n, dtype=torch.float32)
            for start in range(0, n, CHUNK):
                end = min(start + CHUNK, n)
                d_chunk = torch.cdist(pos_t[start:end], pos_t)  # (chunk, N)
                rho_t[start:end] = float(particle_mass) * kernel_cubic_spline(d_chunk, h).sum(dim=1)
            rho = rho_t.numpy()

        rho_means.append(float(rho.mean()))

    return float(sum(rho_means) / len(rho_means))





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

    npy_path = _neighbor_npy_path(data_root, dataset_name, int(frame_idx))
    if not npy_path.exists():
        raise FileNotFoundError(f"Neighbor table not found: {npy_path}")

    arr = torch.from_numpy(np.load(npy_path)).to(dtype=torch.long, device=device)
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


def run_epoch(
    model: ParticleDynamicsNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    stats: dict[str, torch.Tensor],
    cfg: Config,
    device: torch.device,
    data_root: Path,
    epoch: int,
    train_mode: bool,
) -> dict[str, float]:
    model.train(train_mode)
    base_weights = _loss_weights_from_cfg(cfg.loss)
    weights = scheduled_weights(epoch, cfg.train.epochs, base_weights)

    totals = {
        "total": 0.0,
        "vel": 0.0,
        "viscosity": 0.0,
        "incompressibility": 0.0,
        "barrier": 0.0,
    }

    n_batches = 0
    amp_enabled = bool(cfg.train.amp and device.type == "cuda")
    neighbor_cache: dict[tuple[str, int], torch.Tensor] = {}

    h = float(getattr(cfg.physics, "h", 0.04))
    viscosity_coeff = float(getattr(cfg.physics, "viscosity_coeff", 0.01))
    rest_density = float(getattr(cfg.physics, "rest_density", 1000.0))
    particle_mass = float(getattr(cfg.physics, "particle_mass", 6.4e-5))

    for batch in loader:
        dataset_name = str(batch["dataset"])
        start_idx = int(batch["start_idx"])
        target_seq = batch["pos_seq"].to(device)
        dt = batch["dt"].to(device)

        if train_mode:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train_mode):
            with (torch.amp.autocast(device_type="cuda", enabled=True) if amp_enabled else nullcontext()):
                vel_loss_acc = torch.tensor(0.0, device=device)
                vis_loss_acc = torch.tensor(0.0, device=device)
                inc_loss_acc = torch.tensor(0.0, device=device)
                bar_loss_acc = torch.tensor(0.0, device=device)

                prev_pos = target_seq[0]
                curr_pos = target_seq[1]
                curr_vel = (curr_pos - prev_pos) / dt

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
                    # estimation, since we are evaluating predicted t+1 positions.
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
                            # domain_extent lets compute_loss rescale vel to normalised space
                            # so viscosity_loss is dimensionally consistent with pos and h.
                            "domain_extent": (stats["max_bound"] - stats["min_bound"]).clamp(min=1e-6),
                        },
                    )

                    vel_loss_acc = vel_loss_acc + terms["velocity"]
                    vis_loss_acc = vis_loss_acc + terms["viscosity"]
                    inc_loss_acc = inc_loss_acc + terms["incompressibility"]
                    bar_loss_acc = bar_loss_acc + terms["barrier"]

                    curr_pos = step.next_pos
                    curr_vel = step.next_vel

                denom = float(max(target_seq.shape[0] - 2, 1))
                vel_loss = vel_loss_acc / denom
                vis_loss = vis_loss_acc / denom
                inc_loss = inc_loss_acc / denom
                bar_loss = bar_loss_acc / denom

                total_loss = (
                    weights.w_vel * vel_loss
                    + weights.w_viscosity * vis_loss
                    + weights.w_incompressibility * inc_loss
                    + weights.w_barrier * bar_loss
                )

            if train_mode:
                if scaler is not None and amp_enabled:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                    optimizer.step()

        totals["total"] += float(total_loss.detach().item())
        totals["vel"] += float(vel_loss.detach().item())
        totals["viscosity"] += float(vis_loss.detach().item())
        totals["incompressibility"] += float(inc_loss.detach().item())
        totals["barrier"] += float(bar_loss.detach().item())
        n_batches += 1

    if n_batches == 0:
        return {k: 0.0 for k in totals}

    return {k: v / n_batches for k, v in totals.items()}


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_merged_config(args.base_config, args.config)

    # ── DDP / single-GPU setup ────────────────────────────────────────────────
    use_ddp = _is_ddp_available()
    if use_ddp:
        rank, local_rank, world_size = _setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = resolve_device(cfg.train.device)

    is_rank0 = (rank == 0)

    set_seed(cfg.train.seed + rank)   # different seed per rank to diversify data order

    time_now = time.strftime("%Y%m%d-%H%M%S")
    out_root = project_root / cfg.paths.output_root / cfg.experiment / time_now
    ckpt_dir = out_root / "checkpoints"
    log_dir = out_root / "logs"
    if is_rank0:
        ensure_dirs([ckpt_dir, log_dir])
    # Make sure all ranks wait until rank-0 has created the directories.
    if use_ddp:
        dist.barrier()

    train_ds, val_ds, test_ds, split_info = build_datasets(cfg, project_root)
    if is_rank0:
        print("[Data Split]", split_info)
        print(f"Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")
        print(f"[DDP] {'Enabled' if use_ddp else 'Disabled'} | world_size={world_size}")

    stats = compute_bounds_and_scales(train_ds, max_samples=256)
    stats.update(_compute_vel_stats(train_ds, max_samples=256))

    stats_device = _to_device_stats(stats, device)
    data_root = project_root / cfg.paths.data_root

    # ── DataLoaders with DistributedSampler when using DDP ────────────────────
    # DistributedSampler partitions the dataset so that each GPU sees a
    # non-overlapping, roughly equal-sized subset each epoch.
    if use_ddp:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
        )
        val_sampler = DistributedSampler(
            val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            sampler=train_sampler,
            num_workers=args.workers,
            collate_fn=collate_single,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            sampler=val_sampler,
            num_workers=args.workers,
            collate_fn=collate_single,
            pin_memory=True,
        )
    else:
        train_sampler = None
        val_sampler   = None
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=args.workers,
            collate_fn=collate_single,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_single,
        )

    model = ParticleDynamicsNet(
        hidden_dim=cfg.model.hidden_dim,
        depth=cfg.model.depth,
        dropout=cfg.model.dropout,
        neighbor_count=cfg.model.neighbor_count,
        per_neighbor_fc_layers=cfg.model.per_neighbor_fc_layers,
        post_conv_fc_layers=cfg.model.post_conv_fc_layers,
        mlp_layers=cfg.model.mlp_layers,
        conv_kernel_size=cfg.model.conv_kernel_size,
    ).to(device)

    # ── Wrap with DDP ─────────────────────────────────────────────────────────
    # find_unused_parameters=False is the fast path; set True only if the
    # forward doesn't always use every parameter (e.g., optional branches).
    if use_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # Helper: access raw module regardless of DDP wrapping
    raw_model = model.module if use_ddp else model

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=bool(cfg.train.amp and device.type == "cuda"))

    best_val = float("inf")
    start_epoch = 0

    if args.resume is not None:
        resume_path = args.resume if args.resume.is_absolute() else (project_root / args.resume)
        ckpt = load_checkpoint(resume_path, map_location="cpu")

        # Load into raw_model so DDP wrapper is transparent
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if "stats" in ckpt and isinstance(ckpt["stats"], dict):
            stats_device = _to_device_stats(ckpt["stats"], device)
        if "vel_mean" not in stats_device:
            stats_device["vel_mean"] = torch.zeros_like(stats_device["pos_mean"])
        if "vel_std" not in stats_device:
            stats_device["vel_std"] = torch.ones_like(stats_device["pos_std"])
        if "val_metrics" in ckpt and isinstance(ckpt["val_metrics"], dict):
            best_val = float(ckpt["val_metrics"].get("total", best_val))

        start_epoch = int(ckpt.get("epoch", -1)) + 1
        if is_rank0:
            print(f"Resumed from {resume_path} at epoch {start_epoch}.")

    t0 = time.time()

    if start_epoch >= cfg.train.epochs:
        if is_rank0:
            print(
                f"No training run: start epoch {start_epoch} >= configured epochs {cfg.train.epochs}."
            )
        _cleanup_ddp()
        return 0

    for epoch in range(start_epoch, cfg.train.epochs):
        epoch_start = time.time()

        # DistributedSampler needs to know the epoch to produce a different
        # permutation each time; without this every epoch has identical order.
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            stats=stats_device,
            cfg=cfg,
            device=device,
            data_root=data_root,
            epoch=epoch,
            train_mode=True,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            scaler=None,
            stats=stats_device,
            cfg=cfg,
            device=device,
            data_root=data_root,
            epoch=epoch,
            train_mode=False,
        )

        # ── Reduce metrics across all ranks so every process logs the same number ──
        if use_ddp:
            for metrics in (train_metrics, val_metrics):
                for key in list(metrics.keys()):
                    t = torch.tensor(metrics[key], device=device)
                    dist.all_reduce(t, op=dist.ReduceOp.AVG)
                    metrics[key] = float(t.item())

        epoch_elapsed = time.time() - epoch_start

        if is_rank0:
            row = {
                "epoch": epoch,
                "epoch_time_sec": epoch_elapsed,
                "train_total": train_metrics["total"],
                "train_vel": train_metrics["vel"],
                "train_viscosity": train_metrics["viscosity"],
                "train_incompressibility": train_metrics["incompressibility"],
                "train_barrier": train_metrics["barrier"],
                "val_total": val_metrics["total"],
            }
            append_csv_row(log_dir / "metrics.csv", row)

            print(
                f"[Epoch {epoch + 1}/{cfg.train.epochs}] "
                f"train_vel={train_metrics['vel']:.6f} "
                f"train_vis={train_metrics['viscosity']:.6f} "
                f"train_inc={train_metrics['incompressibility']:.6f} "
                f"train_bar={train_metrics['barrier']:.6f} | "
                f"val_total={val_metrics['total']:.6f} "
                f"epoch_time={epoch_elapsed:.2f}s"
            )

            # Checkpoint uses raw_model so the saved state_dict has no 'module.' prefix
            # and can be loaded identically in single-GPU or DDP mode.
            payload = {
                "epoch": epoch,
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "stats": {k: v.cpu() for k, v in stats_device.items()},
                "config": asdict(cfg),
                "split_info": split_info,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }

            if (epoch + 1) % cfg.train.save_every == 0:
                save_checkpoint(ckpt_dir / f"epoch_{epoch + 1:04d}.pt", payload)

            if val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                save_checkpoint(ckpt_dir / "best.pt", payload)

    elapsed = time.time() - t0
    if is_rank0:
        print(f"Training completed in {elapsed:.1f}s. Best val total: {best_val:.6f}")

    _cleanup_ddp()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
