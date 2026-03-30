from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pinn.config import load_merged_config
from data.io_utils import sorted_frame_paths, read_positions_from_ply, write_positions_to_ply
from pinn.model import ParticleDynamicsNet
from pinn.physics import integrate_semi_implicit
from pinn.utils import load_checkpoint, resolve_device


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_base = project_root / "pinn" / "configs" / "base.yaml"
    default_ckpt = project_root / "output" / "pinn" / "baseline_medium_physics" / "checkpoints" / "best.pt"

    parser = argparse.ArgumentParser(description="Autoregressive rollout and export to PLY")
    parser.add_argument("--base-config", type=Path, default=default_base)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=default_ckpt)
    parser.add_argument("--dataset", type=str, default="wcsph")
    parser.add_argument("--start-frame", type=int, default=128)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--output-dataset", type=str, default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_merged_config(args.base_config, args.config)
    device = resolve_device(cfg.train.device)

    data_root = project_root / cfg.paths.data_root
    src_frames = sorted_frame_paths(data_root / args.dataset)

    start = int(max(1, min(args.start_frame, len(src_frames) - 1)))
    prev_pos = read_positions_from_ply(src_frames[start - 1])
    cur_pos = read_positions_from_ply(src_frames[start])

    dt = float(cfg.data.dt)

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

    out_name = args.output_dataset or cfg.paths.pred_dataset
    out_dir = data_root / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    write_positions_to_ply(out_dir / "particles_00000.ply", cur_pos)

    pos = torch.from_numpy(cur_pos).float().to(device)
    vel = ((torch.from_numpy(cur_pos).float() - torch.from_numpy(prev_pos).float()) / dt).to(device)
    dt_t = torch.tensor(dt, dtype=torch.float32, device=device)

    with torch.no_grad():
        for i in range(1, args.steps + 1):
            delta_v = model(pos, vel, stats)
            acc = delta_v / (dt_t + 1e-12)
            step = integrate_semi_implicit(pos, vel, acc, dt_t)
            pos = step.next_pos
            vel = step.next_vel

            out_path = out_dir / f"particles_{i:05d}.ply"
            write_positions_to_ply(out_path, pos.detach().cpu().numpy())

    print(f"Saved rollout to: {out_dir}")
    print("Run viewer:")
    print(f"python viewer/render_wcsph.py --dataset {out_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
