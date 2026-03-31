# PINN for WCSPH Next-Frame Prediction

This folder contains a PyTorch PINN pipeline to learn particle dynamics from WCSPH simulation frames.

## Goal

- Input: current particle state (positions + finite-difference velocity from previous frame)
- Output: next-frame particle positions
- Optimization target: multi-step rollout stability
- Physics strength: medium (data + velocity + density proxy + boundary + rollout consistency)

## Data

Expected folders under `data/`:

- `wcsph`
- `wcsph1`
- `wcsph2`

Each folder should contain `particles_XXXXX.ply` files with `x/y/z` float properties.

## Environment

You already have conda env `pinn` with PyTorch.

Install YAML parser if needed:

```powershell
conda activate pinn
pip install pyyaml
```

## Train

```powershell
conda activate pinn
python -m pinn.train --base-config pinn/configs/base.yaml --config pinn/configs/wcsph.yaml
```

Multi-GPU: 
```powershell
torchrun --nproc_per_node=4 -m pinn.train --config pinn/configs/wcsph.yaml
```

Outputs:

- checkpoints: `output/pinn/<experiment>/checkpoints`
- logs: `output/pinn/<experiment>/logs/metrics.csv`

## Evaluate

```powershell
conda activate pinn
python -m pinn.eval --base-config pinn/configs/base.yaml --config pinn/configs/stable_medium.yaml --checkpoint output/pinn/stable_medium_physics/checkpoints/best.pt
```

## Rollout Export

Export autoregressive predictions to `data/pinn_pred` and visualize in existing viewer.

```powershell
conda activate pinn
python -m pinn.rollout --base-config pinn/configs/base.yaml --config pinn/configs/stable_medium.yaml --checkpoint output/pinn/stable_medium_physics/checkpoints/best.pt --dataset wcsph --start-frame 128 --steps 256 --output-dataset pinn_pred
```

## Visualize with Existing Viewer

```powershell
conda activate pinn
python viewer/render_wcsph.py --dataset pinn_pred --fps 120
```

## File Structure

- `config.py`: config loading and dataclasses
- `io_utils.py`: PLY read/write and frame indexing
- `dataset.py`: sequential sample construction and split
- `model.py`: per-particle dynamics network
- `physics.py`: semi-implicit integration and physics terms
- `losses.py`: loss helpers and weight scheduling
- `train.py`: training loop
- `eval.py`: test split evaluation
- `rollout.py`: autoregressive export for viewer
