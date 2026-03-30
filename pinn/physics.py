from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class StepResult:
    next_pos: torch.Tensor
    next_vel: torch.Tensor


def kernel_cubic_spline(r: torch.Tensor, h: float) -> torch.Tensor:
    """3D cubic spline kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for cubic spline kernel")

    q = torch.abs(r) / h
    sigma = 1.0 / (torch.pi * h ** 3)  # 3D normalization factor

    w = torch.zeros_like(q)
    mask1 = q < 1.0
    mask2 = (q >= 1.0) & (q < 2.0)

    w = torch.where(mask1, sigma * (1.0 - 1.5 * q ** 2 + 0.75 * q ** 3), w)
    w = torch.where(mask2, sigma * 0.25 * (2.0 - q) ** 3, w)
    return w


def kernel_cubic_spline_grad(r: torch.Tensor, h: float) -> torch.Tensor:
    """Gradient of the 3D cubic spline kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for cubic spline kernel gradient")

    r_norm = torch.linalg.norm(r, dim=-1)
    q = r_norm / h
    sigma = 1.0 / (torch.pi * h ** 3)

    dwdq = torch.zeros_like(q)
    mask1 = q < 1.0
    mask2 = (q >= 1.0) & (q < 2.0)

    dwdq = torch.where(mask1, sigma * (-3.0 * q + 2.25 * q ** 2), dwdq)
    dwdq = torch.where(mask2, sigma * (-0.75 * (2.0 - q) ** 2), dwdq)
    dwdr = dwdq / h

    grad = torch.zeros_like(r)
    nonzero = r_norm > 1e-12
    grad = torch.where(nonzero.unsqueeze(-1), dwdr.unsqueeze(-1) * r / r_norm.unsqueeze(-1), grad)
    return grad


def kernel_wendland_c2(r: torch.Tensor, h: float) -> torch.Tensor:
    """3D Wendland C2 kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Wendland C2 kernel")

    q = torch.abs(r) / h
    sigma = 21.0 / (16.0 * torch.pi * h ** 3)  # 3D normalization factor

    w = torch.zeros_like(q)
    mask = q < 2.0
    t = 1.0 - 0.5 * q
    w = torch.where(mask, sigma * (t ** 4) * (2.0 * q + 1.0), w)
    return w


def kernel_wendland_c2_grad(r: torch.Tensor, h: float) -> torch.Tensor:
    """Gradient of the 3D Wendland C2 kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Wendland C2 kernel gradient")

    r_norm = torch.linalg.norm(r, dim=-1)
    q = r_norm / h
    sigma = 21.0 / (16.0 * torch.pi * h ** 3)

    t = 1.0 - 0.5 * q
    dwdq = torch.zeros_like(q)
    mask = q < 2.0
    dwdq = torch.where(mask, sigma * (-5.0 * q * t ** 3), dwdq)
    dwdr = dwdq / h

    grad = torch.zeros_like(r)
    nonzero = r_norm > 1e-12
    grad = torch.where(nonzero.unsqueeze(-1), dwdr.unsqueeze(-1) * r / r_norm.unsqueeze(-1), grad)
    return grad


def kernel_poly6(r: torch.Tensor, h: float) -> torch.Tensor:
    """3D Poly6 kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Poly6 kernel")

    r_abs = torch.abs(r)
    sigma = 315.0 / (64.0 * torch.pi * h ** 9)  # 3D normalization factor

    w = torch.zeros_like(r_abs)
    mask = r_abs < h
    base = h ** 2 - r_abs ** 2
    w = torch.where(mask, sigma * (base ** 3), w)
    return w


def kernel_poly6_grad(r: torch.Tensor, h: float) -> torch.Tensor:
    """Gradient of the 3D Poly6 kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Poly6 kernel gradient")

    r_norm = torch.linalg.norm(r, dim=-1)
    sigma = 315.0 / (64.0 * torch.pi * h ** 9)

    base = h ** 2 - r_norm ** 2
    mask = r_norm < h
    factor = torch.where(mask, -6.0 * sigma * base ** 2, torch.zeros_like(base))
    return factor.unsqueeze(-1) * r


def kernel_spiky(r: torch.Tensor, h: float) -> torch.Tensor:
    """3D Spiky kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Spiky kernel")

    r_abs = torch.abs(r)
    sigma = 15.0 / (torch.pi * h ** 6)  # 3D normalization factor

    w = torch.zeros_like(r_abs)
    mask = r_abs < h
    w = torch.where(mask, sigma * (h - r_abs) ** 3, w)
    return w


def kernel_spiky_grad(r: torch.Tensor, h: float) -> torch.Tensor:
    """Gradient of the 3D Spiky kernel function for SPH interpolation."""
    if h <= 0.0:
        raise ValueError("h must be positive for Spiky kernel gradient")

    r_norm = torch.linalg.norm(r, dim=-1)
    sigma = 15.0 / (torch.pi * h ** 6)

    dwdr = torch.where(r_norm < h, -3.0 * sigma * (h - r_norm) ** 2, torch.zeros_like(r_norm))
    grad = torch.zeros_like(r)
    nonzero = r_norm > 1e-12
    grad = torch.where(nonzero.unsqueeze(-1), dwdr.unsqueeze(-1) * r / r_norm.unsqueeze(-1), grad)
    return grad


def integrate_semi_implicit(cur_pos: torch.Tensor, cur_vel: torch.Tensor, acc: torch.Tensor, dt: torch.Tensor) -> StepResult:
    next_vel = cur_vel + acc * dt
    next_pos = cur_pos + next_vel * dt
    return StepResult(next_pos=next_pos, next_vel=next_vel)
