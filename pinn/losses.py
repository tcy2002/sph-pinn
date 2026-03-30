from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from pinn.physics import kernel_cubic_spline, kernel_cubic_spline_grad

"""
Besides the mse loss with GT, we also add a few physics-inspired losses:
- Viscosity Potential Loss
- Incompressibility Loss
- Barrier Loss
"""


@dataclass
class LossTerms:
    vel_loss: torch.Tensor
    viscosity_loss: torch.Tensor
    incompressibility_loss: torch.Tensor
    barrier_loss: torch.Tensor


@dataclass
class LossWeights:
    w_vel: float
    w_viscosity: float
    w_incompressibility: float
    w_barrier: float


def scheduled_weights(epoch: int, max_epoch: int, base: LossWeights) -> LossWeights:
    """Schedule loss weights: physics losses warm up over the first 20% of training.
    The velocity (data) loss stays at full weight throughout to anchor learning."""
    warmup_steps = max(1, int(0.2 * max_epoch))
    phys_factor = min(1.0, epoch / warmup_steps)
    return LossWeights(
        w_vel=base.w_vel,
        w_viscosity=base.w_viscosity * phys_factor,
        w_incompressibility=base.w_incompressibility * phys_factor,
        w_barrier=base.w_barrier * phys_factor,
    )


def l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(a - b))


def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean((a - b) ** 2)

def viscosity_loss(
        vel: torch.Tensor, 
        pos: torch.Tensor, 
        rho: torch.Tensor, 
        m: torch.Tensor, 
        neighbor_indices: torch.Tensor, 
        kernel_func_grad: Callable[[torch.Tensor, float], torch.Tensor],
        h: float, v: float, d: int, dt: float
    ) -> torch.Tensor:
    """Compute a viscosity potential loss based on the difference in velocity between neighboring particles.

    Args:
        vel: Current velocities of particles, shape (N, d).
        pos: Current positions of particles, shape (N, d).
        rho: Current densities of particles, shape (N,).
        m: Mass of each particle (scalar).
        neighbor_indices: Indices of neighboring particles for each particle, shape (N, max_neighbors). (max_neighbors is defaultly 64)
        kernel_func_grad: The gradient of the kernel function used for SPH interpolation. form: kernel_func_grad(r_ij, h) -> grad_W, where r_ij is the relative position vector between two particles.
        h: Smoothing length.
        v: Viscosity coefficient.
        d: Dimensionality of the simulation (e.g., 2 or 3).
        dt: Time step size.

    Returns:
        A scalar tensor representing the viscosity potential loss.

    """
    device = vel.device
    dtype = vel.dtype

    n = vel.shape[0]
    k = neighbor_indices.shape[1]

    i_idx = torch.arange(n, device=device, dtype=torch.long).unsqueeze(1).expand(n, k)
    j_idx = neighbor_indices.long()

    # Common padded-neighbor convention: invalid entries are marked as -1.
    valid = (j_idx >= 0) & (j_idx < n)
    safe_j_idx = j_idx.clamp(min=0, max=max(0, n - 1))

    vel_i = vel[i_idx]
    vel_j = vel[safe_j_idx]
    pos_i = pos[i_idx]
    pos_j = pos[safe_j_idx]
    rho_i = rho[i_idx]
    rho_j = rho[safe_j_idx]

    u_ij = vel_i - vel_j
    p_ij = pos_i - pos_j

    p_sq = torch.sum(p_ij * p_ij, dim=-1)
    eps = 0.01 * (h ** 2)

    up_dot = torch.sum(u_ij * p_ij, dim=-1)
    frac = up_dot / (p_sq + eps)

    grad_w = kernel_func_grad(p_ij, h)
    grad_dot_u = torch.sum(grad_w * u_ij, dim=-1)

    if m.dim() == 0:
        m_i = m.expand_as(rho_i)
        m_j = m.expand_as(rho_j)
    else:
        mass = m.to(device=device, dtype=dtype)
        m_i = mass[i_idx]
        m_j = mass[safe_j_idx]

    pair_term = (m_i * m_j) / (rho_i + rho_j + 1e-12)
    pair_term = pair_term * frac * grad_dot_u
    pair_term = torch.where(valid, pair_term, torch.zeros_like(pair_term))

    coeff = v * (d + 2.0) * dt
    # Fix: abs() guarantees loss >= 0; without it the sum can be negative and
    # the optimiser would push it toward -inf (unphysical energy injection).
    return coeff * torch.abs(torch.sum(pair_term))


def incompressibility_loss(
        rho_0: float, 
        rho_t: torch.Tensor, 
        kernel_func: Callable[[torch.Tensor, float], torch.Tensor],
    ) -> torch.Tensor:
    """Compute an incompressibility loss based on the difference between the current density and the rest density.
    
    Args:
        rho_0: Rest density of the fluid (scalar).
        rho_t: Current densities of particles, shape (N,).
        kernel_func: The kernel function used for SPH interpolation. form: kernel_func(r, h) -> weight, where r is the distance between two particles and h is the smoothing length.

    Returns:
        A scalar tensor representing the incompressibility loss.
    """
    # rho_t is the per-particle density at t+1 (e.g., from rho^i = sum_j W(p^ij)).
    _ = kernel_func
    rho0 = torch.as_tensor(rho_0, dtype=rho_t.dtype, device=rho_t.device)
    ratio = rho0 / (rho_t + 1e-12)
    # Fix: use mean so the loss is independent of particle count N.
    return torch.mean((ratio - 1.0) ** 2)


def barrier_loss(
        pos: torch.Tensor, 
        min_bound: torch.Tensor, 
        max_bound: torch.Tensor, 
        h: float
    ) -> torch.Tensor:
    """Compute a barrier loss that penalizes particles for being too close to the simulation boundaries.
    
    Args:
        pos: Current positions of particles, shape (N, d).
        min_bound: Minimum boundary of the simulation domain, shape (d,).
        max_bound: Maximum boundary of the simulation domain, shape (d,).
        h: Smoothing length (used as margin).

    Returns:
        A scalar tensor representing the barrier loss.
    """
    min_b = min_bound.to(device=pos.device, dtype=pos.dtype)
    max_b = max_bound.to(device=pos.device, dtype=pos.dtype)

    # d(p_i): nearest distance from particle i to any box boundary plane.
    dist_to_lower = pos - min_b
    dist_to_upper = max_b - pos
    d_i = torch.minimum(dist_to_lower, dist_to_upper).amin(dim=-1)

    h_t = torch.as_tensor(h, dtype=pos.dtype, device=pos.device)
    active = d_i <= h_t

    # Keep log argument strictly positive; outside-domain particles (d_i <= 0)
    # are mapped to a very small distance to produce a large penalty.
    d_safe = torch.clamp(d_i, min=1e-12, max=h_t)
    term = -((h_t - d_safe) ** 2) * torch.log(d_safe / h_t)
    # Fix: use mean so the loss is independent of particle count N.
    return torch.mean(torch.where(active, term, torch.zeros_like(term)))


def compute_loss(
        vel_pred: torch.Tensor,
        vel_gt: torch.Tensor,
        pos_pred: torch.Tensor,
        rho: torch.Tensor,
        dt: float,
        stats: dict[str, torch.Tensor]
    ) -> torch.Tensor:
    """Compute combined loss.

    All spatial quantities (pos_pred, h) live in the normalised [0, 1]^3 space.
    vel_pred is in physical units (m/s).  To make viscosity_loss dimensionally
    consistent we rescale velocity by the domain extent:
        vel_norm = vel / domain_extent   (units: 1/s — same 'space' as pos_norm / dt)
    domain_extent = original max_bound - min_bound must be provided in stats.
    """
    # Velocity MSE against ground truth (physical units, no rescaling needed).
    loss_vel = mse(vel_pred, vel_gt)

    # Rescale velocity to match the normalised position space so that
    # viscosity_loss is dimensionally consistent (vel and pos in same coords).
    domain_extent = stats.get("domain_extent")
    if domain_extent is not None:
        vel_norm = vel_pred / (domain_extent.to(device=vel_pred.device, dtype=vel_pred.dtype) + 1e-8)
    else:
        vel_norm = vel_pred  # fallback: no rescaling

    loss_viscosity = viscosity_loss(
        vel=vel_norm,
        pos=pos_pred,   # normalised [0,1]^3 — same coordinate system as h
        rho=rho,
        m=stats["particle_mass"],
        neighbor_indices=stats["neighbor_indices"],
        kernel_func_grad=kernel_cubic_spline_grad,
        h=stats["h"], v=stats["viscosity_coeff"], d=stats["dim"], dt=dt
    )
    loss_incompressibility = incompressibility_loss(
        rho_0=stats["rest_density"],
        rho_t=rho,
        kernel_func=kernel_cubic_spline
    )
    # barrier_loss uses normalised positions [0, 1]^3 with zero/one bounds.
    loss_barrier = barrier_loss(
        pos=pos_pred,
        min_bound=stats["min_bound"],
        max_bound=stats["max_bound"],
        h=stats["h"]
    )

    return {
        "velocity": loss_vel,
        "viscosity": loss_viscosity,
        "incompressibility": loss_incompressibility,
        "barrier": loss_barrier
    }

