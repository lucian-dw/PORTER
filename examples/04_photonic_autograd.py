"""2D TM Photonics Waveguide Power-Splitter Inverse Design via porter.torch.

Solves the 2D TM-polarized Maxwell / Helmholtz equation:
    (-Delta_h - k0^2 * (eps_bg + delta_eps(x, y)) - i * gamma_PML) E_z = J_z

Because permittivity eps(x, y) enters strictly on the diagonal, PORTER's
porter.torch.port_solve provides machine-precision PyTorch autograd gradients
with respect to all design pixels without storing interior electric fields.

Usage:
    python examples/04_photonic_autograd.py
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
from porter import PortPlan, Solver
from porter.torch import DiagonalCSRMap, port_solve


def build_tm_background(n: int, k0: float, eps_bg: np.ndarray, pml_width: int = 8) -> sp.csr_matrix:
    h = 1.0 / (n - 1)
    inv_h2 = 1.0 / (h * h)
    coord = np.arange(n, dtype=np.float64)
    dist = np.maximum(0.0, np.maximum(pml_width - coord, coord - (n - 1 - pml_width)))
    sigma_1d = 0.40 * (k0**2) * (dist / max(pml_width, 1)) ** 2
    gamma = (sigma_1d[:, None] + sigma_1d[None, :]).ravel()

    d1 = sp.diags(
        [-inv_h2 * np.ones(n - 1), 2.0 * inv_h2 * np.ones(n), -inv_h2 * np.ones(n - 1)],
        [-1, 0, 1],
        format="csr",
    )
    lap = sp.kron(sp.eye(n, format="csr"), d1, format="csr") + sp.kron(
        d1, sp.eye(n, format="csr"), format="csr"
    )
    mat = (
        (lap + sp.diags(-(k0**2) * eps_bg.ravel() - 1j * gamma, format="csr"))
        .tocsr()
        .astype(np.complex128)
    )
    mat.sort_indices()
    return mat


def main() -> None:
    n = 65
    k0 = 18.0
    eps_core = 2.25
    eps_clad = 1.0

    # Background with one input waveguide (left) and two output waveguides (right).
    eps_bg = np.full((n, n), eps_clad, dtype=np.float64)
    cy = n // 2
    y_top, y_bot = cy - 10, cy + 10
    eps_bg[cy - 2 : cy + 3, :24] = eps_core
    eps_bg[y_top - 2 : y_top + 3, 41:] = eps_core
    eps_bg[y_bot - 2 : y_bot + 3, 41:] = eps_core

    # Port cross-sections: 5 transverse pixels per waveguide (15 ports total).
    in_nodes = np.array([(cy + dy) * n + 14 for dy in range(-2, 3)], dtype=np.int64)
    top_nodes = np.array([(y_top + dy) * n + (n - 15) for dy in range(-2, 3)], dtype=np.int64)
    bot_nodes = np.array([(y_bot + dy) * n + (n - 15) for dy in range(-2, 3)], dtype=np.int64)
    raw_ports = np.concatenate([in_nodes, top_nodes, bot_nodes])

    A0 = build_tm_background(n, k0, eps_bg)
    plan = PortPlan(A0, n, raw_ports, leaf=12, quantum=8, leaf_layout="short")
    diag_map = DiagonalCSRMap(plan)

    # Map physical waveguide slices into PORTER's sorted plan.ports order.
    in_idx = [plan.port_map[int(p)] for p in in_nodes]
    top_idx = [plan.port_map[int(p)] for p in top_nodes]
    bot_idx = [plan.port_map[int(p)] for p in bot_nodes]

    # Fundamental transverse mode profile across the 5 waveguide pixels.
    mode = np.sin(np.pi * np.arange(1, 6) / 6.0)
    mode /= np.linalg.norm(mode)
    mode_t = torch.as_tensor(mode, device="cuda", dtype=torch.complex128)

    port_rhs = torch.zeros((len(plan.ports), 1), device="cuda", dtype=torch.complex128)
    port_rhs[in_idx, 0] = mode_t

    # Central 17x29 design region connecting input and output waveguides.
    design_mask = np.zeros((n, n), dtype=bool)
    design_mask[cy - 14 : cy + 15, 24:41] = True
    design_flat = torch.as_tensor(
        np.flatnonzero(design_mask.ravel()), device="cuda", dtype=torch.int64
    )
    base_values = torch.as_tensor(A0.data, device="cuda", dtype=torch.complex128)

    # Latent unconstrained design parameters rho -> eps_delta in [0, eps_core - eps_clad].
    rho = torch.zeros(len(design_flat), device="cuda", dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([rho], lr=0.25)

    t0 = time.perf_counter()
    with Solver(plan) as solver:

        def evaluate_powers(rho_vec: torch.Tensor):
            eps_delta = torch.zeros(n * n, device="cuda", dtype=torch.float64)
            eps_delta = eps_delta.index_add(
                0, design_flat, (eps_core - eps_clad) * torch.sigmoid(rho_vec)
            )
            diag_delta = -(k0**2) * eps_delta
            U = port_solve(solver, diag_map, base_values, diag_delta, port_rhs)
            a_top = torch.vdot(mode_t, U[top_idx, 0])
            a_bot = torch.vdot(mode_t, U[bot_idx, 0])
            p_top = a_top.abs().square()
            p_bot = a_bot.abs().square()
            return p_top, p_bot

        history = []
        for step in range(25):
            optimizer.zero_grad()
            p_top, p_bot = evaluate_powers(rho)
            # Maximize symmetric power transmission into both output branches.
            loss = -(p_top + p_bot) + 2.0 * (p_top - p_bot).square()
            loss.backward()
            optimizer.step()
            history.append((step, float(p_top.item()), float(p_bot.item()), float(loss.item())))

        # Spot-check autograd gradient against central finite differences on one pixel.
        with torch.no_grad():
            probe_idx = len(design_flat) // 2
            eps_fd = 1e-6
            rho_p = rho.detach().clone()
            rho_p[probe_idx] += eps_fd
            pt_p, pb_p = evaluate_powers(rho_p)
            loss_p = -(pt_p + pb_p) + 2.0 * (pt_p - pb_p).square()
            rho_m = rho.detach().clone()
            rho_m[probe_idx] -= eps_fd
            pt_m, pb_m = evaluate_powers(rho_m)
            loss_m = -(pt_m + pb_m) + 2.0 * (pt_m - pb_m).square()
            fd_grad = float((loss_p - loss_m).item() / (2.0 * eps_fd))

        rho_check = rho.detach().clone().requires_grad_(True)
        pt_c, pb_c = evaluate_powers(rho_check)
        (-(pt_c + pb_c) + 2.0 * (pt_c - pb_c).square()).backward()
        ad_grad = float(rho_check.grad[probe_idx].item())
        grad_rel_err = abs(ad_grad - fd_grad) / max(abs(fd_grad), 1e-12)

    elapsed = time.perf_counter() - t0
    s0, t_init, b_init, _ = history[0]
    s1, t_fin, b_fin, _ = history[-1]
    print(
        f"[2D TM Photonics Splitter] {elapsed:.2f}s (25 Adam steps) | "
        f"step {s0}: P_top={t_init:.4e}, P_bot={b_init:.4e} -> "
        f"step {s1}: P_top={t_fin:.4e}, P_bot={b_fin:.4e} "
        f"({(t_fin + b_fin) / max(t_init + b_init, 1e-15):.2f}x total power gain)"
    )
    print(
        f"[Autograd vs FD check    ] ad={ad_grad:.8e}, fd={fd_grad:.8e}, rel_err={grad_rel_err:.2e}"
    )
    if grad_rel_err > 1e-6:
        raise AssertionError(f"Gradient mismatch: {grad_rel_err}")


if __name__ == "__main__":
    main()
