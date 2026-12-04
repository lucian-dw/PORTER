"""Off-Diagonal Stiffness Differentiation via porter.torch (EIT & 2D TE-Maxwell).

Demonstrates full 9-point CSR differentiation (``port_solve_csr``) on two
classic 2D inverse problems where parameters enter off-diagonal stiffness terms:

1. Real SPD Variable-Conductivity EIT:
       -div(sigma(x, y) grad u_s) + beta_bdry * u_s = I_s
   Reconstructs a hidden conductivity inclusion from multi-electrode boundary
   voltage measurements and verifies exact autograd vs. central finite differences.

2. Complex Variable-Density / 2D TE-Maxwell Wave Equation (with PML):
       -div(alpha(x, y) grad H_z) - (k0^2 * mu(x, y) + i * gamma_PML) H_z = J
   Jointly differentiates with respect to both complex off-diagonal stiffness
   ``alpha = 1/eps`` and diagonal wavenumber ``mu`` in a single backward pass,
   verified against central finite differences.

Usage:
    python examples/06_offdiag_te_and_eit.py
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
from porter import PortPlan, Solver
from porter.torch import port_solve_csr
from scipy.sparse.linalg import splu


def build_5pt_pattern(n: int) -> sp.csr_matrix:
    """Canonical sorted 5-point CSR sparsity pattern on an n x n grid."""
    d1 = sp.diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr")
    mat = (sp.kron(sp.eye(n, format="csr"), d1) + sp.kron(d1, sp.eye(n, format="csr"))).tocsr()
    mat = mat.astype(np.complex128)
    mat.sort_indices()
    return mat


class DivergenceCSRAssembler:
    """Differentiable GPU assembler for -div(alpha(x,y) grad u) + diag_term * u."""

    def __init__(self, plan: PortPlan, n: int, device: torch.device | str = "cuda"):
        self.n = int(n)
        self.N = int(plan.N)
        self.inv_h2 = float((n - 1) ** 2)
        self.nnz = len(plan.indices)

        rows = np.repeat(np.arange(self.N, dtype=np.int64), np.diff(plan.indptr))
        cols = np.asarray(plan.indices, dtype=np.int64)
        off_mask = rows != cols
        diag_mask = ~off_mask

        self.off_slots = torch.as_tensor(np.flatnonzero(off_mask), device=device, dtype=torch.int64)
        self.off_rows = torch.as_tensor(rows[off_mask], device=device, dtype=torch.int64)
        self.off_cols = torch.as_tensor(cols[off_mask], device=device, dtype=torch.int64)
        self.diag_slots = torch.as_tensor(
            np.flatnonzero(diag_mask), device=device, dtype=torch.int64
        )

    def assemble(
        self, alpha: torch.Tensor, diag_term: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return 1D canonical CSR values matching ``plan.indptr`` / ``plan.indices``."""
        face = 0.5 * (alpha[self.off_rows] + alpha[self.off_cols]) * self.inv_h2
        diag_vals = torch.zeros_like(alpha)
        diag_vals = diag_vals.index_add(0, self.off_rows, face)
        if diag_term is not None:
            diag_vals = diag_vals + diag_term
        out_dtype = diag_vals.dtype
        csr = torch.zeros(self.nnz, device=alpha.device, dtype=out_dtype)
        csr = csr.index_add(0, self.off_slots, (-face).to(out_dtype))
        csr = csr.index_add(0, self.diag_slots, diag_vals)
        return csr


def perimeter_ports(n: int, num_ports: int, inset: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, num_ports, endpoint=False)
    radius = 0.5 * (n - 1) - inset
    cx = 0.5 * (n - 1)
    xy = np.rint(cx + radius * np.c_[np.cos(angles), np.sin(angles)]).astype(np.int64)
    return xy[:, 1] * n + xy[:, 0]


def run_eit_demo() -> None:
    """Demo A: Real SPD variable-conductivity EIT inversion."""
    n = 49
    pattern = build_5pt_pattern(n)
    raw_ports = perimeter_ports(n, num_ports=16, inset=2)
    plan = PortPlan(pattern, n, raw_ports, leaf=12, quantum=8, leaf_layout="short")
    assembler = DivergenceCSRAssembler(plan, n)

    # Weak Robin boundary grounding ensures -div(sigma grad u) + beta*u is strictly SPD.
    grid = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(grid, grid)
    bdry = np.zeros((n, n), dtype=np.float64)
    bdry[0, :] = bdry[-1, :] = bdry[:, 0] = bdry[:, -1] = 2.0
    diag_robin = torch.as_tensor(bdry.ravel(), device="cuda", dtype=torch.float64)

    # Adjacent bipolar current patterns across the 16 perimeter electrodes.
    P = len(plan.ports)
    rhs = torch.zeros((P, P - 1), device="cuda", dtype=torch.float64)
    for s in range(P - 1):
        rhs[s, s] = 1.0
        rhs[s + 1, s] = -1.0

    # Ground-truth smooth conductivity inclusion (sigma = 1.0 background, 2.5 peak).
    r2 = (xx - 0.22) ** 2 + (yy + 0.18) ** 2
    sigma_true = torch.as_tensor(
        (1.0 + 1.5 * np.exp(-r2 / (2.0 * 0.18**2))).ravel(),
        device="cuda",
        dtype=torch.float64,
    )

    t0 = time.perf_counter()
    with Solver(plan) as solver:
        with torch.no_grad():
            u_obs = port_solve_csr(
                solver, assembler.assemble(sigma_true, diag_robin), rhs, capture=True
            ).real.detach()
            u_bg = port_solve_csr(
                solver,
                assembler.assemble(torch.ones_like(sigma_true), diag_robin),
                rhs,
                capture=True,
            ).real.detach()
            misfit_scale = float((u_obs - u_bg).square().sum().item())

        # Reconstruct log-conductivity theta (sigma = exp(theta)) from uniform guess.
        theta = torch.zeros(n * n, device="cuda", dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.05)

        def eit_loss(th: torch.Tensor) -> torch.Tensor:
            sigma = torch.exp(th)
            u_pred = port_solve_csr(
                solver, assembler.assemble(sigma, diag_robin), rhs, capture=True
            ).real
            th_2d = th.view(n, n)
            reg = 1e-4 * (
                (th_2d[1:, :] - th_2d[:-1, :]).square().sum()
                + (th_2d[:, 1:] - th_2d[:, :-1]).square().sum()
            )
            return 0.5 * (u_pred - u_obs).square().sum() / misfit_scale + reg

        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = eit_loss(theta)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        # 1. Verify full-grid off-diagonal gradient against exact splu volume adjoint.
        th_chk = theta.detach().clone().requires_grad_(True)
        eit_loss(th_chk).backward()
        grad_ad = th_chk.grad.detach()

        csr_np = (
            assembler.assemble(torch.exp(theta.detach()), diag_robin)
            .cpu()
            .numpy()
            .astype(np.complex128)
        )
        mat = sp.csr_matrix(
            (csr_np, plan.indices.copy(), plan.indptr.copy()), shape=(plan.N, plan.N)
        )
        lu = splu(mat.tocsc())
        rhs_full = np.zeros((plan.N, P - 1), dtype=np.complex128)
        rhs_full[plan.ports, :] = rhs.cpu().numpy()
        u_full = lu.solve(rhs_full)
        res_p = (u_full[plan.ports].real - u_obs.cpu().numpy()) / misfit_scale
        adj_rhs = np.zeros((plan.N, P - 1), dtype=np.complex128)
        adj_rhs[plan.ports, :] = res_p
        v_full = lu.solve(adj_rhs, trans="H")
        rows = np.repeat(np.arange(plan.N, dtype=np.int64), np.diff(plan.indptr))
        g_csr_ref = torch.as_tensor(
            -np.sum(v_full[rows] * u_full[plan.indices].conj(), axis=1).real,
            device="cuda",
            dtype=torch.float64,
        )
        th_ref = theta.detach().clone().requires_grad_(True)
        th_2d_ref = th_ref.view(n, n)
        reg_ref = 1e-4 * (
            (th_2d_ref[1:, :] - th_2d_ref[:-1, :]).square().sum()
            + (th_2d_ref[:, 1:] - th_2d_ref[:, :-1]).square().sum()
        )
        ((assembler.assemble(torch.exp(th_ref), diag_robin) * g_csr_ref).sum() + reg_ref).backward()
        splu_rel = float((grad_ad - th_ref.grad).norm().item() / th_ref.grad.norm().item())

        # 2. Verify directional derivative along normalized gradient via central FD.
        direction = grad_ad / grad_ad.norm()
        eps_fd = 1e-6
        with torch.no_grad():
            fd = float(
                (eit_loss(theta + eps_fd * direction) - eit_loss(theta - eps_fd * direction)).item()
                / (2.0 * eps_fd)
            )
        ad = float((grad_ad * direction).sum().item())
        fd_rel = abs(ad - fd) / max(abs(fd), 1e-12)

    elapsed = time.perf_counter() - t0
    print(
        f"[Demo A: 2D EIT Off-Diag ] {elapsed:.2f}s (30 Adam steps) | "
        f"loss {losses[0]:.3e} -> {losses[-1]:.3e} ({losses[0] / max(losses[-1], 1e-30):.1f}x drop)"
    )
    print(
        f"[EIT Gradient Checks     ] full-grid vs splu={splu_rel:.2e}, "
        f"grad-dir vs FD={fd_rel:.2e}"
    )
    if splu_rel > 1e-11 or fd_rel > 1e-6 or losses[-1] >= losses[0]:
        raise AssertionError(
            f"EIT check failed: splu_rel={splu_rel}, fd_rel={fd_rel}, "
            f"losses={losses[0]}->{losses[-1]}"
        )


def run_te_maxwell_demo() -> None:
    """Demo B: Complex 2D TE-Maxwell / variable-density acoustics joint differentiation."""
    n = 49
    k0 = 10.0
    pml_width = 7
    pattern = build_5pt_pattern(n)
    raw_ports = perimeter_ports(n, num_ports=16, inset=pml_width + 2)
    plan = PortPlan(pattern, n, raw_ports, leaf=12, quantum=8, leaf_layout="short")
    assembler = DivergenceCSRAssembler(plan, n)

    coord = np.arange(n, dtype=np.float64)
    dist = np.maximum(0.0, np.maximum(pml_width - coord, coord - (n - 1 - pml_width)))
    sigma_1d = 0.45 * (k0**2) * (dist / max(pml_width, 1)) ** 2
    gamma_pml = torch.as_tensor(
        (sigma_1d[:, None] + sigma_1d[None, :]).ravel(),
        device="cuda",
        dtype=torch.float64,
    )

    P = len(plan.ports)
    rhs = torch.eye(P, device="cuda", dtype=torch.complex128)

    grid = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(grid, grid)
    bump = np.exp(-((xx + 0.15) ** 2 + (yy - 0.1) ** 2) / (2.0 * 0.16**2)).ravel()
    alpha_true = torch.as_tensor(1.0 + (0.35 + 0.08j) * bump, device="cuda", dtype=torch.complex128)
    mu_true = torch.as_tensor(1.0 + 0.25 * bump, device="cuda", dtype=torch.float64)

    t0 = time.perf_counter()
    with Solver(plan) as solver:
        with torch.no_grad():
            csr_true = assembler.assemble(alpha_true, -(k0**2) * mu_true - 1j * gamma_pml)
            u_obs = port_solve_csr(solver, csr_true, rhs, capture=True).detach()
            csr_bg = assembler.assemble(
                torch.ones_like(alpha_true), -(k0**2) * torch.ones_like(mu_true) - 1j * gamma_pml
            )
            u_bg = port_solve_csr(solver, csr_bg, rhs, capture=True).detach()
            misfit_scale = float((u_obs - u_bg).abs().square().sum().item())

        # Jointly optimize complex off-diagonal alpha and real diagonal mu inside the ring.
        roi_mask = torch.as_tensor(
            ((xx**2 + yy**2) <= 0.55**2).ravel(), device="cuda", dtype=torch.float64
        )
        d_alpha = torch.zeros(n * n, device="cuda", dtype=torch.complex128, requires_grad=True)
        d_mu = torch.zeros(n * n, device="cuda", dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([d_alpha, d_mu], lr=0.015)

        def wave_loss(da: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
            a = 1.0 + da * roi_mask
            m = 1.0 + dm * roi_mask
            csr = assembler.assemble(a, -(k0**2) * m - 1j * gamma_pml)
            u_pred = port_solve_csr(solver, csr, rhs, capture=True)
            return 0.5 * (u_pred - u_obs).abs().square().sum() / misfit_scale

        losses = []
        for _ in range(25):
            opt.zero_grad()
            loss = wave_loss(d_alpha, d_mu)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        # 1. Verify full-grid complex Wirtinger gradients against exact splu adjoint.
        a_chk = d_alpha.detach().clone().requires_grad_(True)
        m_chk = d_mu.detach().clone().requires_grad_(True)
        wave_loss(a_chk, m_chk).backward()
        ga_ad = a_chk.grad.detach()
        gm_ad = m_chk.grad.detach()

        a_cur = 1.0 + d_alpha.detach() * roi_mask
        m_cur = 1.0 + d_mu.detach() * roi_mask
        csr_np = (
            assembler.assemble(a_cur, -(k0**2) * m_cur - 1j * gamma_pml)
            .cpu()
            .numpy()
            .astype(np.complex128)
        )
        mat = sp.csr_matrix(
            (csr_np, plan.indices.copy(), plan.indptr.copy()), shape=(plan.N, plan.N)
        )
        lu = splu(mat.tocsc())
        rhs_full = np.zeros((plan.N, P), dtype=np.complex128)
        rhs_full[plan.ports, np.arange(P)] = 1.0
        u_full = lu.solve(rhs_full)
        res_p = (u_full[plan.ports] - u_obs.cpu().numpy()) / misfit_scale
        adj_rhs = np.zeros((plan.N, P), dtype=np.complex128)
        adj_rhs[plan.ports, :] = res_p
        v_full = lu.solve(adj_rhs, trans="H")
        rows = np.repeat(np.arange(plan.N, dtype=np.int64), np.diff(plan.indptr))
        g_csr_ref = torch.as_tensor(
            -np.sum(v_full[rows] * u_full[plan.indices].conj(), axis=1),
            device="cuda",
            dtype=torch.complex128,
        )
        a_ref = d_alpha.detach().clone().requires_grad_(True)
        m_ref = d_mu.detach().clone().requires_grad_(True)
        csr_ref = assembler.assemble(
            1.0 + a_ref * roi_mask, -(k0**2) * (1.0 + m_ref * roi_mask) - 1j * gamma_pml
        )
        torch.real((g_csr_ref.conj() * csr_ref).sum()).backward()
        splu_rel_a = float((ga_ad - a_ref.grad).norm().item() / a_ref.grad.norm().item())
        splu_rel_m = float((gm_ad - m_ref.grad).norm().item() / m_ref.grad.norm().item())

        # 2. Verify Wirtinger directional derivatives along normalized gradients via FD.
        v_re = ga_ad.real / ga_ad.real.norm()
        v_im = ga_ad.imag / ga_ad.imag.norm()
        v_mu = gm_ad / gm_ad.norm()
        eps_fd = 1e-6
        ad_re_a = float((ga_ad.real * v_re).sum().item())
        ad_im_a = float((ga_ad.imag * v_im).sum().item())
        ad_mu = float((gm_ad * v_mu).sum().item())

        with torch.no_grad():
            fd_re_a = float(
                (
                    wave_loss(d_alpha + eps_fd * v_re, d_mu)
                    - wave_loss(d_alpha - eps_fd * v_re, d_mu)
                ).item()
                / (2.0 * eps_fd)
            )
            fd_im_a = float(
                (
                    wave_loss(d_alpha + 1j * eps_fd * v_im, d_mu)
                    - wave_loss(d_alpha - 1j * eps_fd * v_im, d_mu)
                ).item()
                / (2.0 * eps_fd)
            )
            fd_mu = float(
                (
                    wave_loss(d_alpha, d_mu + eps_fd * v_mu)
                    - wave_loss(d_alpha, d_mu - eps_fd * v_mu)
                ).item()
                / (2.0 * eps_fd)
            )

        rel_re_a = abs(ad_re_a - fd_re_a) / max(abs(fd_re_a), 1e-12)
        rel_im_a = abs(ad_im_a - fd_im_a) / max(abs(fd_im_a), 1e-12)
        rel_mu = abs(ad_mu - fd_mu) / max(abs(fd_mu), 1e-12)

    elapsed = time.perf_counter() - t0
    print(
        f"[Demo B: 2D TE-Maxwell   ] {elapsed:.2f}s (25 Adam steps) | "
        f"loss {losses[0]:.3e} -> {losses[-1]:.3e} ({losses[0] / max(losses[-1], 1e-30):.1f}x drop)"
    )
    print(
        f"[TE Gradient Checks      ] vs splu: alpha={splu_rel_a:.2e}, mu={splu_rel_m:.2e} | "
        f"vs FD: Re(alpha)={rel_re_a:.2e}, Im(alpha)={rel_im_a:.2e}, mu={rel_mu:.2e}"
    )
    if (
        max(splu_rel_a, splu_rel_m) > 1e-11
        or max(rel_re_a, rel_im_a, rel_mu) > 1e-6
        or losses[-1] >= losses[0]
    ):
        raise AssertionError(
            f"TE-Maxwell check failed: splu=({splu_rel_a}, {splu_rel_m}), "
            f"fd=({rel_re_a}, {rel_im_a}, {rel_mu}), losses={losses[0]}->{losses[-1]}"
        )


def main() -> None:
    run_eit_demo()
    run_te_maxwell_demo()


if __name__ == "__main__":
    main()
