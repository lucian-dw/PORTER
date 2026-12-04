"""2D Helmholtz Inverse Scattering (FWI) with Zero-Refactorization Gauss-Newton-CG.

Demonstrates two classic scientific-computing workflows on a synthetic circular
sensor array (no external dataset required):
  1. Matrix-free Gauss-Newton-CG: factorizes A(q) ONCE per outer iteration, then
     applies arbitrary many Hessian-vector products (J^H J + lambda I) v by
     reusing PORTER's resident (X, Y) transfer tapes via tangent() + reverse()
     with ZERO additional matrix factorizations.
  2. SciPy L-BFGS-B: standard quasi-Newton wrapper driven by exact diagonal VJP.

Usage:
    python examples/03_helmholtz_fwi_gn.py
"""

from __future__ import annotations

import time

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
import torch
from porter import DerivativeWorkspace, PortPlan, Solver
from porter.torch import DiagonalCSRMap
from scipy.sparse.linalg import LinearOperator, cg


def build_helmholtz_background(
    n: int, k0: float, pml_width: int = 8
) -> tuple[sp.csr_matrix, float]:
    """Dimensionless 5-point 2D Helmholtz operator h^2 * (-Delta_h - k0^2 - i*gamma_PML)."""
    h = 1.0 / (n - 1)
    h2 = h * h
    coord = np.arange(n, dtype=np.float64)
    dist = np.maximum(0.0, np.maximum(pml_width - coord, coord - (n - 1 - pml_width)))
    sigma_1d = 0.35 * (k0**2) * (dist / max(pml_width, 1)) ** 2
    gamma = (sigma_1d[:, None] + sigma_1d[None, :]).ravel()

    d1 = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr")
    lap = sp.kron(sp.eye(n, format="csr"), d1, format="csr") + sp.kron(
        d1, sp.eye(n, format="csr"), format="csr"
    )
    diag_term = sp.diags(-(k0**2) * h2 - 1j * gamma * h2, format="csr")
    mat = (lap + diag_term).tocsr().astype(np.complex128)
    mat.sort_indices()
    return mat, h2


def make_ring_ports_and_anomaly(n: int, num_ports: int = 32):
    angles = np.linspace(0.0, 2.0 * np.pi, num_ports, endpoint=False)
    cx = (n - 1) / 2.0
    radius = 0.34 * n
    xy = np.rint(cx + radius * np.c_[np.cos(angles), np.sin(angles)]).astype(int)
    ports = xy[:, 1] * n + xy[:, 0]

    yy, xx = np.mgrid[0:n, 0:n]
    r2 = ((xx - cx) / n) ** 2 + ((yy - cx) / n) ** 2
    roi = (r2 <= 0.24**2).ravel()
    # Two smooth Gaussian scatterers inside the sensor ring.
    q_true = (
        18.0
        * np.exp(-(((xx - (cx - 0.08 * n)) ** 2 + (yy - (cx + 0.05 * n)) ** 2) / (0.06 * n) ** 2))
        - 12.0
        * np.exp(-(((xx - (cx + 0.09 * n)) ** 2 + (yy - (cx - 0.06 * n)) ** 2) / (0.05 * n) ** 2))
    ).ravel() * roi
    return ports, roi, q_true


def main() -> None:
    n = 65
    k0 = 14.0
    lam = 1e-6

    A0, h2 = build_helmholtz_background(n, k0)
    raw_ports, roi, q_true = make_ring_ports_and_anomaly(n, num_ports=32)
    plan = PortPlan(A0, n, raw_ports, leaf=12, quantum=8, leaf_layout="short")
    diag_map = DiagonalCSRMap(plan)
    roi_idx = np.flatnonzero(roi)

    base_values = torch.as_tensor(A0.data, device="cuda", dtype=torch.complex128)
    q_true_gpu = torch.as_tensor(q_true, device="cuda", dtype=torch.float64)

    with Solver(plan) as solver, DerivativeWorkspace(solver, rank=len(plan.ports)) as ws:
        # Background & synthetic noiseless observations: A(q) = A0 - diag(h^2 * q).
        solver.factor(base_values)
        G_bg = solver.G.clone()
        solver.factor(diag_map.apply(base_values, -h2 * q_true_gpu))
        G_obs = solver.G.clone()
        # Normalize data misfit so the initial scattered misfit is 0.5.
        data_scale = 1.0 / float((G_bg - G_obs).abs().square().sum().item())

        # ------------------------------------------------------------------
        # 1. Zero-refactorization Gauss-Newton-CG (5 outer steps, 12 CG iters)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        q_gn = np.zeros(n * n, dtype=np.float64)
        total_factors = 0
        total_hvps = 0
        gn_losses = []
        for _outer in range(5):
            q_gpu = torch.as_tensor(q_gn, device="cuda", dtype=torch.float64)
            solver.factor(diag_map.apply(base_values, -h2 * q_gpu))
            total_factors += 1
            G = solver.G.clone()
            res = G - G_obs
            misfit = 0.5 * data_scale * float(res.abs().square().sum().item())
            gn_losses.append(misfit)

            # Exact gradient via one reverse() call: dA = -diag(h^2 * dq).
            left = (G.mH @ (data_scale * res)).contiguous()
            grad_full = -h2 * ws.reverse(left, G, clone=True).real.cpu().numpy()
            g_roi = grad_full[roi_idx] + lam * q_gn[roi_idx]

            def hvp(v_roi: np.ndarray) -> np.ndarray:
                nonlocal total_hvps
                total_hvps += 1
                v_full = np.zeros(n * n, dtype=np.float64)
                v_full[roi_idx] = v_roi
                d_gpu = torch.as_tensor(-h2 * v_full, device="cuda", dtype=torch.complex128)
                dS = ws.tangent(d_gpu, clone=True)
                Jv = -(G @ dS @ G)
                JtJv = (
                    -h2
                    * ws.reverse((G.mH @ (data_scale * Jv)).contiguous(), G, clone=True)
                    .real.cpu()
                    .numpy()
                )
                return JtJv[roi_idx] + lam * v_roi

            H_op = LinearOperator((len(roi_idx), len(roi_idx)), matvec=hvp, dtype=np.float64)
            step_roi, _ = cg(H_op, -g_roi, rtol=1e-2, maxiter=12)
            q_gn[roi_idx] += step_roi

        solver.factor(
            diag_map.apply(
                base_values, -h2 * torch.as_tensor(q_gn, device="cuda", dtype=torch.float64)
            )
        )
        final_gn_misfit = 0.5 * data_scale * float((solver.G - G_obs).abs().square().sum().item())
        gn_rel_err = float(np.linalg.norm(q_gn - q_true) / np.linalg.norm(q_true))
        gn_sec = time.perf_counter() - t0
        print(
            f"[Gauss-Newton-CG] {gn_sec:.2f}s | factors={total_factors}, "
            f"zero-refactor HvPs={total_hvps} | "
            f"data misfit {gn_losses[0]:.3e} -> {final_gn_misfit:.3e} | "
            f"anomaly rel_err={gn_rel_err:.3f}"
        )

        # ------------------------------------------------------------------
        # 2. SciPy L-BFGS-B (exact diagonal VJP, 20 iterations)
        # ------------------------------------------------------------------
        t1 = time.perf_counter()

        def obj_and_grad(x_roi: np.ndarray) -> tuple[float, np.ndarray]:
            q_full = np.zeros(n * n, dtype=np.float64)
            q_full[roi_idx] = x_roi
            solver.factor(
                diag_map.apply(
                    base_values, -h2 * torch.as_tensor(q_full, device="cuda", dtype=torch.float64)
                )
            )
            G = solver.G
            res = G - G_obs
            val = 0.5 * data_scale * float(res.abs().square().sum().item()) + 0.5 * lam * float(
                np.dot(x_roi, x_roi)
            )
            grad_full = (
                -h2
                * ws.reverse((G.mH @ (data_scale * res)).contiguous(), G.contiguous(), clone=True)
                .real.cpu()
                .numpy()
            )
            return val, grad_full[roi_idx] + lam * x_roi

        res_opt = opt.minimize(
            obj_and_grad,
            np.zeros(len(roi_idx), dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=20),
        )
        q_lbfgs = np.zeros(n * n, dtype=np.float64)
        q_lbfgs[roi_idx] = res_opt.x
        lbfgs_rel_err = float(np.linalg.norm(q_lbfgs - q_true) / np.linalg.norm(q_true))
        lbfgs_sec = time.perf_counter() - t1
        print(
            f"[SciPy L-BFGS-B ] {lbfgs_sec:.2f}s | nit={res_opt.nit}, nfev={res_opt.nfev} | "
            f"loss {gn_losses[0]:.3e} -> {res_opt.fun:.3e} | anomaly rel_err={lbfgs_rel_err:.3f}"
        )
        if final_gn_misfit > 1e-2 or res_opt.fun > 5e-2:
            raise AssertionError(
                f"Expected strong misfit reduction, got GN={final_gn_misfit}, L-BFGS={res_opt.fun}"
            )


if __name__ == "__main__":
    main()
