"""2D Mesoscopic Quantum Transport (NEGF / Landauer-Buttiker) with PORTER.

Models a 2D tight-binding Hall bar in a perpendicular magnetic field (Peierls
phase exp(+/- i*phi*y) -> complex non-Hermitian 5-point matrix) coupled to
left and right wide-band leads via self-energies Sigma_L = Sigma_R = -i * eta * I:

    A(E, V) = (E + i*0^+) I - H_0 - Sigma_L - Sigma_R - diag(V)

PORTER computes the retarded electrode Green's matrix G^R_{PP} = (A^{-1})_{PP}
directly without materializing interior Green's functions, yielding the
Landauer-Buttiker transmission T(E) = 4 * eta^2 * ||G^R_{RL}||_F^2 and its
exact gate-voltage sensitivity dT/dV_i across all n^2 lattice sites via one
porter.torch.port_response backward pass.

Usage:
    python examples/05_quantum_negf.py
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
from porter import PortPlan, Solver
from porter.torch import DiagonalCSRMap, port_response


def build_tight_binding_negf(n: int, energy: float, flux_phi: float, lead_eta: float):
    """Complex non-Hermitian NEGF operator A = E*I - H_0(phi) - Sigma_L - Sigma_R."""
    N = n * n
    rows, cols, vals = [], [], []
    # Explicit diagonal entries for all sites (energy + lead self-energies on left/right edges).
    left_ports = np.array([y * n + 0 for y in range(6, n - 6)], dtype=np.int64)
    right_ports = np.array([y * n + (n - 1) for y in range(6, n - 6)], dtype=np.int64)
    self_energy = np.zeros(N, dtype=np.complex128)
    self_energy[left_ports] = -1j * lead_eta
    self_energy[right_ports] = -1j * lead_eta

    for idx in range(N):
        rows.append(idx)
        cols.append(idx)
        vals.append(complex(energy, 1e-6) - self_energy[idx])

    # Nearest-neighbor hopping H_0 = -t * sum c_i^dag c_j (t = 1) with Landau-gauge
    # Peierls phase along x; since A = E*I - H_0 - Sigma, off-diagonals carry +t (+phase / +1).
    for y in range(n):
        phase = np.exp(1j * flux_phi * y)
        for x in range(n):
            u = y * n + x
            if x + 1 < n:
                v = u + 1
                rows.extend([u, v])
                cols.extend([v, u])
                vals.extend([phase, np.conj(phase)])
            if y + 1 < n:
                v = u + n
                rows.extend([u, v])
                cols.extend([v, u])
                vals.extend([1.0 + 0.0j, 1.0 + 0.0j])

    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=np.complex128)
    A.sum_duplicates()
    A.sort_indices()
    return A, left_ports, right_ports


def main() -> None:
    n = 49
    energy = 0.8
    flux_phi = 0.12
    lead_eta = 0.75

    A0, left_nodes, right_nodes = build_tight_binding_negf(n, energy, flux_phi, lead_eta)
    ports = np.concatenate([left_nodes, right_nodes])
    plan = PortPlan(A0, n, ports, leaf=12, quantum=8, leaf_layout="short")
    diag_map = DiagonalCSRMap(plan)
    base_values = torch.as_tensor(A0.data, device="cuda", dtype=torch.complex128)

    left_idx = [plan.port_map[int(p)] for p in left_nodes]
    right_idx = [plan.port_map[int(p)] for p in right_nodes]

    # Smooth barrier gate potential V(x, y) across the center of the channel.
    yy, xx = np.mgrid[0:n, 0:n]
    V_init = (0.4 * np.exp(-((xx - n / 2.0) ** 2) / 16.0)).ravel()
    V = torch.tensor(V_init, device="cuda", dtype=torch.float64, requires_grad=True)

    t0 = time.perf_counter()
    with Solver(plan) as solver:

        def transmission(pot: torch.Tensor) -> torch.Tensor:
            # A(V) = A0 - diag(V) -> diag_delta = -V.
            G_ret = port_response(solver, diag_map, base_values, -pot)
            G_rl = G_ret[right_idx][:, left_idx]
            return 4.0 * (lead_eta**2) * G_rl.abs().square().sum()

        T_val = transmission(V)
        T_val.backward()
        sens = V.grad.detach().clone()

        # Verify gate-voltage sensitivity dT/dV_i against central finite difference.
        probe = (n // 2) * n + (n // 2)
        eps_fd = 1e-6
        with torch.no_grad():
            Vp = V.detach().clone()
            Vp[probe] += eps_fd
            Tp = transmission(Vp)
            Vm = V.detach().clone()
            Vm[probe] -= eps_fd
            Tm = transmission(Vm)
            fd_val = float((Tp - Tm).item() / (2.0 * eps_fd))
        ad_val = float(sens[probe].item())
        rel_err = abs(ad_val - fd_val) / max(abs(fd_val), 1e-12)

    elapsed = time.perf_counter() - t0
    print(
        f"[2D Quantum NEGF] {n}x{n} lattice ({len(left_idx)}+{len(right_idx)} lead ports) | "
        f"{elapsed:.3f}s | T(E={energy})={T_val.item():.6f} | "
        f"max |dT/dV|={sens.abs().max().item():.4e}"
    )
    print(f"[Sensitivity FD ] ad={ad_val:.8e}, fd={fd_val:.8e}, rel_err={rel_err:.2e}")
    if rel_err > 1e-6:
        raise AssertionError(f"NEGF sensitivity mismatch: {rel_err}")


if __name__ == "__main__":
    main()
