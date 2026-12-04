"""Oracle verification against SciPy sparse LU on a 33x33 nonsymmetric complex stencil.

Checks port Green's matrix G, diagonal VJP (reverse), and diagonal Born JVP
(tangent) on both safe CUDA Graph replay (risk_threshold=1000) and forced exact
low-rank risk propagation (risk_threshold=0).

Usage:
    python examples/02_verify_oracle.py [--library build/libporter.so]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from porter import PortPlan, SolverSession, __version__
from scipy.sparse.linalg import splu


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def build_nonsymmetric_stencil(n: int) -> sp.csr_matrix:
    line = sp.diags(
        [np.full(n - 1, -1.0 + 0.03j), np.full(n, 4.8 + 0.2j), np.full(n - 1, -0.85 + 0.02j)],
        [-1, 0, 1],
        format="csr",
    )
    vertical = sp.diags([np.full(n - 1, -0.9), np.full(n - 1, -1.05)], [-1, 1], format="csr")
    mat = (sp.kron(sp.eye(n), line) + sp.kron(vertical, sp.eye(n))).tocsr()
    mat.sort_indices()
    return mat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    n, rank = 33, 3
    rng = np.random.default_rng(42)
    base = build_nonsymmetric_stencil(n)
    angles = np.arange(8) * (2.0 * np.pi / 8.0)
    xy = np.rint((n - 1) / 2.0 + 0.35 * n * np.c_[np.cos(angles), np.sin(angles)]).astype(int)
    raw_ports = xy[:, 1] * n + xy[:, 0]

    plan = PortPlan(base, n, raw_ports, leaf=8, quantum=4, leaf_layout="short")
    ports = plan.ports  # Sorted ascending grid indices used by Solver.
    rhs = np.zeros((n * n, len(ports)), dtype=np.complex128)
    rhs[ports, np.arange(len(ports))] = 1.0

    left_np = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal((len(ports), rank))
    right_np = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal(
        (len(ports), rank)
    )
    direction_np = rng.standard_normal(n * n) + 0.2j * rng.standard_normal(n * n)

    def to_gpu(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr), device="cuda", dtype=torch.complex128)

    left_g, right_g, dir_g = map(to_gpu, (left_np, right_np, direction_np))
    modes = []
    for label, threshold in (("safe_graph", 1000.0), ("forced_risky_exact", 0.0)):
        rows = []
        with SolverSession(plan, rank, library=args.library, risk_threshold=threshold) as session:
            for state in range(2):
                current = base + sp.diags(state * 0.025 * rng.standard_normal(n * n), format="csr")
                current.sort_indices()
                lu = splu(current.tocsc())
                u, v = lu.solve(rhs), lu.solve(rhs, trans="H")
                g_ref = u[ports]
                s_ref = np.linalg.inv(g_ref)
                f_ref, e_ref = u @ s_ref, v @ s_ref.conj().T
                seed = -left_np @ right_np.conj().T
                grad_ref = np.sum((e_ref @ seed) * f_ref.conj(), axis=1)
                born_ref = -lu.solve(direction_np[:, None] * u)[ports]

                G, grad, dS = session.evaluate(to_gpu(current.data), left_g, right_g, dir_g)
                errors = dict(
                    G=relative_error(G.cpu().numpy(), g_ref),
                    VJP=relative_error(grad.cpu().numpy(), grad_ref),
                    Born=relative_error((-(G @ dS @ G)).cpu().numpy(), born_ref),
                )
                if max(errors.values()) > 1e-12:
                    raise AssertionError(f"{label} state {state} failed: {errors}")
                rows.append(
                    dict(
                        state=state,
                        errors=errors,
                        risk_nodes=session.solver.gpu_risk_count,
                        risk_mask_sum=int(session.solver.risk_mask().sum()),
                    )
                )
            modes.append(
                dict(
                    mode=label,
                    risk_threshold=threshold,
                    graph_replays=session.workspace.replays,
                    eager_calls=session.workspace.eager_calls,
                    states=rows,
                )
            )

    receipt = dict(
        porter=__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
        grid=n,
        ports=len(ports),
        modes=modes,
        status="PASS",
    )
    text = json.dumps(receipt, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
