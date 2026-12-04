"""GPU numerical regression tests: SciPy LU parity, risk paths, graph lifecycles, and caches."""

from __future__ import annotations

import ctypes as C
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

from porter import (  # noqa: E402
    DerivativeWorkspace,
    PortPlan,
    Solver,
    SolverSession,
    native_solver,
    plan_summary,
)


def make_nonsymmetric_stencil(n: int, diag_shift: complex = 0.0) -> sp.csr_matrix:
    line = sp.diags(
        [
            np.full(n - 1, -1.0 + 0.03j),
            np.full(n, 4.6 + 0.15j + diag_shift),
            np.full(n - 1, -0.88 + 0.02j),
        ],
        [-1, 0, 1],
        format="csr",
    )
    vertical = sp.diags([np.full(n - 1, -0.92), np.full(n - 1, -1.04)], [-1, 1], format="csr")
    mat = (sp.kron(sp.eye(n), line) + sp.kron(vertical, sp.eye(n))).tocsr()
    mat.sort_indices()
    return mat


def oracle_reference(
    mat: sp.csr_matrix,
    ports: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    direction: np.ndarray,
):
    n2 = mat.shape[0]
    rhs = np.zeros((n2, len(ports)), dtype=np.complex128)
    rhs[ports, np.arange(len(ports))] = 1.0
    lu = splu(mat.tocsc())
    u, v = lu.solve(rhs), lu.solve(rhs, trans="H")
    g = u[ports]
    s = np.linalg.inv(g)
    f, e = u @ s, v @ s.conj().T
    seed = -left @ right.conj().T
    grad = np.sum((e @ seed) * f.conj(), axis=1)
    born = -lu.solve(direction[:, None] * u)[ports]
    return g, grad, born


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def to_gpu(x: np.ndarray):
    return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=torch.complex128)


@pytest.mark.parametrize(
    "mode,threshold", [("safe", 1000.0), ("all_risky", 0.0), ("mixed_risky", 1.0)]
)
def test_safe_mixed_and_all_risky_paths_match_splu(mode, threshold):
    n, rank = 33, 3
    rng = np.random.default_rng(7)
    mat = make_nonsymmetric_stencil(n)
    if mode == "mixed_risky":
        # Shift diagonal in one interior quadrant into the resonant Helmholtz band so
        # that subtree exceeds threshold while the rest of the tree remains safe.
        shift = np.zeros((n, n), dtype=np.complex128)
        shift[2:14, 2:14] = -3.7
        mat = (mat + sp.diags(shift.ravel(), format="csr")).tocsr()
        mat.sort_indices()
    # Odd prime port count (11 ports) also verifies non-power-of-two handling.
    angles = np.linspace(0.0, 2.0 * np.pi, 11, endpoint=False)
    xy = np.rint((n - 1) / 2.0 + 0.36 * n * np.c_[np.cos(angles), np.sin(angles)]).astype(int)
    plan = PortPlan(mat, n, xy[:, 1] * n + xy[:, 0], leaf=8, quantum=4, leaf_layout="short")
    ports = plan.ports

    left = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal((len(ports), rank))
    right = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal((len(ports), rank))
    direction = rng.standard_normal(n * n) + 0.25j * rng.standard_normal(n * n)
    g_ref, grad_ref, born_ref = oracle_reference(mat, ports, left, right, direction)

    val_g, l_g, r_g, d_g = map(to_gpu, (mat.data, left, right, direction))

    with Solver(plan, risk_threshold=threshold) as solver, DerivativeWorkspace(solver, rank) as ws:
        solver.factor(val_g, capture=True)
        mask = solver.risk_mask()
        assert mask.shape == (len(plan.nodes),)
        assert mask.dtype == bool
        if mode == "safe":
            assert solver.gpu_risk_count == 0
            assert not mask.any()
        elif mode == "all_risky":
            assert solver.gpu_risk_count == len(plan.nodes)
            assert mask.all()
        else:
            assert 0 < solver.gpu_risk_count < len(plan.nodes)
            assert 0 < int(mask.sum()) < len(plan.nodes)

        # Verify independent reverse(), independent tangent(), and joint evaluate().
        grad_only = ws.reverse(l_g, r_g, clone=True)
        dS_only = ws.tangent(d_g, clone=True)
        grad_j, dS_j = ws.evaluate(l_g, r_g, d_g, clone=True)

        assert rel_err(solver.G.cpu().numpy(), g_ref) < 1e-13
        assert rel_err(grad_only.cpu().numpy(), grad_ref) < 1e-13
        assert rel_err(grad_j.cpu().numpy(), grad_ref) < 1e-13
        assert rel_err((-(solver.G @ dS_only @ solver.G)).cpu().numpy(), born_ref) < 1e-13
        assert rel_err((-(solver.G @ dS_j @ solver.G)).cpu().numpy(), born_ref) < 1e-13


def test_capture_toggle_true_false_true_and_workspace_lifetime():
    """Regression for P0-1 and P0-2: mixed capture=True/False transitions must never
    mutate caller inputs, read freed graph memory, or replay stale (X, Y) pointers.
    """
    n, rank = 25, 2
    rng = np.random.default_rng(19)
    mats = [
        make_nonsymmetric_stencil(n, diag_shift=0.0),
        make_nonsymmetric_stencil(n, diag_shift=0.75 + 0.2j),
        make_nonsymmetric_stencil(n, diag_shift=-0.45 + 0.35j),
    ]
    ports = [26, 48, 300, 576, 598]
    plan = PortPlan(mats[0], n, ports, leaf=8, quantum=4, leaf_layout="short")
    left = rng.standard_normal((len(plan.ports), rank)) + 1j * rng.standard_normal(
        (len(plan.ports), rank)
    )
    right = rng.standard_normal((len(plan.ports), rank)) + 1j * rng.standard_normal(
        (len(plan.ports), rank)
    )
    direction = rng.standard_normal(n * n) + 0.1j * rng.standard_normal(n * n)

    refs = [oracle_reference(m, plan.ports, left, right, direction) for m in mats]
    vals_g = [to_gpu(m.data) for m in mats]
    v2_snapshot = vals_g[1].clone()
    l_g, r_g, d_g = map(to_gpu, (left, right, direction))

    # Exercise capture transitions: True -> False -> False -> True -> False -> True
    schedule = [(0, True), (1, False), (2, False), (2, True), (1, False), (0, True)]
    with SolverSession(plan, rank) as session:
        for idx, use_capture in schedule:
            G, grad, dS = session.evaluate(
                vals_g[idx], l_g, r_g, d_g, clone=True, capture=use_capture
            )
            g_ref, grad_ref, born_ref = refs[idx]
            born = -(G @ dS @ G)
            assert rel_err(G.cpu().numpy(), g_ref) < 1e-13
            assert rel_err(grad.cpu().numpy(), grad_ref) < 1e-13
            assert rel_err(born.cpu().numpy(), born_ref) < 1e-13

        # Caller's read-only input passed to capture=False must remain bit-unchanged.
        assert torch.equal(vals_g[1], v2_snapshot)


def test_natural_layout_and_aten_block_thomas_fallback():
    """Cover leaf_layout='natural' and wide leaves (block=32 > kMaxFusedLeafBlock=16)."""
    n, rank = 17, 2
    rng = np.random.default_rng(29)
    mat = make_nonsymmetric_stencil(n)
    ports = [0, 16, 144, 272, 288]
    # leaf=17 produces a single root leaf of width 17 -> block=32 -> ATen block-Thomas fallback.
    plan = PortPlan(mat, n, ports, leaf=17, quantum=4, leaf_layout="natural")
    left = rng.standard_normal((len(plan.ports), rank)) + 1j * rng.standard_normal(
        (len(plan.ports), rank)
    )
    right = rng.standard_normal((len(plan.ports), rank)) + 1j * rng.standard_normal(
        (len(plan.ports), rank)
    )
    direction = rng.standard_normal(n * n)
    g_ref, grad_ref, born_ref = oracle_reference(mat, plan.ports, left, right, direction)

    val_g, l_g, r_g, d_g = map(to_gpu, (mat.data, left, right, direction))
    with Solver(plan) as solver:
        solver.factor(val_g, capture=False)
        grad = solver.reverse(l_g, r_g)
        dS = solver.tangent(d_g)
        assert rel_err(solver.G.cpu().numpy(), g_ref) < 1e-13
        assert rel_err(grad.cpu().numpy(), grad_ref) < 1e-13
        assert rel_err((-(solver.G @ dS @ solver.G)).cpu().numpy(), born_ref) < 1e-13


def test_singular_and_nan_inputs_fail_checks_and_block_derivatives():
    n = 9
    mat = make_nonsymmetric_stencil(n)
    ports = [0, 8, 72, 80]
    plan = PortPlan(mat, n, ports, leaf=4, quantum=4)
    l_g = torch.ones((len(plan.ports), 1), device="cuda", dtype=torch.complex128)
    r_g = torch.ones_like(l_g)
    d_g = torch.ones(plan.N, device="cuda", dtype=torch.complex128)

    with Solver(plan) as solver:
        # 1. Singular matrix (all-zero CSR values) triggers pivot failure.
        zeros = torch.zeros(len(plan.indices), device="cuda", dtype=torch.complex128)
        with pytest.raises(RuntimeError, match="pivot_fail=1"):
            solver.factor(zeros, capture=False)
        with pytest.raises(RuntimeError, match="factor"):
            solver.reverse(l_g, r_g)
        with pytest.raises(RuntimeError, match="factor"):
            solver.tangent(d_g)

        # 2. NaN in an eliminated-to-port coupling (A_ec) keeps local A_ee pivots
        #    valid while making transfer scores NaN -> triggers nonfinite_fail=1.
        nan_vals = to_gpu(mat.data)
        row1_start, row1_end = int(mat.indptr[1]), int(mat.indptr[2])
        ec_slot = row1_start + int(np.searchsorted(mat.indices[row1_start:row1_end], 0))
        nan_vals[ec_slot] = complex(float("nan"), 0.0)
        with pytest.raises(RuntimeError, match="nonfinite_fail=1"):
            solver.factor(nan_vals, capture=False)


def test_c_abi_rejects_nonsquare_and_incomplete_symbolic_export():
    mat = make_nonsymmetric_stencil(9)
    plan = PortPlan(mat, 9, [0, 8, 72, 80], leaf=4)
    with Solver(plan) as solver:
        lib = solver.lib
        # Non-square num_unknowns must fail immediately in porter_create().
        bad = lib.porter_create(15, 2, 1, 1)
        assert not bad
        assert "perfect square" in lib.porter_error().decode()

        # Exporting an unconfigured handle must fail structural validation cleanly.
        raw = lib.porter_create(16, 2, 1, 1)
        assert raw
        try:
            size = C.c_int64(0)
            rc = lib.porter_symbolic_export(raw, None, 0, C.byref(size))
            assert rc != 0
            assert "missing required" in lib.porter_error().decode()
        finally:
            lib.porter_destroy(raw)


def test_native_cache_roundtrip_and_plan_summary(tmp_path):
    n, rank = 25, 2
    mat = make_nonsymmetric_stencil(n)
    ports = [26, 48, 300, 576, 598, 26]  # deliberate duplicate to verify consistent warning
    val_g = to_gpu(mat.data)

    # First call: cache miss -> build + export + atomic publish (warns once).
    with warnings.catch_warnings(record=True) as miss_warn:
        warnings.simplefilter("always")
        s1, p1, r1 = native_solver(mat, n, ports, tmp_path, leaf=8, quantum=4)
    assert len(miss_warn) == 1
    try:
        assert r1["cache_hit"] is False
        sum1 = plan_summary(p1)
        s1.factor(val_g)
        G1 = s1.G.clone()
    finally:
        s1.close()

    # Second call: cache hit -> memmap import + consistent duplicate-port warning + bit parity.
    with warnings.catch_warnings(record=True) as hit_warn:
        warnings.simplefilter("always")
        s2, p2, r2 = native_solver(mat, n, ports, tmp_path, leaf=8, quantum=4)
    assert len(hit_warn) == 1
    try:
        assert r2["cache_hit"] is True
        assert p2._payload is None  # memmap released immediately after sync
        sum2 = plan_summary(p2)
        assert sum1 == sum2
        s2.factor(val_g)
        G2 = s2.G.clone()
        assert torch.equal(G1, G2)

        l_g = torch.randn((len(p2.ports), rank), device="cuda", dtype=torch.complex128)
        r_g = torch.randn((len(p2.ports), rank), device="cuda", dtype=torch.complex128)
        g_out = s2.reverse(l_g, r_g)
        assert g_out.shape == (n * n,)
        assert torch.isfinite(g_out.real).all() and torch.isfinite(g_out.imag).all()
    finally:
        s2.close()


def make_nonsymmetric_9pt_stencil(n: int) -> sp.csr_matrix:
    """True 9-point non-symmetric, non-Hermitian complex stencil (all 8 neighbors)."""
    eye = sp.eye(n, format="csr")
    dx_m = sp.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    dx_p = sp.diags([np.ones(n - 1)], [1], shape=(n, n), format="csr")
    mat = (
        (5.4 + 0.18j) * sp.kron(eye, eye)
        + (-0.95 + 0.04j) * sp.kron(eye, dx_m)
        + (-0.87 - 0.03j) * sp.kron(eye, dx_p)
        + (-0.91 + 0.02j) * sp.kron(dx_m, eye)
        + (-1.03 - 0.01j) * sp.kron(dx_p, eye)
        + (-0.19 + 0.05j) * sp.kron(dx_m, dx_m)
        + (-0.14 - 0.04j) * sp.kron(dx_m, dx_p)
        + (-0.21 + 0.03j) * sp.kron(dx_p, dx_m)
        + (-0.16 - 0.02j) * sp.kron(dx_p, dx_p)
    ).tocsr()
    mat.sort_indices()
    return mat


def oracle_csr_reference(
    mat: sp.csr_matrix,
    ports: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    direction_csr: np.ndarray,
):
    n2 = mat.shape[0]
    rhs = np.zeros((n2, len(ports)), dtype=np.complex128)
    rhs[ports, np.arange(len(ports))] = 1.0
    lu = splu(mat.tocsc())
    u, v = lu.solve(rhs), lu.solve(rhs, trans="H")
    g = u[ports]
    s = np.linalg.inv(g)
    f, e = u @ s, v @ s.conj().T
    seed = -left @ right.conj().T
    eb = e @ seed
    rows = np.repeat(np.arange(n2, dtype=np.int64), np.diff(mat.indptr))
    cols = mat.indices
    grad_csr = np.sum(eb[rows] * f[cols].conj(), axis=1)
    dmat = sp.csr_matrix((direction_csr, mat.indices.copy(), mat.indptr.copy()), shape=mat.shape)
    born_csr = -lu.solve(dmat @ u)[ports]
    return g, grad_csr, born_csr


@pytest.mark.parametrize(
    "mode,threshold", [("safe", 1000.0), ("mixed_risky", 1.0), ("all_risky", 0.0)]
)
def test_full_csr_offdiag_vjp_and_jvp_match_splu(mode, threshold):
    """Verify full 9-point off-diagonal reverse_csr & tangent_csr against splu."""
    n, rank = 25, 3
    rng = np.random.default_rng(42)
    mat = make_nonsymmetric_9pt_stencil(n)
    if mode == "mixed_risky":
        shift = np.zeros((n, n), dtype=np.complex128)
        shift[2:11, 2:11] = -4.2
        mat = (mat + sp.diags(shift.ravel(), format="csr")).tocsr()
        mat.sort_indices()

    # Include adjacent orthogonal & diagonal port pairs so A_PP has off-diagonal entries,
    # alongside interior ring ports (odd prime total = 11 ports).
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    xy = np.rint((n - 1) / 2.0 + 0.34 * n * np.c_[np.cos(angles), np.sin(angles)]).astype(int)
    ring_ports = (xy[:, 1] * n + xy[:, 0]).tolist()
    adjacent_ports = [3 * n + 3, 3 * n + 4, 4 * n + 4]  # orthogonal + diagonal neighbors
    plan = PortPlan(
        mat, n, ring_ports + adjacent_ports, leaf=8, quantum=4, leaf_layout="short"
    )
    ports = plan.ports

    left = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal((len(ports), rank))
    right = rng.standard_normal((len(ports), rank)) + 1j * rng.standard_normal((len(ports), rank))
    direction_csr = rng.standard_normal(mat.nnz) + 0.3j * rng.standard_normal(mat.nnz)
    g_ref, grad_csr_ref, born_csr_ref = oracle_csr_reference(
        mat, ports, left, right, direction_csr
    )

    val_g, l_g, r_g, d_csr_g = map(to_gpu, (mat.data, left, right, direction_csr))
    with Solver(plan, risk_threshold=threshold) as solver:
        # Unfactored guard for CSR derivative endpoints.
        with pytest.raises(RuntimeError, match="factor"):
            solver.reverse_csr(l_g, r_g)
        with pytest.raises(RuntimeError, match="factor"):
            solver.tangent_csr(d_csr_g)

        solver.factor(val_g, capture=True)
        if mode == "safe":
            assert solver.gpu_risk_count == 0
        elif mode == "all_risky":
            assert solver.gpu_risk_count == len(plan.nodes)
        else:
            assert 0 < solver.gpu_risk_count < len(plan.nodes)

        grad_csr = solver.reverse_csr(l_g, r_g)
        dS_csr = solver.tangent_csr(d_csr_g)
        grad_diag = solver.reverse(l_g, r_g)

        # Diagonal slice of grad_csr must match diagonal reverse() identically.
        rows = np.repeat(np.arange(plan.N, dtype=np.int64), np.diff(mat.indptr))
        diag_slots = np.flatnonzero(rows == mat.indices)
        assert len(diag_slots) == plan.N

        grad_csr_np = grad_csr.cpu().numpy()
        born_csr_np = (-(solver.G @ dS_csr @ solver.G)).cpu().numpy()

        assert rel_err(solver.G.cpu().numpy(), g_ref) < 1e-13
        assert rel_err(grad_csr_np, grad_csr_ref) < 1e-13
        assert rel_err(born_csr_np, born_csr_ref) < 1e-13
        assert rel_err(grad_csr_np[diag_slots], grad_diag.cpu().numpy()) < 1e-14

        # Verify off-diagonal entries specifically (not dominated by diagonals).
        offdiag_slots = np.flatnonzero(rows != mat.indices)
        assert rel_err(grad_csr_np[offdiag_slots], grad_csr_ref[offdiag_slots]) < 1e-13

        # Wrong nnz must raise ValueError cleanly.
        with pytest.raises(ValueError, match="shape"):
            solver.tangent_csr(d_csr_g[:-1])
