"""GPU PyTorch autograd tests: complex/real VJP & JVP gradcheck + stateful epoch & device guards."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

from porter import PortPlan, Solver  # noqa: E402
from porter.torch import (  # noqa: E402
    DiagonalCSRMap,
    port_response,
    port_response_csr,
    port_solve,
    port_solve_csr,
)


def make_small_system(n: int = 9):
    line = sp.diags(
        [np.full(n - 1, -1.0 + 0.04j), np.full(n, 4.7 + 0.25j), np.full(n - 1, -0.9 + 0.01j)],
        [-1, 0, 1],
        format="csr",
    )
    vertical = sp.diags([np.full(n - 1, -0.95), np.full(n - 1, -1.03)], [-1, 1], format="csr")
    mat = (sp.kron(sp.eye(n), line) + sp.kron(vertical, sp.eye(n))).tocsr()
    mat.sort_indices()
    ports = [n + 1, 2 * n - 2, (n // 2) * n + (n // 2), (n - 2) * n + 1, (n - 1) * n - 2]
    plan = PortPlan(mat, n, ports, leaf=4, quantum=4, leaf_layout="short")
    diag_map = DiagonalCSRMap(plan)
    base_values = torch.as_tensor(mat.data, device="cuda", dtype=torch.complex128)
    return plan, diag_map, base_values


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("threshold", [1000.0, 0.0])
def test_port_response_vjp_and_jvp_gradcheck(dtype, threshold):
    plan, diag_map, base_values = make_small_system(n=7)
    torch.manual_seed(0)
    q = (0.05 * torch.randn(plan.N, device="cuda", dtype=dtype)).requires_grad_(True)

    with Solver(plan, risk_threshold=threshold) as solver:

        def fn(delta):
            return port_response(
                solver, diag_map, base_values, delta, capture=False, refactor_on_mismatch=True
            )

        assert torch.autograd.gradcheck(
            fn, (q,), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True, check_backward_ad=True
        )


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_port_solve_vjp_and_jvp_gradcheck(dtype):
    plan, diag_map, base_values = make_small_system(n=7)
    torch.manual_seed(1)
    q = (0.05 * torch.randn(plan.N, device="cuda", dtype=dtype)).requires_grad_(True)
    rhs = torch.randn((len(plan.ports), 2), device="cuda", dtype=dtype, requires_grad=True)

    with Solver(plan) as solver:

        def fn(delta, port_rhs):
            return port_solve(
                solver,
                diag_map,
                base_values,
                delta,
                port_rhs,
                capture=False,
                refactor_on_mismatch=True,
            )

        assert torch.autograd.gradcheck(
            fn,
            (q, rhs),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
            check_forward_ad=True,
            check_backward_ad=True,
        )


def test_factor_epoch_guard_prevents_silent_stale_gradient():
    plan, diag_map, base_values = make_small_system(n=7)
    q1 = torch.zeros(plan.N, device="cuda", dtype=torch.float64, requires_grad=True)
    q2 = (0.1 * torch.ones(plan.N, device="cuda", dtype=torch.float64)).requires_grad_(True)

    with Solver(plan) as solver:
        assert solver.factor_epoch == 0
        G1 = port_response(solver, diag_map, base_values, q1, capture=False)
        assert solver.factor_epoch == 1
        # Overwriting the same Solver before G1.backward() must raise loudly.
        _G2 = port_response(solver, diag_map, base_values, q2, capture=False)
        assert solver.factor_epoch == 2
        with pytest.raises(RuntimeError, match="overwritten"):
            G1.abs().square().sum().backward()


def test_diagonal_csr_map_mixed_cpu_and_cuda_devices():
    """Regression for P0-3: reusing one DiagonalCSRMap on CPU and cuda:0 must not collide."""
    plan, diag_map, base_gpu = make_small_system(n=7)
    base_cpu = base_gpu.cpu()
    delta_cpu = torch.linspace(0.0, 0.2, plan.N, dtype=torch.float64)
    delta_gpu = delta_cpu.cuda().requires_grad_(True)

    out_cpu_1 = diag_map.apply(base_cpu, delta_cpu)
    out_gpu = diag_map.apply(base_gpu, delta_gpu.detach())
    out_cpu_2 = diag_map.apply(base_cpu, delta_cpu)

    assert out_cpu_1.device.type == "cpu"
    assert out_gpu.device.type == "cuda"
    assert torch.allclose(out_cpu_1, out_gpu.cpu())
    assert torch.equal(out_cpu_1, out_cpu_2)

    with Solver(plan) as solver:
        G = port_response(solver, diag_map, base_gpu, delta_gpu, capture=True)
        G.abs().square().sum().backward()
        assert delta_gpu.grad is not None
        assert torch.isfinite(delta_gpu.grad).all()


def make_small_9pt_system(n: int = 7, *, is_complex: bool = True):
    eye = sp.eye(n, format="csr")
    dx_m = sp.diags([np.ones(n - 1)], [-1], shape=(n, n), format="csr")
    dx_p = sp.diags([np.ones(n - 1)], [1], shape=(n, n), format="csr")
    if is_complex:
        mat = (
            (5.5 + 0.25j) * sp.kron(eye, eye)
            + (-0.95 + 0.04j) * sp.kron(eye, dx_m)
            + (-0.88 - 0.02j) * sp.kron(eye, dx_p)
            + (-0.92 + 0.03j) * sp.kron(dx_m, eye)
            + (-1.01 - 0.01j) * sp.kron(dx_p, eye)
            + (-0.18 + 0.04j) * sp.kron(dx_m, dx_m)
            + (-0.15 - 0.03j) * sp.kron(dx_m, dx_p)
            + (-0.19 + 0.02j) * sp.kron(dx_p, dx_m)
            + (-0.14 - 0.01j) * sp.kron(dx_p, dx_p)
        ).tocsr()
    else:
        mat = (
            5.5 * sp.kron(eye, eye)
            - 0.95 * sp.kron(eye, dx_m)
            - 0.88 * sp.kron(eye, dx_p)
            - 0.92 * sp.kron(dx_m, eye)
            - 1.01 * sp.kron(dx_p, eye)
            - 0.18 * sp.kron(dx_m, dx_m)
            - 0.15 * sp.kron(dx_m, dx_p)
            - 0.19 * sp.kron(dx_p, dx_m)
            - 0.14 * sp.kron(dx_p, dx_p)
        ).tocsr()
    mat.sort_indices()
    # Include an adjacent port pair (n+1, n+2) to cover off-diagonal A_PP terms.
    ports = [n + 1, n + 2, (n // 2) * n + (n // 2), (n - 2) * n + 1, (n - 1) * n - 2]
    plan = PortPlan(mat, n, ports, leaf=4, quantum=4, leaf_layout="short")
    dtype = torch.complex128 if is_complex else torch.float64
    values = torch.as_tensor(mat.data, device="cuda", dtype=dtype)
    return plan, values


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("threshold", [1000.0, 0.0])
def test_port_response_csr_vjp_and_jvp_gradcheck(dtype, threshold):
    plan, base_values = make_small_9pt_system(n=7, is_complex=(dtype == torch.complex128))
    torch.manual_seed(11)
    v = (base_values + 0.02 * torch.randn_like(base_values)).detach().requires_grad_(True)

    with Solver(plan, risk_threshold=threshold) as solver:

        def fn(csr_vals):
            return port_response_csr(solver, csr_vals, capture=False, refactor_on_mismatch=True)

        assert torch.autograd.gradcheck(
            fn, (v,), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True, check_backward_ad=True
        )


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_port_solve_csr_vjp_and_jvp_gradcheck(dtype):
    plan, base_values = make_small_9pt_system(n=7, is_complex=(dtype == torch.complex128))
    torch.manual_seed(13)
    v = (base_values + 0.02 * torch.randn_like(base_values)).detach().requires_grad_(True)
    rhs = torch.randn((len(plan.ports), 2), device="cuda", dtype=dtype, requires_grad=True)

    with Solver(plan) as solver:

        def fn(csr_vals, port_rhs):
            return port_solve_csr(
                solver, csr_vals, port_rhs, capture=False, refactor_on_mismatch=True
            )

        assert torch.autograd.gradcheck(
            fn,
            (v, rhs),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
            check_forward_ad=True,
            check_backward_ad=True,
        )
