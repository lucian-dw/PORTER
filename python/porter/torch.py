"""Optional PyTorch differentiable physics interface for PORTER.

Exposes exact reverse-mode (VJP via ``loss.backward()``) and forward-mode
(Born JVP via ``torch.autograd.forward_ad`` / ``torch.func.jvp``) derivatives
for any 2D local 9-point sparse operator in two modes:

1. Diagonal parameterization (``port_response``, ``port_solve``):
       A(q) = A_0 + diag(q),    q in C^N  (or R^N with automatic real projection)
   Exact to machine precision (~1e-16) for diagonal parameters (e.g., 5-point
   Helmholtz k^2(x), 2D TM photonics eps(x), Schrodinger potential V(x), DOT).

2. Full 9-point CSR parameterization (``port_response_csr``, ``port_solve_csr``):
       A = csr(v),              v in C^nnz (or R^nnz with automatic real projection)
   Exact to machine precision (~1e-16) for arbitrary off-diagonal + diagonal
   parameters inside the 9-point stencil (e.g., variable-conductivity EIT
   -div(sigma grad u) = 0, variable-density acoustics / 2D TE-Maxwell
   -div(alpha grad u) - k^2 u = f, or general anisotropic 9-point FEM/FDM).

Stateful Solver safety:
    A ``Solver`` holds only the latest factorization's (X, Y) transfer tapes.
    Every autograd call records ``solver.factor_epoch`` and raises a clear
    ``RuntimeError`` if a later ``factor()`` overwrites those tapes before
    ``backward()`` or ``jvp()`` executes.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from .runtime import Solver


class DiagonalCSRMap:
    """Precomputed O(N) mapping from grid nodes 0..N-1 to CSR diagonal slots."""

    def __init__(self, plan):
        N = int(plan.N)
        indptr = np.asarray(plan.indptr, dtype=np.int64)
        indices = np.asarray(plan.indices, dtype=np.int64)
        diag_slots = np.empty(N, dtype=np.int64)
        for row in range(N):
            start, stop = int(indptr[row]), int(indptr[row + 1])
            row_cols = indices[start:stop]
            pos = int(np.searchsorted(row_cols, row))
            if pos >= (stop - start) or int(row_cols[pos]) != row:
                raise ValueError(
                    f"CSR sparsity pattern is missing explicit diagonal entry ({row}, {row}); "
                    "store explicit diagonal zeros before building PortPlan."
                )
            diag_slots[row] = start + pos
        self.N = N
        self.nnz = len(indices)
        self.host_indices = diag_slots
        self._device_cache: dict[torch.device, torch.Tensor] = {}

    @staticmethod
    def _normalize_device(device: torch.device) -> torch.device:
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device(device.type, device.index)

    def device_indices(self, device: torch.device) -> torch.Tensor:
        key = self._normalize_device(device)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = torch.as_tensor(self.host_indices, dtype=torch.int64, device=key)
            self._device_cache[key] = cached
        return cached

    def apply(self, base_values: torch.Tensor, diag_delta: torch.Tensor) -> torch.Tensor:
        """Return ``base_values`` with ``diag_delta`` added to CSR diagonal slots."""
        if base_values.ndim != 1 or base_values.numel() != self.nnz:
            raise ValueError(f"base_values must have shape ({self.nnz},)")
        if diag_delta.shape != (self.N,):
            raise ValueError(f"diag_delta must have shape ({self.N},)")
        delta_c128 = _as_c128_resolved(diag_delta)
        idx = self.device_indices(base_values.device)
        return _as_c128_resolved(base_values).index_add(0, idx, delta_c128).contiguous()


def _as_c128_resolved(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(dtype=torch.complex128).resolve_conj().resolve_neg().contiguous()


def _ensure_epoch(
    solver: Solver,
    expected_epoch: int,
    op: str,
    *,
    refactor_on_mismatch: bool,
    saved_values: torch.Tensor | None,
    capture: bool,
) -> None:
    if solver.factor_epoch == expected_epoch:
        return
    if refactor_on_mismatch and saved_values is not None:
        solver.factor(saved_values, capture=capture)
        return
    raise RuntimeError(
        f"Solver factors were overwritten by a later factor() call before {op}(). "
        "Call .backward() before reusing the same Solver instance, pass "
        "refactor_on_mismatch=True for automatic rematerialization, or use one "
        "Solver per concurrent frequency/state."
    )


def _bind_ctx(
    ctx,
    solver: Solver,
    capture: bool,
    refactor_on_mismatch: bool,
    param_is_real: bool,
    saved_values: torch.Tensor | None,
) -> None:
    ctx.solver = solver
    ctx.epoch = solver.factor_epoch
    ctx.capture = capture
    ctx.refactor_on_mismatch = refactor_on_mismatch
    ctx.param_is_real = param_is_real
    ctx.saved_values = saved_values


def _eval_response_backward(ctx, grad_G: torch.Tensor | None, *, full_csr: bool):
    if grad_G is None:
        return None
    _ensure_epoch(
        ctx.solver,
        ctx.epoch,
        "backward",
        refactor_on_mismatch=ctx.refactor_on_mismatch,
        saved_values=ctx.saved_values,
        capture=ctx.capture,
    )
    (G,) = ctx.saved_tensors
    # PyTorch Wirtinger convention: dL = Re(tr(grad_G^H dG)).
    # With dG = -G dS G -> dS cotangent B = -G^H grad_G G^H = -(G^H grad_G) G^H.
    g_out = _as_c128_resolved(grad_G)
    reverse_fn = ctx.solver.reverse_csr if full_csr else ctx.solver.reverse
    grad_param = reverse_fn((G.mH @ g_out).contiguous(), G.contiguous())
    return grad_param.real if ctx.param_is_real else grad_param


def _eval_response_jvp(ctx, d_param: torch.Tensor | None, *, full_csr: bool):
    if d_param is None:
        return None
    _ensure_epoch(
        ctx.solver,
        ctx.epoch,
        "jvp",
        refactor_on_mismatch=ctx.refactor_on_mismatch,
        saved_values=ctx.saved_values,
        capture=ctx.capture,
    )
    G = ctx.G_forward
    tangent_fn = ctx.solver.tangent_csr if full_csr else ctx.solver.tangent
    dS = tangent_fn(_as_c128_resolved(d_param))
    return -(G @ dS @ G)


def _eval_solve_backward(
    ctx, grad_U: torch.Tensor | None, grad_G: torch.Tensor | None, *, full_csr: bool
):
    if grad_U is None and grad_G is None:
        return None, None
    _ensure_epoch(
        ctx.solver,
        ctx.epoch,
        "backward",
        refactor_on_mismatch=ctx.refactor_on_mismatch,
        saved_values=ctx.saved_values,
        capture=ctx.capture,
    )
    G, U = ctx.saved_tensors
    reverse_fn = ctx.solver.reverse_csr if full_csr else ctx.solver.reverse
    grad_param = None
    grad_rhs = None
    if grad_U is not None:
        gu = _as_c128_resolved(grad_U)
        left = (G.mH @ gu).contiguous()
        if ctx.needs_input_grad[0]:
            grad_param = reverse_fn(left, U.contiguous())
        if ctx.needs_input_grad[1]:
            grad_rhs = left.real if ctx.rhs_is_real else left
    if grad_G is not None and ctx.needs_input_grad[0]:
        gg = _as_c128_resolved(grad_G)
        extra = reverse_fn((G.mH @ gg).contiguous(), G.contiguous())
        grad_param = extra if grad_param is None else (grad_param + extra)
    if grad_param is not None and ctx.param_is_real:
        grad_param = grad_param.real
    return grad_param, grad_rhs


def _eval_solve_jvp(
    ctx, d_param: torch.Tensor | None, d_rhs: torch.Tensor | None, *, full_csr: bool
):
    if d_param is None and d_rhs is None:
        return None, None
    _ensure_epoch(
        ctx.solver,
        ctx.epoch,
        "jvp",
        refactor_on_mismatch=ctx.refactor_on_mismatch,
        saved_values=ctx.saved_values,
        capture=ctx.capture,
    )
    G = ctx.G_forward
    U = ctx.U_forward
    dG = torch.zeros_like(G)
    dU = torch.zeros_like(U)
    if d_param is not None:
        tangent_fn = ctx.solver.tangent_csr if full_csr else ctx.solver.tangent
        dS = tangent_fn(_as_c128_resolved(d_param))
        dG = -(G @ dS @ G)
        dU = dU - (G @ (dS @ U))
    if d_rhs is not None:
        dU = dU + (G @ _as_c128_resolved(d_rhs))
    return dU, dG


class _PortResponseFn(torch.autograd.Function):
    @staticmethod
    def forward(diag_delta, solver, diag_map, base_values, capture, refactor_on_mismatch):
        values = diag_map.apply(base_values, diag_delta.detach())
        solver.factor(values, capture=capture)
        return solver.G.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        diag_delta, solver, diag_map, base_values, capture, refactor_on_mismatch = inputs
        saved = diag_map.apply(base_values, diag_delta.detach()) if refactor_on_mismatch else None
        _bind_ctx(ctx, solver, capture, refactor_on_mismatch, not diag_delta.is_complex(), saved)
        ctx.save_for_backward(output)
        ctx.G_forward = output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_G):
        return _eval_response_backward(ctx, grad_G, full_csr=False), None, None, None, None, None

    @staticmethod
    @once_differentiable
    def jvp(ctx, d_diag, *_):
        return _eval_response_jvp(ctx, d_diag, full_csr=False)


class _PortSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(diag_delta, port_rhs, solver, diag_map, base_values, capture, refactor_on_mismatch):
        values = diag_map.apply(base_values, diag_delta.detach())
        solver.factor(values, capture=capture)
        G = solver.G.clone()
        U = (G @ _as_c128_resolved(port_rhs.detach())).contiguous()
        return U, G

    @staticmethod
    def setup_context(ctx, inputs, output):
        diag_delta, port_rhs, solver, diag_map, base_values, capture, refactor_on_mismatch = inputs
        U, G = output
        saved = diag_map.apply(base_values, diag_delta.detach()) if refactor_on_mismatch else None
        _bind_ctx(ctx, solver, capture, refactor_on_mismatch, not diag_delta.is_complex(), saved)
        ctx.rhs_is_real = not port_rhs.is_complex()
        ctx.save_for_backward(G, U)
        ctx.G_forward = G
        ctx.U_forward = U
        ctx.set_materialize_grads(False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_U, grad_G):
        g_diag, g_rhs = _eval_solve_backward(ctx, grad_U, grad_G, full_csr=False)
        return g_diag, g_rhs, None, None, None, None, None

    @staticmethod
    @once_differentiable
    def jvp(ctx, d_diag, d_rhs, *_):
        return _eval_solve_jvp(ctx, d_diag, d_rhs, full_csr=False)


class _PortResponseCsrFn(torch.autograd.Function):
    @staticmethod
    def forward(csr_values, solver, capture, refactor_on_mismatch):
        solver.factor(_as_c128_resolved(csr_values.detach()), capture=capture)
        return solver.G.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        csr_values, solver, capture, refactor_on_mismatch = inputs
        saved = _as_c128_resolved(csr_values.detach()) if refactor_on_mismatch else None
        _bind_ctx(ctx, solver, capture, refactor_on_mismatch, not csr_values.is_complex(), saved)
        ctx.save_for_backward(output)
        ctx.G_forward = output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_G):
        return _eval_response_backward(ctx, grad_G, full_csr=True), None, None, None

    @staticmethod
    @once_differentiable
    def jvp(ctx, d_csr, *_):
        return _eval_response_jvp(ctx, d_csr, full_csr=True)


class _PortSolveCsrFn(torch.autograd.Function):
    @staticmethod
    def forward(csr_values, port_rhs, solver, capture, refactor_on_mismatch):
        solver.factor(_as_c128_resolved(csr_values.detach()), capture=capture)
        G = solver.G.clone()
        U = (G @ _as_c128_resolved(port_rhs.detach())).contiguous()
        return U, G

    @staticmethod
    def setup_context(ctx, inputs, output):
        csr_values, port_rhs, solver, capture, refactor_on_mismatch = inputs
        U, G = output
        saved = _as_c128_resolved(csr_values.detach()) if refactor_on_mismatch else None
        _bind_ctx(ctx, solver, capture, refactor_on_mismatch, not csr_values.is_complex(), saved)
        ctx.rhs_is_real = not port_rhs.is_complex()
        ctx.save_for_backward(G, U)
        ctx.G_forward = G
        ctx.U_forward = U
        ctx.set_materialize_grads(False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_U, grad_G):
        g_csr, g_rhs = _eval_solve_backward(ctx, grad_U, grad_G, full_csr=True)
        return g_csr, g_rhs, None, None, None

    @staticmethod
    @once_differentiable
    def jvp(ctx, d_csr, d_rhs, *_):
        return _eval_solve_jvp(ctx, d_csr, d_rhs, full_csr=True)


def port_response(
    solver: Solver,
    diag_map: DiagonalCSRMap,
    base_values: torch.Tensor,
    diag_delta: torch.Tensor,
    *,
    capture: bool = True,
    refactor_on_mismatch: bool = False,
) -> torch.Tensor:
    """Differentiable port Green's matrix ``G = (A_0 + diag(diag_delta))^{-1}_{PP}``.

    Supports both reverse-mode ``.backward()`` (exact diagonal VJP) and
    forward-mode AD ``torch.autograd.forward_ad`` / ``torch.func.jvp`` (exact
    Born JVP). ``diag_delta`` may be ``float64`` or ``complex128`` of shape ``(N,)``.
    Set ``refactor_on_mismatch=True`` to automatically rematerialize overwritten
    factors (useful for multi-frequency accumulation on a single ``Solver`` or
    ``torch.autograd.gradcheck``).
    """
    return _PortResponseFn.apply(
        diag_delta, solver, diag_map, base_values, capture, refactor_on_mismatch
    )


def port_solve(
    solver: Solver,
    diag_map: DiagonalCSRMap,
    base_values: torch.Tensor,
    diag_delta: torch.Tensor,
    port_rhs: torch.Tensor,
    *,
    capture: bool = True,
    refactor_on_mismatch: bool = False,
) -> torch.Tensor:
    """Differentiable multi-source port wavefield ``U_P = G @ port_rhs``.

    ``port_rhs`` has shape ``(P, r)`` in sorted ``plan.ports`` order. Preserves
    low-rank ``r << P`` cotangents along risky ancestor paths in ``backward()``
    and differentiates with respect to both ``diag_delta`` and ``port_rhs``.
    """
    if port_rhs.ndim != 2 or port_rhs.shape[0] != len(solver.plan.ports) or port_rhs.shape[1] < 1:
        raise ValueError(f"port_rhs must have shape ({len(solver.plan.ports)}, r) with r >= 1")
    U, _G = _PortSolveFn.apply(
        diag_delta, port_rhs, solver, diag_map, base_values, capture, refactor_on_mismatch
    )
    return U


def port_response_csr(
    solver: Solver,
    csr_values: torch.Tensor,
    *,
    capture: bool = True,
    refactor_on_mismatch: bool = False,
) -> torch.Tensor:
    """Differentiable port Green's matrix ``G = A(csr_values)^{-1}_{PP}``.

    Differentiates with respect to every entry of the 1D canonical 9-point CSR
    value tensor ``csr_values`` (shape ``(nnz,)``, ``float64`` or ``complex128``),
    supporting both reverse-mode ``.backward()`` (exact full-CSR VJP) and
    forward-mode AD (exact full-CSR Born JVP).
    """
    if csr_values.ndim != 1 or csr_values.numel() != len(solver.plan.indices):
        raise ValueError(f"csr_values must have shape ({len(solver.plan.indices)},)")
    return _PortResponseCsrFn.apply(csr_values, solver, capture, refactor_on_mismatch)


def port_solve_csr(
    solver: Solver,
    csr_values: torch.Tensor,
    port_rhs: torch.Tensor,
    *,
    capture: bool = True,
    refactor_on_mismatch: bool = False,
) -> torch.Tensor:
    """Differentiable multi-source port wavefield ``U_P = A(csr_values)^{-1}_{PP} @ port_rhs``.

    Differentiates with respect to both the full 9-point CSR value vector
    ``csr_values`` (shape ``(nnz,)``, ``float64`` or ``complex128``) and
    ``port_rhs`` (shape ``(P, r)``), enabling native end-to-end autograd for
    off-diagonal stiffness operators (variable-conductivity EIT, TE-Maxwell,
    variable-density acoustics, and general 9-point FEM/FDM stencils).
    """
    if csr_values.ndim != 1 or csr_values.numel() != len(solver.plan.indices):
        raise ValueError(f"csr_values must have shape ({len(solver.plan.indices)},)")
    if port_rhs.ndim != 2 or port_rhs.shape[0] != len(solver.plan.ports) or port_rhs.shape[1] < 1:
        raise ValueError(f"port_rhs must have shape ({len(solver.plan.ports)}, r) with r >= 1")
    U, _G = _PortSolveCsrFn.apply(csr_values, port_rhs, solver, capture, refactor_on_mismatch)
    return U


__all__ = [
    "DiagonalCSRMap",
    "port_response",
    "port_solve",
    "port_response_csr",
    "port_solve_csr",
]
