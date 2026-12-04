"""Thin Python binding over the PORTER C ABI (version 1).

No numerical tree traversal happens in Python. Symbolic maps are uploaded once
at construction; factor(), reverse(), and tangent() execute in C++/CUDA.
"""

from __future__ import annotations

import ctypes as C
import math
import os
import sys
from pathlib import Path

import numpy as np

from ._abi import load_library
from ._metadata import array, emit_metadata


def _default_library_filename() -> str:
    return "porter.dll" if sys.platform == "win32" else "libporter.so"


def _resolve_library_path(library: str | Path | None) -> Path:
    if library is not None:
        return Path(library)
    env_path = os.environ.get("PORTER_LIBRARY")
    if env_path:
        return Path(env_path)
    lib_name = _default_library_filename()
    packaged = Path(__file__).resolve().parent / lib_name
    if packaged.is_file():
        return packaged
    repo_build = Path(__file__).resolve().parents[2] / "build" / lib_name
    return repo_build


class Solver:
    """Single-device GPU solver handle bound to one symbolic plan.

    All port matrices (``solver.G``, ``left``, ``right``, ``dS``) use the
    ascending sorted port order ``plan.ports``. ``solver.G`` is a reusable
    internal CUDA buffer updated in place by each ``factor()`` call; call
    ``solver.G.clone()`` when keeping a response across multiple factorizations.
    Use ``with Solver(plan) as s:`` or call ``s.close()`` explicitly when done.
    """

    def __init__(
        self,
        plan,
        library: str | Path | None = None,
        risk_threshold: float = 1000.0,
    ):
        import torch

        self._torch = torch
        self.handle = None
        self._factored = False
        self._factor_epoch = 0
        self._graph_captured = False
        self._factor_graph_generation = 0
        if not math.isfinite(risk_threshold) or risk_threshold < 0.0:
            raise ValueError("risk_threshold must be finite and nonnegative")
        self.plan = plan
        self.device = torch.cuda.current_device()
        self.lib = load_library(_resolve_library_path(library))
        num_groups = getattr(plan, "num_groups", None)
        if num_groups is None:
            num_groups = len(plan.groups)
        num_nodes = getattr(plan, "num_nodes", None)
        if num_nodes is None:
            num_nodes = len(plan.nodes)
        self._num_nodes = int(num_nodes)
        self.handle = self.lib.porter_create(
            int(plan.N), len(plan.ports), int(num_groups), int(num_nodes)
        )
        if not self.handle:
            raise RuntimeError(self.lib.porter_error().decode())
        try:
            self._configure(plan, risk_threshold)
        except BaseException:
            self.close()
            raise

    @property
    def factor_epoch(self) -> int:
        """Monotonic counter incremented after each successful ``factor()`` call."""
        return self._factor_epoch

    def _configure(self, plan, risk_threshold: float) -> None:
        self._call("threshold", float(risk_threshold))
        self.G = self._torch.empty(
            len(plan.ports),
            len(plan.ports),
            device=f"cuda:{self.device}",
            dtype=self._torch.complex128,
        )
        self.dtype = self._torch.complex128
        self.gpu_risk_count = 0
        if getattr(plan, "is_native_cache", False):
            plan.configure(self)
        else:
            emit_metadata(self, plan)

    @staticmethod
    def _host(a: np.ndarray) -> C.c_void_p:
        return C.c_void_p(a.ctypes.data)

    def _call(self, name: str, *args) -> None:
        if not self.handle:
            raise RuntimeError("Solver is closed")
        if self._torch.cuda.current_device() != self.device:
            raise RuntimeError("Use the CUDA device on which the Solver was constructed")
        rc = getattr(self.lib, f"porter_{name}")(self.handle, *args)
        if rc:
            raise RuntimeError(self.lib.porter_error().decode())

    def _index(self, gid: int, key: str, a) -> None:
        arr = array(a)
        self._call("index", gid, key.encode("utf-8"), self._host(arr), len(arr))

    def _ptr(self, t) -> C.c_void_p:
        torch = self._torch
        if (
            not isinstance(t, torch.Tensor)
            or not t.is_cuda
            or t.device.index != self.device
            or t.dtype != torch.complex128
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
        ):
            raise ValueError(
                "ABI requires a contiguous, resolved complex128 CUDA tensor on the solver device"
            )
        return C.c_void_p(t.data_ptr())

    def factor(self, values, capture: bool = True) -> "Solver":
        """Compute fresh numerical factors and update ``self.G = S_P(A)^{-1}`` in place.

        ``values`` is a 1D contiguous ``complex128`` CUDA tensor of length ``nnz``
        in the plan's canonical CSR order. ``capture=True`` captures/replays an
        internal CUDA Graph (copying ``values`` into an owned stable buffer);
        ``capture=False`` executes eagerly and invalidates any prior internal
        CUDA Graph so a subsequent ``capture=True`` re-captures cleanly.
        """
        use_capture = bool(capture)
        if not isinstance(values, self._torch.Tensor) or values.ndim != 1:
            raise ValueError("values must be a one-dimensional CSR value tensor")
        if values.numel() != len(self.plan.indices):
            raise ValueError("CSR value count does not match the symbolic plan")
        values_ptr = self._ptr(values)

        self._factored = False
        if use_capture != self._graph_captured:
            self._factor_graph_generation += 1
        self._graph_captured = False
        self._call("factor", values_ptr, values.numel(), self._ptr(self.G), int(use_capture))
        self._graph_captured = use_capture
        self.checks()
        self._factored = True
        self._factor_epoch += 1
        return self

    def checks(self) -> np.ndarray:
        """Return ``[pivot_fail, nonfinite_fail, risk_node_count]`` from latest factor."""
        check = np.empty(3, np.int64)
        self._call("checks", self._host(check))
        self.gpu_risk_count = int(check[2])
        return check

    def risk_mask(self) -> np.ndarray:
        """Return a boolean host array of length ``num_nodes`` marking the active risk closure."""
        self._require_factor()
        mask = np.empty(self._num_nodes, dtype=np.uint8)
        self._call("risk_mask", self._host(mask), len(mask))
        return mask.astype(bool)

    def _require_factor(self) -> None:
        if not self.handle:
            raise RuntimeError("Solver is closed")
        if not self._factored:
            raise RuntimeError("Call factor() successfully before differentiation")

    def _output(self, out, shape: tuple[int, ...], inputs: tuple):
        if out is None:
            return self._torch.empty(shape, device=self.G.device, dtype=self._torch.complex128)
        self._ptr(out)
        if tuple(out.shape) != tuple(shape):
            raise ValueError(f"output shape must be {tuple(shape)}")
        storage = out.untyped_storage().data_ptr()
        for inp in (*inputs, self.G):
            if storage == inp.untyped_storage().data_ptr():
                raise ValueError("output must not alias inputs or solver.G")
        return out

    def _validate_seed_pair(self, left, right):
        torch = self._torch
        if (
            not isinstance(left, torch.Tensor)
            or not isinstance(right, torch.Tensor)
            or left.shape != right.shape
            or left.ndim != 2
            or left.shape[0] != len(self.plan.ports)
            or left.shape[1] < 1
        ):
            raise ValueError("left and right must have shape (num_ports, rank) with rank >= 1")
        return self._ptr(left), self._ptr(right), int(left.shape[1])

    def reverse(self, left, right, *, out=None):
        """Diagonal VJP seeded by Schur cotangent ``B = -left @ right.mH``.

        Returns ``g`` of shape ``(N,)`` satisfying
        ``Re(g^H d) = Re(tr(B^H dS_P(d)))`` under the real Frobenius inner product.
        """
        self._require_factor()
        left_ptr, right_ptr, rank = self._validate_seed_pair(left, right)
        out = self._output(out, (self.plan.N,), (left, right))
        self._call("reverse", left_ptr, right_ptr, rank, self._ptr(out))
        return out

    def tangent(self, direction, *, out=None):
        """Diagonal JVP ``dS_P`` for ``dA = diag(direction)``; gives ``dG = -G @ dS_P @ G``."""
        self._require_factor()
        if not isinstance(direction, self._torch.Tensor) or direction.shape != (self.plan.N,):
            raise ValueError(f"direction must have shape ({self.plan.N},)")
        direction_ptr = self._ptr(direction)
        out = self._output(out, tuple(self.G.shape), (direction,))
        self._call("tangent", direction_ptr, self._ptr(out))
        return out

    def reverse_csr(self, left, right, *, out=None):
        """Full 9-point CSR VJP seeded by Schur cotangent ``B = -left @ right.mH``.

        Returns ``grad_csr`` of shape ``(nnz,)`` in the plan's canonical CSR
        order satisfying ``Re(grad_csr^H dA_csr) = Re(tr(B^H dS_P(dA_csr)))``
        under the real Frobenius inner product.
        """
        self._require_factor()
        left_ptr, right_ptr, rank = self._validate_seed_pair(left, right)
        nnz = len(self.plan.indices)
        out = self._output(out, (nnz,), (left, right))
        self._call("reverse_csr", left_ptr, right_ptr, rank, self._ptr(out), nnz)
        return out

    def tangent_csr(self, direction_csr, *, out=None):
        """Full 9-point CSR JVP ``dS_P`` for arbitrary sparse ``dA_csr`` of shape ``(nnz,)``."""
        self._require_factor()
        nnz = len(self.plan.indices)
        if not isinstance(direction_csr, self._torch.Tensor) or direction_csr.shape != (nnz,):
            raise ValueError(f"direction_csr must have shape ({nnz},)")
        direction_ptr = self._ptr(direction_csr)
        out = self._output(out, tuple(self.G.shape), (direction_csr,))
        self._call("tangent_csr", direction_ptr, nnz, self._ptr(out))
        return out

    def close(self) -> None:
        if getattr(self, "handle", None):
            with self._torch.cuda.device(self.device):
                rc = self.lib.porter_destroy(self.handle)
            self.handle = None
            self._factored = False
            self._graph_captured = False
            if rc:
                raise RuntimeError(self.lib.porter_error().decode())

    def __enter__(self) -> "Solver":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if getattr(self, "handle", None):
                self.close()
        except Exception:
            pass
