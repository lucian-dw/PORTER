"""Reusable single-device diagonal derivative workspaces with lazy CUDA Graph capture.

Supports independent reverse-only (VJP), tangent-only (JVP), and joint
reverse+tangent graph replay for diagonal derivatives on safe, graph-captured
factorizations (``gpu_risk_count == 0`` and ``factor(..., capture=True)``),
falling back automatically to exact native eager dispatch on risky or
eager-factored states. For full 9-point CSR differentiation, call
``Solver.reverse_csr()`` / ``Solver.tangent_csr()`` or ``porter.torch`` directly.
"""

from __future__ import annotations

import time

from .runtime import Solver


class DerivativeWorkspace:
    """Stable-address workspace for fixed-rank derivative CUDA Graph replay.

    By default (``clone=False``), ``reverse()``, ``tangent()``, and
    ``evaluate()`` return views into internal workspace buffers that are
    overwritten on the next call. Pass ``clone=True`` when retaining outputs
    across steps.
    """

    def __init__(self, solver: Solver, rank: int):
        import torch

        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer")
        self._torch = torch
        self.solver = solver
        self.handle = solver.handle
        self.rank = rank
        dev = torch.device("cuda", solver.device)
        self.left = torch.empty(len(solver.plan.ports), rank, dtype=torch.complex128, device=dev)
        self.right = torch.empty_like(self.left)
        self.direction = torch.empty(solver.plan.N, dtype=torch.complex128, device=dev)
        self.gradient = torch.empty_like(self.direction)
        self.schur_tangent = torch.empty_like(solver.G)
        self._graph_joint = None
        self._graph_reverse = None
        self._graph_tangent = None
        self._captured_graph_gen = -1
        self.capture_seconds = 0.0
        self.replays = 0
        self.eager_calls = 0
        self.closed = False

    def _validate_owner(self) -> Solver:
        s = self.solver
        if self.closed:
            raise RuntimeError("DerivativeWorkspace is closed")
        s._require_factor()
        if s.handle != self.handle:
            raise RuntimeError("DerivativeWorkspace owner Solver has changed or closed")
        return s

    def _invalidate_graphs(self) -> None:
        graphs = (self._graph_joint, self._graph_reverse, self._graph_tangent)
        if any(g is not None for g in graphs):
            self._torch.cuda.synchronize(self.solver.device)
            for g in graphs:
                if g is not None:
                    g.reset()
        self._graph_joint = None
        self._graph_reverse = None
        self._graph_tangent = None

    def _can_use_graph(self, s: Solver) -> bool:
        # Derivative CUDA Graphs bake the device addresses of Runtime::gs[id].{x,y}.
        # Those addresses stay stable only across replays of the same internal
        # factor graph generation; eager factorizations or rebuilt factor graphs
        # allocate new tensor addresses and must not replay stale graphs.
        if self._captured_graph_gen != s._factor_graph_generation:
            self._invalidate_graphs()
            self._captured_graph_gen = s._factor_graph_generation
        return bool(s.gpu_risk_count == 0 and s._graph_captured)

    def _stage(self, pairs: tuple) -> None:
        s = self.solver
        for src, dst in pairs:
            s._ptr(src)
            if src.shape != dst.shape:
                raise ValueError(
                    f"workspace shape/rank is immutable (expected {tuple(dst.shape)}, "
                    f"got {tuple(src.shape)})"
                )
            dst.copy_(src)

    def _capture(self, fn):
        torch = self._torch
        s = self.solver
        t0 = time.perf_counter()
        stream = torch.cuda.Stream(device=s.device)
        stream.wait_stream(torch.cuda.current_stream(s.device))
        with torch.cuda.stream(stream):
            fn()
            fn()
        torch.cuda.current_stream(s.device).wait_stream(stream)
        torch.cuda.synchronize(s.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        torch.cuda.synchronize(s.device)
        self.capture_seconds += time.perf_counter() - t0
        return graph

    def _run_reverse(self) -> None:
        self.solver.reverse(self.left, self.right, out=self.gradient)

    def _run_tangent(self) -> None:
        self.solver.tangent(self.direction, out=self.schur_tangent)

    def _run_joint(self) -> None:
        self._run_reverse()
        self._run_tangent()

    def reverse(self, left, right, *, clone: bool = False):
        """Evaluate diagonal VJP only (borrowed internal buffer unless ``clone=True``)."""
        s = self._validate_owner()
        self._stage(((left, self.left), (right, self.right)))
        if self._can_use_graph(s):
            if self._graph_reverse is None:
                self._graph_reverse = self._capture(self._run_reverse)
            self._graph_reverse.replay()
            self.replays += 1
        else:
            self._run_reverse()
            self.eager_calls += 1
        return self.gradient.clone() if clone else self.gradient

    def tangent(self, direction, *, clone: bool = False):
        """Evaluate diagonal Schur JVP only (borrowed internal buffer unless ``clone=True``)."""
        s = self._validate_owner()
        self._stage(((direction, self.direction),))
        if self._can_use_graph(s):
            if self._graph_tangent is None:
                self._graph_tangent = self._capture(self._run_tangent)
            self._graph_tangent.replay()
            self.replays += 1
        else:
            self._run_tangent()
            self.eager_calls += 1
        return self.schur_tangent.clone() if clone else self.schur_tangent

    def evaluate(self, left, right, direction, *, clone: bool = False):
        """Evaluate VJP and Schur JVP together (borrowed internal buffers unless ``clone=True``)."""
        s = self._validate_owner()
        self._stage(((left, self.left), (right, self.right), (direction, self.direction)))
        if self._can_use_graph(s):
            if self._graph_joint is None:
                self._graph_joint = self._capture(self._run_joint)
            self._graph_joint.replay()
            self.replays += 1
        else:
            self._run_joint()
            self.eager_calls += 1
        if clone:
            return self.gradient.clone(), self.schur_tangent.clone()
        return self.gradient, self.schur_tangent

    def close(self) -> None:
        if not self.closed:
            self._invalidate_graphs()
            self._captured_graph_gen = -1
            self.handle = None
            self.closed = True

    def __enter__(self) -> "DerivativeWorkspace":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class SolverSession:
    """Owns one ``Solver`` and one ``DerivativeWorkspace`` with deterministic teardown order."""

    def __init__(self, plan, rank: int, **solver_options):
        self.solver = Solver(plan, **solver_options)
        try:
            self.workspace = DerivativeWorkspace(self.solver, rank)
        except BaseException:
            self.solver.close()
            raise

    def factor(self, values, *, capture: bool = True, clone: bool = False):
        """Factor ``values`` and return ``G`` (borrowed unless ``clone=True``)."""
        self.solver.factor(values, capture=capture)
        return self.solver.G.clone() if clone else self.solver.G

    def reverse(self, left, right, *, clone: bool = False):
        """Evaluate diagonal VJP on the latest factorization."""
        return self.workspace.reverse(left, right, clone=clone)

    def tangent(self, direction, *, clone: bool = False):
        """Evaluate diagonal Schur JVP on the latest factorization."""
        return self.workspace.tangent(direction, clone=clone)

    def evaluate(
        self, values, left, right, direction, *, clone: bool = False, capture: bool = True
    ):
        """Factor ``values`` and compute ``(G, grad, dS)`` in one call.

        Returned tensors are borrowed internal buffers overwritten by the next
        call unless ``clone=True``.
        """
        self.solver.factor(values, capture=capture)
        grad, dS = self.workspace.evaluate(left, right, direction, clone=clone)
        G = self.solver.G.clone() if clone else self.solver.G
        return G, grad, dS

    def close(self) -> None:
        self.workspace.close()
        self.solver.close()

    def __enter__(self) -> "SolverSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
