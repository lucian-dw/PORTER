"""Atomic local cache for Format-1 integer symbolic plans.

Stores only integer topology metadata (never numerical matrices, factors,
CUDA pointers, or CUDA Graphs). Cache hits import a single binary blob onto GPU
and release host file mappings immediately after synchronous upload.
"""

from __future__ import annotations

import ctypes as C
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .cache_contract import check_pattern, contract, save_pattern
from .plan import PortPlan, normalize_ports
from .runtime import Solver


class NativePlan:
    """Lightweight host descriptor backed by a cached Format-1 symbolic blob."""

    is_native_cache = True

    def __init__(
        self,
        A,
        n: int,
        ports,
        stats: dict,
        group_summaries: list[dict],
        payload,
        *,
        warn_duplicates: bool = True,
    ):
        self.n, self.N = int(n), int(n) * int(n)
        self.ports, self.port_map, self.input_port_indices = normalize_ports(
            ports, self.N, warn_duplicates=warn_duplicates, stacklevel=4
        )
        self.indices = np.array(A.indices, copy=True)
        self.indptr = np.array(A.indptr, copy=True)
        self.num_groups = int(stats["groups"])
        self.num_nodes = int(stats["nodes"])
        self.stats = dict(stats)
        self.group_summaries = list(group_summaries)
        self._payload = payload

    def configure(self, solver: Solver) -> None:
        if self._payload is None:
            raise RuntimeError("Cached symbolic payload has already been released")
        rc = solver.lib.porter_symbolic_import(
            solver.handle, C.c_void_p(self._payload.ctypes.data), self._payload.nbytes
        )
        if rc:
            raise RuntimeError(solver.lib.porter_error().decode())

    def release_payload(self) -> None:
        """Close/release any host memmap once GPU import has synchronized."""
        if self._payload is not None:
            mmap_obj = getattr(self._payload, "_mmap", None)
            self._payload = None
            if mmap_obj is not None:
                mmap_obj.close()


def export_symbolic(solver: Solver) -> np.ndarray:
    size = C.c_int64()
    rc = solver.lib.porter_symbolic_export(solver.handle, None, 0, C.byref(size))
    if rc:
        raise RuntimeError(solver.lib.porter_error().decode())
    payload = np.empty(size.value, dtype=np.uint8)
    rc = solver.lib.porter_symbolic_export(
        solver.handle, C.c_void_p(payload.ctypes.data), payload.nbytes, C.byref(size)
    )
    if rc:
        raise RuntimeError(solver.lib.porter_error().decode())
    return payload


def _same_publication(existing: dict, candidate: dict) -> bool:
    for key in ("contract", "key", "bytes", "group_summaries"):
        if existing.get(key) != candidate.get(key):
            return False

    def structural_stats(meta: dict) -> dict:
        return {k: v for k, v in meta["stats"].items() if k != "symbolic_seconds"}

    return structural_stats(existing) == structural_stats(candidate)


def native_solver(
    A,
    n: int,
    ports,
    cache_dir: str | Path,
    library: str | Path | None = None,
    *,
    risk_threshold: float = 1000.0,
    **options,
) -> tuple[Solver, NativePlan, dict]:
    """Load or build-and-cache a symbolic plan, returning ``(solver, plan, receipt)``."""
    import torch

    start = time.perf_counter()
    info, key = contract(A, n, ports, options)
    cache = Path(cache_dir).resolve()
    path = cache / key
    hit = (path / "manifest.json").is_file()
    receipt = dict(cache_hit=hit, key=key, path=str(path), contract=info)

    if hit:
        meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if meta["contract"] != info or meta["key"] != key:
            raise ValueError("Native cache contract mismatch")
        check_pattern(path / "pattern.npz", A)
        blob_file = path / "symbolic.bin"
        if blob_file.stat().st_size != meta["bytes"]:
            raise ValueError("Native cache length mismatch")
        payload = np.memmap(blob_file, mode="r", dtype=np.uint8)
        plan = NativePlan(
            A, n, ports, meta["stats"], meta["group_summaries"], payload, warn_duplicates=True
        )
        receipt["load_seconds"] = time.perf_counter() - start
        t = time.perf_counter()
        try:
            solver = Solver(plan, library=library, risk_threshold=risk_threshold)
            torch.cuda.synchronize(solver.device)
        finally:
            plan.release_payload()
        receipt["configure_seconds"] = time.perf_counter() - t
    else:
        t = time.perf_counter()
        raw = PortPlan(A, n, ports, **info["options"])
        receipt["plan_build_seconds"] = time.perf_counter() - t
        t = time.perf_counter()
        solver = Solver(raw, library=library, risk_threshold=risk_threshold)
        try:
            torch.cuda.synchronize(solver.device)
            receipt["configure_seconds"] = time.perf_counter() - t
            t = time.perf_counter()
            payload = export_symbolic(solver)
            receipt["export_seconds"] = time.perf_counter() - t
            meta = dict(
                contract=info,
                key=key,
                stats=raw.stats,
                group_summaries=raw.group_summaries,
                bytes=int(payload.nbytes),
            )
            cache.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=".native-plan-", dir=cache)).resolve()
            try:
                save_pattern(temporary / "pattern.npz", A)
                with (temporary / "symbolic.bin").open("wb") as f:
                    f.write(memoryview(payload))
                    f.flush()
                    os.fsync(f.fileno())
                with (temporary / "manifest.json").open("w", encoding="utf-8") as f:
                    json.dump(meta, f, sort_keys=True)
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.rename(temporary, path)
                except OSError:
                    if not (path / "manifest.json").is_file():
                        raise
                    existing = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                    if not _same_publication(existing, meta):
                        raise ValueError("Concurrent cache publication differs")
                    check_pattern(path / "pattern.npz", A)
                    meta = existing
            finally:
                if temporary.exists():
                    if temporary.parent != cache or not temporary.name.startswith(".native-plan-"):
                        raise RuntimeError("Unexpected temporary cache path")
                    shutil.rmtree(temporary)
            # Duplicate-port warning was already emitted by PortPlan above.
            plan = NativePlan(
                A, n, ports, meta["stats"], meta["group_summaries"], payload=None,
                warn_duplicates=False,
            )
            solver.plan = plan
            receipt["load_seconds"] = 0.0
            receipt["compile_and_publish_seconds"] = time.perf_counter() - start
        except BaseException:
            solver.close()
            raise

    receipt.update(bytes=meta["bytes"], total_seconds=time.perf_counter() - start)
    return solver, plan, receipt
