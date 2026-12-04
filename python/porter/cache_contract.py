"""Local symbolic cache compatibility contract.

Increment PLAN_REVISION in _version.py whenever ordering or native symbolic
metadata interpretation changes. The short CRC32 bucket key is a directory
locator only; exact CSR sparsity and ordered port checks gate every reuse.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from ._version import ABI_VERSION, PLAN_REVISION, SYMBOLIC_SCHEMA
from .plan import _integer, validate_csr_matrix

DEFAULTS = dict(leaf=12, quantum=8, leaf_layout="short")


def contract(A, n: int, ports, options: dict) -> tuple[dict, str]:
    n = _integer("n", n, 3)
    validate_csr_matrix(A, n)
    if set(options) - DEFAULTS.keys():
        raise ValueError(
            f"Unknown symbolic-plan option(s): {sorted(set(options) - DEFAULTS.keys())}"
        )
    opts = DEFAULTS | options
    info = dict(
        schema=SYMBOLIC_SCHEMA,
        abi=ABI_VERSION,
        plan_revision=PLAN_REVISION,
        layout="linear-topology",
        n=int(n),
        nnz=int(A.nnz),
        ports=np.asarray(ports, dtype=np.int64).tolist(),
        options=opts,
    )
    locator = zlib.crc32(json.dumps(info, sort_keys=True).encode("utf-8"))
    return info, f"n{n}-nnz{A.nnz}-{locator:08x}"


def save_pattern(path: str | Path, A) -> None:
    np.savez(path, indices=A.indices, indptr=A.indptr)


def check_pattern(path: str | Path, A) -> None:
    with np.load(path, allow_pickle=False) as saved:
        if not (
            np.array_equal(saved["indices"], A.indices)
            and np.array_equal(saved["indptr"], A.indptr)
        ):
            raise ValueError("CSR entry order differs from cached plan; use a new cache directory")
