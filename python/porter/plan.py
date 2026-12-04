"""Host-only nested-dissection symbolic plan for 2D local 9-point stencils.

Constructs only integer geometry, elimination ordering, and CSR/topology index
maps on CPU. All numerical factorization and differentiation execute on GPU via
the native PORTER shared library. See NOTICE for attribution of the four-block
frontal layout.
"""

from __future__ import annotations

import operator
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class Node:
    number: int
    depth: int
    eliminated: np.ndarray
    retained: np.ndarray
    children: list["Node"] = field(default_factory=list)
    group: int = -1
    batch: int = -1
    bandwidth: int = 1
    child_positions: dict[int, np.ndarray] = field(default_factory=dict)


def _integer(name: str, value, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if iv < minimum or iv > np.iinfo(np.int32).max:
        raise ValueError(f"{name} is outside the supported int32 range")
    return int(iv)


def validate_csr_matrix(A, n: int) -> None:
    """Validate that ``A`` is a canonical sorted ``(n*n, n*n)`` SciPy CSR matrix."""
    if not sp.issparse(A):
        raise ValueError("A must be a SciPy sparse matrix or array")
    if getattr(A, "format", None) != "csr":
        raise ValueError("A must already be CSR: format conversion would reorder values")
    num_unknowns = n * n
    if num_unknowns > np.iinfo(np.int32).max or A.nnz > np.iinfo(np.int32).max:
        raise ValueError("grid/CSR indices exceed the native int32 lookup limit")
    if A.shape != (num_unknowns, num_unknowns):
        raise ValueError("Expected square (n*n, n*n) matrix for an n-by-n grid, n >= 3")
    if not A.has_canonical_format:
        raise ValueError(
            "CSR matrix must have sorted unique indices; call A.sum_duplicates(); "
            "A.sort_indices() before planning and preserve that entry order"
        )


def normalize_ports(
    ports, num_unknowns: int, *, warn_duplicates: bool = True, stacklevel: int = 3
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """Validate, deduplicate, and sort port indices into ascending global order."""
    port_array = np.asarray(ports)
    if port_array.ndim != 1 or port_array.dtype.kind not in "iu":
        raise ValueError("ports must be a one-dimensional integer sequence")
    if port_array.size and (np.any(port_array < 0) or np.any(port_array >= num_unknowns)):
        raise ValueError("Invalid port indices: out of [0, n*n) range")
    port_int64 = port_array.astype(np.int64, copy=False)
    sorted_ports = np.unique(port_int64)
    if warn_duplicates and len(sorted_ports) != len(port_int64):
        warnings.warn(
            "Duplicate entries in `ports` were deduplicated and sorted into "
            "ascending grid-index order (`plan.ports`).",
            UserWarning,
            stacklevel=stacklevel,
        )
    if len(sorted_ports) == 0 or len(sorted_ports) >= num_unknowns:
        raise ValueError("ports must be non-empty and strictly smaller than n*n")
    port_map = {int(v): i for i, v in enumerate(sorted_ports)}
    input_port_indices = np.array([port_map[int(v)] for v in port_int64], dtype=np.int64)
    return sorted_ports, port_map, input_port_indices


def _operation_proxy_term(e: int, c: int) -> float:
    # Complex multiplication proxy for fresh factor + one VJP + one JVP.
    return (2.0 / 3.0) * e**3 + 5.0 * e * e * c + 7.0 * e * c * c


class PortPlan:
    """Immutable host symbolic plan for an n x n 2D local 9-point CSR matrix.

    Important port-ordering contract:
        Input ``ports`` are deduplicated and sorted in ascending global grid
        index order via ``np.unique``. All solver port matrices and vectors
        (``solver.G``, ``left``, ``right``, ``dS``) are indexed in this sorted
        ``plan.ports`` order, NOT the caller's original input order. Use
        ``plan.port_map`` or ``plan.input_port_indices`` to map back and forth
        between physical sensor ordering and ``plan.ports``.
    """

    def __init__(
        self,
        A,
        n: int,
        ports,
        *,
        leaf: int = 12,
        quantum: int = 8,
        leaf_layout: str = "short",
    ):
        start = time.perf_counter()
        n = _integer("n", n, 3)
        leaf = _integer("leaf", leaf, 1)
        quantum = _integer("quantum", quantum, 1)
        if leaf_layout not in ("natural", "short"):
            raise ValueError("leaf_layout must be 'natural' or 'short'")
        validate_csr_matrix(A, n)

        self.n, self.N = n, n * n
        self.ports, self.port_map, self.input_port_indices = normalize_ports(
            ports, self.N, warn_duplicates=True, stacklevel=3
        )
        rr, cols = self._validate_stencil(A)
        self.port_flag = np.zeros(self.N, dtype=bool)
        self.port_flag[self.ports] = True
        self.indptr, self.indices = A.indptr.copy(), A.indices.copy()

        self.nodes: list[Node] = []
        self.root = self._build_node(0, n, 0, n, 0, leaf, leaf_layout)
        self._verify_partition()
        self._build_groups(quantum)
        self._build_csr_and_links(A, rr, cols)
        self._build_summaries(leaf, quantum, leaf_layout, time.perf_counter() - start)

    def _validate_stencil(self, A) -> tuple[np.ndarray, np.ndarray]:
        rr = np.repeat(np.arange(self.N, dtype=np.int64), np.diff(A.indptr))
        cols = A.indices.astype(np.int64, copy=False)
        if np.any(np.abs(rr // self.n - cols // self.n) > 1) or np.any(
            np.abs(rr % self.n - cols % self.n) > 1
        ):
            raise ValueError(
                "Only local 2D 9-point (nearest + diagonal neighbour) stencils are supported"
            )
        return rr, cols

    def _rectangle(self, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
        return (
            np.arange(x0, x1, dtype=np.int64)[:, None] * self.n + np.arange(y0, y1, dtype=np.int64)
        ).ravel()

    def _build_node(
        self, x0: int, x1: int, y0: int, y1: int, depth: int, leaf: int, leaf_layout: str
    ) -> Node:
        n = self.n
        box = self._rectangle(x0, x1, y0, y1)
        boundary = []
        ya, yb = max(0, y0 - 1), min(n, y1 + 1)
        if x0:
            boundary.append(self._rectangle(x0 - 1, x0, ya, yb))
        if x1 < n:
            boundary.append(self._rectangle(x1, x1 + 1, ya, yb))
        if y0:
            boundary.append(self._rectangle(x0, x1, y0 - 1, y0))
        if y1 < n:
            boundary.append(self._rectangle(x0, x1, y1, y1 + 1))
        boundary.append(box[self.port_flag[box]])
        kept = np.unique(np.concatenate(boundary))

        children: list[Node] = []
        bandwidth = 1
        if max(x1 - x0, y1 - y0) <= leaf:
            elim = box[~self.port_flag[box]]
            width = min(x1 - x0, y1 - y0) if leaf_layout == "short" else (y1 - y0)
            bandwidth = width + 1 if len(elim) else 1
            if leaf_layout == "short" and x1 - x0 < y1 - y0:
                elim = elim[np.lexsort((elim // n, elim % n))]
        else:
            axis = 0 if (x1 - x0) >= (y1 - y0) else 1
            mid = (x0 + x1) // 2 if axis == 0 else (y0 + y1) // 2
            if axis == 0:
                if mid > x0:
                    children.append(self._build_node(x0, mid, y0, y1, depth + 1, leaf, leaf_layout))
                if mid + 1 < x1:
                    children.append(
                        self._build_node(mid + 1, x1, y0, y1, depth + 1, leaf, leaf_layout)
                    )
                sep = self._rectangle(mid, mid + 1, y0, y1)
                elim = sep[~self.port_flag[sep]]
            else:
                if mid > y0:
                    children.append(self._build_node(x0, x1, y0, mid, depth + 1, leaf, leaf_layout))
                if mid + 1 < y1:
                    children.append(
                        self._build_node(x0, x1, mid + 1, y1, depth + 1, leaf, leaf_layout)
                    )
                sep = self._rectangle(x0, x1, mid, mid + 1)
                elim = sep[~self.port_flag[sep]]

        node = Node(len(self.nodes), depth, elim, kept, children, bandwidth=bandwidth)
        self.nodes.append(node)
        return node

    def _verify_partition(self) -> None:
        if not np.array_equal(self.root.retained, self.ports):
            raise RuntimeError("root does not retain exactly the requested ports")
        elim_all = np.concatenate([nd.eliminated for nd in self.nodes])
        if len(elim_all) + len(self.ports) != self.N or len(np.unique(elim_all)) != len(elim_all):
            raise RuntimeError("invalid symbolic elimination partition")

    def _build_groups(self, quantum: int) -> None:
        buckets: dict[tuple[int, int, int], list[Node]] = {}
        for nd in self.nodes:
            e_pad = max(1, ((len(nd.eliminated) + quantum - 1) // quantum) * quantum)
            c_pad = max(1, ((len(nd.retained) + quantum - 1) // quantum) * quantum)
            buckets.setdefault((nd.depth, e_pad, c_pad), []).append(nd)

        self.groups: list[dict] = []
        # Deepest level first; independent groups within the same level execute in parallel.
        for (d, e, c), nodes in sorted(buckets.items(), key=lambda x: (-x[0][0], x[0][1], x[0][2])):
            gid = len(self.groups)
            for b, nd in enumerate(nodes):
                nd.group = gid
                nd.batch = b
            self.groups.append(dict(depth=d, e=e, c=c, f=e + c, nodes=nodes, links=[]))

    def _build_csr_and_links(self, A, rr: np.ndarray, cols: np.ndarray) -> None:
        # Direct O(nnz) 9-point lookup table mapping (row, 3x3 offset) -> CSR data slot.
        offsets = (cols // self.n - rr // self.n + 1) * 3 + (cols % self.n - rr % self.n + 1)
        self.csr_lookup = np.full((self.N, 9), -1, np.int64)
        self.csr_lookup[rr, offsets] = np.arange(A.nnz, dtype=np.int64)

        links: dict[tuple[int, int, int], list[list[np.ndarray]]] = {}
        position_packets: list[tuple[Node, int, np.ndarray]] = []
        for nd in self.nodes:
            g = self.groups[nd.group]
            e, f = g["e"], g["f"]
            nd.child_positions = {}
            front = np.r_[nd.eliminated, nd.retained]
            order = np.argsort(front)
            sorted_front = front[order]
            for side, ch in enumerate(nd.children):
                cg = self.groups[ch.group]
                child_c = cg["c"]
                position = order[np.searchsorted(sorted_front, ch.retained)]
                idx = np.where(
                    position < len(nd.eliminated),
                    position,
                    position - len(nd.eliminated) + e,
                )
                position_packets.append(
                    (nd, ch.number, np.where(idx < e, idx, idx - e + len(nd.eliminated)))
                )
                q = len(idx)
                key = (nd.group, ch.group, side)
                ds = nd.batch * f + idx
                sr = ch.batch * child_c + np.arange(q, dtype=np.int64)
                links.setdefault(key, [[], []])
                links[key][0].append(ds)
                links[key][1].append(sr)

        packed = (
            np.concatenate([v for _, _, v in position_packets])
            if position_packets
            else np.empty(0, dtype=np.int64)
        )
        offset = 0
        for nd, ch_num, v in position_packets:
            nd.child_positions[ch_num] = packed[offset : offset + len(v)]
            offset += len(v)
        for (pg, cg, _side), (ds, sr) in links.items():
            self.groups[pg]["links"].append((cg, np.concatenate(ds), np.concatenate(sr)))

        ap_ports = sp.csr_matrix(
            (np.arange(A.nnz, dtype=np.int64), self.indices, self.indptr), shape=A.shape
        )
        pp = ap_ports[self.ports][:, self.ports].tocoo()
        self.pp_src = np.ascontiguousarray(pp.data, dtype=np.int64)
        self.pp_dst = np.ascontiguousarray(pp.row * len(self.ports) + pp.col, dtype=np.int64)

    def _build_summaries(self, leaf: int, quantum: int, leaf_layout: str, elapsed: float) -> None:
        self.seconds = elapsed
        self.group_summaries = [
            dict(
                group=gid,
                depth=int(g["depth"]),
                batch=len(g["nodes"]),
                e=int(g["e"]),
                c=int(g["c"]),
                is_leaf=not bool(g["links"]),
                actual_eliminated_slots=sum(len(nd.eliminated) for nd in g["nodes"]),
                actual_retained_slots=sum(len(nd.retained) for nd in g["nodes"]),
            )
            for gid, g in enumerate(self.groups)
        ]
        self.stats = dict(
            unknowns=self.N,
            ports=len(self.ports),
            nodes=len(self.nodes),
            groups=len(self.groups),
            leaf=leaf,
            quantum=quantum,
            ordering="balanced",
            leaf_layout=leaf_layout,
            symbolic_seconds=self.seconds,
            max_front=max(g["f"] for g in self.groups),
            transfer_elements=sum(len(g["nodes"]) * g["e"] * g["c"] * 2 for g in self.groups),
            largest_group_elements=max(len(g["nodes"]) * g["f"] ** 2 for g in self.groups),
            operation_proxy=sum(
                len(g["nodes"]) * _operation_proxy_term(g["e"], g["c"]) for g in self.groups
            ),
        )
