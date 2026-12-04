"""CPU-only regression tests: symbolic geometry, cache contracts, and ABI/version SSoT."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from porter import (
    ABI_VERSION,
    PLAN_REVISION,
    SYMBOLIC_SCHEMA,
    PortPlan,
    __version__,
    plan_summary,
)
from porter.cache_contract import check_pattern, contract, save_pattern

ROOT = Path(__file__).resolve().parents[1]


def make_laplacian(n: int = 17) -> sp.csr_matrix:
    t = sp.diags([-np.ones(n - 1), np.full(n, 4.0), -np.ones(n - 1)], [-1, 0, 1])
    mat = (sp.kron(sp.eye(n), t) + sp.kron(t, sp.eye(n))).tocsr().astype(np.complex128)
    mat.sort_indices()
    return mat


def test_version_and_abi_single_source_of_truth():
    header = (ROOT / "include/porter.h").read_text(encoding="utf-8")
    m_abi = re.search(r"#define\s+PORTER_ABI_VERSION\s+(\d+)", header)
    assert m_abi is not None
    assert int(m_abi.group(1)) == ABI_VERSION == 1

    codec = (ROOT / "src/symbolic_codec.h").read_text(encoding="utf-8")
    m_magic = re.search(r"MAGIC\s*=\s*0x([0-9a-fA-F]+)LL", codec)
    assert m_magic is not None
    magic_ascii = bytes.fromhex(m_magic.group(1)).decode("ascii")
    assert magic_ascii == f"PRTSYM{SYMBOLIC_SCHEMA:02d}"
    assert PLAN_REVISION == 1
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


@pytest.mark.parametrize("leaf_layout", ["short", "natural"])
def test_partition_child_maps_and_port_ordering(leaf_layout):
    a = make_laplacian(17)
    raw_ports = [288, 18, 0, 144, 8]
    plan = PortPlan(a, 17, raw_ports, leaf=4, leaf_layout=leaf_layout)

    # Ports are sorted ascending; input_port_indices maps original positions cleanly.
    np.testing.assert_array_equal(plan.ports, np.sort(raw_ports))
    np.testing.assert_array_equal(plan.ports[plan.input_port_indices], raw_ports)

    eliminated = np.concatenate([node.eliminated for node in plan.nodes])
    np.testing.assert_array_equal(np.sort(np.r_[eliminated, plan.ports]), np.arange(289))
    for node in plan.nodes:
        front = np.r_[node.eliminated, node.retained]
        for child in node.children:
            np.testing.assert_array_equal(front[node.child_positions[child.number]], child.retained)


def test_duplicate_ports_emit_warning():
    a = make_laplacian(17)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan = PortPlan(a, 17, [10, 5, 10, 20], leaf=4)
    assert len(caught) == 1
    np.testing.assert_array_equal(plan.ports, [5, 10, 20])


def test_cache_contract_and_csr_order_enforcement(tmp_path):
    a = make_laplacian(17)
    info, key = contract(a, 17, [3, 8, 3], {})
    assert info["abi"] == ABI_VERSION
    assert info["schema"] == SYMBOLIC_SCHEMA
    assert info["plan_revision"] == PLAN_REVISION

    with pytest.raises(ValueError, match="SciPy sparse"):
        contract(np.eye(289), 17, [3, 8], {})

    b = a.copy()
    b.data *= 1.01
    assert contract(b, 17, [3, 8, 3], {}) == (info, key)
    assert contract(a, 17, [8, 3, 3], {})[0] != info

    save_pattern(tmp_path / "pattern.npz", a)
    check_pattern(tmp_path / "pattern.npz", b)
    b.indices[[0, 1]] = b.indices[[1, 0]]
    with pytest.raises(ValueError, match="CSR entry order"):
        check_pattern(tmp_path / "pattern.npz", b)


def test_plan_summary_cpu():
    a = make_laplacian(17)
    plan = PortPlan(a, 17, [0, 18, 144, 288], leaf=4)
    summary = plan_summary(plan)
    assert summary["N"] == 289
    assert summary["ports"] == 4
    assert summary["root_response_bytes_c128"] == 16 * 4 * 4
    assert summary["hypothetical_one_full_field_bytes_c128"] == 16 * 289 * 4


def test_diagonal_csr_map_cpu():
    torch = pytest.importorskip("torch")
    from porter.torch import DiagonalCSRMap

    a = make_laplacian(17)
    plan = PortPlan(a, 17, [0, 18, 144, 288], leaf=4)
    dmap = DiagonalCSRMap(plan)
    assert dmap.host_indices.shape == (289,)
    np.testing.assert_allclose(a.data[dmap.host_indices], a.diagonal())
    base = torch.as_tensor(a.data, dtype=torch.complex128)
    delta = torch.arange(289, dtype=torch.float64)
    updated = dmap.apply(base, delta)
    np.testing.assert_allclose(updated.numpy()[dmap.host_indices], a.diagonal() + np.arange(289))
