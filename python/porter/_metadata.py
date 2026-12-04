"""One-time emission of PortPlan host metadata across the C ABI.

Child-to-parent group row maps (row0, row1) pack the child link index into the
upper 32 bits and the flat child retained slot into the lower 32 bits:
    packed = (int64(link_index) << 32) | uint32(child_slot)
matching src/frontal.cu (kMaxGroupLinks = 32).
"""

from __future__ import annotations

import numpy as np

MAX_GROUP_LINKS = 32


def array(x) -> np.ndarray:
    """Return a flat contiguous host int64 array preserving entry order."""
    return np.ascontiguousarray(x, dtype=np.int64).ravel()


def emit_metadata(solver, plan) -> None:
    parent = np.full(len(plan.nodes), -1, np.int64)
    solver._index(-1, "stencil", plan.csr_lookup)
    for nd in plan.nodes:
        for ch in nd.children:
            parent[ch.number] = nd.number
    for key, val in dict(
        ports=plan.ports,
        pp_src=plan.pp_src,
        pp_dst=plan.pp_dst,
        # "numbers" = group-ordered elimination-tree node ids for host risk scoring.
        numbers=[nd.number for g in plan.groups for nd in g["nodes"]],
    ).items():
        solver._index(-1, key, val)

    for gid, g in enumerate(plan.groups):
        b, e, c, f = len(g["nodes"]), g["e"], g["c"], g["f"]
        if len(g["links"]) > MAX_GROUP_LINKS:
            raise ValueError(
                f"Group {gid} has {len(g['links'])} child links, exceeding "
                f"the native limit MAX_GROUP_LINKS={MAX_GROUP_LINKS}"
            )
        block = 1
        if not g["links"]:
            # Power-of-two block-Thomas panel width bounding the leaf bandwidth.
            block = 1 << (max(nd.bandwidth for nd in g["nodes"]) - 1).bit_length()
        solver._call("group", gid, b, e, c, g["depth"], block)

        ret = np.full((b, c), plan.N, np.int64)
        elim = np.full((b, e), plan.N, np.int64)
        for nd in g["nodes"]:
            ret[nd.batch, : len(nd.retained)] = nd.retained
            elim[nd.batch, : len(nd.eliminated)] = nd.eliminated
        solver._index(gid, "ret", ret)
        solver._index(gid, "elim", elim)

        rowmaps = np.full((2, b * f), -1, np.int64)
        slotcounts = np.zeros(b, np.int64)
        for li, (ch, dst, src) in enumerate(g["links"]):
            d, s = array(dst), array(src)
            cg = plan.groups[ch]
            pos = np.full(len(cg["nodes"]) * cg["c"], -1, np.int64)
            pos[s] = d
            solver._call("link_linear", gid, ch, solver._host(pos), len(pos))
            for ba in np.unique(d // f):
                slot = slotcounts[ba]
                if slot >= 2:
                    raise ValueError("Linear topology layout requires a binary elimination tree")
                keep = d // f == ba
                rowmaps[slot, d[keep]] = (np.int64(li) << np.int64(32)) + s[keep]
                slotcounts[ba] += 1
        solver._index(gid, "row0", rowmaps[0])
        solver._index(gid, "row1", rowmaps[1])

    child_parents: list[int] = []
    child_ids: list[int] = []
    positions: list[np.ndarray] = []
    for nd in plan.nodes:
        solver._call(
            "node",
            nd.number,
            nd.group,
            nd.batch,
            int(parent[nd.number]),
            len(nd.eliminated),
            len(nd.retained),
        )
        for ch in nd.children:
            child_parents.append(nd.number)
            child_ids.append(ch.number)
            positions.append(nd.child_positions[ch.number])
    if positions:
        offsets = array(np.r_[0, np.cumsum([len(x) for x in positions])])
        pos = array(np.concatenate(positions))
        parents_arr, children_arr = array(child_parents), array(child_ids)
        solver._call(
            "children",
            solver._host(parents_arr),
            solver._host(children_arr),
            solver._host(offsets),
            solver._host(pos),
            len(parents_arr),
            len(pos),
        )
    solver._call("root", plan.root.group, plan.root.batch, plan.root.number)
