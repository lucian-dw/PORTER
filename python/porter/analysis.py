"""Symbolic work and storage accounting for PortPlan and NativePlan.

These counts are analytical proxies rather than measured GPU FLOPs or peak
device memory: the runtime uses short-axis block-Thomas leaves, padded batches,
dual transfer tapes, and data-dependent factored risk paths.

Note on proxy formulas:
    - ``dense_front_polynomial`` here sums ``b * (e^3 + e^2 c + e c^2)`` as a
      scale-free frontal work indicator.
    - ``PortPlan.stats["operation_proxy"]`` weights the same terms by the
      complex multiplication prefactors ``(2/3 e^3 + 5 e^2 c + 7 e c^2)`` for
      one fresh factor + one diagonal VJP + one diagonal JVP.
"""

from __future__ import annotations

import operator


def plan_summary(plan, *, seed_rank: int | None = None) -> dict:
    """Return analytical symbolic work and storage accounting for a ``PortPlan`` or ``NativePlan``.

    ``seed_rank`` defaults to ``len(plan.ports)`` and scales only the reference
    ``hypothetical_one_full_field_bytes_c128`` comparison metric.
    """
    m = len(plan.ports)
    if seed_rank is None:
        rank = m
    else:
        if isinstance(seed_rank, bool):
            raise ValueError("seed_rank must be a positive integer")
        try:
            rank = operator.index(seed_rank)
        except TypeError as exc:
            raise ValueError("seed_rank must be a positive integer") from exc
        if rank <= 0:
            raise ValueError("seed_rank must be a positive integer")

    groups = []
    for g in plan.group_summaries:
        b, e, c = int(g["batch"]), int(g["e"]), int(g["c"])
        groups.append(
            dict(
                group=int(g["group"]),
                depth=int(g["depth"]),
                batch=b,
                e=e,
                c=c,
                is_leaf=bool(g["is_leaf"]),
                dense_front_polynomial=b * (e**3 + e * e * c + e * c * c),
                transfer_tape_bytes_c128=2 * b * e * c * 16,
                packed_front_bytes_c128=b * (e + c) ** 2 * 16,
                schur_bytes_c128=b * c * c * 16,
                padded_eliminated_slots=b * e,
                actual_eliminated_slots=int(g["actual_eliminated_slots"]),
                padded_retained_slots=b * c,
                actual_retained_slots=int(g["actual_retained_slots"]),
            )
        )
    return dict(
        interpretation="Symbolic counts, not measured FLOPs/traffic or GPU peak memory",
        N=int(plan.N),
        ports=m,
        nodes=int(plan.stats["nodes"]),
        groups=len(groups),
        max_padded_front=max(g["e"] + g["c"] for g in groups),
        dense_front_work_proxy=m**3 + sum(g["dense_front_polynomial"] for g in groups),
        transfer_tape_bytes_c128=sum(g["transfer_tape_bytes_c128"] for g in groups),
        root_response_bytes_c128=16 * m * m,
        hypothetical_one_full_field_bytes_c128=16 * int(plan.N) * rank,
        storage_excludes="LU/workspaces, graph pools, allocator fragmentation, and caller arrays",
        per_group=groups,
    )
