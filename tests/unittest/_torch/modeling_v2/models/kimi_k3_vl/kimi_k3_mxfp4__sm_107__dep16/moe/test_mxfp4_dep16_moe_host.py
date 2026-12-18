# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the MoE block's host logic: the FGS slot of each MoE layer, the prefill chunk plan, the counted-write
workspace layout, the one-sided all-to-all layout entry (a host op) and the vote before the exchange setup."""

from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import (  # noqa: E402
    moe,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.moe import (  # noqa: E501, E402
    comm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe import (  # noqa: E501, E402
    ep_dispatch_combine as exchange,
)

pytestmark = pytest.mark.cpu_only

_HIDDEN, _TOP_K = 3584, 16


@pytest.mark.parametrize("count", range(2, 8))
def test_neighbouring_moe_layers_never_share_a_slot(count) -> None:
    slots = [moe._slot_index(i, count) for i in range(count)]
    assert set(slots) <= ({0, 1, 2} if count % 2 else {0, 1})
    # Layer i writes its slot while it re-arms layer i - 1's; the first layer follows the last of the previous forward.
    for i in range(count):
        mine, prev = moe._slots_of(i, count)
        assert mine == slots[i] and prev == slots[(i - 1) % count]
        assert mine != prev, f"layer {i} of {count} re-arms the slot it writes"


@pytest.mark.parametrize(
    "rows_per_rank, chunks",
    [((300, 300, 300, 300), 2), ((5, 1, 9, 2), 3), ((4096, 1, 17, 2), 4)],
)
def test_chunk_plan(rows_per_rank, chunks) -> None:
    # The block pads every rank to the largest count before it plans when a rank has no rows.
    for rank, rows in enumerate(rows_per_rank):
        plan = moe.chunk_plan(chunks, list(rows_per_rank), rank)
        assert sum(plan.sizes) == rows and len(plan.sizes) == chunks
        assert plan.sizes == sorted(plan.sizes, reverse=True)
        assert plan.used == [n != 0 for n in plan.sizes]
        for c, counts in enumerate(plan.exchange_rows):
            # The one-sided all-to-all takes no rank without rows; every rank sees the same counts.
            assert all(n > 0 for n in counts)
            assert all(n <= -(-r // chunks) for n, r in zip(counts, rows_per_rank))
            assert counts == moe.chunk_plan(chunks, list(rows_per_rank), 0).exchange_rows[c]
            assert counts[rank] == (plan.sizes[c] if plan.used[c] else plan.sizes[0])


@pytest.mark.parametrize("ep, lpc", [(4, False), (16, False), (16, True)])
def test_cft_layout(ep, lpc) -> None:
    base = 1 << 20
    lay = comm.cft_layout(ep, 128, _TOP_K, _HIDDEN, lpc, base=base)
    regions = [
        (name, getattr(lay, name))
        for name in lay._fields
        if name not in ("combine_recv_size", "max_tokens", "size")
    ]
    offsets = [off for _, off in regions]
    assert offsets == sorted(offsets) and offsets[0] == base
    for name in ("dispatch_payload", "combine_input", "combine_recv"):
        assert getattr(lay, name) % 256 == 0, name
    tokens = ep * 128
    assert lay.combine_recv_size >= tokens * _HIDDEN * (1 if lpc else 2)
    assert lay.combine_recv + lay.combine_recv_size <= base + lay.size
    assert lay.combine_recv - lay.combine_input >= tokens * _HIDDEN * 2
    with pytest.raises(ValueError):
        comm.cft_layout(ep, 128, _TOP_K, _HIDDEN, lpc, base=base + 128)


def _region_bytes(ep: int, max_tokens: int) -> tuple:
    """The dispatch and combine-input bytes the K3 exchange plans (BF16, MXFP8 payloads)."""

    def pad128(n: int) -> int:
        return (n + 127) // 128 * 128

    tokens = ep * max_tokens
    activations = pad128(tokens * _HIDDEN * 2)
    quantized = pad128(tokens * _HIDDEN) + pad128(tokens * ((_HIDDEN + 15) // 16) * 4)
    dispatch = max(activations, quantized) + 2 * pad128(tokens * _TOP_K * 4)
    combine = tokens * _HIDDEN * 2
    return dispatch, combine


_layout = exchange.moe_a2a_get_workspace_layout


@pytest.mark.parametrize("cell", _layout.CELLS, ids=[c.why for c in _layout.CELLS])
def test_one_sided_workspace_layout_cells(cell) -> None:
    spec = cell.spec
    args = (spec["ep"], spec["max_tokens"], _TOP_K, *_region_bytes(**spec))
    got = _layout(*args)
    assert got.equal(_layout.reference(*args)), (got.tolist(), _layout.reference(*args).tolist())


@pytest.mark.parametrize(
    "votes, reason",
    [
        ([(None, 128)] * 4, None),
        ([(None, 128), (None, 0)] * 2, "TRTLLM_KIMI_K3_FGS"),
        ([(None, 128), ("no NVLink fabric", 0)] * 2, "no NVLink fabric"),
    ],
    ids=["agree", "fgs_differs", "no_fabric"],
)
def test_ranks_agree_on_the_exchange_before_setup(monkeypatch, votes, reason) -> None:
    comm = SimpleNamespace(allgather=lambda vote: votes)
    monkeypatch.setattr(exchange.MnnvlMemory, "get_comm", lambda mapping: comm)
    monkeypatch.setattr(exchange, "_local_one_sided_mismatch", lambda mapping: None)
    got = exchange._one_sided_unavailable(None, 128)
    assert (got is None) if reason is None else (reason in got)
