# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side planning of the sm_103 DEP ModelCore's sparse attention, CPU only: the Q8KV4 decode indexer's
cost-aware page partition, the decode producer's cache-layout check and the Q8KV4 decode's layout gate, also through
its entry points."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        cost_partition,
        producer,
        q8kv4_decode,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

PAGE = cost_partition.PAGE_TOKENS


def _virtual_cost(lengths, starts, cost, max_pages):
    """Each share's cost: its pages plus `cost` per request boundary strictly inside it."""
    counts = cost_partition.page_counts(lengths, max_pages)
    firsts = []
    page = 0
    for count in counts:
        if count > 0:
            firsts.append(page)
        page += count
    costs = []
    for begin, end in zip(starts, starts[1:]):
        inner = sum(1 for first in firsts if begin < first < end)
        costs.append(end - begin + cost * inner)
    return costs


@pytest.mark.parametrize(
    "lengths",
    [[PAGE * 900 + 1, PAGE * 3, 1, PAGE * 2000 + 64, PAGE * 17], [8] * 8],
    ids=["mixed", "short"],
)
@pytest.mark.parametrize("workers", [1, 304])
def test_zero_cost_is_the_equal_partition(lengths, workers):
    starts = cost_partition.share_starts(lengths, workers=workers, cost=0, max_pages=16384)
    total = sum(cost_partition.page_counts(lengths, 16384))
    quotient, remainder = divmod(total, workers)
    assert starts == [w * quotient + min(w, remainder) for w in range(workers)] + [total]


@pytest.mark.parametrize(
    "lengths",
    [[PAGE * 900 + 1, PAGE * 3, 1, PAGE * 2000 + 64, PAGE * 17], [PAGE * 8193] * 24],
    ids=["mixed", "long"],
)
@pytest.mark.parametrize("workers", [7, 304])
@pytest.mark.parametrize("cost", [1, 1024])
def test_cost_partition_shares(lengths, workers, cost):
    max_pages = 16384
    starts = cost_partition.share_starts(lengths, workers=workers, cost=cost, max_pages=max_pages)
    total = sum(cost_partition.page_counts(lengths, max_pages))
    assert len(starts) == workers + 1
    assert starts[0] == 0 and starts[-1] == total
    assert all(a <= b for a, b in zip(starts, starts[1:]))
    nonempty = sum(1 for c in cost_partition.page_counts(lengths, max_pages) if c > 0)
    bound = math.ceil((total + cost * max(nonempty - 1, 0)) / workers)
    assert max(_virtual_cost(lengths, starts, cost, max_pages)) <= bound


def test_page_counts_clamp():
    assert cost_partition.page_counts([0, 1, PAGE, PAGE + 1, PAGE * 3 + 7], 2) == [0, 0, 0, 1, 2]


def _caches(pages=6, heads=4):
    kv_data = torch.empty((pages, 2, heads, 128, 64), dtype=torch.uint8)
    kv_scale = torch.empty((pages, 2, heads, 128, 8), dtype=torch.uint8)
    index_k = torch.empty((pages, 1, 128, 72), dtype=torch.uint8)
    return kv_data, kv_scale, index_k


def test_producer_takes_only_the_nvfp4_pools():
    kv_data, kv_scale, index_k = _caches()
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k, 4) is None
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k, 8) is not None
    fp8_index = torch.empty((6, 1, 128, 128), dtype=torch.uint8)
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, fp8_index, 4) is not None
    assert producer.cache_layout_decline_reason(kv_data, kv_scale, index_k[:5], 4) is not None


def _decode_operands(pages=4, kv_heads=4, total_q=3, q_heads=64):
    """CPU operands laid out as the served pool and the attention module hand them to the Q8KV4 decode."""
    q = torch.empty(total_q, q_heads, 128, dtype=torch.uint8)
    output = torch.empty(total_q, q_heads, 128, dtype=torch.bfloat16)
    k = torch.empty(pages, kv_heads, 128, 64, dtype=torch.uint8)
    v = torch.empty_like(k)
    k_scale = torch.empty(pages, kv_heads, 128, 8, dtype=torch.uint8)
    v_scale = torch.empty_like(k_scale)
    return q, output, k, v, k_scale, v_scale


def _offset(t, nbytes):
    """A view of `t`'s shape and strides that starts `nbytes` into a larger allocation."""
    base = torch.empty(t.numel() * t.element_size() + 64, dtype=torch.uint8)
    pad = (-base.data_ptr()) % 64 + nbytes
    return base[pad : pad + t.numel() * t.element_size()].view(t.dtype).view(t.shape)


@pytest.mark.parametrize("output_mode", ["bf16", "mxfp8"])
def test_decode_layout_gate_accepts_the_served_layout(output_mode):
    operands = [_offset(t, 0) for t in _decode_operands()]
    assert q8kv4_decode._layout_supported(*operands, output_mode)


@pytest.mark.parametrize("operand", ["q", "output", "k", "k_scale"])
def test_decode_layout_gate_declines_misaligned_operands(operand):
    names = ["q", "output", "k", "v", "k_scale", "v_scale"]
    operands = [_offset(t, 0) for t in _decode_operands()]
    index = names.index(operand)
    operands[index] = _offset(operands[index], 8 if operand != "output" else 2)
    if operand == "k":
        operands[names.index("v")] = _offset(operands[names.index("v")], 8)
    assert not q8kv4_decode._layout_supported(*operands, "bf16")


def test_decode_layout_gate_ignores_the_unwritten_mxfp8_output():
    operands = [_offset(t, 0) for t in _decode_operands()]
    operands[1] = _offset(operands[1], 2)
    assert q8kv4_decode._layout_supported(*operands, "mxfp8")


def test_decode_layout_gate_declines_unpacked_or_mismatched_pages():
    q, output, k, v, k_scale, v_scale = [_offset(t, 0) for t in _decode_operands()]
    # V pages strided differently from K.
    wide = torch.empty(4, 4, 128, 128, dtype=torch.uint8)[..., :64]
    assert not q8kv4_decode._layout_supported(q, output, k, wide, k_scale, v_scale, "bf16")
    # K/V pages whose channels are not contiguous.
    strided = torch.empty(4, 4, 128, 128, dtype=torch.uint8)[..., ::2]
    assert not q8kv4_decode._layout_supported(q, output, strided, strided, k_scale, v_scale, "bf16")
    # Scale pages not packed below the page dimension.
    gapped = torch.empty(4, 4, 128, 16, dtype=torch.uint8)[..., :8]
    assert not q8kv4_decode._layout_supported(q, output, k, v, gapped, gapped, "bf16")


class _Planned(Exception):
    """Raised by the stubbed scale check and planner: the call got past the layout gate."""


def _reach_planning(*args, **kwargs):
    raise _Planned


@pytest.mark.parametrize("output_mode", ["bf16", "mxfp8"])
@pytest.mark.parametrize("misaligned", [False, True], ids=["aligned", "misaligned"])
def test_decode_entry_point_declines_a_misaligned_q_before_planning(
    monkeypatch, output_mode, misaligned
):
    monkeypatch.setattr(q8kv4_decode, "_device_supported", lambda device: True)
    monkeypatch.setattr(q8kv4_decode, "_unit_scale", _reach_planning)
    monkeypatch.setattr(q8kv4_decode, "_get_or_plan", _reach_planning)
    q, output, k, v, k_scale, v_scale = [_offset(t, 0) for t in _decode_operands()]
    q = q.view(torch.float8_e4m3fn)
    if misaligned:
        q = _offset(q, 8)
    total_q, kv_heads = q.shape[0], k.shape[1]
    decode = q8kv4_decode.try_decode if output_mode == "bf16" else q8kv4_decode.try_decode_mxfp8
    call = lambda: decode(  # noqa: E731
        q,
        k,
        v,
        torch.zeros(kv_heads, total_q, 16, dtype=torch.int32),
        torch.zeros(total_q, 4, dtype=torch.int32),
        torch.ones(total_q, dtype=torch.int32),
        sm_scale=1.0,
        output=output,
        decode_query_len=1,
        k_block_scale=k_scale,
        v_block_scale=v_scale,
        k_global_scale=torch.ones(1),
        v_global_scale=torch.ones(1),
        plan_cache={},
    )
    if misaligned:
        # Declined before the scales are read or a plan is built: the caller runs the stock decode.
        assert not call()
    else:
        # The same operands with an aligned q pass the gate, so the misaligned case declines on q alone.
        with pytest.raises(_Planned):
            call()


@pytest.mark.parametrize("world_size, fold", [(16, False), (32, True)])
def test_decode_options_build_on_the_staged_package(world_size, fold):
    """The DEP decode options construct on the staged msa_v1_q8kv4 package, with the 32-rank low-row fold."""
    options = q8kv4_decode.decode_options(world_size)
    assert (options.ctas_per_sm, options.balance_static, options.low_row_fold_legacy) == (
        2,
        True,
        fold,
    )
