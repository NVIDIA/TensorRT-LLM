# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 unit tests for K31IndexFront OpWrapper (fused 8-token FP8 index + BF16 MLA query front-end)."""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.index_front import (
    index_front_available,
    pack_weight,
    unpack_weight,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.index_front import (
    k31_index_front as op,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = inputs.on_sm103

WEIGHT_SCALE = (128**-0.5) * (32**-0.5)
Q_EPS = 1e-6
KV_EPS = 1e-6
K_EPS = 1e-6


def _build_inputs(spec: dict, seed: int):
    gen = torch.Generator().manual_seed(seed)
    data = spec["data"]
    if data == "basis":
        # Exercise index/MLA boundary (heads 31 and 32) with structured weights.
        w_full = torch.zeros((5248, 1536), dtype=torch.bfloat16)
        for row in range(5248):
            w_full[row, row % 1536] = 1.0 if (row % 2 == 0) else -0.5
        projected = (torch.randn((8, 3040), generator=gen) * 0.25).to(torch.bfloat16)
    else:
        w_full = (torch.randn((5248, 1536), generator=gen) * 0.04).to(torch.bfloat16)
        projected = (torch.randn((8, 3040), generator=gen) * 0.5).to(torch.bfloat16)
        if data == "zeros_row":
            projected[0].zero_()
            projected[5, 2112:2240].zero_()

    packed = pack_weight(w_full.cuda())
    assert torch.equal(unpack_weight(packed).cpu(), w_full)

    q_norm_w = (torch.randn((1536,), generator=gen) * 0.2 + 1.0).to(torch.bfloat16).cuda()
    kv_norm_w = (torch.randn((512,), generator=gen) * 0.2 + 1.0).to(torch.bfloat16).cuda()
    k_norm_w = (torch.randn((128,), generator=gen) * 0.2 + 1.0).to(torch.float32).cuda()
    k_norm_b = (torch.randn((128,), generator=gen) * 0.1).to(torch.float32).cuda()

    num_pages = spec["num_pages"]
    page = spec["tokens_per_block"]
    base, view = inputs.raw_index_cache(num_pages, page, gen, spec["page_stride_pad"])
    if spec["last_page"]:
        # Place tokens in the last page of the cache backing buffer.
        page_bytes = page * 132
        last_page_base = (num_pages - 1) * page_bytes
        fp8_slots = torch.tensor(
            [last_page_base + i * 128 for i in range(8)], dtype=torch.int64, device="cuda"
        )
        scale_slots = torch.tensor(
            [last_page_base + page * 128 + i * 4 for i in range(8)],
            dtype=torch.int64,
            device="cuda",
        )
    else:
        fp8_slots, scale_slots = inputs.slot_mappings(8, num_pages, page, gen)

    neg = spec["negative_slots"]
    if neg == "mixed":
        fp8_slots[1] = -1  # key-only -1
        scale_slots[3] = -1  # scale-only -1
        fp8_slots[6] = -1
        scale_slots[6] = -1
    elif neg == "all":
        fp8_slots.fill_(-1)
        scale_slots.fill_(-1)

    args = dict(
        projected=projected.cuda(),
        packed_weight=packed,
        q_norm_weight=q_norm_w,
        kv_norm_weight=kv_norm_w,
        k_norm_weight=k_norm_w,
        k_norm_bias=k_norm_b,
        k_cache=view,
        slot_mapping_fp8=fp8_slots,
        slot_mapping_scale=scale_slots,
        q_eps=Q_EPS,
        kv_eps=KV_EPS,
        k_eps=K_EPS,
        weight_scale=WEIGHT_SCALE,
    )
    return base, args


def _rebase(base: torch.Tensor, args: dict) -> tuple[torch.Tensor, dict]:
    copy = base.clone()
    page_bytes = args["k_cache"].shape[1] * args["k_cache"].shape[3]
    view = copy[:, :page_bytes].view(args["k_cache"].shape)
    return copy, dict(args, k_cache=view)


def _assert_close_outputs(got, want, got_cache: torch.Tensor, want_cache: torch.Tensor) -> None:
    (g_q, g_k, g_ks, g_hw), g_mla, g_lat = got
    (w_q, w_k, w_ks, w_hw), w_mla, w_lat = want
    # Key LayerNorm + quant + scatter and rotary copy match bit-for-bit; MMA/RMSNorm allow 1-ULP
    # BF16 drift, and E4M3 quantization has 1-ULP steps of 1/8 = 0.125 (16 at 128..144).
    assert torch.equal(g_ks.view(torch.uint8), w_ks.view(torch.uint8))
    assert torch.equal(g_k.view(torch.uint8), w_k.view(torch.uint8))
    assert torch.equal(got_cache, want_cache), "paged index-key cache bytes differ"
    assert torch.equal(g_lat[:, 512:].view(torch.uint8), w_lat[:, 512:].view(torch.uint8))
    torch.testing.assert_close(g_lat[:, :512].float(), w_lat[:, :512].float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(g_mla.float(), w_mla.float(), rtol=2e-2, atol=2e-2)
    # Compare dequantized index queries (q_fp8 * head_weights) and E4M3 within 1 FP8 ULP (<= 0.13).
    torch.testing.assert_close(g_q.float(), w_q.float(), rtol=0.15, atol=1e-1)
    torch.testing.assert_close(g_hw, w_hw, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    if not index_front_available():
        pytest.skip("FlashInfer CuTe reduction helper unavailable")
    seed = zlib.crc32(cell.why.encode()) % 2**31
    base, args = _build_inputs(cell.spec, seed)
    got_cache, op_args = _rebase(base, args)
    want_cache, ref_args = _rebase(base, args)

    certifying(op)
    got = op(**op_args)
    want = op.reference(**ref_args)
    torch.cuda.synchronize()
    _assert_close_outputs(got, want, got_cache, want_cache)


def test_index_front_two_graph_replays_and_inplace_refit() -> None:
    """Two CUDA-graph replays with mutated inputs/slots and in-place weight refit preserve the
    captured packed weight address and match the PyTorch reference."""
    if not index_front_available():
        pytest.skip("FlashInfer CuTe reduction helper unavailable")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep import (
        modeling as tep_modeling,
    )

    spec = op.CELLS[0].spec
    base, args = _build_inputs(spec, seed=4242)
    w_full = unpack_weight(args["packed_weight"]).contiguous()
    wq_b = SimpleNamespace(weight=w_full[:4096].contiguous())
    q_b_proj = SimpleNamespace(weight=w_full[4096:].contiguous())
    fake_mla = tep_modeling.K31MLA.__new__(tep_modeling.K31MLA)
    torch.nn.Module.__init__(fake_mla)
    fake_mla.mapping = SimpleNamespace(tp_size=16)
    fake_mla.mqa = SimpleNamespace(indexer=SimpleNamespace(use_fp4=False, wq_b=wq_b))
    fake_mla.q_b_proj = q_b_proj
    fake_mla._weights_transformed = False
    fake_mla.post_load_weights()
    packed_ptr_before = fake_mla._k31_index_query_weights[2].data_ptr()
    args["packed_weight"] = fake_mla._k31_index_query_weights[2]

    got_cache, op_args = _rebase(base, args)
    # Warmup eagerly before capture.
    op(**op_args)
    torch.cuda.synchronize()

    # Capture graph on stable packed weight address.
    got_cache.copy_(base)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = op(**op_args)

    # Replay 1: mutate projected input + slot mappings.
    gen = torch.Generator().manual_seed(9001)
    op_args["projected"].copy_((torch.randn((8, 3040), generator=gen) * 0.4).to(torch.bfloat16))
    fp8_2, scale_2 = inputs.slot_mappings(8, spec["num_pages"], spec["tokens_per_block"], gen)
    fp8_2[2] = -1
    op_args["slot_mapping_fp8"].copy_(fp8_2)
    op_args["slot_mapping_scale"].copy_(scale_2)
    got_cache.copy_(base)
    graph.replay()
    want_cache1, ref_args1 = _rebase(base, op_args)
    want1 = op.reference(**ref_args1)
    torch.cuda.synchronize()
    _assert_close_outputs(captured_out, want1, got_cache, want_cache1)

    # Replay 2: refit weights in place via cache_derived_state -> _refresh_index_front_weights
    # without reallocating the packed tensor, then replay the retained CUDA graph.
    wq_b.weight.copy_((torch.randn((4096, 1536), generator=gen) * 0.05).to(torch.bfloat16))
    q_b_proj.weight.copy_((torch.randn((1152, 1536), generator=gen) * 0.05).to(torch.bfloat16))
    fake_mla.cache_derived_state()
    assert fake_mla._k31_index_query_weights[2].data_ptr() == packed_ptr_before
    got_cache.copy_(base)
    graph.replay()
    want_cache2, ref_args2 = _rebase(base, op_args)
    want2 = op.reference(**ref_args2)
    torch.cuda.synchronize()
    _assert_close_outputs(captured_out, want2, got_cache, want_cache2)
