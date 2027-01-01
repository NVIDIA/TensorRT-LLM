# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Mistral 5 Flash 528-B/tok FP8 sparse-MQA KV cache and kernels."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import (
    AttentionLayerGroup,
    MambaLayerGroup,
    MapperKind,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager import (
    INDEX_KEY_SCALE_ROLE,
    PHASE2_FP8_KV_BYTES_PER_TOKEN,
    SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN,
    SPARSE_MQA_FP8_KV_ROLE,
    Mistral5FlashCacheManager,
    _resolve_kv_cache_mode,
    indexer_bytes_per_token,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
    FP8_ROW_BYTES,
    HEAD_DIM,
    append_sparse_mqa_fp8_kv,
    build_sparse_mqa_slot_mapping,
    dequantize_kv_528b_ref,
    gather_bf16_528b_ref,
    map_request_indices_to_slots,
    quantize_kv_528b_ref,
    resolve_sparse_mqa_block_table,
    sparse_mqa_bf16_ref,
    sparse_mqa_fp8_attention,
    sparse_mqa_fp8_prefill_request,
    sparse_mqa_fp8_ref,
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
    triton_sparse_mqa_fwd,
    write_fp8_rows,
)
from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import (
    QUANT_MODES,
    ByHead,
    Own,
    Replicated,
    Sectioned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CacheTier,
    DataRole,
    LayerId,
    SsmLayerConfig,
)


def _make_model_config(
    *,
    quant_algo: QuantAlgo | None = QuantAlgo.W4A16_MXFP4,
    kv_cache_quant_algo: QuantAlgo | None = None,
    world_size: int = 4,
    enable_attention_dp: bool = False,
    spec_config: object | None = None,
) -> tuple[SimpleNamespace, Mapping, Mistral5FlashConfig]:
    cfg = Mistral5FlashConfig(vision_config=None, mxfp4_routed_experts=True)
    mapping = Mapping(
        world_size=world_size,
        rank=0,
        gpus_per_node=min(world_size, 8),
        tp_size=world_size,
        pp_size=1,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=enable_attention_dp,
    )
    quant_config = QuantConfig(
        quant_algo=quant_algo,
        kv_cache_quant_algo=kv_cache_quant_algo,
        group_size=32,
    )
    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        quant_config=quant_config,
        spec_config=spec_config,
    )
    return model_config, mapping, cfg


def _make_stub_manager(
    *,
    use_fp8: bool,
    with_mtp: bool,
    tokens_per_block: int = 32,
    mamba_tp_size: int = 4,
    replay_roles: frozenset[DataRole] | None = None,
) -> Mistral5FlashCacheManager:
    """Build a lightweight CPU stub of ``Mistral5FlashCacheManager`` without CUDA pools."""
    cfg = Mistral5FlashConfig(vision_config=None, mxfp4_routed_experts=True)
    attn_globals = [
        idx for idx, btype in enumerate(cfg.block_types) if btype == "shortcut_moe_attn"
    ]
    gdp_globals = [
        idx
        for idx, btype in enumerate(cfg.block_types)
        if btype in ("linear_attention", "shortcut_moe_gdp")
    ]
    pp_layers = sorted(gdp_globals + attn_globals)
    if with_mtp:
        pp_layers.append(cfg.num_hidden_layers)  # layer 56

    gdp_set = set(gdp_globals)
    mgr = object.__new__(Mistral5FlashCacheManager)
    mgr.use_fp8_sparse_mqa = use_fp8
    mgr._num_target_layers = cfg.num_hidden_layers
    mgr.index_key_dim = cfg.index_head_dim
    mgr.index_bytes_per_token = indexer_bytes_per_token(cfg.index_head_dim)
    mgr.dtype = DataType.FP8 if use_fp8 else DataType.BF16
    mgr.kv_factor = 2
    mgr.tokens_per_block = tokens_per_block
    mgr.pp_layers = pp_layers
    mgr.num_local_layers = len(pp_layers)
    mgr.layer_offsets = {g: local for local, g in enumerate(pp_layers)}
    mgr.layer_specs = None
    mgr._appended_draft_layer_specs = {}
    mgr.dkv = None
    mgr.independent_draft_layer_ids = frozenset()
    mgr.mixed_precision_low_dtype = None
    mgr.mixed_precision_high_layers = {}
    mgr.layer_to_pool_mapping_dict = {}
    mgr._recurrent_buffers = {}
    mgr._state_anchor_role = MambaRole.SSM_STATE
    mgr._ssm_page_index_scale = 1
    mgr.num_kv_heads_per_layer = [0 if g in gdp_set else 1 for g in pp_layers]
    mgr.head_dim_per_layer = [0 if g in gdp_set else cfg.head_dim for g in pp_layers]
    mgr._mamba_local_layer_set = {local for local, g in enumerate(pp_layers) if g in gdp_set}
    mgr.local_num_mamba_layers = len(gdp_globals)
    mgr.is_local_recurrent_layer = lambda idx: int(idx) in mgr._mamba_local_layer_set
    mgr._attention_cache_layout_policy = None
    mgr.conv_state_shape = [cfg.gdp_conv_dim // mamba_tp_size, cfg.gdp_conv_kernel - 1]
    mgr.conv_section_dims = [w // mamba_tp_size for w in cfg.gdp_conv_section_widths]
    mgr.ssm_state_shape = [
        cfg.gdp_num_heads // mamba_tp_size,
        cfg.gdp_head_dim,
        cfg.gdp_key_head_dim,
    ]
    mgr.conv_state_dtype = torch.bfloat16
    mgr.ssm_state_dtype = torch.float32
    mgr.spec_config = MTPDecodingConfig(num_nextn_predict_layers=3) if with_mtp else None
    mgr._replay_region = SimpleNamespace(roles=replay_roles) if replay_roles is not None else None
    mgr.impl = SimpleNamespace(
        layer_grouping=[[LayerId(i) for i in range(len(pp_layers))]],
        buffer_grouping=[[SimpleNamespace(layer_id=LayerId(0), role=MambaRole.SSM_STATE)]],
    )
    return mgr


# ---------------------------------------------------------------------------
# CPU tests: 528-B packing, dequantization, and reference attention
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_quantize_dequantize_528b_pow2_scales_and_edge_cases() -> None:
    """Verify exact pow2 ceiling scales, zero rows, subnormals, and extreme magnitudes."""
    assert (
        FP8_ROW_BYTES == SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN == PHASE2_FP8_KV_BYTES_PER_TOKEN == 528
    )

    key = torch.zeros((6, HEAD_DIM), dtype=torch.float32)
    value = torch.zeros((6, HEAD_DIM), dtype=torch.float32)

    # Row 0: exact powers of two across all 4 groups -> scales [1.0, 0.5, 2.0, 0.25].
    key[0, 0] = 448.0
    key[0, 128] = -224.0
    value[0, 0] = 896.0
    value[0, 128] = -112.0

    # Row 1: strictly above a power of two -> rounds UP to next power of two.
    key[1, 0] = 448.0 * 1.0001  # -> 2.0
    key[1, 128] = 224.0 * 1.0001  # -> 1.0
    value[1, 0] = 112.0 * 1.0001  # -> 0.5
    value[1, 128] = 56.0 * 1.0001  # -> 0.25

    # Row 2: all-zero row (tested with scale_floor=0.0 and >0.0 below).
    # Row 3: subnormal raw scale (< 2^-126) -> clamps up to 2^-126 without NaN.
    key[3, 0] = 1e-40
    value[3, 128] = -1e-40

    # Row 4: extreme FP32 magnitudes near 1e38 -> finite pow2 scale, no overflow.
    key[4, 0] = 1e38
    value[4, 128] = -3.0e38

    # Row 5: random normal values.
    gen = torch.Generator().manual_seed(1234)
    key[5] = torch.randn(HEAD_DIM, generator=gen)
    value[5] = torch.randn(HEAD_DIM, generator=gen)

    packed = quantize_kv_528b_ref(key, value)
    assert packed.dtype == torch.uint8
    assert packed.shape == (6, 528)

    scales = packed[:, 512:].contiguous().view(torch.float32)
    assert scales[0].tolist() == [1.0, 0.5, 2.0, 0.25]
    assert scales[1].tolist() == [2.0, 1.0, 0.5, 0.25]
    assert scales[2].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert scales[3, 0].item() == pytest.approx(2.0**-126, rel=0.0, abs=0.0)
    assert scales[3, 3].item() == pytest.approx(2.0**-126, rel=0.0, abs=0.0)
    assert torch.isfinite(scales[4]).all()
    assert scales[4, 0].item() == 2.0 ** math.ceil(math.log2(1e38 / 448.0))
    assert scales[4, 3].item() == 2.0 ** math.ceil(math.log2(3.0e38 / 448.0))

    # Every non-zero scale must be an exact IEEE-754 power of two (zero mantissa).
    scale_bits = scales.view(torch.int32)
    assert bool(((scale_bits & 0x007FFFFF) == 0).all())

    k_dq, v_dq = dequantize_kv_528b_ref(packed)
    assert torch.isfinite(k_dq).all() and torch.isfinite(v_dq).all()
    assert k_dq[0, 0].item() == 448.0
    assert k_dq[0, 128].item() == -224.0
    assert v_dq[0, 0].item() == 896.0
    assert v_dq[0, 128].item() == -112.0
    assert torch.equal(k_dq[2], torch.zeros(HEAD_DIM))
    assert torch.equal(v_dq[2], torch.zeros(HEAD_DIM))
    # Random row FP8 E4M3 quantization preserves high cosine similarity (> 0.995).
    cos_k = torch.nn.functional.cosine_similarity(k_dq[5:6], key[5:6]).item()
    cos_v = torch.nn.functional.cosine_similarity(v_dq[5:6], value[5:6]).item()
    assert cos_k > 0.995 and cos_v > 0.995

    # Positive scale_floor on all-zero row produces exact pow2 floor and zero values.
    packed_floor = quantize_kv_528b_ref(key[2:3], value[2:3], scale_floor=1e-4)
    floor_scales = packed_floor[:, 512:].contiguous().view(torch.float32)
    expected_floor = 2.0 ** math.ceil(math.log2(1e-4))
    assert floor_scales[0].tolist() == [expected_floor] * 4
    k_zero, v_zero = dequantize_kv_528b_ref(packed_floor)
    assert torch.equal(k_zero, torch.zeros(1, HEAD_DIM))
    assert torch.equal(v_zero, torch.zeros(1, HEAD_DIM))


@pytest.mark.cpu_only
def test_gather_bf16_528b_ref_flat_and_strided_paged() -> None:
    """Verify BF16 gather on both flat and coalesced strided paged pools, plus OOB masking."""
    gen = torch.Generator().manual_seed(77)
    num_blocks, block_size, coalesced_layers, active_slot = 4, 8, 12, 5
    total_slots = num_blocks * block_size
    k = torch.randn((total_slots, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((total_slots, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    packed = quantize_kv_528b_ref(k, v)

    # Flat layout [S_kv, 1, 528]
    flat_kv = packed.unsqueeze(1).contiguous()
    # Coalesced KVCM2 strided layout [num_blocks, coalesced_layers, block_size, 528][:, active_slot]
    backing = torch.zeros(
        (num_blocks, coalesced_layers, block_size, FP8_ROW_BYTES), dtype=torch.uint8
    )
    backing[:, active_slot] = packed.view(num_blocks, block_size, FP8_ROW_BYTES)
    strided_view = backing[:, active_slot]
    assert not strided_view.is_contiguous()
    # Zero-copy float8 view must succeed on the strided uint8 view.
    assert strided_view.view(torch.float8_e4m3fn).stride() == strided_view.stride()

    rows = torch.tensor([19, 0, -1, total_slots, 31, 7], dtype=torch.int32)
    out_flat = gather_bf16_528b_ref(flat_kv, rows)
    out_paged = gather_bf16_528b_ref(strided_view, rows)
    assert torch.equal(out_flat, out_paged)
    assert out_flat.shape == (6, 1, 2 * HEAD_DIM)
    assert out_flat.dtype == torch.bfloat16
    assert torch.equal(out_flat[2], torch.zeros(1, 2 * HEAD_DIM, dtype=torch.bfloat16))
    assert torch.equal(out_flat[3], torch.zeros(1, 2 * HEAD_DIM, dtype=torch.bfloat16))

    k_dq, v_dq = dequantize_kv_528b_ref(packed[19])
    expected_row = torch.cat([k_dq, v_dq], dim=-1).to(torch.bfloat16)
    assert torch.equal(out_flat[0, 0], expected_row)


@pytest.mark.cpu_only
@pytest.mark.parametrize("h_q", [4, 8, 16, 32])
def test_sparse_mqa_fp8_ref_matches_bf16_dense_and_sparse_across_heads(h_q: int) -> None:
    """Verify sparse_mqa_fp8_ref vs dequantized BF16 reference across H_q and masking modes."""
    gen = torch.Generator().manual_seed(100 + h_q)
    s_q, s_kv, topk = 6, 48, 16
    sm_scale = HEAD_DIM**-0.5

    q = torch.randn((s_q, h_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((s_kv, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((s_kv, HEAD_DIM), generator=gen, dtype=torch.bfloat16)

    packed = quantize_kv_528b_ref(k, v)
    flat_kv_u8 = packed.unsqueeze(1).contiguous()
    k_dq, v_dq = dequantize_kv_528b_ref(packed)
    kv_bf16_dq = torch.cat([k_dq, v_dq], dim=-1).to(torch.bfloat16).unsqueeze(1).contiguous()

    # Mix dense valid rows, -1 masked rows, OOB indices, and one all-masked empty row.
    indices = torch.randint(0, s_kv, (s_q, 1, topk), generator=gen, dtype=torch.int32)
    indices[1, 0, 8:] = -1
    indices[2, 0, 0] = -1
    indices[2, 0, 1] = s_kv + 5
    indices[3, 0, :] = -1  # all-masked row
    topk_length = torch.tensor([topk, 12, topk, topk, 0, 5], dtype=torch.int32)

    out_fp8, max_fp8, lse_fp8 = sparse_mqa_fp8_ref(
        q, flat_kv_u8, indices, sm_scale, topk_length=topk_length
    )
    out_bf16, max_bf16, lse_bf16 = sparse_mqa_bf16_ref(
        q, kv_bf16_dq, indices, sm_scale, topk_length=topk_length
    )

    assert out_fp8.shape == (s_q, h_q, HEAD_DIM)
    assert out_fp8.dtype == torch.bfloat16
    # Empty rows (row 3 all -1, row 4 topk_length=0) must return 0 / -inf / +inf.
    for empty_row in (3, 4):
        assert torch.equal(out_fp8[empty_row], torch.zeros(h_q, HEAD_DIM, dtype=torch.bfloat16))
        assert bool((max_fp8[empty_row] == -float("inf")).all())
        assert bool((lse_fp8[empty_row] == float("inf")).all())

    # Valid rows must closely match the BF16-dequantized reference (within BF16 rounding).
    valid_rows = [0, 1, 2, 5]
    torch.testing.assert_close(
        out_fp8[valid_rows].float(), out_bf16[valid_rows].float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(max_fp8[valid_rows], max_bf16[valid_rows], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_fp8[valid_rows], lse_bf16[valid_rows], atol=2e-2, rtol=2e-2)

    # Dense causal comparison against original unquantized BF16 K/V (row 0 with full valid K).
    dense_idx = torch.arange(s_kv, dtype=torch.int32).view(1, 1, s_kv).expand(2, 1, s_kv)
    out_dense_fp8, _, _ = sparse_mqa_fp8_ref(q[:2], flat_kv_u8, dense_idx, sm_scale)
    kv_orig_bf16 = torch.cat([k, v], dim=-1).unsqueeze(1).contiguous()
    out_dense_orig, _, _ = sparse_mqa_bf16_ref(q[:2], kv_orig_bf16, dense_idx, sm_scale)
    cos = torch.nn.functional.cosine_similarity(
        out_dense_fp8.float().reshape(-1, HEAD_DIM),
        out_dense_orig.float().reshape(-1, HEAD_DIM),
    )
    assert float(cos.min().item()) > 0.99


@pytest.mark.cpu_only
def test_high_level_append_prefill_workspace_fallback_and_slot_mapping() -> None:
    """Verify high-level write, slot mapping, prefill BF16 workspace, and FP8 fallback."""
    gen = torch.Generator().manual_seed(2026)
    num_blocks, block_size, coalesced_layers, active_slot = 6, 8, 12, 3
    backing = torch.zeros(
        (num_blocks, coalesced_layers, block_size, FP8_ROW_BYTES), dtype=torch.uint8
    )
    kv_view = backing[:, active_slot]

    # Non-trivial physical block permutation for 2 sequences.
    raw_block_table = torch.tensor([[4, 1, 5, 0], [2, 3, 0, 0]], dtype=torch.int32)
    raw_offsets = torch.zeros((2, 2, 2, 4), dtype=torch.int32)
    # Simulate per-layer page table at pool_idx=1 with scale=12, layer_offset=active_slot.
    raw_offsets[1, :, 0, :] = raw_block_table * coalesced_layers + active_slot
    pool_mapping = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    fake_mgr = SimpleNamespace(
        layer_offsets={5: 1},
        tokens_per_block=block_size,
        get_layer_page_index_scale=lambda layer_idx: coalesced_layers,
    )
    meta = SimpleNamespace(
        num_seqs=2,
        kv_cache_block_offsets=raw_offsets,
        host_kv_cache_pool_mapping=pool_mapping,
        tokens_per_block=block_size,
    )
    resolved_bt, tpb = resolve_sparse_mqa_block_table(meta, layer_idx=5, kv_cache_manager=fake_mgr)
    assert tpb == block_size
    assert torch.equal(resolved_bt, raw_block_table)

    # Append 20 tokens for req 0 and 12 tokens for req 1.
    seq_lens = torch.tensor([20, 12], dtype=torch.int32)
    kv_lens = torch.tensor([20, 12], dtype=torch.int32)
    slots, reqs = build_sparse_mqa_slot_mapping(
        resolved_bt, seq_lens, kv_lens, tokens_per_block=block_size, num_tokens=32
    )
    assert slots.shape == (32,)
    assert reqs[:20].eq(0).all() and reqs[20:].eq(1).all()

    k = torch.randn((32, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((32, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    append_sparse_mqa_fp8_kv(k, v, kv_view, slots)

    # Neighboring coalesced layers must remain untouched.
    for other_slot in range(coalesced_layers):
        if other_slot != active_slot:
            assert int(backing[:, other_slot].sum().item()) == 0

    # Decode step on seq 0 & seq 1 via map_request_indices_to_slots + sparse_mqa_fp8_attention.
    q_dec = torch.randn((2, 8, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    dec_req_idx = torch.tensor([[0, 5, 19, -1], [0, 3, 11, -1]], dtype=torch.int32)
    dec_reqs = torch.tensor([0, 1], dtype=torch.int64)
    dec_slots = map_request_indices_to_slots(
        dec_req_idx, dec_reqs, resolved_bt, tokens_per_block=block_size
    )
    assert dec_slots[0, 3].item() == -1 and dec_slots[1, 3].item() == -1
    out_dec = sparse_mqa_fp8_attention(q_dec, kv_view, dec_slots)
    ref_dec, _, _ = sparse_mqa_fp8_ref(q_dec, kv_view, dec_slots.unsqueeze(1), HEAD_DIM**-0.5)
    assert torch.equal(out_dec, ref_dec)

    # Prefill request 0: compare BF16 workspace path (cap=64) vs direct FP8 fallback (cap=8 < 20).
    q_pre = torch.randn((20, 8, HEAD_DIM), generator=gen, dtype=torch.bfloat16)
    req0_slots = slots[:20].to(torch.int32)
    req0_idx = torch.randint(0, 20, (20, 8), generator=gen, dtype=torch.int32)
    req0_idx[0, 4:] = -1

    ws = torch.empty((64, 1, 2 * HEAD_DIM), dtype=torch.bfloat16)
    out_ws, max_ws, lse_ws = sparse_mqa_fp8_prefill_request(
        q_pre, kv_view, req0_slots, req0_idx, bf16_workspace=ws
    )
    out_fb, max_fb, lse_fb = sparse_mqa_fp8_prefill_request(
        q_pre, kv_view, req0_slots, req0_idx, max_workspace_rows=8
    )
    torch.testing.assert_close(out_ws.float(), out_fb.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(max_ws, max_fb, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_ws, lse_fb, atol=2e-2, rtol=2e-2)

    # Negative seq_slot_rows entries must be excluded identically on BF16 gather and direct paths.
    neg_slots = req0_slots.clone()
    neg_slots[0] = -1
    neg_idx = torch.full((20, 8), -1, dtype=torch.int32)
    neg_idx[:, :2] = torch.tensor([0, 1], dtype=torch.int32)
    ws_neg = sparse_mqa_fp8_prefill_request(q_pre, kv_view, neg_slots, neg_idx, bf16_workspace=ws)
    fb_neg = sparse_mqa_fp8_prefill_request(
        q_pre, kv_view, neg_slots, neg_idx, max_workspace_rows=8
    )
    for got, ref in zip(ws_neg, fb_neg):
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# CPU tests: KVCM2 mode resolution, mixed pool config, and cost accounting
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_cache_manager_mode_resolution_and_nvfp4_rejection() -> None:
    """Verify BF16/FP8 mode selection, draft BF16 pinning, and strict NVFP4 rejection."""
    assert Mistral5FlashCacheManager._supports_mixed_precision_kv is False
    assert Mistral5FlashCacheManager.provides_dsa_indexer_k_cache is True

    mc_bf16, _, _ = _make_model_config(kv_cache_quant_algo=None)
    mc_fp8, _, _ = _make_model_config(kv_cache_quant_algo=QuantAlgo.FP8)
    mc_nvfp4, _, _ = _make_model_config(kv_cache_quant_algo=QuantAlgo.NVFP4)

    assert _resolve_kv_cache_mode(mc_bf16, dtype=DataType.BF16)[:2] == (False, DataType.BF16)
    assert _resolve_kv_cache_mode(
        mc_bf16, dtype=DataType.BF16, kv_cache_config=KvCacheConfig(dtype="bfloat16")
    )[:2] == (False, DataType.BF16)
    assert _resolve_kv_cache_mode(
        mc_fp8, dtype=DataType.FP8, kv_cache_config=KvCacheConfig(dtype="fp8")
    )[:2] == (True, DataType.FP8)
    assert _resolve_kv_cache_mode(
        mc_fp8, dtype=DataType.FP8, kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla")
    )[:2] == (True, DataType.FP8)
    assert _resolve_kv_cache_mode(mc_fp8, dtype=None, kv_cache_dtype="auto")[:2] == (
        True,
        DataType.FP8,
    )

    # Separate draft manager always forces BF16 even when target requests FP8.
    assert _resolve_kv_cache_mode(
        mc_fp8,
        dtype=DataType.FP8,
        kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla"),
        is_draft=True,
    )[:2] == (False, DataType.BF16)

    # Strict NVFP4 rejection across dtype, kv_cache_config.dtype, and QuantAlgo.
    with pytest.raises(ValueError, match="NVFP4"):
        _resolve_kv_cache_mode(mc_bf16, dtype=DataType.NVFP4)
    with pytest.raises(ValueError, match="NVFP4"):
        _resolve_kv_cache_mode(
            mc_bf16, dtype=DataType.BF16, kv_cache_config=KvCacheConfig(dtype="nvfp4")
        )
    with pytest.raises(ValueError, match="NVFP4"):
        _resolve_kv_cache_mode(mc_nvfp4, dtype=DataType.BF16)

    # Conflicting explicit FP8 DataType + bfloat16 config dtype must fail.
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_kv_cache_mode(
            mc_bf16, dtype=DataType.FP8, kv_cache_config=KvCacheConfig(dtype="bfloat16")
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_attention_dp", [False, True])
def test_cache_manager_cost_accounting_bf16_fp8_mtp_and_separate_draft(
    enable_attention_dp: bool,
) -> None:
    """Verify exact attention byte accounting: main FP8 (528+132) + MTP BF16 (1024+132)."""
    spec = MTPDecodingConfig(num_nextn_predict_layers=3)
    mc_bf16, mapping, _ = _make_model_config(
        kv_cache_quant_algo=None,
        world_size=4,
        enable_attention_dp=enable_attention_dp,
    )
    mc_fp8, _, _ = _make_model_config(
        kv_cache_quant_algo=QuantAlgo.FP8,
        world_size=4,
        enable_attention_dp=enable_attention_dp,
    )

    bf16_layer = 1024 + 132  # 1156 B/tok
    fp8_layer = 528 + 132  # 660 B/tok

    # 1. No MTP: 12 main attention layers.
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_bf16, mapping, max_batch_size=8, tokens_per_block=32
    ) == (12 * bf16_layer, 0, 0)
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_fp8, mapping, max_batch_size=8, tokens_per_block=32, kv_cache_dtype="fp8"
    ) == (12 * fp8_layer, 0, 0)
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_bf16, mapping, max_batch_size=8, tokens_per_block=32, kv_cache_dtype="fp8_ds_mla"
    ) == (12 * fp8_layer, 0, 0)

    # 2. Unified MTP (ADP / disagg): 12 main FP8 + 1 MTP BF16 = 9,076 B/tok.
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_bf16,
        mapping,
        max_batch_size=8,
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=False,
    ) == (13 * bf16_layer, 0, 0)
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_fp8,
        mapping,
        max_batch_size=8,
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=False,
        kv_cache_dtype="fp8",
    ) == (12 * fp8_layer + 1 * bf16_layer, 0, 0)

    # 3. Separate draft KV cache (non-disagg TP): target bills 12 main FP8; draft bills 1 MTP BF16.
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_fp8,
        mapping,
        max_batch_size=8,
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=True,
        is_draft=False,
        kv_cache_dtype="fp8",
    ) == (12 * fp8_layer, 0, 0)
    assert Mistral5FlashCacheManager._estimate_attention_cache_cost(
        mc_fp8,
        mapping,
        max_batch_size=8,
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=True,
        is_draft=True,
        kv_cache_dtype="fp8",
    ) == (1 * bf16_layer, 0, 0)

    # 4. End-to-end get_cache_size_per_token forwards kv_cache_config.dtype cleanly.
    slope_bf16, _ = Mistral5FlashCacheManager.get_cache_size_per_token(
        mc_bf16,
        mapping,
        max_batch_size=8,
        kv_cache_config=KvCacheConfig(dtype="bfloat16"),
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=False,
    )
    slope_fp8, _ = Mistral5FlashCacheManager.get_cache_size_per_token(
        mc_bf16,
        mapping,
        max_batch_size=8,
        kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla"),
        tokens_per_block=32,
        spec_config=spec,
        use_separate_draft_kv_cache=False,
    )
    assert slope_bf16 - slope_fp8 == 12 * (1024 - 528)


@pytest.mark.cpu_only
def test_cache_manager_mixed_fp8_main_and_bf16_mtp_buffer_configs_and_view() -> None:
    """Verify mixed pool roles, coalescing groups, byte accounting, and zero-copy buffer view."""
    tpb = 32
    mgr = _make_stub_manager(use_fp8=True, with_mtp=True, tokens_per_block=tpb)
    mtp_global = 56
    mtp_local = mgr.layer_offsets[mtp_global]
    main_attn_globals = [
        g
        for g in mgr.pp_layers
        if g < 56 and not mgr.is_local_recurrent_layer(mgr.layer_offsets[g])
    ]
    gdp_global = next(
        g for g in mgr.pp_layers if mgr.is_local_recurrent_layer(mgr.layer_offsets[g])
    )
    assert len(main_attn_globals) == 12
    assert mgr._has_mixed_attention_layer_roles() is True

    # Roles, kv_factor, dtypes, and per-role byte accounting.
    for g in main_attn_globals:
        local = mgr.layer_offsets[g]
        assert mgr.is_local_fp8_attention_layer(local) is True
        assert mgr._get_buffer_roles_for_layer(local) == [SPARSE_MQA_FP8_KV_ROLE]
        assert mgr._get_layer_kv_factor_by_local_id(local) == 1
        assert mgr.get_layer_dtype(g) == DataType.FP8
        assert mgr.get_layer_bytes_per_token(local, SPARSE_MQA_FP8_KV_ROLE) == 528
        assert mgr.get_layer_bytes_per_token(local, Role.INDEX_KEY) == 132
        assert mgr.get_layer_bytes_per_token(local, INDEX_KEY_SCALE_ROLE) == 4
        assert mgr.get_layer_bytes_per_token(local, Role.KEY) == 0
        assert mgr.get_layer_bytes_per_token(local, Role.VALUE) == 0
        assert mgr.get_layer_bytes_per_token(local, Role.ALL) == 660

    assert mgr.is_local_fp8_attention_layer(mtp_local) is False
    assert mgr._get_buffer_roles_for_layer(mtp_local) == [Role.KEY, Role.VALUE]
    assert mgr._get_layer_kv_factor_by_local_id(mtp_local) == 2
    assert mgr.get_layer_dtype(mtp_global) == DataType.BF16
    assert mgr.get_layer_bytes_per_token(mtp_local, Role.KEY) == 512
    assert mgr.get_layer_bytes_per_token(mtp_local, Role.VALUE) == 512
    assert mgr.get_layer_bytes_per_token(mtp_local, Role.INDEX_KEY) == 132
    assert mgr.get_layer_bytes_per_token(mtp_local, SPARSE_MQA_FP8_KV_ROLE) == 0
    assert mgr.get_layer_bytes_per_token(mtp_local, Role.ALL) == 1156

    gdp_local = mgr.layer_offsets[gdp_global]
    assert mgr.get_layer_bytes_per_token(gdp_local, SPARSE_MQA_FP8_KV_ROLE) == 0
    assert mgr.get_layer_bytes_per_token(gdp_local, Role.INDEX_KEY) == 0
    assert mgr._attention_cache_bytes_per_token() == 12 * 660 + 1156

    # Extra buffers: 132-B INDEX_KEY with coalescing_group=3 on all 13 attention layers only.
    extra = mgr._extra_buffers_per_layer(tokens_per_block=tpb)
    assert len(extra) == 13
    assert gdp_local not in extra
    for bufs in extra.values():
        assert len(bufs) == 1
        assert bufs[0].role == Role.INDEX_KEY
        assert bufs[0].size == 132 * tpb
        assert bufs[0].coalescing_group == 3

    # Coalescing groups after _build_cache_config: main FP8=1, MTP K/V=0, INDEX_KEY=3.
    raw_layers = []
    for local in range(mgr.num_local_layers):
        if mgr.is_local_recurrent_layer(local):
            raw_layers.append(
                SsmLayerConfig(
                    layer_id=LayerId(local),
                    buffers=[BufferConfig(role=MambaRole.SSM_STATE, size=4096)],
                )
            )
        else:
            roles = mgr._get_buffer_roles_for_layer(local)
            bufs = [
                BufferConfig(role=r, size=mgr.get_layer_bytes_per_token(local, r) * tpb)
                for r in roles
            ]
            bufs.extend(extra.get(local, []))
            raw_layers.append(AttentionLayerConfig(layer_id=LayerId(local), buffers=bufs))

    @dataclass
    class _FakeCacheConfig:
        layers: list[object]

    base_cfg = _FakeCacheConfig(layers=raw_layers)
    with patch.object(MambaHybridCacheManagerV2, "_build_cache_config", return_value=base_cfg):
        built_cfg = mgr._build_cache_config(base_cfg)
    for layer in built_cfg.layers:
        if not isinstance(layer, AttentionLayerConfig):
            continue
        by_role = {b.role: b for b in layer.buffers}
        if int(layer.layer_id) == mtp_local:
            assert set(by_role) == {Role.KEY, Role.VALUE, Role.INDEX_KEY}
            assert by_role[Role.KEY].coalescing_group == 0 and by_role[Role.KEY].size == 512 * tpb
            assert (
                by_role[Role.VALUE].coalescing_group == 0 and by_role[Role.VALUE].size == 512 * tpb
            )
            assert by_role[Role.INDEX_KEY].coalescing_group == 3
        else:
            assert set(by_role) == {SPARSE_MQA_FP8_KV_ROLE, Role.INDEX_KEY}
            assert by_role[SPARSE_MQA_FP8_KV_ROLE].coalescing_group == 1
            assert by_role[SPARSE_MQA_FP8_KV_ROLE].size == 528 * tpb
            assert by_role[Role.INDEX_KEY].coalescing_group == 3

    # Verify zero-copy get_sparse_mqa_fp8_kv_buffer view on a coalesced backing tensor.
    def _cpu_convert_wrapper(wrapper: Any) -> torch.Tensor:
        assert wrapper.dtype == torch.uint8
        buf = (ctypes.c_uint8 * wrapper.numel()).from_address(wrapper.data_ptr())
        return torch.frombuffer(buf, dtype=torch.uint8).reshape(wrapper.shape)

    num_blocks = 3
    scale = 12
    page_stride = 528 * tpb
    backing = torch.zeros((num_blocks + 1, scale, tpb, 528), dtype=torch.uint8)
    layer_slot = 4
    target_global = main_attn_globals[layer_slot]
    target_local = mgr.layer_offsets[target_global]
    base_addr = backing.data_ptr() + layer_slot * page_stride
    mgr.impl = SimpleNamespace(
        get_mem_pool_base_address=lambda lid, role, mode: base_addr,
        get_page_stride=lambda lid, role: page_stride,
        get_page_index_converter=lambda lid, role: SimpleNamespace(
            scale=scale, layer_offset=layer_slot, expansion=1
        ),
        get_page_index_upper_bound=lambda lid, role: num_blocks * scale - layer_slot,
    )
    with patch(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager."
        "convert_to_torch_tensor",
        side_effect=_cpu_convert_wrapper,
    ):
        view = mgr.get_sparse_mqa_fp8_kv_buffer(target_global)
    assert view is not None
    assert view.shape == (num_blocks, tpb, 528)
    assert view.dtype == torch.uint8
    assert view.stride() == (scale * page_stride, 528, 1)
    assert view.data_ptr() == base_addr
    # Writing through the view mutates only the target layer slot in backing memory.
    view[1, 3, :4] = torch.tensor([11, 22, 33, 44], dtype=torch.uint8)
    assert backing[1, layer_slot, 3, :4].tolist() == [11, 22, 33, 44]
    assert int(backing[1, layer_slot - 1].sum().item()) == 0
    # Also verify non-coalesced scale=1 branch.
    uncoalesced = torch.zeros((num_blocks, tpb, 528), dtype=torch.uint8)
    uncoalesced_impl = SimpleNamespace(
        get_mem_pool_base_address=lambda lid, role, mode: uncoalesced.data_ptr(),
        get_page_stride=lambda lid, role: page_stride,
        get_page_index_converter=lambda lid, role: SimpleNamespace(
            scale=1, layer_offset=0, expansion=1
        ),
        get_page_index_upper_bound=lambda lid, role: num_blocks,
    )
    saved_impl = mgr.impl
    mgr.impl = uncoalesced_impl
    with patch(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager."
        "convert_to_torch_tensor",
        side_effect=_cpu_convert_wrapper,
    ):
        u_view = mgr.get_sparse_mqa_fp8_kv_buffer(target_global)
    assert u_view is not None
    assert u_view.shape == (num_blocks, tpb, 528)
    assert u_view.stride() == (page_stride, 528, 1)
    assert u_view.data_ptr() == uncoalesced.data_ptr()
    mgr.impl = saved_impl
    # MTP layer 56 and GDP layers return None.
    assert mgr.get_sparse_mqa_fp8_kv_buffer(mtp_global) is None
    assert mgr.get_sparse_mqa_fp8_kv_buffer(gdp_global) is None
    assert mgr.layer_offsets[target_global] == target_local

    # Verify _get_num_free_blocks_for_layers, blocks_in_primary_pool, and invalid-check iterator.
    assert mgr._get_num_free_blocks_for_layers([target_local]) == num_blocks * scale - layer_slot
    assert mgr.blocks_in_primary_pool == num_blocks * scale - layer_slot
    with (
        patch.object(mgr, "get_sparse_mqa_fp8_kv_buffer", return_value=view),
        patch.object(mgr, "get_indexer_k_cache", return_value=None),
        patch(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager."
            "KVCacheManagerV2.get_buffers",
            return_value=torch.zeros((1, 2, tpb, 256), dtype=torch.bfloat16),
        ),
    ):
        checked = list(mgr._iter_cache_buffers_for_invalid_check())
    assert len(checked) == 13
    assert sum(1 for lid, _ in checked if lid == -1) == 12
    assert sum(1 for lid, _ in checked if lid == mtp_global) == 1


# ---------------------------------------------------------------------------
# CPU tests: disaggregated serving role mapper, page_table_spec, and extractor
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_disagg_role_mapper_page_table_spec_and_mamba2_state_audit() -> None:
    """Verify disagg role mappers, PageTableSpec invariants, and Mamba2State scratch audit."""
    mgr_fp8 = _make_stub_manager(use_fp8=True, with_mtp=True)
    mgr_bf16 = _make_stub_manager(use_fp8=False, with_mtp=True)

    # 1. Role mapper kinds: SPARSE_MQA_FP8_KV_ROLE -> REPLICATED; BF16/MTP -> INDEXED.
    mappers = mgr_fp8.get_disagg_role_mapper_kinds()
    assert mappers[SPARSE_MQA_FP8_KV_ROLE] == MapperKind.REPLICATED
    assert mappers[Role.INDEX_KEY] == MapperKind.REPLICATED
    assert mappers[Role.ALL] == MapperKind.INDEXED
    assert mappers[MambaRole.CONV_STATE] == MapperKind.SECTIONED

    # 2. PageTableSpec in FP8 mode uses valid QUANT_MODES member "fp8_ds_mla".
    spec_fp8 = mgr_fp8.page_table_spec()
    assert spec_fp8.quant_mode == "fp8_ds_mla"
    assert spec_fp8.quant_mode in QUANT_MODES
    assert spec_fp8.layout_of(str(SPARSE_MQA_FP8_KV_ROLE)) == Replicated()
    assert spec_fp8.layout_of(str(Role.INDEX_KEY)) == Replicated()
    assert spec_fp8.layout_of(str(Role.KEY)) == ByHead()
    assert spec_fp8.layout_of(str(Role.VALUE)) == ByHead()
    assert isinstance(spec_fp8.layout_of(str(MambaRole.CONV_STATE)), Sectioned)
    assert isinstance(spec_fp8.layout_of(str(MambaRole.SSM_STATE)), ByHead)
    assert not (spec_fp8.untransferred_roles & spec_fp8.derived_roles)

    # BF16 mode keeps quant_mode=None while preserving all role layout declarations.
    spec_bf16 = mgr_bf16.page_table_spec()
    assert spec_bf16.quant_mode is None
    assert spec_bf16.layout_of(str(SPARSE_MQA_FP8_KV_ROLE)) == Replicated()
    assert spec_bf16.layout_of(str(Role.KEY)) == ByHead()

    # 3. Mamba2State audit: intermediate MTP snapshots live in external tensors, not pool roles.
    spec_state = mgr_fp8._initialize_spec_state()
    assert isinstance(spec_state, Mamba2State)
    assert spec_state.uses_replay is False
    assert mgr_fp8.get_disagg_ignored_roles() == frozenset()
    assert spec_fp8.untransferred_roles == frozenset()

    # 4. If a replay scratch region is attached, both hooks exclude its roles cleanly.
    scratch_roles = frozenset({DataRole("mamba2_old_x"), DataRole("mamba2_replay_meta")})
    mgr_replay = _make_stub_manager(use_fp8=True, with_mtp=True, replay_roles=scratch_roles)
    assert mgr_replay.get_disagg_ignored_roles() == scratch_roles
    spec_replay = mgr_replay.page_table_spec()
    assert spec_replay.untransferred_roles == frozenset(str(r) for r in scratch_roles)
    for role in scratch_roles:
        assert spec_replay.layout_of(str(role)) == Own()


@pytest.mark.cpu_only
def test_disagg_build_page_table_from_manager_and_peer_validation_mixed_fp8_mtp() -> None:
    """Exercise build_page_table_from_manager + AttentionPolicy + MambaPolicy on FP8+MTP."""
    tpb = 32

    def _build_extractor_ready_manager(
        *, use_fp8: bool, mamba_tp_size: int = 4
    ) -> Mistral5FlashCacheManager:
        mgr = _make_stub_manager(
            use_fp8=use_fp8,
            with_mtp=True,
            tokens_per_block=tpb,
            mamba_tp_size=mamba_tp_size,
        )
        gdp_locals = [i for i in range(mgr.num_local_layers) if mgr.is_local_recurrent_layer(i)]
        main_attn_locals = [
            i
            for i in range(mgr.num_local_layers)
            if not mgr.is_local_recurrent_layer(i) and mgr.pp_layers[i] < 56
        ]
        mtp_local = mgr.layer_offsets[56]
        all_attn_locals = main_attn_locals + [mtp_local]

        conv_section_bytes, ssm_bytes_per_head = mgr._recurrent_role_geometry()
        conv_bytes = sum(conv_section_bytes)
        ssm_bytes = mgr.ssm_state_shape[0] * ssm_bytes_per_head

        config_layers = []
        for local in range(mgr.num_local_layers):
            if mgr.is_local_recurrent_layer(local):
                config_layers.append(
                    SsmLayerConfig(
                        layer_id=LayerId(local),
                        buffers=[
                            BufferConfig(role=MambaRole.CONV_STATE, size=conv_bytes),
                            BufferConfig(role=MambaRole.SSM_STATE, size=ssm_bytes),
                        ],
                    )
                )
            elif use_fp8 and local in main_attn_locals:
                config_layers.append(
                    AttentionLayerConfig(
                        layer_id=LayerId(local),
                        buffers=[
                            BufferConfig(
                                role=SPARSE_MQA_FP8_KV_ROLE, size=528 * tpb, coalescing_group=1
                            ),
                            BufferConfig(role=Role.INDEX_KEY, size=132 * tpb, coalescing_group=3),
                        ],
                    )
                )
            else:
                config_layers.append(
                    AttentionLayerConfig(
                        layer_id=LayerId(local),
                        buffers=[
                            BufferConfig(role=Role.KEY, size=512 * tpb, coalescing_group=0),
                            BufferConfig(role=Role.VALUE, size=512 * tpb, coalescing_group=0),
                            BufferConfig(role=Role.INDEX_KEY, size=132 * tpb, coalescing_group=3),
                        ],
                    )
                )

        # Pool group 0 (attention lifecycle, layer_group_id=0):
        if use_fp8:
            attn_pools = [
                SimpleNamespace(
                    base_address=0x1000000,
                    slot_bytes=2 * 512 * tpb,
                    storage_medium=CacheTier.GPU_MEM,
                ),
                SimpleNamespace(
                    base_address=0x2000000,
                    slot_bytes=12 * 528 * tpb,
                    storage_medium=CacheTier.GPU_MEM,
                ),
                SimpleNamespace(
                    base_address=0x3000000,
                    slot_bytes=13 * 132 * tpb,
                    storage_medium=CacheTier.GPU_MEM,
                ),
            ]
            attn_coalesced = [
                SimpleNamespace(
                    pool_index=0,
                    offset=0,
                    single_buffer_size=512 * tpb,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(mtp_local), role=Role.KEY),
                        SimpleNamespace(layer_id=LayerId(mtp_local), role=Role.VALUE),
                    ],
                ),
                SimpleNamespace(
                    pool_index=1,
                    offset=0,
                    single_buffer_size=528 * tpb,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(i), role=SPARSE_MQA_FP8_KV_ROLE)
                        for i in main_attn_locals
                    ],
                ),
                SimpleNamespace(
                    pool_index=2,
                    offset=0,
                    single_buffer_size=132 * tpb,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(i), role=Role.INDEX_KEY)
                        for i in all_attn_locals
                    ],
                ),
            ]
        else:
            attn_pools = [
                SimpleNamespace(
                    base_address=0x1000000,
                    slot_bytes=26 * 512 * tpb,
                    storage_medium=CacheTier.GPU_MEM,
                ),
                SimpleNamespace(
                    base_address=0x3000000,
                    slot_bytes=13 * 132 * tpb,
                    storage_medium=CacheTier.GPU_MEM,
                ),
            ]
            attn_coalesced = [
                SimpleNamespace(
                    pool_index=0,
                    offset=0,
                    single_buffer_size=512 * tpb,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(i), role=r)
                        for i in all_attn_locals
                        for r in (Role.KEY, Role.VALUE)
                    ],
                ),
                SimpleNamespace(
                    pool_index=1,
                    offset=0,
                    single_buffer_size=132 * tpb,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(i), role=Role.INDEX_KEY)
                        for i in all_attn_locals
                    ],
                ),
            ]

        # Pool group 1 (GDP recurrent lifecycle, layer_group_id=1):
        ssm_pools = [
            SimpleNamespace(
                base_address=0x4000000,
                slot_bytes=len(gdp_locals) * conv_bytes,
                storage_medium=CacheTier.GPU_MEM,
            ),
            SimpleNamespace(
                base_address=0x5000000,
                slot_bytes=len(gdp_locals) * ssm_bytes,
                storage_medium=CacheTier.GPU_MEM,
            ),
        ]
        ssm_coalesced = [
            SimpleNamespace(
                pool_index=0,
                offset=0,
                single_buffer_size=conv_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=MambaRole.CONV_STATE)
                    for i in gdp_locals
                ],
            ),
            SimpleNamespace(
                pool_index=1,
                offset=0,
                single_buffer_size=ssm_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=MambaRole.SSM_STATE)
                    for i in gdp_locals
                ],
            ),
        ]

        pg_attn = SimpleNamespace(
            pool_group_index=0,
            num_slots=64,
            pools=attn_pools,
            slot_desc=SimpleNamespace(
                variants=[SimpleNamespace(layer_group_id=0, coalesced_buffers=attn_coalesced)]
            ),
        )
        pg_ssm = SimpleNamespace(
            pool_group_index=1,
            num_slots=16,
            pools=ssm_pools,
            slot_desc=SimpleNamespace(
                variants=[SimpleNamespace(layer_group_id=1, coalesced_buffers=ssm_coalesced)]
            ),
        )
        init_cfg = SimpleNamespace(layers=config_layers, tokens_per_block=tpb)
        mgr.kv_cache_manager_py_config = init_cfg
        mgr.impl = SimpleNamespace(
            init_config=init_cfg,
            pool_group_descs=[pg_attn, pg_ssm],
            buffer_grouping=[
                [buf for cb in attn_coalesced for buf in cb.buffer_ids],
                [buf for cb in ssm_coalesced for buf in cb.buffer_ids],
            ],
        )
        return mgr

    def _make_rank_info(*, name: str, tp_size: int, enable_attention_dp: bool) -> RankInfo:
        return RankInfo(
            instance_name=name,
            instance_rank=0,
            tp_size=tp_size,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            dp_size=tp_size if enable_attention_dp else 1,
            dp_rank=0,
            layer_num_per_pp=[57],
            sender_endpoints=["tcp://127.0.0.1:5000"],
            self_endpoint="tcp://127.0.0.1:5000",
            transfer_engine_info=b"",
            attention=AttentionInfo(
                kv_heads_per_rank=1,
                tokens_per_block=tpb,
                dims_per_head=256,
                element_bytes=2,
                enable_attention_dp=enable_attention_dp,
                is_mla=False,
            ),
        )

    fp8_mgr_tp4 = _build_extractor_ready_manager(use_fp8=True, mamba_tp_size=4)
    fp8_mgr_dep4 = _build_extractor_ready_manager(use_fp8=True, mamba_tp_size=1)
    bf16_mgr_tp4 = _build_extractor_ready_manager(use_fp8=False, mamba_tp_size=4)

    pt_fp8_tp4 = build_page_table_from_manager(fp8_mgr_tp4)
    pt_fp8_dep4 = build_page_table_from_manager(fp8_mgr_dep4)
    pt_bf16_tp4 = build_page_table_from_manager(bf16_mgr_tp4)

    attn_group = pt_fp8_tp4.layer_groups[0]
    mamba_group = pt_fp8_tp4.layer_groups[1]
    assert isinstance(attn_group, AttentionLayerGroup)
    assert isinstance(mamba_group, MambaLayerGroup)
    assert len(attn_group.pool_views) == 3

    views_by_role = {frozenset(v.pool_role): v for v in attn_group.pool_views}
    fp8_view = views_by_role[frozenset({str(SPARSE_MQA_FP8_KV_ROLE)})]
    mtp_view = views_by_role[frozenset({str(Role.KEY), str(Role.VALUE)})]
    idx_view = views_by_role[frozenset({str(Role.INDEX_KEY)})]

    assert fp8_view.mapper_kind == MapperKind.REPLICATED
    assert fp8_view.num_kv_heads is None
    assert len(fp8_view.buffer_entries) == 12
    assert mtp_view.mapper_kind == MapperKind.INDEXED
    assert mtp_view.num_kv_heads == 1
    assert len(mtp_view.buffer_entries) == 2
    assert idx_view.mapper_kind == MapperKind.REPLICATED
    assert len(idx_view.buffer_entries) == 13

    # Matching FP8 peers validate cleanly; FP8 vs BF16 mismatch is caught loudly.
    AttentionPolicy.validate_peer_compatible(pt_fp8_tp4, pt_fp8_dep4)
    with pytest.raises(ValueError, match="replicated roles differ"):
        AttentionPolicy.validate_peer_compatible(pt_fp8_tp4, pt_bf16_tp4)

    # MambaPolicy validates both symmetric TP4->TP4 and asymmetric TP4->DEP4 resharding.
    ri_tp4 = _make_rank_info(name="ctx_tp4", tp_size=4, enable_attention_dp=False)
    ri_dep4 = _make_rank_info(name="gen_dep4", tp_size=4, enable_attention_dp=True)
    MambaPolicy.validate_peer_compatible(ri_tp4, ri_tp4, pt_fp8_tp4, pt_fp8_tp4)
    MambaPolicy.validate_peer_compatible(ri_tp4, ri_dep4, pt_fp8_tp4, pt_fp8_dep4)


# ---------------------------------------------------------------------------
# GPU / Blackwell Triton parity tests (skipped cleanly on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_write_fp8_rows_and_gather_bf16_parity() -> None:
    """Verify Triton write_fp8_rows and gather_bf16 match CPU references on strided pools."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9001)
    num_blocks, block_size, coalesced_layers, active_slot = 4, 16, 12, 7
    num_tokens = 40

    k = torch.randn((num_tokens, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((num_tokens, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    slots = torch.randperm(num_blocks * block_size, generator=gen, dtype=torch.int32)[
        :num_tokens
    ].to(device)
    slots[5] = -1  # verify skipped slot stays zero

    backing = torch.zeros(
        (num_blocks, coalesced_layers, block_size, FP8_ROW_BYTES), dtype=torch.uint8, device=device
    )
    kv_view = backing[:, active_slot]
    write_fp8_rows(k, v, kv_view, slots)

    ref_packed = quantize_kv_528b_ref(k.cpu(), v.cpu())
    for i in range(num_tokens):
        s = int(slots[i].item())
        if s < 0:
            continue
        got_row = kv_view[s // block_size, s % block_size].cpu()
        assert torch.equal(got_row, ref_packed[i])
    for other in range(coalesced_layers):
        if other != active_slot:
            assert int(backing[:, other].sum().item()) == 0

    query_rows = torch.cat([slots[:12], torch.tensor([-1, num_blocks * block_size], device=device)])
    got_bf16 = triton_sparse_mqa_fp8_gather_bf16(kv_view, query_rows.to(torch.int32))
    ref_bf16 = gather_bf16_528b_ref(kv_view.cpu(), query_rows.cpu().to(torch.int32))
    assert torch.equal(got_bf16.cpu(), ref_bf16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("h_q", [4, 8, 16, 32])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_cuda_triton_sparse_mqa_fp8_fwd_decode_and_prefill_parity(
    h_q: int, num_splits: int
) -> None:
    """Verify Triton FP8 sparse-MQA forward (decode split-K + prefill workspace) vs reference."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9100 + h_q * 10 + num_splits)
    num_blocks, block_size, coalesced_layers, active_slot = 8, 32, 4, 2
    total_slots = num_blocks * block_size
    s_q, topk = 4, 128
    sm_scale = HEAD_DIM**-0.5

    k = torch.randn((total_slots, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((total_slots, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    q = torch.randn((s_q, h_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    backing = torch.zeros(
        (num_blocks, coalesced_layers, block_size, FP8_ROW_BYTES), dtype=torch.uint8, device=device
    )
    kv_view = backing[:, active_slot]
    write_fp8_rows(k, v, kv_view, torch.arange(total_slots, dtype=torch.int32, device=device))

    indices = torch.randint(0, total_slots, (s_q, 1, topk), generator=gen, dtype=torch.int32).to(
        device
    )
    indices[1, 0, 64:] = -1
    indices[2, 0, :] = -1  # empty row
    topk_len = torch.tensor([topk, 80, topk, 32], dtype=torch.int32, device=device)

    out_gpu, max_gpu, lse_gpu = triton_sparse_mqa_fp8_fwd(
        q, kv_view, indices, sm_scale, topk_length=topk_len, num_splits=num_splits
    )
    out_ref, max_ref, lse_ref = sparse_mqa_fp8_ref(
        q.cpu(), kv_view.cpu(), indices.cpu(), sm_scale, topk_length=topk_len.cpu()
    )

    assert torch.equal(out_gpu[2].cpu(), torch.zeros(h_q, HEAD_DIM, dtype=torch.bfloat16))
    assert bool((max_gpu[2].cpu() == -float("inf")).all())
    assert bool((lse_gpu[2].cpu() == float("inf")).all())
    valid = [0, 1, 3]
    torch.testing.assert_close(
        out_gpu[valid].cpu().float(), out_ref[valid].float(), atol=2.5e-2, rtol=2.5e-2
    )
    torch.testing.assert_close(max_gpu[valid].cpu(), max_ref[valid], atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(lse_gpu[valid].cpu(), lse_ref[valid], atol=2.5e-2, rtol=2.5e-2)

    # Verify gather + triton_sparse_mqa_fwd prefill path matches direct FP8.
    seq_rows = torch.arange(total_slots, dtype=torch.int32, device=device)
    ws = torch.empty((total_slots, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=device)
    triton_sparse_mqa_fp8_gather_bf16(kv_view, seq_rows, out=ws)
    out_bf16, _, _ = triton_sparse_mqa_fwd(
        q, ws, indices, sm_scale, topk_length=topk_len, num_splits=num_splits
    )
    torch.testing.assert_close(
        out_bf16[valid].cpu().float(), out_gpu[valid].cpu().float(), atol=2.5e-2, rtol=2.5e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_int64_stride_over_2gib_pool() -> None:
    """Verify 64-bit byte addressing on a >2 GiB FP8 KV pool without int32 overflow."""
    free_bytes, _ = torch.cuda.mem_get_info()
    target_bytes = (1 << 31) + (64 << 20)  # 2.0625 GiB
    if free_bytes < target_bytes + (512 << 20):
        pytest.skip("Insufficient free GPU memory for >2 GiB int64 stride test.")

    device = torch.device("cuda")
    block_size = 64
    block_bytes = block_size * FP8_ROW_BYTES
    num_blocks = (target_bytes + block_bytes - 1) // block_bytes
    assert num_blocks * block_bytes > (1 << 31)

    cache = torch.zeros((num_blocks, block_size, FP8_ROW_BYTES), dtype=torch.uint8, device=device)
    high_block = num_blocks - 1
    high_slot = high_block * block_size + 7
    assert high_block * block_bytes > (1 << 31)

    gen = torch.Generator(device="cpu").manual_seed(9200)
    k = torch.randn((2, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((2, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    slots = torch.tensor([3, high_slot], dtype=torch.int32, device=device)
    write_fp8_rows(k, v, cache, slots)

    q = torch.randn((1, 8, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    indices = torch.tensor([[[3, high_slot, -1, -1]]], dtype=torch.int32, device=device)
    out_gpu, _, _ = triton_sparse_mqa_fp8_fwd(q, cache, indices, HEAD_DIM**-0.5, num_splits=1)
    gathered = triton_sparse_mqa_fp8_gather_bf16(cache, slots)

    ref_packed = quantize_kv_528b_ref(k.cpu(), v.cpu())
    assert torch.equal(cache[high_block, 7].cpu(), ref_packed[1])
    ref_out, _, _ = sparse_mqa_fp8_ref(
        q.cpu(),
        ref_packed.unsqueeze(1),
        torch.tensor([[[0, 1, -1, -1]]], dtype=torch.int32),
        HEAD_DIM**-0.5,
    )
    torch.testing.assert_close(out_gpu.cpu().float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    k_dq, v_dq = dequantize_kv_528b_ref(ref_packed)
    assert torch.equal(gathered.cpu()[:, 0], torch.cat([k_dq, v_dq], dim=-1).to(torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_decode_static_buffer_append_and_attention_parity() -> None:
    """Verify sequential decode KV append + attention writes exact results into static output buffers."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(9300)
    num_blocks, block_size, h_q, topk = 4, 32, 8, 64
    batch = 2

    cache = torch.zeros((num_blocks, block_size, FP8_ROW_BYTES), dtype=torch.uint8, device=device)
    # Prime history.
    hist_n = 80
    write_fp8_rows(
        torch.randn((hist_n, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device),
        torch.randn((hist_n, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device),
        cache,
        torch.arange(hist_n, dtype=torch.int32, device=device),
    )

    q_buf = torch.randn((batch, h_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    k_buf = torch.randn((batch, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    v_buf = torch.randn((batch, HEAD_DIM), generator=gen, dtype=torch.bfloat16).to(device)
    slot_buf = torch.tensor([80, 81], dtype=torch.int32, device=device)
    idx_buf = torch.randint(0, 82, (batch, 1, topk), generator=gen, dtype=torch.int32).to(device)
    out_buf = torch.empty((batch, h_q, HEAD_DIM), dtype=torch.bfloat16, device=device)

    append_sparse_mqa_fp8_kv(k_buf, v_buf, cache, slot_buf)
    sparse_mqa_fp8_attention(q_buf, cache, idx_buf, out=out_buf)

    # Update input buffers in-place for the next decode step and verify static output parity.
    q_buf.copy_(torch.randn((batch, h_q, HEAD_DIM), generator=gen, dtype=torch.bfloat16))
    k_buf.copy_(torch.randn((batch, HEAD_DIM), generator=gen, dtype=torch.bfloat16))
    v_buf.copy_(torch.randn((batch, HEAD_DIM), generator=gen, dtype=torch.bfloat16))
    slot_buf.copy_(torch.tensor([82, 83], dtype=torch.int32))
    idx_buf[:, 0, 0] = 82
    idx_buf[:, 0, 1] = 83
    append_sparse_mqa_fp8_kv(k_buf, v_buf, cache, slot_buf)
    sparse_mqa_fp8_attention(q_buf, cache, idx_buf, out=out_buf)
    torch.cuda.synchronize()

    expected_rows = quantize_kv_528b_ref(k_buf.cpu(), v_buf.cpu())
    actual_rows = cache.view(-1, FP8_ROW_BYTES)[slot_buf.long()].cpu()
    assert torch.equal(actual_rows, expected_rows)
    eager = sparse_mqa_fp8_attention(q_buf, cache, idx_buf)
    torch.testing.assert_close(out_buf, eager, atol=0.0, rtol=0.0)
