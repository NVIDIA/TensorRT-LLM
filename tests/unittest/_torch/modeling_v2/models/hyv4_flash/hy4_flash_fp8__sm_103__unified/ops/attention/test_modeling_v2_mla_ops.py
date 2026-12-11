# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local MLA attention ops:
- ``ops/attention/mla_mrope_kv_append``
- ``ops/attention/swa_window_indices``
- ``ops/attention/flashinfer_sparse_mla``
"""

from __future__ import annotations

import math
from typing import Optional

import pytest
import torch
from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.flashinfer_sparse_mla import (  # noqa: E501
    DEFAULT_SOFTMAX_SCALE,
    KV_HEAD_DIM,
    WORKSPACE_BYTES,
    counter_bytes,
    flashinfer_sparse_mla,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.mla_mrope_kv_append import (  # noqa: E501
    FP8_E4M3_MAX,
    KV_LORA_RANK,
    MLA_LATENT_DIM,
    MROPE_SECTION,
    QK_ROPE_HEAD_DIM,
    SPARSE_ROPE_THETA,
    SWA_ROPE_THETA,
    TOKENS_PER_BLOCK,
    build_mrope_cos_sin_cache,
    mla_mrope_kv_append,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.swa_window_indices import (  # noqa: E501
    DEFAULT_TOKENS_PER_BLOCK,
    DEFAULT_WINDOW_SIZE,
    MAX_SEQ_LEN,
    swa_window_indices,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "MLA attention op tests require a CUDA device"

DEVICE = "cuda"
QK_NOPE_DIM = 192

_MAX_POS = 16384
_COS_SIN_CACHE: dict[float, torch.Tensor] = {}

#: E4M3 carries 3 explicit mantissa bits (1 ULP = 2^-3 relative; min subnormal = 2^-9).
_E4M3_ULP_RTOL = 2.0**-3
_E4M3_SUBNORMAL_ATOL = 2.0**-9
_E4M3_MAX_INEXACT_FRACTION = 1e-3

# FlashinferSparseMla comparison bands (measured across all 18 cells on SM_103):
_FP8_KV_SCALE = 0.75
_FP8_Q_SCALE = 0.85
_BF16_BAND = dict(element_ulp=4.0, rms_ulp=1.0)
_BF16_MIN_COS = 0.99995
_FP8_MAX_REL_RMS = 2**-4  # 0.0625
_FP8_MAX_P999_REL = 0.06
_FP8_MIN_COS = 0.999
_LSE_ATOL = 1e-4
_LSE_RTOL = 1e-5


# ---------------------------------------------------------------------------
# Shared hybrid KVCacheManagerV2 helper
# ---------------------------------------------------------------------------


def _make_hybrid_kvcm2(
    max_batch_size: int,
    max_tokens: int = 131072,
    tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
    window_size: int = DEFAULT_WINDOW_SIZE,
    max_seq_len: int = MAX_SEQ_LEN,
    dtype: DataType = DataType.BF16,
) -> tuple[KVCacheManagerV2, int, int]:
    """Create a real hybrid sparse(5120) + SWA(512) MLA KVCacheManagerV2.

    Returns ``(manager, swa_layer_idx, swa_pool_idx)``. Having 2 layers per pool yields
    ``index_scales[swa_pool_idx] == 2`` (non-unit scaled page indices).
    """
    mgr = KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=max_tokens,
            enable_block_reuse=False,
            max_attention_window=[max_seq_len, max_seq_len, window_size, window_size],
        ),
        CacheType.SELFKONLY,
        num_layers=4,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=dtype,
    )
    swa_layer_idx = 2
    swa_pool_idx = mgr.layer_to_pool_mapping_dict[swa_layer_idx]
    assert mgr.is_vswa and mgr.num_pools == 2
    assert int(mgr.index_scales[swa_pool_idx]) == 2
    return mgr, swa_layer_idx, swa_pool_idx


# ---------------------------------------------------------------------------
# 1. mla_mrope_kv_append helpers & tests
# ---------------------------------------------------------------------------


def _get_cos_sin(rope_theta: float) -> torch.Tensor:
    key = float(rope_theta)
    if key not in _COS_SIN_CACHE:
        _COS_SIN_CACHE[key] = build_mrope_cos_sin_cache(_MAX_POS, key, device=DEVICE)
    return _COS_SIN_CACHE[key]


def _assert_bf16_within_1ulp(out: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    assert out.dtype == ref.dtype == torch.bfloat16, (label, out.dtype, ref.dtype)
    assert out.shape == ref.shape, (label, out.shape, ref.shape)
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)


def _assert_fp8_close(out: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    assert out.dtype == ref.dtype == torch.float8_e4m3fn, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    out_f, ref_f = out.float(), ref.float()
    assert not bool(torch.isnan(out_f).any()), f"{label}: NaN in FP8 output"
    torch.testing.assert_close(out_f, ref_f, rtol=_E4M3_ULP_RTOL, atol=_E4M3_SUBNORMAL_ATOL)
    inexact = int(
        (out.contiguous().view(torch.uint8) != ref.contiguous().view(torch.uint8)).sum().item()
    )
    allowed = max(1, int(_E4M3_MAX_INEXACT_FRACTION * out.numel()))
    assert inexact <= allowed, (
        f"{label}: {inexact}/{out.numel()} FP8 bytes differ (allowed {allowed})"
    )


def _build_append_inputs(spec: dict, seed: int) -> dict:
    """Build deterministic GPU inputs for one mla_mrope_kv_append Cell spec."""
    g = torch.Generator().manual_seed(seed)
    tokens = spec["tokens"]
    heads = spec["heads"]
    q_dim = spec["q_dim"]
    mrope_3d = spec["mrope_3d"]
    rope_theta = spec["rope_theta"]
    kv_dtype = torch.float8_e4m3fn if spec["kv_dtype"] == "fp8" else torch.bfloat16
    quant_q = spec["quant_q"]
    cyclic_len = spec["cyclic_len"]
    pool_blocks = spec["pool_blocks"]
    tpb = TOKENS_PER_BLOCK
    cached = spec.get("cached", 0)
    strided_pool = spec.get("strided_pool", False)
    skip_mask = spec.get("skip_mask", False)

    if tokens in (1, 6, 64) and cached == 0 and not mrope_3d:
        if tokens == 6:
            num_reqs = 1
            start_pos = 510 if cyclic_len > 0 else 190
            req_indices = torch.zeros(tokens, dtype=torch.int32)
            kv_positions = torch.arange(start_pos, start_pos + tokens, dtype=torch.int32)
            seq_lens = torch.tensor([start_pos + tokens], dtype=torch.int32)
        else:
            num_reqs = tokens
            req_indices = torch.arange(num_reqs, dtype=torch.int32)
            kv_positions = torch.randint(0, 5000, (num_reqs,), generator=g, dtype=torch.int32)
            if cyclic_len > 0 and num_reqs >= 4:
                kv_positions[0] = cyclic_len - 1
                kv_positions[1] = cyclic_len
                kv_positions[2] = cyclic_len + 1
                kv_positions[3] = 5119
            seq_lens = kv_positions + 1
    elif tokens == 384 and cached == 0 and not mrope_3d:
        num_reqs = 64
        starts = torch.randint(0, 4800, (num_reqs,), generator=g, dtype=torch.int32)
        if cyclic_len > 0:
            starts[0] = cyclic_len - 3
        req_indices = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(6)
        offsets = torch.arange(6, dtype=torch.int32).repeat(num_reqs)
        kv_positions = starts.repeat_interleave(6) + offsets
        seq_lens = starts + 6
    else:
        num_reqs = 2 if tokens >= 512 and not skip_mask else 1
        if num_reqs == 2:
            t0 = tokens // 2
            t1 = tokens - t0
            req_indices = torch.cat(
                [torch.zeros(t0, dtype=torch.int32), torch.ones(t1, dtype=torch.int32)]
            )
            kv_positions = torch.cat(
                [
                    torch.arange(cached, cached + t0, dtype=torch.int32),
                    torch.arange(cached + 19, cached + 19 + t1, dtype=torch.int32),
                ]
            )
            seq_lens = torch.tensor([cached + t0, cached + 19 + t1], dtype=torch.int32)
        else:
            req_indices = torch.zeros(tokens, dtype=torch.int32)
            kv_positions = torch.arange(cached, cached + tokens, dtype=torch.int32)
            seq_lens = torch.tensor([cached + tokens], dtype=torch.int32)

    if mrope_3d:
        base_p = kv_positions.clamp(min=0)
        p_t = (base_p // 4 + 3).clamp(0, _MAX_POS - 1)
        p_h = (base_p % 37 + 11).clamp(0, _MAX_POS - 1)
        p_w = ((base_p * 7) % 53 + 2).clamp(0, _MAX_POS - 1)
        position_ids = torch.stack([p_t, p_h, p_w], dim=0).to(torch.int32)
    else:
        position_ids = kv_positions.clamp(0, _MAX_POS - 1).to(torch.int32)

    if cyclic_len > 0:
        bt_cols = math.ceil(cyclic_len / tpb) + 2
    else:
        bt_cols = max(math.ceil(5120 / tpb) + 2, math.ceil((cached + tokens + 64) / tpb) + 2)

    block_table = torch.full((num_reqs, bt_cols), -1, dtype=torch.int32)
    perm = torch.randperm(pool_blocks, generator=g, dtype=torch.int32)
    used_pairs: set[tuple[int, int]] = set()
    cursor = 0
    for i in range(tokens):
        r = int(req_indices[i].item())
        p = int(kv_positions[i].item())
        if p < 0 or r < 0:
            continue
        eff = (p % cyclic_len) if cyclic_len > 0 else p
        bc = eff // tpb
        if (r, bc) not in used_pairs:
            used_pairs.add((r, bc))
            assert cursor < pool_blocks, (
                f"pool_blocks={pool_blocks} too small for {len(used_pairs)} unique blocks"
            )
            block_table[r, bc] = perm[cursor]
            cursor += 1

    if skip_mask:
        kv_positions[0] = -1
        req_indices[1] = -1
        r2 = int(req_indices[2].item())
        bc2 = int(kv_positions[2].item()) // tpb
        block_table[r2, bc2] = -1

    if strided_pool:
        backing = torch.randint(
            0, 256, (pool_blocks, 2, tpb, MLA_LATENT_DIM), dtype=torch.uint8, generator=g
        )
        if kv_dtype == torch.bfloat16:
            backing = torch.randn(pool_blocks, 2, tpb, MLA_LATENT_DIM, generator=g).to(
                torch.bfloat16
            )
            kv_cache = backing[:, 0, :, :]
        else:
            kv_cache = backing.view(torch.float8_e4m3fn)[:, 0, :, :]
    else:
        if kv_dtype == torch.bfloat16:
            kv_cache = torch.randn(pool_blocks, tpb, MLA_LATENT_DIM, generator=g).to(torch.bfloat16)
        else:
            kv_cache = (torch.randn(pool_blocks, tpb, MLA_LATENT_DIM, generator=g) * 10.0).to(
                torch.float8_e4m3fn
            )

    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 3.0).to(torch.bfloat16)
    if kv_dtype == torch.float8_e4m3fn and tokens >= 16:
        latent[0, 0] = 600.0
        latent[0, 512] = -700.0

    q = None
    q_out = None
    if heads > 0:
        q = (torch.randn(tokens, heads, q_dim, generator=g) * 3.0).to(torch.bfloat16)
        if quant_q:
            q[0, 0, 0] = 650.0
            q[0, 0, q_dim - 2] = -800.0
            q_out = torch.empty(tokens, heads, q_dim, dtype=torch.float8_e4m3fn)

    kv_scale = spec.get("kv_scale", None)
    q_scale = spec.get("q_scale", None)
    kv_scale_t = (
        torch.tensor([kv_scale], dtype=torch.float32, device=DEVICE)
        if kv_scale is not None
        else None
    )
    q_scale_t = (
        torch.tensor([q_scale], dtype=torch.float32, device=DEVICE)
        if q_scale is not None
        else None
    )

    kv_cache_cuda = kv_cache.cuda()
    if strided_pool:
        backing_cuda = backing.cuda()
        kv_cache_cuda = (
            backing_cuda[:, 0, :, :]
            if kv_dtype == torch.bfloat16
            else backing_cuda.view(torch.float8_e4m3fn)[:, 0, :, :]
        )
    else:
        backing_cuda = None

    return dict(
        q=None if q is None else q.cuda(),
        latent=latent.cuda(),
        position_ids=position_ids.cuda(),
        cos_sin_cache=_get_cos_sin(rope_theta),
        kv_cache=kv_cache_cuda,
        backing=backing_cuda,
        block_table=block_table.cuda(),
        req_indices=req_indices.cuda(),
        kv_positions=kv_positions.cuda(),
        q_out=None if q_out is None else q_out.cuda(),
        kv_scale_orig_quant=kv_scale_t,
        q_scale_orig_quant=q_scale_t,
        seq_lens=seq_lens.cuda() if cyclic_len > 0 else None,
        cyclic_kv_cache_len=cyclic_len,
        mrope_section=MROPE_SECTION,
    )


def _append_call_kwargs(b: dict) -> dict:
    return dict(
        q=b["q"],
        latent=b["latent"],
        position_ids=b["position_ids"],
        cos_sin_cache=b["cos_sin_cache"],
        kv_cache=b["kv_cache"],
        block_table=b["block_table"],
        req_indices=b["req_indices"],
        kv_positions=b["kv_positions"],
        q_out=b["q_out"],
        kv_scale_orig_quant=b["kv_scale_orig_quant"],
        q_scale_orig_quant=b["q_scale_orig_quant"],
        seq_lens=b["seq_lens"],
        cyclic_kv_cache_len=b["cyclic_kv_cache_len"],
        mrope_section=b["mrope_section"],
    )


def _verify_append_against_reference(b: dict, q_before, kv_before, q_actual, kv_actual) -> None:
    ref_kw = _append_call_kwargs(b)
    ref_kw["q"] = None if q_before is None else q_before.clone()
    ref_kw["kv_cache"] = kv_before.clone()
    ref_q, ref_kv = mla_mrope_kv_append.reference(**ref_kw)

    if ref_q is None:
        assert q_actual is None
    elif b["q_out"] is not None:
        assert torch.equal(b["q"], q_before), "BF16 input q was mutated when q_out was provided"
        _assert_fp8_close(q_actual, ref_q, "q_out(fp8)")
    else:
        q_nope_dim = q_actual.shape[-1] - QK_ROPE_HEAD_DIM
        if q_nope_dim > 0:
            assert torch.equal(q_actual[..., :q_nope_dim], q_before[..., :q_nope_dim]), (
                "q_nope was mutated by BF16 in-place q_pe rotation"
            )
        _assert_bf16_within_1ulp(q_actual[..., q_nope_dim:], ref_q[..., q_nope_dim:], "q_pe(bf16)")

    kv_act_u8 = kv_actual.contiguous().view(torch.uint8)
    kv_ref_u8 = ref_kv.contiguous().view(torch.uint8)
    kv_bef_u8 = kv_before.contiguous().view(torch.uint8)
    changed_mask = (kv_ref_u8 != kv_bef_u8).any(dim=-1)
    unchanged_mask = ~changed_mask

    assert torch.equal(kv_act_u8[unchanged_mask], kv_bef_u8[unchanged_mask]), (
        "KV cache slots outside written tokens were modified"
    )

    if bool(changed_mask.any()):
        if kv_actual.dtype == torch.bfloat16:
            assert torch.equal(
                kv_actual[changed_mask][:, :KV_LORA_RANK],
                ref_kv[changed_mask][:, :KV_LORA_RANK],
            ), "BF16 c_kv copy differs from reference"
            _assert_bf16_within_1ulp(
                kv_actual[changed_mask][:, KV_LORA_RANK:],
                ref_kv[changed_mask][:, KV_LORA_RANK:],
                "k_pe(bf16)",
            )
        else:
            _assert_fp8_close(kv_actual[changed_mask], ref_kv[changed_mask], "kv_cache(fp8)")


def _hf_hyv4_rotary_and_apply(
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    position_ids_3d: torch.Tensor,
    rope_theta: float,
    mrope_section: tuple[int, int, int] = MROPE_SECTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of HF PR #50903 HYV4FlashRotaryEmbedding + rotate_half + apply_rotary_pos_emb."""
    dim = QK_ROPE_HEAD_DIM
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=q_pe.device) / dim)
    )
    freqs = position_ids_3d[..., None].float() * inv_freq
    cos = freqs.cos()
    sin = freqs.sin()

    def recomposition_frequencies(freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0].clone()
        for axis, offset in enumerate((1, 2), start=1):
            length = mrope_section[axis] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[axis, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    cos = recomposition_frequencies(cos)
    sin = recomposition_frequencies(sin)

    def rotate_half_hf(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    cos_i = cos_u[..., : dim // 2].repeat_interleave(2, dim=-1)
    sin_i = sin_u[..., : dim // 2].repeat_interleave(2, dim=-1)

    q_embed = (q_pe.float() * cos_i) + (rotate_half_hf(q_pe).float() * sin_i)
    k_embed = (k_pe.float() * cos_i) + (rotate_half_hf(k_pe).float() * sin_i)
    return q_embed.to(q_pe.dtype), k_embed.to(k_pe.dtype)


@pytest.mark.parametrize("cell", mla_mrope_kv_append.CELLS, ids=lambda c: c.why)
def test_mla_mrope_kv_append_certified_cells(cell, certifying):  # noqa: F811
    certifying(mla_mrope_kv_append)
    b = _build_append_inputs(cell.spec, seed=cell.seed_base())
    q_before = None if b["q"] is None else b["q"].clone()
    kv_before = b["kv_cache"].clone()
    backing_other_before = None if b["backing"] is None else b["backing"][:, 1, :, :].clone()

    q_actual, kv_actual = mla_mrope_kv_append(**_append_call_kwargs(b))
    _verify_append_against_reference(b, q_before, kv_before, q_actual, kv_actual)

    if backing_other_before is not None:
        assert torch.equal(b["backing"][:, 1, :, :], backing_other_before), (
            "strided V2 sibling layer slice was overwritten"
        )

    if cell.spec.get("captured", False):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mla_mrope_kv_append(**_append_call_kwargs(b))
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_q_out, g_kv_out = mla_mrope_kv_append(**_append_call_kwargs(b))

        b2 = _build_append_inputs(cell.spec, seed=cell.seed_base() + 99991)
        if b["q"] is not None:
            b["q"].copy_(b2["q"])
        b["latent"].copy_(b2["latent"])
        b["position_ids"].copy_(b2["position_ids"])
        b["kv_cache"].copy_(b2["kv_cache"])
        b["block_table"].copy_(b2["block_table"])
        b["req_indices"].copy_(b2["req_indices"])
        b["kv_positions"].copy_(b2["kv_positions"])
        if b["seq_lens"] is not None:
            b["seq_lens"].copy_(b2["seq_lens"])

        q_before2 = None if b["q"] is None else b["q"].clone()
        kv_before2 = b["kv_cache"].clone()

        graph.replay()
        torch.cuda.synchronize()
        replay_q = None if g_q_out is None else g_q_out.clone()
        replay_kv = g_kv_out.clone()

        eager_q, eager_kv = mla_mrope_kv_append(**_append_call_kwargs(b2))
        if replay_q is not None:
            assert torch.equal(
                replay_q.contiguous().view(torch.uint8),
                eager_q.contiguous().view(torch.uint8),
            ), "CUDA graph replay Q differs from eager"
        assert torch.equal(
            replay_kv.contiguous().view(torch.uint8),
            eager_kv.contiguous().view(torch.uint8),
        ), "CUDA graph replay KV differs from eager"

        _verify_append_against_reference(b, q_before2, kv_before2, replay_q, replay_kv)


@pytest.mark.parametrize(
    "rope_theta", [SPARSE_ROPE_THETA, SWA_ROPE_THETA], ids=["sparse_1e7", "swa_1e4"]
)
def test_mla_mrope_kv_append_exact_hf_mrope_parity_and_negative_controls(
    rope_theta: float, certifying  # noqa: F811
):
    """Verify exact numerical parity with HF HYV4FlashRotaryEmbedding + negative controls."""
    certifying(mla_mrope_kv_append)
    g = torch.Generator().manual_seed(20261210 + int(rope_theta))
    tokens, heads = 128, 32
    q_init = (
        (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 2.0).to(torch.bfloat16).cuda()
    )
    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 2.0).to(torch.bfloat16).cuda()

    p_t = torch.cat([torch.arange(16), torch.full((96,), 16), torch.arange(28, 44)])
    h_grid = torch.arange(8).repeat_interleave(12) + 16
    w_grid = torch.arange(12).repeat(8) + 16
    p_h = torch.cat([torch.arange(16), h_grid, torch.arange(28, 44)])
    p_w = torch.cat([torch.arange(16), w_grid, torch.arange(28, 44)])
    position_ids = torch.stack([p_t, p_h, p_w], dim=0).to(torch.int32).cuda()
    kv_positions = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    req_indices = torch.zeros(tokens, dtype=torch.int32, device=DEVICE)
    block_table = torch.tensor([[3, 7, 11, 2]], dtype=torch.int32, device=DEVICE)
    kv_cache = torch.zeros(16, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.bfloat16, device=DEVICE)
    cos_sin = _get_cos_sin(rope_theta)

    q_work = q_init.clone()
    q_act, kv_act = mla_mrope_kv_append(
        q=q_work,
        latent=latent,
        position_ids=position_ids,
        cos_sin_cache=cos_sin,
        kv_cache=kv_cache,
        block_table=block_table,
        req_indices=req_indices,
        kv_positions=kv_positions,
    )
    q_ref, _ = mla_mrope_kv_append.reference(
        q=q_init,
        latent=latent,
        position_ids=position_ids,
        cos_sin_cache=cos_sin,
        kv_cache=torch.zeros_like(kv_cache),
        block_table=block_table,
        req_indices=req_indices,
        kv_positions=kv_positions,
    )

    q_pe_hf_in = q_init[..., KV_LORA_RANK:].transpose(0, 1).unsqueeze(0)
    k_pe_hf_in = latent[:, KV_LORA_RANK:].unsqueeze(0).unsqueeze(0)
    q_pe_hf, k_pe_hf = _hf_hyv4_rotary_and_apply(
        q_pe_hf_in, k_pe_hf_in, position_ids.unsqueeze(1), rope_theta
    )
    q_pe_hf = q_pe_hf.squeeze(0).transpose(0, 1).contiguous()
    k_pe_hf = k_pe_hf.squeeze(0).squeeze(0).contiguous()

    pages = block_table[0, kv_positions.long() // TOKENS_PER_BLOCK].long()
    offs = kv_positions.long() % TOKENS_PER_BLOCK
    k_pe_act = kv_act[pages, offs, KV_LORA_RANK:]

    _assert_bf16_within_1ulp(q_act[..., KV_LORA_RANK:], q_pe_hf, "HF q_pe parity")
    _assert_bf16_within_1ulp(k_pe_act, k_pe_hf, "HF k_pe parity")
    _assert_bf16_within_1ulp(q_act[..., KV_LORA_RANK:], q_ref[..., KV_LORA_RANK:], "op.ref q_pe")
    assert torch.equal(kv_act[pages, offs, :KV_LORA_RANK], latent[:, :KV_LORA_RANK])

    # Negative control 1: NeoX half-split rotation must strongly diverge from GPT-J pair rotation.
    half = QK_ROPE_HEAD_DIM // 2
    j = torch.arange(half, device=DEVICE)
    coord = torch.zeros(half, dtype=torch.long, device=DEVICE)
    coord[(j % 3 == 1) & (j < 30)] = 1
    coord[(j % 3 == 2) & (j < 30)] = 2
    p = position_ids.long()[coord, :].t()
    c = cos_sin[p, j][:, None, :]
    s = cos_sin[p, half + j][:, None, :]
    q_raw = q_init[..., KV_LORA_RANK:].float()
    q_neox = torch.cat(
        [
            q_raw[..., :half] * c - q_raw[..., half:] * s,
            q_raw[..., half:] * c + q_raw[..., :half] * s,
        ],
        dim=-1,
    ).to(torch.bfloat16)
    neox_rel_rms = float(
        (
            (q_act[..., KV_LORA_RANK:].float() - q_neox.float()).pow(2).mean().sqrt()
            / q_pe_hf.float().pow(2).mean().sqrt()
        ).item()
    )
    assert neox_rel_rms > 0.5, f"NeoX negative control failed to separate: rel_rms={neox_rel_rms}"

    # Negative control 2: Contiguous (non-interleaved) [12, 10, 10] MRoPE must strongly diverge.
    coord_contig = torch.cat(
        [
            torch.zeros(12, dtype=torch.long, device=DEVICE),
            torch.ones(10, dtype=torch.long, device=DEVICE),
            torch.full((10,), 2, dtype=torch.long, device=DEVICE),
        ]
    )
    p_c = position_ids.long()[coord_contig, :].t()
    cc, sc = cos_sin[p_c, j][:, None, :], cos_sin[p_c, half + j][:, None, :]
    x0, x1 = q_raw[..., 0::2], q_raw[..., 1::2]
    q_contig = (
        torch.stack([x0 * cc - x1 * sc, x1 * cc + x0 * sc], dim=-1)
        .reshape_as(q_raw)
        .to(torch.bfloat16)
    )
    contig_rel_rms = float(
        (
            (q_act[..., KV_LORA_RANK:].float() - q_contig.float()).pow(2).mean().sqrt()
            / q_pe_hf.float().pow(2).mean().sqrt()
        ).item()
    )
    assert contig_rel_rms > 0.1, (
        f"Contiguous MRoPE negative control failed to separate: rel_rms={contig_rel_rms}"
    )


@pytest.mark.parametrize("fp8_kv", [False, True], ids=["bf16_kv", "fp8_kv"])
def test_mla_mrope_kv_append_real_kv_cache_manager_v2_hybrid_sparse_and_swa(
    fp8_kv: bool, certifying  # noqa: F811
):
    """Drive mla_mrope_kv_append directly on real KVCacheManagerV2 hybrid sparse + SWA buffers."""
    certifying(mla_mrope_kv_append)
    kv_mgr, _, _ = _make_hybrid_kvcm2(
        max_batch_size=8,
        max_tokens=16384,
        tokens_per_block=TOKENS_PER_BLOCK,
        window_size=512,
        max_seq_len=5120,
        dtype=DataType.FP8 if fp8_kv else DataType.BF16,
    )
    try:
        req_ids = [100, 101]
        seq_lens_list = [150, 700]
        kv_mgr.add_dummy_requests(req_ids, token_nums=seq_lens_list, is_gen=False)

        num_pools = kv_mgr.num_pools
        max_blocks = kv_mgr.max_blocks_per_seq
        block_offsets = torch.zeros(
            num_pools, len(req_ids), 2, max_blocks, dtype=torch.int32, device=DEVICE
        )
        kv_mgr.copy_batch_block_offsets(
            block_offsets, req_ids, beam_width=1, num_contexts=len(req_ids), num_seqs=len(req_ids)
        )
        torch.cuda.synchronize()

        g = torch.Generator().manual_seed(4242 if not fp8_kv else 4343)
        for target_layer, sibling_layer, theta, heads in (
            (0, 1, SPARSE_ROPE_THETA, 8),
            (2, 3, SWA_ROPE_THETA, 16),
        ):
            pool_idx = int(kv_mgr.kv_cache_pool_mapping[target_layer, 0].item())
            buf_target = kv_mgr.get_buffers(target_layer, kv_layout="NHD")
            buf_sibling = kv_mgr.get_buffers(sibling_layer, kv_layout="NHD")
            assert buf_target is not None and buf_sibling is not None
            assert buf_target.ndim == 5 and buf_target.shape[-1] == MLA_LATENT_DIM

            scale_target = kv_mgr.get_layer_page_index_scale(target_layer)
            scale_sibling = kv_mgr.get_layer_page_index_scale(sibling_layer)
            assert scale_target == scale_sibling == 2
            buf_target.view(torch.uint8).zero_()
            sibling_own_before = buf_sibling[0::scale_sibling].clone()
            target_before = buf_target.clone()

            k_new = 16
            req_indices = torch.cat(
                [torch.zeros(k_new, dtype=torch.int32), torch.ones(k_new, dtype=torch.int32)]
            ).cuda()
            kv_positions = torch.cat(
                [
                    torch.arange(seq_lens_list[0] - k_new, seq_lens_list[0], dtype=torch.int32),
                    torch.arange(seq_lens_list[1] - k_new, seq_lens_list[1], dtype=torch.int32),
                ]
            ).cuda()
            tokens = 2 * k_new
            q_in = (
                (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 2.0)
                .to(torch.bfloat16)
                .cuda()
            )
            q_before = q_in.clone()
            latent = (
                (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 2.0).to(torch.bfloat16).cuda()
            )
            q_out = (
                torch.empty(tokens, heads, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
                if fp8_kv
                else None
            )
            kv_scale = torch.tensor([0.5], dtype=torch.float32, device=DEVICE) if fp8_kv else None
            q_scale = torch.tensor([0.5], dtype=torch.float32, device=DEVICE) if fp8_kv else None

            bt = block_offsets[pool_idx, :, 0, :].contiguous()
            cos_sin = _get_cos_sin(theta)
            q_act, kv_act = mla_mrope_kv_append(
                q=q_in,
                latent=latent,
                position_ids=kv_positions,
                cos_sin_cache=cos_sin,
                kv_cache=buf_target,
                block_table=bt,
                req_indices=req_indices,
                kv_positions=kv_positions,
                q_out=q_out,
                kv_scale_orig_quant=kv_scale,
                q_scale_orig_quant=q_scale,
            )
            q_ref, kv_ref = mla_mrope_kv_append.reference(
                q=q_before,
                latent=latent,
                position_ids=kv_positions,
                cos_sin_cache=cos_sin,
                kv_cache=target_before,
                block_table=bt,
                req_indices=req_indices,
                kv_positions=kv_positions,
                q_out=q_out,
                kv_scale_orig_quant=kv_scale,
                q_scale_orig_quant=q_scale,
            )

            assert torch.equal(
                buf_sibling[0::scale_sibling].contiguous().view(torch.uint8),
                sibling_own_before.contiguous().view(torch.uint8),
            ), f"Layer {target_layer} write corrupted sibling layer {sibling_layer} in pool {pool_idx}"
            assert bool((kv_act[0::scale_target].contiguous().view(torch.uint8) != 0).any()), (
                f"Layer {target_layer} wrote nothing into V2 pool {pool_idx}"
            )

            if fp8_kv:
                _assert_fp8_close(q_act, q_ref, f"V2 layer {target_layer} q_out")
                _assert_fp8_close(kv_act, kv_ref, f"V2 layer {target_layer} kv_cache")
            else:
                _assert_bf16_within_1ulp(
                    q_act[..., KV_LORA_RANK:],
                    q_ref[..., KV_LORA_RANK:],
                    f"V2 layer {target_layer} q",
                )
                assert torch.equal(kv_act[..., :KV_LORA_RANK], kv_ref[..., :KV_LORA_RANK]), (
                    f"V2 layer {target_layer} c_kv mismatch"
                )
                _assert_bf16_within_1ulp(
                    kv_act[..., KV_LORA_RANK:],
                    kv_ref[..., KV_LORA_RANK:],
                    f"V2 layer {target_layer} k_pe",
                )
    finally:
        kv_mgr.shutdown()


@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_mla_mrope_kv_append_all_local_head_counts(
    heads: int, kv_dtype: str, certifying  # noqa: F811
):
    """Explicitly verify all Hy4-Flash local head counts {4, 8, 16, 32, 64} in both BF16 and FP8."""
    certifying(mla_mrope_kv_append)
    spec = dict(
        tokens=64,
        heads=heads,
        q_dim=MLA_LATENT_DIM,
        mrope_3d=True,
        rope_theta=SPARSE_ROPE_THETA if heads <= 32 else SWA_ROPE_THETA,
        kv_dtype=kv_dtype,
        quant_q=(kv_dtype == "fp8"),
        kv_scale=0.5 if kv_dtype == "fp8" else None,
        q_scale=0.5 if kv_dtype == "fp8" else None,
        cyclic_len=512 if heads == 64 else 0,
        pool_blocks=128,
        cached=0,
    )
    b = _build_append_inputs(spec, seed=1000 + heads * 17 + (1 if kv_dtype == "fp8" else 0))
    q_before = b["q"].clone()
    kv_before = b["kv_cache"].clone()
    q_act, kv_act = mla_mrope_kv_append(**_append_call_kwargs(b))
    _verify_append_against_reference(b, q_before, kv_before, q_act, kv_act)


def test_mla_mrope_kv_append_empty_tokens_noop(certifying):  # noqa: F811
    """T == 0 returns cleanly without launching a kernel or mutating kv_cache."""
    certifying(mla_mrope_kv_append)
    q = torch.empty(0, 8, MLA_LATENT_DIM, dtype=torch.bfloat16, device=DEVICE)
    latent = torch.empty(0, MLA_LATENT_DIM, dtype=torch.bfloat16, device=DEVICE)
    pos = torch.empty(0, dtype=torch.int32, device=DEVICE)
    cos_sin = _get_cos_sin(SPARSE_ROPE_THETA)
    kv = torch.ones(4, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.bfloat16, device=DEVICE)
    kv_before = kv.clone()
    bt = torch.zeros(1, 4, dtype=torch.int32, device=DEVICE)
    req = torch.empty(0, dtype=torch.int32, device=DEVICE)
    kv_pos = torch.empty(0, dtype=torch.int32, device=DEVICE)

    q_act, kv_act = mla_mrope_kv_append(q, latent, pos, cos_sin, kv, bt, req, kv_pos)
    q_ref, kv_ref = mla_mrope_kv_append.reference(
        q, latent, pos, cos_sin, kv_before, bt, req, kv_pos
    )
    assert q_act.shape == q_ref.shape == (0, 8, MLA_LATENT_DIM)
    assert torch.equal(kv_act, kv_ref)


def test_mla_mrope_kv_append_is_valid_guards():
    """Demonstrate unguarded silent wrong behavior and verify validating() catches every bad input."""
    spec = dict(
        tokens=8,
        heads=8,
        q_dim=MLA_LATENT_DIM,
        mrope_3d=True,
        rope_theta=SPARSE_ROPE_THETA,
        kv_dtype="bf16",
        quant_q=False,
        cyclic_len=0,
        pool_blocks=32,
        cached=0,
    )
    b = _build_append_inputs(spec, seed=777)

    bad_scale = torch.tensor([0.125], dtype=torch.float32, device=DEVICE)
    kw = _append_call_kwargs(b)
    kw["kv_cache"] = b["kv_cache"].clone()
    kw["q"] = b["q"].clone()
    kw["kv_scale_orig_quant"] = bad_scale
    _, kv_unguarded = mla_mrope_kv_append(**kw)
    assert kv_unguarded.dtype == torch.bfloat16
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="kv_scale_orig_quant"):
        mla_mrope_kv_append(**kw)

    kw2 = _append_call_kwargs(b)
    kw2["q_scale_orig_quant"] = bad_scale
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="q_scale_orig_quant"):
        mla_mrope_kv_append(**kw2)

    kw3 = _append_call_kwargs(b)
    kw3["mrope_section"] = (12, 10, 8)
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="mrope_section"):
        mla_mrope_kv_append(**kw3)

    kw4 = _append_call_kwargs(b)
    kw4["mrope_section"] = (10, 11, 11)
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="interleaved"):
        mla_mrope_kv_append(**kw4)

    kw5 = _append_call_kwargs(b)
    kw5["position_ids"] = b["position_ids"].clone()
    kw5["position_ids"][0, 0] = _MAX_POS + 5
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="cos_sin_cache"):
        mla_mrope_kv_append(**kw5)

    kw6 = _append_call_kwargs(b)
    kw6["q"] = None
    kw6["q_out"] = torch.empty(8, 8, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="q_out requires q"):
        mla_mrope_kv_append(**kw6)

    kw7 = _append_call_kwargs(b)
    kw7["q_out"] = torch.empty_like(b["q"])
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="float8_e4m3fn"):
        mla_mrope_kv_append(**kw7)

    kw8 = _append_call_kwargs(b)
    kw8["block_table"] = b["block_table"][:, :4].contiguous()
    kw8["cyclic_kv_cache_len"] = 512
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="circular SWA"):
        mla_mrope_kv_append(**kw8)

    kw9 = _append_call_kwargs(b)
    kw9["latent"] = b["latent"][:, :512].contiguous()
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="latent"):
        mla_mrope_kv_append(**kw9)

    kw10 = _append_call_kwargs(b)
    kw10["block_table"] = b["block_table"].to(torch.int64)
    with validating(mla_mrope_kv_append), pytest.raises(AssertionError, match="block_table"):
        mla_mrope_kv_append(**kw10)


def test_mla_mrope_kv_append_fp8_saturation_and_wrong_scale_negative_control(
    certifying,  # noqa: F811
):
    """Verify FP8 E4M3 clamps outliers to +-448.0 without NaN and rejects wrong-scale controls."""
    certifying(mla_mrope_kv_append)
    tokens, heads = 16, 8
    g = torch.Generator().manual_seed(98765)
    q = (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 5.0).to(torch.bfloat16).cuda()
    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 5.0).to(torch.bfloat16).cuda()
    q[0, 0, :4] = torch.tensor([1000.0, -1000.0, 500.0, -500.0], dtype=torch.bfloat16, device=DEVICE)
    q[0, 0, KV_LORA_RANK : KV_LORA_RANK + 4] = torch.tensor(
        [900.0, -900.0, 700.0, -700.0], dtype=torch.bfloat16, device=DEVICE
    )
    latent[0, :4] = torch.tensor(
        [1200.0, -1200.0, 448.0, -448.0], dtype=torch.bfloat16, device=DEVICE
    )
    latent[0, KV_LORA_RANK : KV_LORA_RANK + 4] = torch.tensor(
        [800.0, -800.0, 600.0, -600.0], dtype=torch.bfloat16, device=DEVICE
    )

    pos = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    cos_sin = _get_cos_sin(SPARSE_ROPE_THETA)
    kv = torch.zeros(4, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    bt = torch.tensor([[2, 1]], dtype=torch.int32, device=DEVICE)
    req = torch.zeros(tokens, dtype=torch.int32, device=DEVICE)
    q_out = torch.empty(tokens, heads, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    kv_scale = torch.tensor([1.0], dtype=torch.float32, device=DEVICE)
    q_scale = torch.tensor([1.0], dtype=torch.float32, device=DEVICE)

    q_act, kv_act = mla_mrope_kv_append(
        q=q,
        latent=latent,
        position_ids=pos,
        cos_sin_cache=cos_sin,
        kv_cache=kv,
        block_table=bt,
        req_indices=req,
        kv_positions=pos,
        q_out=q_out,
        kv_scale_orig_quant=kv_scale,
        q_scale_orig_quant=q_scale,
    )
    q_ref, kv_ref = mla_mrope_kv_append.reference(
        q=q,
        latent=latent,
        position_ids=pos,
        cos_sin_cache=cos_sin,
        kv_cache=torch.zeros_like(kv),
        block_table=bt,
        req_indices=req,
        kv_positions=pos,
        q_out=q_out,
        kv_scale_orig_quant=kv_scale,
        q_scale_orig_quant=q_scale,
    )
    assert float(q_act[0, 0, 0].float().item()) == FP8_E4M3_MAX
    assert float(q_act[0, 0, 1].float().item()) == -FP8_E4M3_MAX
    assert float(kv_act[2, 0, 0].float().item()) == FP8_E4M3_MAX
    assert float(kv_act[2, 0, 1].float().item()) == -FP8_E4M3_MAX
    _assert_fp8_close(q_act, q_ref, "saturation q_out")
    _assert_fp8_close(kv_act, kv_ref, "saturation kv_cache")

    wrong_scale = torch.tensor([2.0], dtype=torch.float32, device=DEVICE)
    q_wrong, kv_wrong = mla_mrope_kv_append.reference(
        q=q,
        latent=latent,
        position_ids=pos,
        cos_sin_cache=cos_sin,
        kv_cache=torch.zeros_like(kv),
        block_table=bt,
        req_indices=req,
        kv_positions=pos,
        q_out=q_out,
        kv_scale_orig_quant=wrong_scale,
        q_scale_orig_quant=wrong_scale,
    )
    with pytest.raises(AssertionError):
        _assert_fp8_close(q_act, q_wrong, "wrong-scale q control")
    with pytest.raises(AssertionError):
        _assert_fp8_close(kv_act, kv_wrong, "wrong-scale kv control")


# ---------------------------------------------------------------------------
# 2. swa_window_indices helpers & tests
# ---------------------------------------------------------------------------


def _kvcm2_swa_block_tables(
    mgr: KVCacheManagerV2,
    swa_pool_idx: int,
    req_capacities: list[tuple[int, int]],
    pool_slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    req_ids = list(range(1, len(req_capacities) + 1))
    init_lens = [max(1, min(cap, max(hist, 64))) for cap, hist in req_capacities]
    mgr.add_dummy_requests(req_ids, init_lens)
    for rid, (cap, hist) in zip(req_ids, req_capacities):
        kv = mgr.kv_cache_map[rid]
        if hist > 0:
            assert kv.resize(cap, hist)
        elif cap > init_lens[rid - 1]:
            assert kv.resize(cap, 0)

    full_offsets = torch.full(
        (mgr.num_pools, pool_slots, 2, mgr.max_blocks_per_seq),
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    mgr.copy_batch_block_offsets(full_offsets, req_ids, 1, 0, len(req_ids))
    swa_view = full_offsets[swa_pool_idx, :, 0, :]
    assert swa_view.stride(1) == 1 and swa_view.stride(0) == 2 * mgr.max_blocks_per_seq
    return full_offsets, swa_view


def _make_circular_block_tables(
    pool_slots: int,
    cyclic_window_size: int,
    tokens_per_block: int,
    gen: torch.Generator,
    index_scale: int = 30,
) -> torch.Tensor:
    ring_blocks = (cyclic_window_size + tokens_per_block - 1) // tokens_per_block
    total_pages = pool_slots * ring_blocks + 32
    perm = torch.randperm(total_pages, generator=gen, device=DEVICE, dtype=torch.int32)
    pages = (perm[: pool_slots * ring_blocks].view(pool_slots, ring_blocks) * index_scale).to(
        torch.int32
    )
    backing = torch.full((pool_slots, 2, ring_blocks), -1, dtype=torch.int32, device=DEVICE)
    backing[:, 0, :] = pages
    return backing[:, 0, :]


def _build_swa_cell_inputs(
    cell: Cell,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    dict,
    Optional[KVCacheManagerV2],
]:
    s = cell.spec
    gen = torch.Generator(device=DEVICE).manual_seed(cell.seed_base())
    tpb = s["tokens_per_block"]
    win = s["window_size"]
    cyc = s["cyclic_window_size"]
    pool_slots = s["pool_slots"]
    mode = s["mode"]
    use_kvcm2 = s["kvcm2"]

    req_capacities: list[tuple[int, int]] = []
    request_ids: Optional[torch.Tensor] = None

    if mode == "decode":
        reqs = s["requests"]
        if isinstance(s["positions"], tuple):
            pos_list = list(s["positions"])
        else:
            edges = [0, 1, 63, 64, 65, 510, 511, 512, 513, 575, 576, 1024, 2560, 4608, 5118, 5119]
            pos_list = []
            for i in range(reqs):
                if i < len(edges):
                    pos_list.append(edges[i])
                elif i >= reqs - 4:
                    pos_list.append(-1)
                else:
                    pos_list.append(
                        int(torch.randint(0, MAX_SEQ_LEN, (1,), generator=gen, device=DEVICE))
                    )
        positions = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        for p in pos_list:
            cap = max(1, p + 1) if p >= 0 else 1
            hist = max(0, p) if p >= 0 else 0
            req_capacities.append((cap, hist))
        request_ids = None

    elif mode == "dflash_verify":
        reqs = s["requests"]
        block = s["draft_block"]
        if isinstance(s["anchor_positions"], tuple):
            anchors = list(s["anchor_positions"])
        else:
            edges = [0, 60, 61, 63, 508, 509, 511, 512, 1021, 2048, 4605, 5114]
            anchors = []
            for i in range(reqs):
                if i < len(edges):
                    anchors.append(edges[i])
                else:
                    anchors.append(
                        int(
                            torch.randint(
                                0, MAX_SEQ_LEN - block + 1, (1,), generator=gen, device=DEVICE
                            )
                        )
                    )
        pos_rows, rid_rows = [], []
        for i, anchor in enumerate(anchors):
            for k in range(block):
                pos_rows.append(anchor + k)
                rid_rows.append(i)
            req_capacities.append((anchor + block, anchor))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "prefill":
        prompts = s["prompts"]
        pos_rows, rid_rows = [], []
        for i, plen in enumerate(prompts):
            pos_rows.extend(range(plen))
            rid_rows.extend([i] * plen)
            req_capacities.append((plen, 0))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "chunked_prefill":
        chunks = s["chunks"]
        pos_rows, rid_rows = [], []
        for i, (cached, new_toks) in enumerate(chunks):
            pos_rows.extend(range(cached, cached + new_toks))
            rid_rows.extend([i] * new_toks)
            req_capacities.append((cached + new_toks, cached))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "mixed_envelope":
        prompts = s["prompts"]
        dec_reqs = s["decode_requests"]
        pos_rows, rid_rows = [], []
        for i, plen in enumerate(prompts):
            pos_rows.extend(range(plen))
            rid_rows.extend([i] * plen)
            req_capacities.append((plen, 0))
        base_rid = len(prompts)
        for j in range(dec_reqs):
            p = int(torch.randint(0, MAX_SEQ_LEN, (1,), generator=gen, device=DEVICE))
            pos_rows.append(p)
            rid_rows.append(base_rid + j)
            req_capacities.append((p + 1, p))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    else:
        raise ValueError(f"Unknown cell mode: {mode}")

    assert pool_slots > len(req_capacities), "every cell exercises pool_slots != batch"

    mgr: Optional[KVCacheManagerV2] = None
    if use_kvcm2:
        needed_tokens = sum(max(tpb, ((cap + tpb - 1) // tpb) * tpb) for cap, _ in req_capacities)
        max_tokens = max(65536, needed_tokens * 4)
        mgr, _, swa_pool_idx = _make_hybrid_kvcm2(
            max_batch_size=pool_slots,
            max_tokens=max_tokens,
            tokens_per_block=tpb,
            window_size=win,
            max_seq_len=MAX_SEQ_LEN,
        )
        _, block_tables = _kvcm2_swa_block_tables(mgr, swa_pool_idx, req_capacities, pool_slots)
    else:
        block_tables = _make_circular_block_tables(pool_slots, cyc, tpb, gen)

    kwargs = dict(
        tokens_per_block=tpb,
        window_size=win,
        cyclic_window_size=cyc,
    )
    if s.get("use_out", False):
        kwargs["out"] = torch.empty((positions.shape[0], win), dtype=torch.int32, device=DEVICE)

    return positions, block_tables, request_ids, kwargs, mgr


@pytest.mark.parametrize(
    "cell",
    swa_window_indices.CELLS,
    ids=[c.why[:64] for c in swa_window_indices.CELLS],
)
def test_swa_window_indices_cells(cell, certifying):  # noqa: F811
    """Bit-exact parity with plain-PyTorch reference across all certified cells."""
    certifying(swa_window_indices)
    positions, block_tables, request_ids, kwargs, mgr = _build_swa_cell_inputs(cell)
    try:
        out_arg = kwargs.get("out")
        got = swa_window_indices(positions, block_tables, request_ids, **kwargs)

        ref_kwargs = dict(kwargs)
        if out_arg is not None:
            assert got.data_ptr() == out_arg.data_ptr(), "in-place out buffer must be reused"
            ref_kwargs["out"] = torch.empty_like(out_arg)
        ref = swa_window_indices.reference(positions, block_tables, request_ids, **ref_kwargs)

        win = cell.spec["window_size"]
        assert got.shape == (positions.shape[0], win)
        assert got.dtype == torch.int32
        assert torch.equal(got, ref)

        pos_cpu = positions.cpu().tolist()
        got_cpu = got.cpu()
        for idx in (0, len(pos_cpu) // 2, len(pos_cpu) - 1):
            p = pos_cpu[idx]
            row = got_cpu[idx]
            if p < 0:
                assert bool((row == -1).all()), "padded row must be all -1"
            else:
                expected_valid = min(p + 1, win)
                valid_slice = row[:expected_valid]
                pad_slice = row[expected_valid:]
                assert bool((valid_slice >= 0).all()), f"row {idx} pos {p} has unexpected -1"
                if pad_slice.numel() > 0:
                    assert bool((pad_slice == -1).all()), f"row {idx} pos {p} trailing pad != -1"
                assert valid_slice.unique().numel() == expected_valid, (
                    f"row {idx} pos {p} has aliased physical KV slots"
                )
    finally:
        if mgr is not None:
            mgr.shutdown()


@pytest.mark.parametrize(
    "num_rows,cyclic_window_size,use_req_ids",
    [
        (1, 0, False),
        (64, 0, False),
        (384, 0, True),
        (512, 0, True),
        (8192, 0, True),
        (64, 512, False),
        (384, 512, True),
        (8192, 576, True),
    ],
    ids=[
        "linear-T1-decode",
        "linear-T64-decode",
        "linear-T384-dflash",
        "linear-T512-chunked",
        "linear-T8192-envelope",
        "circular512-T64-decode",
        "circular512-T384-dflash",
        "circular576-T8192-envelope",
    ],
)
def test_swa_window_indices_cuda_graph_capture_and_replay(
    num_rows: int, cyclic_window_size: int, use_req_ids: bool
):
    """Capture into a CUDA graph and replay twice with in-place mutated inputs."""
    gen = torch.Generator(device=DEVICE).manual_seed(1000 + num_rows + cyclic_window_size)
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE
    num_seqs = max(num_rows + 8, 96) if not use_req_ids else 96
    max_blocks = (
        (MAX_SEQ_LEN + tpb - 1) // tpb
        if cyclic_window_size == 0
        else (cyclic_window_size + tpb - 1) // tpb
    )

    bt_backing = torch.randint(
        0, 4096, (num_seqs, 2, max_blocks), generator=gen, device=DEVICE, dtype=torch.int32
    )
    block_tables = bt_backing[:, 0, :]
    positions = torch.randint(
        0, MAX_SEQ_LEN, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
    )
    request_ids = (
        torch.randint(0, num_seqs, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32)
        if use_req_ids
        else None
    )
    out = torch.empty((num_rows, win), dtype=torch.int32, device=DEVICE)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        swa_window_indices(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
            out=out,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        swa_window_indices(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
            out=out,
        )
    stream.synchronize()

    for replay_idx in range(2):
        new_pos = torch.randint(
            0, MAX_SEQ_LEN, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
        )
        if num_rows >= 4:
            new_pos[0] = 0
            new_pos[1] = 511
            new_pos[2] = 512
            new_pos[-1] = -1
        positions.copy_(new_pos)
        if request_ids is not None:
            new_req = torch.randint(
                0, num_seqs, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
            )
            request_ids.copy_(new_req)
        bt_backing[:, 0, :].copy_(
            torch.randint(
                0,
                4096,
                (num_seqs, max_blocks),
                generator=gen,
                device=DEVICE,
                dtype=torch.int32,
            )
        )
        out.fill_(-999)

        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        ref = swa_window_indices.reference(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
        )
        assert torch.equal(out, ref), f"CUDA graph replay {replay_idx} diverged from reference"


def test_swa_window_indices_edge_cases(certifying):  # noqa: F811
    """Empty batch T=0, BAD_PAGE_INDEX (-1) unmapped blocks, and strided 1D inputs."""
    certifying(swa_window_indices)
    empty_pos = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    bt = torch.zeros((4, 80), dtype=torch.int32, device=DEVICE)
    got_empty = swa_window_indices(empty_pos, bt)
    ref_empty = swa_window_indices.reference(empty_pos, bt)
    assert got_empty.shape == (0, DEFAULT_WINDOW_SIZE) and got_empty.dtype == torch.int32
    assert torch.equal(got_empty, ref_empty)

    bt_sparse = torch.full((4, 16), -1, dtype=torch.int32, device=DEVICE)
    bt_sparse[0, 1] = 10
    bt_sparse[1, 0] = 20
    bt_sparse[1, 2] = 30
    pos_full = torch.tensor([100, 999, 150, 999, 10, 999], dtype=torch.int32, device=DEVICE)
    req_full = torch.tensor([0, 0, 1, 0, -1, 0], dtype=torch.int32, device=DEVICE)
    pos_strided = pos_full[::2]
    req_strided = req_full[::2]
    assert pos_strided.stride(0) == 2 and req_strided.stride(0) == 2

    got = swa_window_indices(pos_strided, bt_sparse, req_strided)
    ref = swa_window_indices.reference(pos_strided, bt_sparse, req_strided)
    assert torch.equal(got, ref)
    assert bool((got[0, :64] == -1).all())
    assert torch.equal(got[0, 64:101], torch.arange(640, 677, dtype=torch.int32, device=DEVICE))
    assert bool((got[0, 101:] == -1).all())
    assert bool((got[2] == -1).all())


def test_swa_window_indices_is_valid_guards_silent_failures():
    """Demonstrate each unguarded silent wrong answer, then verify ``is_valid`` refuses it."""
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE

    pos = torch.tensor([128], dtype=torch.int32, device=DEVICE)
    bt_transposed = torch.arange(32, dtype=torch.int32, device=DEVICE).view(8, 4).t()
    assert bt_transposed.stride(1) != 1
    unguarded = swa_window_indices(pos, bt_transposed, tokens_per_block=tpb, window_size=win)
    ref = swa_window_indices.reference(pos, bt_transposed, tokens_per_block=tpb, window_size=win)
    assert not torch.equal(unguarded, ref), "expected unguarded transposed block_tables to err"
    with pytest.raises(AssertionError, match="unit inner stride"):
        with validating(swa_window_indices):
            swa_window_indices(pos, bt_transposed, tokens_per_block=tpb, window_size=win)

    overflow_page = (1 << 31) // tpb
    bt_overflow = torch.tensor([[overflow_page]], dtype=torch.int32, device=DEVICE)
    pos_zero = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    unguarded_ovf = swa_window_indices(pos_zero, bt_overflow, tokens_per_block=tpb, window_size=win)
    assert int(unguarded_ovf[0, 0]) < 0, "expected unguarded int32 overflow to wrap negative"
    with pytest.raises(AssertionError, match="overflows int32"):
        with validating(swa_window_indices):
            swa_window_indices(pos_zero, bt_overflow, tokens_per_block=tpb, window_size=win)

    bt_small_ring = torch.arange(8, dtype=torch.int32, device=DEVICE).view(1, 8)
    pos_511 = torch.tensor([511], dtype=torch.int32, device=DEVICE)
    unguarded_alias = swa_window_indices(
        pos_511, bt_small_ring, tokens_per_block=tpb, window_size=win, cyclic_window_size=256
    )
    assert unguarded_alias[0].unique().numel() == 256, "expected silent intra-window aliasing"
    with pytest.raises(AssertionError, match="aliases distinct positions"):
        with validating(swa_window_indices):
            swa_window_indices(
                pos_511,
                bt_small_ring,
                tokens_per_block=tpb,
                window_size=win,
                cyclic_window_size=256,
            )

    bt_short = torch.arange(4, dtype=torch.int32, device=DEVICE).view(1, 4)
    pos_300 = torch.tensor([300], dtype=torch.int32, device=DEVICE)
    unguarded_trunc = swa_window_indices(pos_300, bt_short, tokens_per_block=tpb, window_size=win)
    assert int(unguarded_trunc[0, 256]) == -1, "expected unguarded position past table to emit -1"
    with pytest.raises(AssertionError, match="exceeds linear block_tables capacity"):
        with validating(swa_window_indices):
            swa_window_indices(pos_300, bt_short, tokens_per_block=tpb, window_size=win)

    bt_narrow = torch.arange(7, dtype=torch.int32, device=DEVICE).view(1, 7)
    unguarded_narrow = swa_window_indices(
        pos_511, bt_narrow, tokens_per_block=tpb, window_size=win, cyclic_window_size=512
    )
    assert int(unguarded_narrow[0, 448]) == -1, "expected unguarded narrow circular table to emit -1"
    with pytest.raises(AssertionError, match="circular table width"):
        with validating(swa_window_indices):
            swa_window_indices(
                pos_511, bt_narrow, tokens_per_block=tpb, window_size=win, cyclic_window_size=512
            )

    bt_one = torch.arange(8, dtype=torch.int32, device=DEVICE).view(1, 8)
    pos_two = torch.tensor([5, 6], dtype=torch.int32, device=DEVICE)
    unguarded_oob = swa_window_indices(pos_two, bt_one, tokens_per_block=tpb, window_size=win)
    assert bool((unguarded_oob[1] == -1).all()), "expected unguarded T > num_seqs row to be -1"
    with pytest.raises(AssertionError, match="implicit 1:1 decode"):
        with validating(swa_window_indices):
            swa_window_indices(pos_two, bt_one, tokens_per_block=tpb, window_size=win)

    pos_float = torch.tensor([5.0], dtype=torch.float32, device=DEVICE)
    with pytest.raises(AssertionError, match="positions must be int32 or int64"):
        with validating(swa_window_indices):
            swa_window_indices(pos_float, bt_one, tokens_per_block=tpb, window_size=win)

    bad_out = torch.empty((1, win), dtype=torch.int64, device=DEVICE)
    with pytest.raises(AssertionError, match="out must be int32"):
        with validating(swa_window_indices):
            swa_window_indices(pos_zero, bt_one, tokens_per_block=tpb, window_size=win, out=bad_out)


def test_swa_window_indices_end_to_end_with_flashinfer_sparse_mla(certifying):  # noqa: F811
    """End-to-end check: ``swa_window_indices`` over a real ``KVCacheManagerV2`` SWA pool feeds
    directly into ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`` (``sparse_mla_top_k=512``)
    and matches exact FP32 causal sliding-window absorbed MLA attention with learnable sinks."""
    certifying(swa_window_indices)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE
    num_heads = 16

    query_positions = [17, 511, 512, 1200]
    req_caps = [(p + 1, p) for p in query_positions]
    pool_slots = 8
    mgr, swa_layer_idx, swa_pool_idx = _make_hybrid_kvcm2(
        max_batch_size=pool_slots,
        max_tokens=32768,
        tokens_per_block=tpb,
        window_size=win,
        max_seq_len=MAX_SEQ_LEN,
    )
    try:
        _, swa_bt = _kvcm2_swa_block_tables(mgr, swa_pool_idx, req_caps, pool_slots)
        kv_buf = mgr.get_buffers(swa_layer_idx)
        assert kv_buf is not None
        kv_cache_4d = kv_buf.view(-1, 1, tpb, MLA_LATENT_DIM)
        kv_flat = kv_cache_4d.view(-1, MLA_LATENT_DIM)

        kv_flat.fill_(float("nan"))
        positions = torch.tensor(query_positions, dtype=torch.int32, device=DEVICE)
        indices = swa_window_indices(positions, swa_bt, tokens_per_block=tpb, window_size=win)
        ref_indices = swa_window_indices.reference(
            positions, swa_bt, tokens_per_block=tpb, window_size=win
        )
        assert torch.equal(indices, ref_indices)

        valid_slots = indices[indices >= 0].unique().long()
        kv_flat[valid_slots] = (
            torch.randn((valid_slots.numel(), MLA_LATENT_DIM), generator=gen, device=DEVICE) * 0.25
        ).to(torch.bfloat16)

        query = (
            torch.randn(
                (len(query_positions), num_heads, MLA_LATENT_DIM), generator=gen, device=DEVICE
            )
            * 0.25
        ).to(torch.bfloat16)
        sinks = torch.randn((num_heads,), generator=gen, device=DEVICE, dtype=torch.float32) * 0.5
        bmm1_scale = 1.0 / math.sqrt(QK_NOPE_DIM + QK_ROPE_HEAD_DIM)

        seq_lens = (positions + 1).clamp(max=win).to(torch.int32)
        workspace = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
        sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        counter = torch.zeros(
            get_trtllm_gen_multi_ctas_kv_counter_bytes(len(query_positions), num_heads, sm_count),
            dtype=torch.uint8,
            device=DEVICE,
        )

        fi_out = trtllm_batch_decode_with_kv_cache_mla(
            query=query.unsqueeze(1),
            kv_cache=kv_cache_4d,
            workspace_buffer=workspace,
            qk_nope_head_dim=QK_NOPE_DIM,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            block_tables=indices.unsqueeze(1),
            seq_lens=seq_lens,
            max_seq_len=win,
            sparse_mla_top_k=win,
            bmm1_scale=bmm1_scale,
            bmm2_scale=1.0,
            sinks=sinks,
            backend="trtllm-gen",
            multi_ctas_kv_counter_buffer=counter,
        ).squeeze(1)

        ref_out = torch.empty_like(fi_out)
        with true_fp32_matmul():
            for t in range(len(query_positions)):
                row_idx = indices[t]
                valid_mask = row_idx >= 0
                slots_t = row_idx[valid_mask].long()
                k_t = kv_flat[slots_t].float()
                v_t = k_t[:, :KV_LORA_RANK]
                q_t = query[t].float()
                logits = (q_t @ k_t.t()) * bmm1_scale
                logits_with_sink = torch.cat([logits, sinks[:, None]], dim=-1)
                probs = torch.softmax(logits_with_sink, dim=-1)[:, :-1]
                ref_out[t] = (probs @ v_t).to(torch.bfloat16)

        assert not torch.isnan(fi_out).any(), "FlashInfer read an unmapped NaN slot"
        max_abs = float((fi_out.float() - ref_out.float()).abs().max())
        assert max_abs < 5e-3, f"FlashInfer SWA MLA max_abs_err={max_abs:.6f} exceeded 5e-3"
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 3. flashinfer_sparse_mla helpers & tests
# ---------------------------------------------------------------------------


def _build_sparse_mla_args(spec: dict, seed: int) -> dict:
    """Build deterministic inputs for one ``FlashinferSparseMla`` cell."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rows = spec["rows"]
    heads = spec["heads"]
    top_k = spec["top_k"]
    dtype = spec["dtype"]
    num_pages = spec["num_pages"]
    use_sinks = spec.get("sinks", True)
    return_lse = spec.get("return_lse", False)
    tensor_scales = spec.get("tensor_scales", False)
    prealloc = spec.get("prealloc", False)
    coalesced_layers = spec.get("coalesced_layers", 1)
    seq_lens_gt_topk = spec.get("seq_lens_gt_topk", False)

    if coalesced_layers > 1:
        slots_per_layer = num_pages // coalesced_layers
        assert slots_per_layer >= 1
        storage = torch.full(
            (slots_per_layer, coalesced_layers, TOKENS_PER_BLOCK, KV_HEAD_DIM),
            float("nan"),
            dtype=torch.float32,
            device=DEVICE,
        )
        storage[:, 1] = 0.5 * torch.randn(
            slots_per_layer, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE
        )
        kv_cache = storage.to(dtype).reshape(
            slots_per_layer * coalesced_layers, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM
        )
        valid_pool_rows = (
            (torch.arange(slots_per_layer, device=DEVICE) * coalesced_layers + 1)[:, None]
            * TOKENS_PER_BLOCK
            + torch.arange(TOKENS_PER_BLOCK, device=DEVICE)[None, :]
        ).reshape(-1)
    else:
        kv_cache = (
            0.5
            * torch.randn(num_pages, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE)
        ).to(dtype)
        valid_pages = max(num_pages - 4, (top_k + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
        if valid_pages < num_pages:
            kv_cache[valid_pages:] = torch.tensor(float("nan"), dtype=dtype, device=DEVICE)
        valid_pool_rows = torch.arange(valid_pages * TOKENS_PER_BLOCK, device=DEVICE)

    query = (0.5 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(dtype)

    if rows == 1:
        lengths = torch.tensor([min(top_k, 137)], dtype=torch.int32, device=DEVICE)
    else:
        lengths = torch.randint(1, top_k + 1, (rows,), generator=g, device=DEVICE, dtype=torch.int32)
        lengths[0] = 1
        lengths[-1] = top_k
        if rows >= 4:
            lengths[1] = 7
            lengths[2] = TOKENS_PER_BLOCK + 3
    if seq_lens_gt_topk:
        lengths = lengths.clone()
        lengths[-1] = top_k + 1500

    eff_lens = lengths.clamp(max=top_k)
    pool_count = valid_pool_rows.numel()
    pick = torch.randint(0, pool_count, (rows, top_k), generator=g, device=DEVICE)
    indices = valid_pool_rows[pick].to(torch.int32)
    col = torch.arange(top_k, device=DEVICE)
    indices = torch.where(col[None, :] < eff_lens[:, None], indices, -1)

    sinks = (
        torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 1.5
        if use_sinks
        else None
    )
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros(counter_bytes(rows, heads, sm_count), dtype=torch.uint8, device=DEVICE)

    if dtype == torch.float8_e4m3fn:
        s1_val = DEFAULT_SOFTMAX_SCALE * _FP8_Q_SCALE * _FP8_KV_SCALE
        s2_val = _FP8_KV_SCALE
    else:
        s1_val = DEFAULT_SOFTMAX_SCALE
        s2_val = 1.0

    if tensor_scales:
        bmm1_scale: float | torch.Tensor = torch.tensor([s1_val], dtype=torch.float32, device=DEVICE)
        bmm2_scale: float | torch.Tensor = torch.tensor([s2_val], dtype=torch.float32, device=DEVICE)
    else:
        bmm1_scale = s1_val
        bmm2_scale = s2_val

    out = (
        torch.empty(rows, heads, KV_LORA_RANK, dtype=torch.bfloat16, device=DEVICE)
        if prealloc
        else None
    )
    lse = (
        torch.empty(rows, heads, dtype=torch.float32, device=DEVICE)
        if (prealloc and return_lse)
        else None
    )
    return dict(
        query=query,
        kv_cache=kv_cache,
        indices=indices,
        lengths=lengths,
        workspace=workspace,
        counter=counter,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        sinks=sinks,
        out=out,
        lse=lse,
        return_lse=return_lse,
    )


def _sparse_mla_distribution_metrics(
    out: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float]:
    o = out.float().reshape(-1, out.shape[-1])
    r = ref.float().reshape(-1, ref.shape[-1])
    diff = (o - r).abs()
    cos = float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item())
    rel_rms = float(
        diff.square().mean().sqrt().item() / max(r.square().mean().sqrt().item(), 1e-9)
    )
    row_scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    rel_elem = (diff / row_scale).flatten()
    if rel_elem.numel() > 16_000_000:
        stride = (rel_elem.numel() + 15_999_999) // 16_000_000
        rel_elem = rel_elem[::stride]
    p999 = float(torch.quantile(rel_elem, 0.999).item())
    return cos, rel_rms, p999


def _check_sparse_mla_output(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all()), "kernel produced non-finite output"
    cos, rel_rms, p999 = _sparse_mla_distribution_metrics(out, ref)
    if dtype == torch.bfloat16:
        assert_within_ulp(out, ref, **_BF16_BAND)
        assert cos >= _BF16_MIN_COS, f"BF16 cosine {cos:.6f} < {_BF16_MIN_COS}"
    else:
        assert rel_rms <= _FP8_MAX_REL_RMS, f"FP8 rel_rms {rel_rms:.4f} > {_FP8_MAX_REL_RMS}"
        assert p999 <= _FP8_MAX_P999_REL, f"FP8 p99.9 rel abs err {p999:.4f} > {_FP8_MAX_P999_REL}"
        assert cos >= _FP8_MIN_COS, f"FP8 cosine {cos:.6f} < {_FP8_MIN_COS}"


@pytest.mark.parametrize(
    "cell",
    flashinfer_sparse_mla.CELLS,
    ids=[c.why[:56] for c in flashinfer_sparse_mla.CELLS],
)
def test_flashinfer_sparse_mla_certified_cells(cell, certifying):  # noqa: F811
    """Drive every certified cell through both ``__call__`` and FP32 ``reference``."""
    certifying(flashinfer_sparse_mla)
    kwargs = _build_sparse_mla_args(cell.spec, seed=cell.seed_base() % 2**31)
    result = flashinfer_sparse_mla(**kwargs)
    ref = flashinfer_sparse_mla.reference(**kwargs)

    assert not bool(kwargs["counter"].any()), "kernel must return counter zeroed"

    if kwargs["return_lse"]:
        out, lse = result
        ref_out, ref_lse = ref
        if kwargs["out"] is not None:
            assert out.data_ptr() == kwargs["out"].data_ptr()
        if kwargs["lse"] is not None:
            assert lse.data_ptr() == kwargs["lse"].data_ptr()
        assert lse.shape == ref_lse.shape and lse.dtype == torch.float32
        assert bool(torch.isfinite(lse).all())
        torch.testing.assert_close(lse, ref_lse, atol=_LSE_ATOL, rtol=_LSE_RTOL)
    else:
        out, ref_out = result, ref
        if kwargs["out"] is not None:
            assert out.data_ptr() == kwargs["out"].data_ptr()

    _check_sparse_mla_output(out, ref_out, cell.spec["dtype"])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
def test_flashinfer_sparse_mla_negative_controls(dtype):
    """Verify our comparison bands reject genuinely wrong variants with large margin."""
    spec = dict(
        rows=16,
        heads=16,
        top_k=512,
        dtype=dtype,
        num_pages=128,
        sinks=True,
        return_lse=True,
    )
    kwargs = _build_sparse_mla_args(spec, seed=2026)
    kwargs["sinks"] = torch.full((16,), 3.0, dtype=torch.float32, device=DEVICE)
    out, lse = flashinfer_sparse_mla(**kwargs)

    kwargs_no_sink = dict(kwargs, sinks=None)
    ref_no_sink, lse_no_sink = flashinfer_sparse_mla.reference(**kwargs_no_sink)
    _, rel_rms_no_sink, _ = _sparse_mla_distribution_metrics(out, ref_no_sink)
    assert rel_rms_no_sink > 5.0 * _FP8_MAX_REL_RMS, (
        f"omitted-sink control too close: rel_rms={rel_rms_no_sink:.4f}"
    )
    assert float((lse - lse_no_sink).abs().max().item()) > 0.5

    kwargs_bad_scale = dict(kwargs, bmm1_scale=1.0)
    ref_bad_scale, lse_bad_scale = flashinfer_sparse_mla.reference(**kwargs_bad_scale)
    _, rel_rms_bad_scale, _ = _sparse_mla_distribution_metrics(out, ref_bad_scale)
    assert rel_rms_bad_scale > 5.0 * _FP8_MAX_REL_RMS, (
        f"bad-scale control too close: rel_rms={rel_rms_bad_scale:.4f}"
    )
    assert float((lse - lse_bad_scale).abs().max().item()) > 1.0

    _, ref_lse_base2 = flashinfer_sparse_mla.reference(**kwargs)
    ref_lse_basee = ref_lse_base2 * math.log(2.0)
    assert float((lse - ref_lse_basee).abs().max().item()) > 1.0


@pytest.mark.parametrize(
    "dtype,rows,heads,top_k,return_lse",
    [
        (torch.bfloat16, 384, 16, 512, False),
        (torch.bfloat16, 64, 32, 2048, True),
        (torch.float8_e4m3fn, 384, 16, 512, False),
        (torch.float8_e4m3fn, 64, 8, 2048, True),
    ],
    ids=["bf16-swa-384", "bf16-sparse-lse-64", "fp8-swa-384", "fp8-sparse-lse-64"],
)
def test_flashinfer_sparse_mla_cuda_graph_capture_and_replay(dtype, rows, heads, top_k, return_lse):
    """Verify CUDA-graph capture + replay with mutated inputs matches eager and FP32 reference."""
    spec = dict(
        rows=rows,
        heads=heads,
        top_k=top_k,
        dtype=dtype,
        num_pages=256,
        sinks=True,
        return_lse=return_lse,
        tensor_scales=(dtype == torch.float8_e4m3fn),
        prealloc=True,
    )
    kwargs = _build_sparse_mla_args(spec, seed=777)

    eager = flashinfer_sparse_mla(**kwargs)
    if return_lse:
        eager_out, eager_lse = eager[0].clone(), eager[1].clone()
    else:
        eager_out, eager_lse = eager.clone(), None

    kwargs["out"].zero_()
    if kwargs["lse"] is not None:
        kwargs["lse"].zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer_sparse_mla(**kwargs)

    graph.replay()
    torch.cuda.synchronize()
    assert bool((kwargs["out"] == eager_out).all()), "graph replay diverged from eager output"
    if return_lse:
        assert bool((kwargs["lse"] == eager_lse).all()), "graph replay diverged from eager LSE"

    kwargs2 = _build_sparse_mla_args(spec, seed=999)
    kwargs["query"].copy_(kwargs2["query"])
    kwargs["indices"].copy_(kwargs2["indices"])
    kwargs["lengths"].copy_(kwargs2["lengths"])
    kwargs["sinks"].copy_(kwargs2["sinks"])
    kwargs["out"].zero_()
    if kwargs["lse"] is not None:
        kwargs["lse"].zero_()

    graph.replay()
    torch.cuda.synchronize()
    ref2 = flashinfer_sparse_mla.reference(**kwargs)
    if return_lse:
        _check_sparse_mla_output(kwargs["out"], ref2[0], dtype)
        torch.testing.assert_close(kwargs["lse"], ref2[1], atol=_LSE_ATOL, rtol=_LSE_RTOL)
    else:
        _check_sparse_mla_output(kwargs["out"], ref2, dtype)
    assert not bool(kwargs["counter"].any())


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
def test_flashinfer_sparse_mla_index_boundary_past_2_31_elements(dtype):
    """Probe the 2^31 / 576 (= 3,728,270 token rows) element-offset boundary on SM_103."""
    num_pages = 60_000
    high_start_page = num_pages - 32
    g = torch.Generator(device=DEVICE).manual_seed(31415)
    kv_cache = torch.zeros(
        (num_pages, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM), dtype=dtype, device=DEVICE
    )
    kv_cache[:32] = torch.tensor(3.0, dtype=dtype, device=DEVICE)
    kv_cache[high_start_page:] = (
        0.5 * torch.randn(32, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE)
    ).to(dtype)

    rows, heads, top_k = 2, 16, 2048
    query = (0.5 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(dtype)
    high_ids = torch.arange(
        high_start_page * TOKENS_PER_BLOCK,
        num_pages * TOKENS_PER_BLOCK,
        dtype=torch.int32,
        device=DEVICE,
    )
    indices = high_ids.unsqueeze(0).expand(rows, -1).contiguous()
    lengths = torch.full((rows,), top_k, dtype=torch.int32, device=DEVICE)
    sinks = torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32)
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros(counter_bytes(rows, heads, sm_count), dtype=torch.uint8, device=DEVICE)

    kwargs = dict(
        query=query,
        kv_cache=kv_cache,
        indices=indices,
        lengths=lengths,
        workspace=workspace,
        counter=counter,
        bmm1_scale=DEFAULT_SOFTMAX_SCALE,
        bmm2_scale=1.0,
        sinks=sinks,
        return_lse=True,
    )
    with validating(flashinfer_sparse_mla):
        out, lse = flashinfer_sparse_mla(**kwargs)
    ref_out, ref_lse = flashinfer_sparse_mla.reference(**kwargs)
    _check_sparse_mla_output(out, ref_out, dtype)
    torch.testing.assert_close(lse, ref_lse, atol=_LSE_ATOL, rtol=_LSE_RTOL)


def test_flashinfer_sparse_mla_is_valid_guards_silent_failures():
    """Demonstrate measured silent failures unguarded, then verify ``is_valid`` refuses each."""
    base_spec = dict(
        rows=4,
        heads=16,
        top_k=512,
        dtype=torch.bfloat16,
        num_pages=64,
        sinks=True,
        return_lse=True,
    )

    kw_neg = _build_sparse_mla_args(base_spec, seed=101)
    kw_neg["lengths"] = torch.full((4,), 512, dtype=torch.int32, device=DEVICE)
    unguarded_out, unguarded_lse = flashinfer_sparse_mla(**kw_neg)
    ref_out_good, ref_lse_good = flashinfer_sparse_mla.reference(
        **_build_sparse_mla_args(base_spec, seed=101)
    )
    assert float((unguarded_lse[0] - ref_lse_good[0]).abs().max().item()) > 1.0, (
        "expected unguarded -1 inside active prefix to silently corrupt LSE"
    )
    assert float((unguarded_out[0].float() - ref_out_good[0].float()).abs().max().item()) > 0.05
    with pytest.raises(AssertionError, match="active indices"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_neg)

    kw_zero = _build_sparse_mla_args(base_spec, seed=102)
    kw_zero["lengths"][0] = 0
    kw_zero["indices"][0] = -1
    _, unguarded_zero_lse = flashinfer_sparse_mla(**kw_zero)
    expected_sink_lse = kw_zero["sinks"] / math.log(2.0)
    assert float((unguarded_zero_lse[0] - expected_sink_lse).abs().max().item()) > 1.0, (
        "expected unguarded length=0 to silently return bogus LSE"
    )
    with pytest.raises(AssertionError, match="lengths must be >= 1"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_zero)

    kw_strided = _build_sparse_mla_args(base_spec, seed=103)
    multi = torch.full(
        (64, 4, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    multi[:, 1] = kw_strided["kv_cache"]
    kw_strided["kv_cache"] = multi[:, 1]
    unguarded_strided_out, _ = flashinfer_sparse_mla(**kw_strided)
    assert not bool(torch.isfinite(unguarded_strided_out).all()), (
        "expected unguarded strided kv_cache to silently read sibling-layer NaNs"
    )
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_strided)

    kw_sink = _build_sparse_mla_args(base_spec, seed=104)
    kw_sink["sinks"] = kw_sink["sinks"][:4]
    with pytest.raises(AssertionError, match="sinks"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_sink)

    kw_ws = _build_sparse_mla_args(base_spec, seed=105)
    kw_ws["workspace"] = torch.zeros(1 << 20, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(AssertionError, match="workspace"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_ws)

    kw_ctr = _build_sparse_mla_args(base_spec, seed=106)
    kw_ctr["counter"][0] = 1
    with pytest.raises(AssertionError, match="counter must be zero"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_ctr)

    kw_oob = _build_sparse_mla_args(base_spec, seed=107)
    kw_oob["indices"][0, 0] = kw_oob["kv_cache"].shape[0] * TOKENS_PER_BLOCK
    with pytest.raises(AssertionError, match="kv_cache row count"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_oob)
