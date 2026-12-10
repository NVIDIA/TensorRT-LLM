# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for target-local ``ops/attention/mla_mrope_kv_append``.

Certifies fused GPT-J pair-rotated 1D/3D interleaved MRoPE ``[12, 10, 10]`` (bases ``1e7``
sparse / ``1e4`` SWA, FP32 math) on MLA ``q_pe``/``k_pe``, paged BF16 and FP8 E4M3 MLA latent
KV cache ``[c_kv | k_pe]`` (576 dims, ``tokens_per_block=64``) append via ``KVCacheManagerV2``
page tables (full/sparse linear and circular SWA slot addressing), optional FP8 query
quantization (``kv_fp8``), CUDA-graph capture/replay, exact HF ``HYV4FlashRotaryEmbedding``
parity with negative controls, and ``is_valid`` metadata guards.
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.mla_mrope_kv_append import (
    FP8_E4M3_MAX,
    KV_LORA_RANK,
    MLA_LATENT_DIM,
    MROPE_SECTION,
    QK_ROPE_HEAD_DIM,
    SPARSE_ROPE_THETA,
    SWA_ROPE_THETA,
    TOKENS_PER_BLOCK,
    build_mrope_cos_sin_cache,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.mla_mrope_kv_append import (
    mla_mrope_kv_append as op,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mla_mrope_kv_append requires a CUDA device"

_MAX_POS = 16384
_COS_SIN_CACHE: dict[float, torch.Tensor] = {}

#: E4M3 carries 3 explicit mantissa bits (1 ULP = 2^-3 relative; min subnormal = 2^-9).
_E4M3_ULP_RTOL = 2.0**-3
_E4M3_SUBNORMAL_ATOL = 2.0**-9
_E4M3_MAX_INEXACT_FRACTION = 1e-3


def _get_cos_sin(rope_theta: float) -> torch.Tensor:
    key = float(rope_theta)
    if key not in _COS_SIN_CACHE:
        _COS_SIN_CACHE[key] = build_mrope_cos_sin_cache(_MAX_POS, key, device="cuda")
    return _COS_SIN_CACHE[key]


def _assert_bf16_within_1ulp(out: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    """Assert BF16 outputs agree within 1 BF16 step (`2.0 * ULP[bf16] = 2^-7`) of row scale.

    `_validating.ULP[torch.bfloat16]` is `2^-8` (half a BF16 step at `[1, 2)`), so one BF16
    rounding step from FP32 FMA contraction is up to `2.0 * ULP[bf16]`.
    """
    assert out.dtype == ref.dtype == torch.bfloat16, (label, out.dtype, ref.dtype)
    assert out.shape == ref.shape, (label, out.shape, ref.shape)
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)


def _assert_fp8_close(out: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    """Assert FP8 E4M3 outputs have zero NaNs, <= 1 E4M3 ULP error, and >= 99.9% bit-exact bytes."""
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


def _build_cell_inputs(spec: dict, seed: int) -> dict:
    """Build deterministic GPU inputs for one Cell spec with pool_blocks != batch_size."""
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

    # Determine request structure (decode / verify / prefill).
    if tokens in (1, 6, 64) and cached == 0 and not mrope_3d:
        if tokens == 6:
            # 1 request verifying 6 tokens (DFly2 block width 6)
            num_reqs = 1
            start_pos = 510 if cyclic_len > 0 else 190
            req_indices = torch.zeros(tokens, dtype=torch.int32)
            kv_positions = torch.arange(start_pos, start_pos + tokens, dtype=torch.int32)
            seq_lens = torch.tensor([start_pos + tokens], dtype=torch.int32)
        else:
            # 1 token per request at varied positions (crossing page and circular ring boundaries)
            num_reqs = tokens
            req_indices = torch.arange(num_reqs, dtype=torch.int32)
            kv_positions = torch.randint(0, 5000, (num_reqs,), generator=g, dtype=torch.int32)
            if cyclic_len > 0 and num_reqs >= 4:
                # Explicitly hit circular wrap edges
                kv_positions[0] = cyclic_len - 1
                kv_positions[1] = cyclic_len
                kv_positions[2] = cyclic_len + 1
                kv_positions[3] = 5119
            seq_lens = kv_positions + 1
    elif tokens == 384 and cached == 0 and not mrope_3d:
        # 64 requests x 6 verify tokens (max CUDA graph batch under DFly2)
        num_reqs = 64
        starts = torch.randint(0, 4800, (num_reqs,), generator=g, dtype=torch.int32)
        if cyclic_len > 0:
            starts[0] = cyclic_len - 3  # wraps mid-verify block!
        req_indices = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(6)
        offsets = torch.arange(6, dtype=torch.int32).repeat(num_reqs)
        kv_positions = starts.repeat_interleave(6) + offsets
        seq_lens = starts + 6
    else:
        # Prefill / chunked prefill (single or multi-request packed)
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

    # Build MRoPE positions (for 3D multimodal, deliberately decouple from kv_positions!)
    if mrope_3d:
        base_p = kv_positions.clamp(min=0)
        p_t = (base_p // 4 + 3).clamp(0, _MAX_POS - 1)
        p_h = (base_p % 37 + 11).clamp(0, _MAX_POS - 1)
        p_w = ((base_p * 7) % 53 + 2).clamp(0, _MAX_POS - 1)
        position_ids = torch.stack([p_t, p_h, p_w], dim=0).to(torch.int32)
    else:
        position_ids = kv_positions.clamp(0, _MAX_POS - 1).to(torch.int32)

    # Build block_table with static width (independent of random draw, matching KVCacheManagerV2's
    # fixed max_blocks_per_seq so CUDA-graph replay buffers always have identical shapes).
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
        # Inject negative kv_positions, negative req_indices, and BAD_PAGE_INDEX (-1) blocks
        kv_positions[0] = -1
        req_indices[1] = -1
        # Leave block_table entry for token 2 as -1 (BAD_PAGE_INDEX)
        r2 = int(req_indices[2].item())
        bc2 = int(kv_positions[2].item()) // tpb
        block_table[r2, bc2] = -1

    # Allocate pool (optionally strided across 2 interleaved layers as KVCacheManagerV2 does)
    if strided_pool:
        backing = torch.randint(
            0, 256, (pool_blocks, 2, tpb, MLA_LATENT_DIM), dtype=torch.uint8, generator=g
        )
        if kv_dtype == torch.bfloat16:
            backing = torch.randn(pool_blocks, 2, tpb, MLA_LATENT_DIM, generator=g).to(
                torch.bfloat16
            )
            kv_cache = backing[:, 0, :, :]  # strided dim 0!
        else:
            kv_cache = backing.view(torch.float8_e4m3fn)[:, 0, :, :]
    else:
        if kv_dtype == torch.bfloat16:
            kv_cache = torch.randn(pool_blocks, tpb, MLA_LATENT_DIM, generator=g).to(torch.bfloat16)
        else:
            # Random valid finite FP8 bytes as sentinel background
            kv_cache = (torch.randn(pool_blocks, tpb, MLA_LATENT_DIM, generator=g) * 10.0).to(
                torch.float8_e4m3fn
            )

    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 3.0).to(torch.bfloat16)
    if kv_dtype == torch.float8_e4m3fn and tokens >= 16:
        # Exercise FP8 saturation past +-448.0 without producing NaN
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
        torch.tensor([kv_scale], dtype=torch.float32, device="cuda")
        if kv_scale is not None
        else None
    )
    q_scale_t = (
        torch.tensor([q_scale], dtype=torch.float32, device="cuda")
        if q_scale is not None
        else None
    )

    kv_cache_cuda = kv_cache.cuda()
    if strided_pool:
        # Preserve strided dim 0 on GPU!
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


def _call_kwargs(b: dict) -> dict:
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


def _verify_against_reference(b: dict, q_before, kv_before, q_actual, kv_actual) -> None:
    ref_kw = _call_kwargs(b)
    ref_kw["q"] = None if q_before is None else q_before.clone()
    ref_kw["kv_cache"] = kv_before.clone()
    ref_q, ref_kv = op.reference(**ref_kw)

    # 1. Verify Q output
    if ref_q is None:
        assert q_actual is None
    elif b["q_out"] is not None:
        # FP8 quantized query output; input BF16 q must be bitwise untouched!
        assert torch.equal(b["q"], q_before), "BF16 input q was mutated when q_out was provided"
        _assert_fp8_close(q_actual, ref_q, "q_out(fp8)")
    else:
        q_nope_dim = q_actual.shape[-1] - QK_ROPE_HEAD_DIM
        if q_nope_dim > 0:
            assert torch.equal(q_actual[..., :q_nope_dim], q_before[..., :q_nope_dim]), (
                "q_nope was mutated by BF16 in-place q_pe rotation"
            )
        _assert_bf16_within_1ulp(q_actual[..., q_nope_dim:], ref_q[..., q_nope_dim:], "q_pe(bf16)")

    # 2. Verify KV cache written rows AND bitwise-untouched non-written rows
    kv_act_u8 = kv_actual.contiguous().view(torch.uint8)
    kv_ref_u8 = ref_kv.contiguous().view(torch.uint8)
    kv_bef_u8 = kv_before.contiguous().view(torch.uint8)
    changed_mask = (kv_ref_u8 != kv_bef_u8).any(dim=-1)  # [pages, tpb]
    unchanged_mask = ~changed_mask

    # Every slot the reference did NOT modify must be bitwise unchanged!
    assert torch.equal(kv_act_u8[unchanged_mask], kv_bef_u8[unchanged_mask]), (
        "KV cache slots outside written tokens were modified"
    )

    if bool(changed_mask.any()):
        if kv_actual.dtype == torch.bfloat16:
            # c_kv (first 512 dims) must be bitwise identical!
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
            _assert_fp8_close(
                kv_actual[changed_mask],
                ref_kv[changed_mask],
                "kv_cache(fp8)",
            )


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_certified_cells(cell, certifying):
    certifying(op)
    b = _build_cell_inputs(cell.spec, seed=cell.seed_base())
    q_before = None if b["q"] is None else b["q"].clone()
    kv_before = b["kv_cache"].clone()
    backing_other_before = None if b["backing"] is None else b["backing"][:, 1, :, :].clone()

    q_actual, kv_actual = op(**_call_kwargs(b))
    _verify_against_reference(b, q_before, kv_before, q_actual, kv_actual)

    if backing_other_before is not None:
        assert torch.equal(b["backing"][:, 1, :, :], backing_other_before), (
            "strided V2 sibling layer slice was overwritten"
        )

    # CUDA-graph capture and replay on rewritten inputs for decode/verify cells
    if cell.spec.get("captured", False):
        # Warmup once on side stream before capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            op(**_call_kwargs(b))
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_q_out, g_kv_out = op(**_call_kwargs(b))

        # Generate brand-new inputs and copy in-place into the captured buffers
        b2 = _build_cell_inputs(cell.spec, seed=cell.seed_base() + 99991)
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

        # Replay captured graph
        graph.replay()
        torch.cuda.synchronize()
        replay_q = None if g_q_out is None else g_q_out.clone()
        replay_kv = g_kv_out.clone()

        # Run eager on identical b2 inputs and require bitwise match with graph replay
        eager_q, eager_kv = op(**_call_kwargs(b2))
        if replay_q is not None:
            assert torch.equal(
                replay_q.contiguous().view(torch.uint8),
                eager_q.contiguous().view(torch.uint8),
            ), "CUDA graph replay Q differs from eager"
        assert torch.equal(
            replay_kv.contiguous().view(torch.uint8),
            eager_kv.contiguous().view(torch.uint8),
        ), "CUDA graph replay KV differs from eager"

        # And check against op.reference
        _verify_against_reference(b, q_before2, kv_before2, replay_q, replay_kv)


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
    # position_ids_3d: [3, 1, T]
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

    cos = recomposition_frequencies(cos)  # [1, T, 64]
    sin = recomposition_frequencies(sin)

    def rotate_half_hf(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    # q_pe: [1, H, T, 64], k_pe: [1, 1, T, 64]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    cos_i = cos_u[..., : dim // 2].repeat_interleave(2, dim=-1)
    sin_i = sin_u[..., : dim // 2].repeat_interleave(2, dim=-1)

    q_embed = (q_pe.float() * cos_i) + (rotate_half_hf(q_pe).float() * sin_i)
    k_embed = (k_pe.float() * cos_i) + (rotate_half_hf(k_pe).float() * sin_i)
    return q_embed.to(q_pe.dtype), k_embed.to(k_pe.dtype)


@pytest.mark.parametrize("rope_theta", [SPARSE_ROPE_THETA, SWA_ROPE_THETA], ids=["sparse_1e7", "swa_1e4"])
def test_exact_hf_mrope_parity_and_negative_controls(rope_theta: float, certifying):
    """Verify exact numerical parity with HF HYV4FlashRotaryEmbedding + negative controls."""
    certifying(op)
    g = torch.Generator().manual_seed(20261210 + int(rope_theta))
    tokens, heads = 128, 32
    q_init = (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 2.0).to(torch.bfloat16).cuda()
    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 2.0).to(torch.bfloat16).cuda()

    # Realistic 3D multimodal positions: 16 text prefix + 96 image (8x12 grid) + 16 text suffix
    # (negative mrope_position_delta: suffix rope pos starts at 16 + 12 = 28 while kv_pos = 112!)
    p_t = torch.cat([torch.arange(16), torch.full((96,), 16), torch.arange(28, 44)])
    h_grid = torch.arange(8).repeat_interleave(12) + 16
    w_grid = torch.arange(12).repeat(8) + 16
    p_h = torch.cat([torch.arange(16), h_grid, torch.arange(28, 44)])
    p_w = torch.cat([torch.arange(16), w_grid, torch.arange(28, 44)])
    position_ids = torch.stack([p_t, p_h, p_w], dim=0).to(torch.int32).cuda()
    kv_positions = torch.arange(tokens, dtype=torch.int32, device="cuda")
    req_indices = torch.zeros(tokens, dtype=torch.int32, device="cuda")
    block_table = torch.tensor([[3, 7, 11, 2]], dtype=torch.int32, device="cuda")
    kv_cache = torch.zeros(16, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.bfloat16, device="cuda")
    cos_sin = _get_cos_sin(rope_theta)

    q_work = q_init.clone()
    q_act, kv_act = op(
        q=q_work,
        latent=latent,
        position_ids=position_ids,
        cos_sin_cache=cos_sin,
        kv_cache=kv_cache,
        block_table=block_table,
        req_indices=req_indices,
        kv_positions=kv_positions,
    )
    # Also exercise op.reference for certifying fixture
    q_ref, kv_ref = op.reference(
        q=q_init,
        latent=latent,
        position_ids=position_ids,
        cos_sin_cache=cos_sin,
        kv_cache=torch.zeros_like(kv_cache),
        block_table=block_table,
        req_indices=req_indices,
        kv_positions=kv_positions,
    )

    # Exact HF reference
    q_pe_hf_in = q_init[..., KV_LORA_RANK:].transpose(0, 1).unsqueeze(0)  # [1, H, T, 64]
    k_pe_hf_in = latent[:, KV_LORA_RANK:].unsqueeze(0).unsqueeze(0)  # [1, 1, T, 64]
    q_pe_hf, k_pe_hf = _hf_hyv4_rotary_and_apply(
        q_pe_hf_in, k_pe_hf_in, position_ids.unsqueeze(1), rope_theta
    )
    q_pe_hf = q_pe_hf.squeeze(0).transpose(0, 1).contiguous()  # [T, H, 64]
    k_pe_hf = k_pe_hf.squeeze(0).squeeze(0).contiguous()  # [T, 64]

    # Gather appended k_pe from paged kv_cache
    pages = block_table[0, kv_positions.long() // TOKENS_PER_BLOCK].long()
    offs = kv_positions.long() % TOKENS_PER_BLOCK
    k_pe_act = kv_act[pages, offs, KV_LORA_RANK:]

    _assert_bf16_within_1ulp(q_act[..., KV_LORA_RANK:], q_pe_hf, "HF q_pe parity")
    _assert_bf16_within_1ulp(k_pe_act, k_pe_hf, "HF k_pe parity")
    _assert_bf16_within_1ulp(q_act[..., KV_LORA_RANK:], q_ref[..., KV_LORA_RANK:], "op.ref q_pe")
    assert torch.equal(kv_act[pages, offs, :KV_LORA_RANK], latent[:, :KV_LORA_RANK])

    # Negative control 1: NeoX half-split rotation must strongly diverge from GPT-J pair rotation
    half = QK_ROPE_HEAD_DIM // 2
    j = torch.arange(half, device="cuda")
    coord = torch.zeros(half, dtype=torch.long, device="cuda")
    coord[(j % 3 == 1) & (j < 30)] = 1
    coord[(j % 3 == 2) & (j < 30)] = 2
    p = position_ids.long()[coord, :].t()
    c = cos_sin[p, j][:, None, :]
    s = cos_sin[p, half + j][:, None, :]
    q_raw = q_init[..., KV_LORA_RANK:].float()
    q_neox = torch.cat(
        [q_raw[..., :half] * c - q_raw[..., half:] * s, q_raw[..., half:] * c + q_raw[..., :half] * s],
        dim=-1,
    ).to(torch.bfloat16)
    neox_rel_rms = float(
        ((q_act[..., KV_LORA_RANK:].float() - q_neox.float()).pow(2).mean().sqrt()
         / q_pe_hf.float().pow(2).mean().sqrt()).item()
    )
    assert neox_rel_rms > 0.5, f"NeoX negative control failed to separate: rel_rms={neox_rel_rms}"

    # Negative control 2: Contiguous (non-interleaved) [12, 10, 10] MRoPE must strongly diverge
    coord_contig = torch.cat(
        [
            torch.zeros(12, dtype=torch.long, device="cuda"),
            torch.ones(10, dtype=torch.long, device="cuda"),
            torch.full((10,), 2, dtype=torch.long, device="cuda"),
        ]
    )
    p_c = position_ids.long()[coord_contig, :].t()
    cc, sc = cos_sin[p_c, j][:, None, :], cos_sin[p_c, half + j][:, None, :]
    x0, x1 = q_raw[..., 0::2], q_raw[..., 1::2]
    q_contig = torch.stack([x0 * cc - x1 * sc, x1 * cc + x0 * sc], dim=-1).reshape_as(q_raw).to(
        torch.bfloat16
    )
    contig_rel_rms = float(
        ((q_act[..., KV_LORA_RANK:].float() - q_contig.float()).pow(2).mean().sqrt()
         / q_pe_hf.float().pow(2).mean().sqrt()).item()
    )
    assert contig_rel_rms > 0.1, (
        f"Contiguous MRoPE negative control failed to separate: rel_rms={contig_rel_rms}"
    )


@pytest.mark.parametrize("fp8_kv", [False, True], ids=["bf16_kv", "fp8_kv"])
def test_real_kv_cache_manager_v2_hybrid_sparse_and_swa(fp8_kv: bool, certifying):
    """Drive mla_mrope_kv_append directly on real KVCacheManagerV2 hybrid sparse + SWA buffers."""
    certifying(op)
    # 4 layers: layers 0, 1 = sparse (full 5120); layers 2, 3 = SWA (window 512) -> 2 pools!
    kv_mgr = KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=16384,
            enable_block_reuse=False,
            max_attention_window=[5120, 5120, 512, 512],
        ),
        CacheType.SELFKONLY,
        num_layers=4,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=5120,
        max_batch_size=8,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.FP8 if fp8_kv else DataType.BF16,
    )
    try:
        # Allocate 2 requests: req 100 (len=150) and req 101 (len=700, exceeding 512 SWA window!)
        req_ids = [100, 101]
        seq_lens_list = [150, 700]
        kv_mgr.add_dummy_requests(req_ids, token_nums=seq_lens_list, is_gen=False)

        num_pools = kv_mgr.num_pools
        max_blocks = kv_mgr.max_blocks_per_seq
        block_offsets = torch.zeros(
            num_pools, len(req_ids), 2, max_blocks, dtype=torch.int32, device="cuda"
        )
        kv_mgr.copy_batch_block_offsets(
            block_offsets, req_ids, beam_width=1, num_contexts=len(req_ids), num_seqs=len(req_ids)
        )
        torch.cuda.synchronize()

        # Verify both sparse pool (layer 0, leaving layer 1 untouched) and SWA pool (layer 2, leaving layer 3 untouched)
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

            # Zero pools before write to cleanly detect any cross-layer corruption.
            # In KVCacheManagerV2 SELFKONLY pools, get_buffers(layer) spans the whole
            # interleaved pool starting at `layer`'s offset with page stride 1, so `layer`'s
            # own pages sit at indices `0::scale` where `scale = get_layer_page_index_scale`.
            scale_target = kv_mgr.get_layer_page_index_scale(target_layer)
            scale_sibling = kv_mgr.get_layer_page_index_scale(sibling_layer)
            assert scale_target == scale_sibling == 2
            buf_target.view(torch.uint8).zero_()
            sibling_own_before = buf_sibling[0::scale_sibling].clone()
            target_before = buf_target.clone()

            # Write the last 16 tokens of each request (all within active SWA window)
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
            q_in = (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 2.0).to(
                torch.bfloat16
            ).cuda()
            q_before = q_in.clone()
            latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 2.0).to(
                torch.bfloat16
            ).cuda()
            q_out = (
                torch.empty(tokens, heads, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device="cuda")
                if fp8_kv
                else None
            )
            kv_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda") if fp8_kv else None
            q_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda") if fp8_kv else None

            bt = block_offsets[pool_idx, :, 0, :].contiguous()
            cos_sin = _get_cos_sin(theta)
            q_act, kv_act = op(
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
            q_ref, kv_ref = op.reference(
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

            # Sibling layer's own pages (`0::scale`) in the SAME pool must be bitwise untouched!
            assert torch.equal(
                buf_sibling[0::scale_sibling].contiguous().view(torch.uint8),
                sibling_own_before.contiguous().view(torch.uint8),
            ), f"Layer {target_layer} write corrupted sibling layer {sibling_layer} in pool {pool_idx}"
            # Target layer must have written non-zero bytes into its own pages
            assert bool(
                (kv_act[0::scale_target].contiguous().view(torch.uint8) != 0).any()
            ), f"Layer {target_layer} wrote nothing into V2 pool {pool_idx}"

            if fp8_kv:
                _assert_fp8_close(q_act, q_ref, f"V2 layer {target_layer} q_out")
                _assert_fp8_close(kv_act, kv_ref, f"V2 layer {target_layer} kv_cache")
            else:
                _assert_bf16_within_1ulp(
                    q_act[..., KV_LORA_RANK:], q_ref[..., KV_LORA_RANK:], f"V2 layer {target_layer} q"
                )
                assert torch.equal(
                    kv_act[..., :KV_LORA_RANK], kv_ref[..., :KV_LORA_RANK]
                ), f"V2 layer {target_layer} c_kv mismatch"
                _assert_bf16_within_1ulp(
                    kv_act[..., KV_LORA_RANK:], kv_ref[..., KV_LORA_RANK:], f"V2 layer {target_layer} k_pe"
                )
    finally:
        kv_mgr.shutdown()


@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_all_local_head_counts(heads: int, kv_dtype: str, certifying):
    """Explicitly verify all Hy4-Flash local head counts {4, 8, 16, 32, 64} in both BF16 and FP8."""
    certifying(op)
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
    b = _build_cell_inputs(spec, seed=1000 + heads * 17 + (1 if kv_dtype == "fp8" else 0))
    q_before = b["q"].clone()
    kv_before = b["kv_cache"].clone()
    q_act, kv_act = op(**_call_kwargs(b))
    _verify_against_reference(b, q_before, kv_before, q_act, kv_act)


def test_empty_tokens_noop(certifying):
    """T == 0 returns cleanly without launching a kernel or mutating kv_cache."""
    certifying(op)
    q = torch.empty(0, 8, MLA_LATENT_DIM, dtype=torch.bfloat16, device="cuda")
    latent = torch.empty(0, MLA_LATENT_DIM, dtype=torch.bfloat16, device="cuda")
    pos = torch.empty(0, dtype=torch.int32, device="cuda")
    cos_sin = _get_cos_sin(SPARSE_ROPE_THETA)
    kv = torch.ones(4, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.bfloat16, device="cuda")
    kv_before = kv.clone()
    bt = torch.zeros(1, 4, dtype=torch.int32, device="cuda")
    req = torch.empty(0, dtype=torch.int32, device="cuda")
    kv_pos = torch.empty(0, dtype=torch.int32, device="cuda")

    q_act, kv_act = op(q, latent, pos, cos_sin, kv, bt, req, kv_pos)
    q_ref, kv_ref = op.reference(q, latent, pos, cos_sin, kv_before, bt, req, kv_pos)
    assert q_act.shape == q_ref.shape == (0, 8, MLA_LATENT_DIM)
    assert torch.equal(kv_act, kv_ref)


def test_is_valid_guards():
    """Demonstrate unguarded silent wrong behavior and verify validating(op) catches every bad input."""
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
    b = _build_cell_inputs(spec, seed=777)

    # 1. Unguarded silent wrong answer: passing kv_scale_orig_quant on BF16 kv_cache is silently ignored
    bad_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    kw = _call_kwargs(b)
    kw["kv_cache"] = b["kv_cache"].clone()
    kw["q"] = b["q"].clone()
    kw["kv_scale_orig_quant"] = bad_scale
    _, kv_unguarded = op(**kw)
    # Unguarded kernel wrote unscaled BF16 values (0.125 scale was silently dropped)
    assert kv_unguarded.dtype == torch.bfloat16
    with validating(op), pytest.raises(AssertionError, match="kv_scale_orig_quant"):
        op(**kw)

    # 2. Unguarded silent wrong answer: q_scale_orig_quant without q_out silently dropped
    kw2 = _call_kwargs(b)
    kw2["q_scale_orig_quant"] = bad_scale
    with validating(op), pytest.raises(AssertionError, match="q_scale_orig_quant"):
        op(**kw2)

    # 3. Invalid mrope_section sum != 32 (would silently map wrong frequency channels)
    kw3 = _call_kwargs(b)
    kw3["mrope_section"] = (12, 10, 8)
    with validating(op), pytest.raises(AssertionError, match="mrope_section"):
        op(**kw3)

    # 4. Invalid mrope_section where 3 * s1 > 32
    kw4 = _call_kwargs(b)
    kw4["mrope_section"] = (10, 11, 11)
    with validating(op), pytest.raises(AssertionError, match="interleaved"):
        op(**kw4)

    # 5. position_ids out of cos_sin_cache bounds
    kw5 = _call_kwargs(b)
    kw5["position_ids"] = b["position_ids"].clone()
    kw5["position_ids"][0, 0] = _MAX_POS + 5
    with validating(op), pytest.raises(AssertionError, match="cos_sin_cache"):
        op(**kw5)

    # 6. q_out without q
    kw6 = _call_kwargs(b)
    kw6["q"] = None
    kw6["q_out"] = torch.empty(8, 8, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device="cuda")
    with validating(op), pytest.raises(AssertionError, match="q_out requires q"):
        op(**kw6)

    # 7. q_out wrong dtype (BF16 instead of FP8 E4M3)
    kw7 = _call_kwargs(b)
    kw7["q_out"] = torch.empty_like(b["q"])
    with validating(op), pytest.raises(AssertionError, match="float8_e4m3fn"):
        op(**kw7)

    # 8. Circular SWA with insufficient block_table columns (would silently drop wrapped blocks)
    kw8 = _call_kwargs(b)
    kw8["block_table"] = b["block_table"][:, :4].contiguous()
    kw8["cyclic_kv_cache_len"] = 512
    with validating(op), pytest.raises(AssertionError, match="circular SWA"):
        op(**kw8)

    # 9. Wrong latent trailing dimension
    kw9 = _call_kwargs(b)
    kw9["latent"] = b["latent"][:, :512].contiguous()
    with validating(op), pytest.raises(AssertionError, match="latent"):
        op(**kw9)

    # 10. Wrong block_table dtype (int64 instead of int32)
    kw10 = _call_kwargs(b)
    kw10["block_table"] = b["block_table"].to(torch.int64)
    with validating(op), pytest.raises(AssertionError, match="block_table"):
        op(**kw10)


def test_fp8_saturation_and_wrong_scale_negative_control(certifying):
    """Verify FP8 E4M3 clamps outliers to +-448.0 without NaN and rejects wrong-scale controls."""
    certifying(op)
    tokens, heads = 16, 8
    g = torch.Generator().manual_seed(98765)
    q = (torch.randn(tokens, heads, MLA_LATENT_DIM, generator=g) * 5.0).to(torch.bfloat16).cuda()
    latent = (torch.randn(tokens, MLA_LATENT_DIM, generator=g) * 5.0).to(torch.bfloat16).cuda()
    # Inject extreme values well past +-448.0 in both nope and rope parts
    q[0, 0, :4] = torch.tensor([1000.0, -1000.0, 500.0, -500.0], dtype=torch.bfloat16, device="cuda")
    q[0, 0, KV_LORA_RANK : KV_LORA_RANK + 4] = torch.tensor(
        [900.0, -900.0, 700.0, -700.0], dtype=torch.bfloat16, device="cuda"
    )
    latent[0, :4] = torch.tensor([1200.0, -1200.0, 448.0, -448.0], dtype=torch.bfloat16, device="cuda")
    latent[0, KV_LORA_RANK : KV_LORA_RANK + 4] = torch.tensor(
        [800.0, -800.0, 600.0, -600.0], dtype=torch.bfloat16, device="cuda"
    )

    pos = torch.arange(tokens, dtype=torch.int32, device="cuda")
    cos_sin = _get_cos_sin(SPARSE_ROPE_THETA)
    kv = torch.zeros(4, TOKENS_PER_BLOCK, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device="cuda")
    bt = torch.tensor([[2, 1]], dtype=torch.int32, device="cuda")
    req = torch.zeros(tokens, dtype=torch.int32, device="cuda")
    q_out = torch.empty(tokens, heads, MLA_LATENT_DIM, dtype=torch.float8_e4m3fn, device="cuda")
    kv_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    q_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    q_act, kv_act = op(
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
    q_ref, kv_ref = op.reference(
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

    # Negative control: wrong scale (2.0 instead of 1.0) must fail the FP8 gate
    wrong_scale = torch.tensor([2.0], dtype=torch.float32, device="cuda")
    q_wrong, kv_wrong = op.reference(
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

