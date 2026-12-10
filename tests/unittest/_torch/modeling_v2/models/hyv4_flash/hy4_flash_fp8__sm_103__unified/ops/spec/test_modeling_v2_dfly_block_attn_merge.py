# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for Hy4-Flash target-local op ``ops/spec/dfly_block_attn_merge``."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.flashinfer_sparse_mla import (  # noqa: E501
    TOKENS_PER_BLOCK,
    WORKSPACE_BYTES,
    counter_bytes,
    flashinfer_sparse_mla,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.spec.dfly_block_attn_merge import (  # noqa: E501
    DEFAULT_BLOCK_WIDTH,
    DEFAULT_SOFTMAX_SCALE,
    KV_HEAD_DIM,
    KV_LORA_RANK,
    dfly_block_attn_merge,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "dfly_block_attn_merge requires a CUDA device"

DEVICE = "cuda"
_LN2 = math.log(2.0)
_FP8_KV_SCALE = 0.75
_FP8_Q_SCALE = 0.85

# Band derivation (measured on SM_103 / NVIDIA GB300):
# - Standalone merge vs IEEE FP32 reference: both accumulate in exact IEEE FP32 and round once to
#   BF16, differing only in FP32 online-softmax reduction order across <= 6 keys (~1e-6 FP32).
#   Measured across all 12 CELLS: min_cos=1.000000, max_rel_rms=0.000068 (0.017 ulp),
#   max_p999_rel=0.000000, max_abs=0.007812.
_MERGE_BAND = dict(element_ulp=2.0, rms_ulp=0.5)
_MERGE_MIN_COS = 0.99999
# - End-to-end concatenated [history | causal_block | sink] parity via FlashinferSparseMla:
#   - BF16 history: inherits FlashinferSparseMla's BF16 P@V rounding. Measured: min_cos=0.999998,
#     max_rel_rms=0.002068 (0.53 ulp), max_p999_rel=0.006024, max_abs=0.003906.
#   - FP8 history: inherits FlashinferSparseMla's E4M3 P@V rounding. Measured: min_cos=0.999914,
#     max_rel_rms=0.013089, max_p999_rel=0.028662, max_abs=0.008942. Negative controls verify >5x
#     separation against wrong LSE base, double/omitted sinks, non-causal mask, and wrong scale.
_E2E_BF16_BAND = dict(element_ulp=4.0, rms_ulp=1.0)
_E2E_BF16_MIN_COS = 0.99995
_E2E_FP8_MAX_REL_RMS = 2**-4
_E2E_FP8_MAX_P999_REL = 0.06
_E2E_FP8_MIN_COS = 0.999


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(cosine_similarity, rel_rms, p999_rel_abs_err)`` over the output tensor."""
    o = out.float().reshape(-1, out.shape[-1])
    r = ref.float().reshape(-1, ref.shape[-1])
    diff = (o - r).abs()
    cos = float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item())
    rel_rms = float(
        diff.square().mean().sqrt().item() / max(r.square().mean().sqrt().item(), 1e-9)
    )
    row_scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    p999 = float(torch.quantile((diff / row_scale).flatten(), 0.999).item())
    return cos, rel_rms, p999


def _build_merge_args(spec: dict, seed: int) -> dict:
    """Build deterministic inputs for one ``DflyBlockAttnMerge`` cell."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    batch_size = spec["batch_size"]
    heads = spec["heads"]
    block_width = spec.get("block_width", DEFAULT_BLOCK_WIDTH)
    use_sinks = spec.get("sinks", True)
    softmax_scale = spec.get("softmax_scale", DEFAULT_SOFTMAX_SCALE)
    prealloc = spec.get("prealloc", False)
    inplace = spec.get("inplace", False)
    strided_outer = spec.get("strided_outer", False)
    extreme_lse = spec.get("extreme_lse", False)

    rows = batch_size * block_width

    if strided_outer:
        # Simulate non-contiguous outer strides (e.g. slicing a wider static CUDA-graph buffer
        # or interleaved head dimension while keeping last dim contiguous).
        pad_heads = heads + 4
        q_full = (0.5 * torch.randn(rows + 12, pad_heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        kv_full = (0.5 * torch.randn(rows + 12, KV_HEAD_DIM + 64, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        ho_full = (0.5 * torch.randn(rows + 12, pad_heads, KV_LORA_RANK, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        lse_full = (
            torch.randn(rows + 12, pad_heads, generator=g, device=DEVICE, dtype=torch.float32) * 2.0
            + 3.0
        )
        query = q_full[:rows, :heads, :]
        block_kv = kv_full[:rows, :KV_HEAD_DIM]
        hist_out = ho_full[:rows, :heads, :]
        hist_lse = lse_full[:rows, :heads]
    else:
        query = (0.5 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        block_kv = (0.5 * torch.randn(rows, KV_HEAD_DIM, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        hist_out = (0.5 * torch.randn(rows, heads, KV_LORA_RANK, generator=g, device=DEVICE)).to(
            torch.bfloat16
        )
        # Base-2 LSE in the realistic range around log2(1..2048) ~ [0, 11].
        hist_lse = (
            torch.randn(rows, heads, generator=g, device=DEVICE, dtype=torch.float32) * 2.5 + 4.0
        )

    sinks = (
        torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 1.5
        if use_sinks
        else None
    )

    if extreme_lse:
        # Req 0: history strongly dominates; Req 1: block strongly dominates;
        # Req 2: empty history (-inf) with NaN payload in hist_out (must be ignored);
        # Req 3: balanced history/block with extreme +/-8.0 sinks.
        hist_lse = hist_lse.clone()
        hist_out = hist_out.clone()
        hist_lse[0:block_width] = 40.0
        hist_lse[block_width : 2 * block_width] = -40.0
        hist_lse[2 * block_width : 3 * block_width] = float("-inf")
        hist_out[2 * block_width : 3 * block_width] = float("nan")
        if sinks is not None:
            sinks = sinks.clone()
            sinks[0::2] = 8.0
            sinks[1::2] = -8.0

    if inplace:
        out = hist_out
    elif prealloc:
        out = torch.empty(rows, heads, KV_LORA_RANK, dtype=torch.bfloat16, device=DEVICE)
    else:
        out = None

    return dict(
        query=query,
        block_kv=block_kv,
        hist_out=hist_out,
        hist_lse=hist_lse,
        sinks=sinks,
        softmax_scale=softmax_scale,
        block_width=block_width,
        out=out,
    )


def _concatenated_attention_fp32(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    block_kv: torch.Tensor,
    sinks: torch.Tensor | None,
    softmax_scale: float,
    block_width: int,
    kv_dequant_scale: float = 1.0,
) -> torch.Tensor:
    """Exact IEEE FP32 concatenated ``[history_kv | causal_block_kv | (sink)]`` attention.

    Computes ground-truth absorbed MLA in one unified softmax over all history keys
    ``indices[r, :min(lengths[r], top_k)]`` concatenated with causal block keys ``0..i``
    and optional per-head learnable ``sinks`` (with zero intermediate LSE split).
    """
    rows, heads, _ = query.shape
    top_k = indices.shape[1]
    kv_bytes = kv_cache.reshape(-1, KV_HEAD_DIM).view(torch.uint8)
    col = torch.arange(top_k, device=query.device)
    out = torch.empty((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16, device=query.device)

    chunk = 24
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        c = r1 - r0
        part = slice(r0, r1)
        q_c = query[part].float()  # [c, H, 576]

        # History KV gathered from paged cache (dequantized if FP8).
        eff_len = lengths[part].long().clamp(max=top_k)
        hist_mask = col[None, :] < eff_len[:, None]  # [c, top_k]
        ids = indices[part].long().clamp(min=0)
        hist_kv = kv_bytes[ids].view(kv_cache.dtype).float() * kv_dequant_scale  # [c, top_k, 576]
        hist_kv = hist_kv.masked_fill(~hist_mask[:, :, None], 0.0)

        # Within-block causal KV for each row r in [r0, r1).
        row_ids = torch.arange(r0, r1, device=query.device)
        req_ids = row_ids // block_width
        pos_in_blk = row_ids % block_width
        blk_cols = torch.arange(block_width, device=query.device)
        blk_mask = blk_cols[None, :] <= pos_in_blk[:, None]  # [c, W]
        blk_row_ids = req_ids[:, None] * block_width + blk_cols[None, :]
        blk_kv_c = block_kv[blk_row_ids].float()  # [c, W, 576]
        blk_kv_c = blk_kv_c.masked_fill(~blk_mask[:, :, None], 0.0)

        # Concatenate [history | block] keys & values and run one unified softmax.
        cat_k = torch.cat([hist_kv, blk_kv_c], dim=1)  # [c, top_k + W, 576]
        cat_mask = torch.cat([hist_mask, blk_mask], dim=1)  # [c, top_k + W]
        with true_fp32_matmul():
            logits = torch.einsum("rhd,rkd->rhk", q_c, cat_k) * float(softmax_scale)
        logits = logits.masked_fill(~cat_mask[:, None, :], float("-inf"))

        if sinks is not None:
            sink_col = sinks.float().view(1, heads, 1).expand(c, heads, 1)
            probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
        else:
            probs = torch.softmax(logits, dim=-1)

        with true_fp32_matmul():
            attended = torch.einsum("rhk,rkd->rhd", probs, cat_k[..., :KV_LORA_RANK])
        out[part] = attended.to(torch.bfloat16)

    return out


def _build_e2e_scenario(
    batch_size: int,
    heads: int,
    kv_dtype: torch.dtype,
    num_pages: int,
    seed: int,
    block_width: int = DEFAULT_BLOCK_WIDTH,
    top_k: int = 2048,
    include_padded_rows: bool = True,
) -> dict:
    """Build realistic DFly2 paged target KV cache + draft block inputs (pool slots != batch)."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rows = batch_size * block_width

    # Allocate paged KV cache with trailing NaN sentinel pages to verify bounds.
    kv_cache = (
        0.4 * torch.randn(num_pages, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE)
    ).to(kv_dtype)
    valid_pages = max(num_pages - 4, (top_k + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
    if valid_pages < num_pages:
        kv_cache[valid_pages:] = torch.tensor(float("nan"), dtype=kv_dtype, device=DEVICE)
    valid_rows = valid_pages * TOKENS_PER_BLOCK

    query_bf16 = (0.4 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(
        torch.bfloat16
    )
    block_kv = (0.4 * torch.randn(rows, KV_HEAD_DIM, generator=g, device=DEVICE)).to(torch.bfloat16)
    sinks = torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 1.5

    # Per-request history indices (shared across all 6 tokens of each request, matching DFly2).
    # Callers guarantee lengths >= 1 with packed indices (no -1 inside active prefix), including
    # on CUDA-graph padded rows (dummy length 1, dummy slot 0).
    req_lengths = torch.randint(1, top_k + 1, (batch_size,), generator=g, device=DEVICE, dtype=torch.int32)
    req_lengths[0] = 1
    if batch_size >= 2:
        req_lengths[-1] = top_k
    if batch_size >= 4:
        req_lengths[1] = 17
        req_lengths[2] = TOKENS_PER_BLOCK + 5
    if include_padded_rows and batch_size >= 8:
        # Simulate trailing CUDA-graph padded requests: length=1, packed dummy slot 0.
        req_lengths[-2:] = 1

    req_indices = torch.randint(0, valid_rows, (batch_size, top_k), generator=g, device=DEVICE, dtype=torch.int32)
    col = torch.arange(top_k, device=DEVICE)
    req_indices = torch.where(col[None, :] < req_lengths[:, None], req_indices, -1)
    if include_padded_rows and batch_size >= 8:
        req_indices[-2:, 0] = 0
        req_indices[-2:, 1:] = -1

    # Broadcast per-request history indices & lengths across the block_width rows of each request.
    indices = req_indices.repeat_interleave(block_width, dim=0).contiguous()
    lengths = req_lengths.repeat_interleave(block_width, dim=0).contiguous()

    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros(counter_bytes(rows, heads, sm_count), dtype=torch.uint8, device=DEVICE)

    if kv_dtype == torch.float8_e4m3fn:
        query_hist = (query_bf16.float() / _FP8_Q_SCALE).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # Dequantized BF16 view of the quantized query used to judge exact concatenated parity
        # without conflating Q quantization noise with LSE merge math.
        query_for_exact = (query_hist.float() * _FP8_Q_SCALE).to(torch.bfloat16)
        bmm1_scale: float | torch.Tensor = torch.tensor(
            [DEFAULT_SOFTMAX_SCALE * _FP8_Q_SCALE * _FP8_KV_SCALE], dtype=torch.float32, device=DEVICE
        )
        bmm2_scale: float | torch.Tensor = torch.tensor(
            [_FP8_KV_SCALE], dtype=torch.float32, device=DEVICE
        )
        kv_dequant_scale = _FP8_KV_SCALE
    else:
        query_hist = query_bf16
        query_for_exact = query_bf16
        bmm1_scale = DEFAULT_SOFTMAX_SCALE
        bmm2_scale = 1.0
        kv_dequant_scale = 1.0

    return dict(
        query_bf16=query_for_exact,
        query_hist=query_hist,
        kv_cache=kv_cache,
        indices=indices,
        lengths=lengths,
        block_kv=block_kv,
        sinks=sinks,
        workspace=workspace,
        counter=counter,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        kv_dequant_scale=kv_dequant_scale,
        block_width=block_width,
    )


@pytest.mark.parametrize(
    "cell",
    dfly_block_attn_merge.CELLS,
    ids=[c.why[:60] for c in dfly_block_attn_merge.CELLS],
)
def test_certified_cells(cell, certifying):  # noqa: F811
    """Drive every certified cell through both ``__call__`` and exact FP32 ``reference``."""
    certifying(dfly_block_attn_merge)
    kwargs = _build_merge_args(cell.spec, seed=cell.seed_base() % 2**31)

    # Snapshot hist_out before calling when testing in-place out=hist_out so reference reads
    # the original pre-overwrite hist_out.
    ref_kwargs = dict(kwargs)
    if kwargs["out"] is kwargs["hist_out"]:
        ref_kwargs["hist_out"] = kwargs["hist_out"].clone()

    ref = dfly_block_attn_merge.reference(**ref_kwargs)
    out = dfly_block_attn_merge(**kwargs)

    if kwargs["out"] is not None:
        assert out.data_ptr() == kwargs["out"].data_ptr()
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all()), "kernel produced non-finite output"
    assert_within_ulp(out, ref, **_MERGE_BAND)
    cos, _, _ = _distribution_metrics(out, ref)
    assert cos >= _MERGE_MIN_COS, f"merge cosine {cos:.6f} < {_MERGE_MIN_COS}"


@pytest.mark.parametrize(
    "kv_dtype,batch_size,heads,sink_placement",
    [
        (torch.bfloat16, 1, 4, "in_merge"),
        (torch.bfloat16, 1, 8, "in_history"),
        (torch.bfloat16, 8, 16, "in_merge"),
        (torch.bfloat16, 8, 16, "none"),
        (torch.bfloat16, 64, 32, "in_merge"),
        (torch.bfloat16, 64, 8, "in_history"),
        (torch.float8_e4m3fn, 1, 4, "in_merge"),
        (torch.float8_e4m3fn, 8, 8, "in_history"),
        (torch.float8_e4m3fn, 16, 16, "in_merge"),
        (torch.float8_e4m3fn, 64, 32, "in_merge"),
    ],
    ids=[
        "bf16-b1-h4-sink_merge",
        "bf16-b1-h8-sink_hist",
        "bf16-b8-h16-sink_merge",
        "bf16-b8-h16-no_sink",
        "bf16-b64-h32-sink_merge",
        "bf16-b64-h8-sink_hist",
        "fp8-b1-h4-sink_merge",
        "fp8-b8-h8-sink_hist",
        "fp8-b16-h16-sink_merge",
        "fp8-b64-h32-sink_merge",
    ],
)
def test_concatenated_history_and_block_parity(kv_dtype, batch_size, heads, sink_placement):
    """Verify end-to-end ``flashinfer_sparse_mla`` + ``dfly_block_attn_merge`` matches exact
    concatenated ``[history | causal_block | (sink)]`` FP32 attention (BF16 and FP8 KV)."""
    sc = _build_e2e_scenario(
        batch_size=batch_size,
        heads=heads,
        kv_dtype=kv_dtype,
        num_pages=256,
        seed=1000 + batch_size * 31 + heads,
    )
    hist_sinks = sc["sinks"] if sink_placement == "in_history" else None
    merge_sinks = sc["sinks"] if sink_placement == "in_merge" else None
    exact_sinks = None if sink_placement == "none" else sc["sinks"]

    with validating(flashinfer_sparse_mla, dfly_block_attn_merge):
        hist_out, hist_lse = flashinfer_sparse_mla(
            query=sc["query_hist"],
            kv_cache=sc["kv_cache"],
            indices=sc["indices"],
            lengths=sc["lengths"],
            workspace=sc["workspace"],
            counter=sc["counter"],
            bmm1_scale=sc["bmm1_scale"],
            bmm2_scale=sc["bmm2_scale"],
            sinks=hist_sinks,
            return_lse=True,
        )
        merged = dfly_block_attn_merge(
            query=sc["query_bf16"],
            block_kv=sc["block_kv"],
            hist_out=hist_out,
            hist_lse=hist_lse,
            sinks=merge_sinks,
            softmax_scale=DEFAULT_SOFTMAX_SCALE,
            block_width=sc["block_width"],
        )

    # 1. Exact parity against unified concatenated [history | causal_block | (sink)] FP32 attention.
    ref_cat = _concatenated_attention_fp32(
        query=sc["query_bf16"],
        kv_cache=sc["kv_cache"],
        indices=sc["indices"],
        lengths=sc["lengths"],
        block_kv=sc["block_kv"],
        sinks=exact_sinks,
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
        kv_dequant_scale=sc["kv_dequant_scale"],
    )
    assert bool(torch.isfinite(merged).all())
    cos, rel_rms, p999 = _distribution_metrics(merged, ref_cat)
    if kv_dtype == torch.bfloat16:
        assert_within_ulp(merged, ref_cat, **_E2E_BF16_BAND)
        assert cos >= _E2E_BF16_MIN_COS, f"e2e BF16 cosine {cos:.6f} < {_E2E_BF16_MIN_COS}"
    else:
        assert rel_rms <= _E2E_FP8_MAX_REL_RMS, (
            f"e2e FP8 rel_rms {rel_rms:.4f} > {_E2E_FP8_MAX_REL_RMS}"
        )
        assert p999 <= _E2E_FP8_MAX_P999_REL, (
            f"e2e FP8 p99.9 rel abs err {p999:.4f} > {_E2E_FP8_MAX_P999_REL}"
        )
        assert cos >= _E2E_FP8_MIN_COS, f"e2e FP8 cosine {cos:.6f} < {_E2E_FP8_MIN_COS}"

    # 2. The merge op itself also matches its own FP32 reference to <= 2 BF16 ULP even on FP8 history.
    ref_merge = dfly_block_attn_merge.reference(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out,
        hist_lse=hist_lse,
        sinks=merge_sinks,
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
    )
    assert_within_ulp(merged, ref_merge, **_MERGE_BAND)


def test_negative_controls():
    """Verify our bands decisively reject wrong LSE base, double sinks, omitted sinks,
    bidirectional block mask, and wrong softmax scale."""
    sc = _build_e2e_scenario(
        batch_size=8, heads=16, kv_dtype=torch.bfloat16, num_pages=128, seed=2026
    )
    # Strong sinks (+3.0) and shorter history lengths (<= 16) so history, block, and sink
    # all carry substantial weight in the combined softmax.
    sc["sinks"] = torch.full((16,), 3.0, dtype=torch.float32, device=DEVICE)
    sc["lengths"].clamp_(max=16)
    col = torch.arange(sc["indices"].shape[1], device=DEVICE)
    sc["indices"] = torch.where(col[None, :] < sc["lengths"][:, None], sc["indices"], -1)

    hist_out, hist_lse = flashinfer_sparse_mla(
        query=sc["query_hist"],
        kv_cache=sc["kv_cache"],
        indices=sc["indices"],
        lengths=sc["lengths"],
        workspace=sc["workspace"],
        counter=sc["counter"],
        bmm1_scale=sc["bmm1_scale"],
        bmm2_scale=sc["bmm2_scale"],
        sinks=None,
        return_lse=True,
    )
    good = dfly_block_attn_merge(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out,
        hist_lse=hist_lse,
        sinks=sc["sinks"],
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
    )

    # 1. Passing natural-log LSE instead of base-2 LSE must fail by >5x.
    bad_basee = dfly_block_attn_merge(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out,
        hist_lse=hist_lse * _LN2,
        sinks=sc["sinks"],
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
    )
    _, rel_rms_basee, _ = _distribution_metrics(bad_basee, good)
    assert rel_rms_basee > 0.05, f"base-e control too close: rel_rms={rel_rms_basee:.4f}"

    # 2. Omitting sinks must fail by >5x.
    bad_no_sink = dfly_block_attn_merge(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out,
        hist_lse=hist_lse,
        sinks=None,
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
    )
    _, rel_rms_nosink, _ = _distribution_metrics(bad_no_sink, good)
    assert rel_rms_nosink > 0.15, f"omitted-sink control too close: rel_rms={rel_rms_nosink:.4f}"

    # 3. Double-counting sinks (both in history and in merge) must fail by >5x.
    hist_out_s, hist_lse_s = flashinfer_sparse_mla(
        query=sc["query_hist"],
        kv_cache=sc["kv_cache"],
        indices=sc["indices"],
        lengths=sc["lengths"],
        workspace=sc["workspace"],
        counter=sc["counter"],
        bmm1_scale=sc["bmm1_scale"],
        bmm2_scale=sc["bmm2_scale"],
        sinks=sc["sinks"],
        return_lse=True,
    )
    bad_double_sink = dfly_block_attn_merge(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out_s,
        hist_lse=hist_lse_s,
        sinks=sc["sinks"],
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
    )
    _, rel_rms_double, _ = _distribution_metrics(bad_double_sink, good)
    assert rel_rms_double > 0.15, f"double-sink control too close: rel_rms={rel_rms_double:.4f}"

    # 4. Bidirectional (non-causal) within-block mask must differ sharply from causal.
    rows, heads, _ = sc["query_bf16"].shape
    bw = sc["block_width"]
    bsz = rows // bw
    q = sc["query_bf16"].float().reshape(bsz, bw, heads, KV_HEAD_DIM).transpose(1, 2)
    k = sc["block_kv"].float().reshape(bsz, bw, KV_HEAD_DIM)
    with true_fp32_matmul():
        scores_bidir = torch.einsum("bhwd,bkd->bhwk", q, k) * DEFAULT_SOFTMAX_SCALE
    hlse_nat = hist_lse.float().reshape(bsz, bw, heads).transpose(1, 2) * _LN2
    sink_col = sc["sinks"].float().view(1, heads, 1, 1).expand(bsz, heads, bw, 1)
    probs_bidir = torch.softmax(torch.cat([hlse_nat.unsqueeze(-1), scores_bidir, sink_col], dim=-1), dim=-1)
    ho = hist_out.float().reshape(bsz, bw, heads, KV_LORA_RANK).transpose(1, 2)
    with true_fp32_matmul():
        bidir_out = (
            probs_bidir[..., 0:1] * ho
            + torch.einsum("bhwk,bkd->bhwd", probs_bidir[..., 1 : 1 + bw], k[..., :KV_LORA_RANK])
        ).transpose(1, 2).reshape(rows, heads, KV_LORA_RANK).to(torch.bfloat16)
    _, rel_rms_bidir, _ = _distribution_metrics(bidir_out, good)
    assert rel_rms_bidir > 0.05, f"bidirectional control too close: rel_rms={rel_rms_bidir:.4f}"

    # 5. Wrong softmax_scale (unscaled 1.0 instead of 0.0625) must fail decisively.
    bad_scale = dfly_block_attn_merge(
        query=sc["query_bf16"],
        block_kv=sc["block_kv"],
        hist_out=hist_out,
        hist_lse=hist_lse,
        sinks=sc["sinks"],
        softmax_scale=1.0,
        block_width=sc["block_width"],
    )
    _, rel_rms_scale, _ = _distribution_metrics(bad_scale, good)
    assert rel_rms_scale > 0.15, f"wrong-scale control too close: rel_rms={rel_rms_scale:.4f}"


@pytest.mark.parametrize(
    "kv_dtype,batch_size,heads,inplace",
    [
        (torch.bfloat16, 1, 8, False),
        (torch.bfloat16, 64, 32, False),
        (torch.bfloat16, 16, 8, True),
        (torch.float8_e4m3fn, 64, 8, False),
    ],
    ids=["bf16-b1-h8", "bf16-b64-h32", "bf16-b16-h8-inplace", "fp8-b64-h8"],
)
def test_cuda_graph_capture_and_replay(kv_dtype, batch_size, heads, inplace):
    """Capture the full 2-op DFly2 attention chain (``flashinfer_sparse_mla`` +
    ``dfly_block_attn_merge``) in one CUDA graph and verify replay bit-exactness + mutation."""
    sc = _build_e2e_scenario(
        batch_size=batch_size,
        heads=heads,
        kv_dtype=kv_dtype,
        num_pages=256,
        seed=777 + batch_size,
    )
    rows = batch_size * sc["block_width"]
    hist_out_buf = torch.empty((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16, device=DEVICE)
    hist_lse_buf = torch.empty((rows, heads), dtype=torch.float32, device=DEVICE)
    out_buf = (
        hist_out_buf
        if inplace
        else torch.empty((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16, device=DEVICE)
    )

    def _run_chain():
        flashinfer_sparse_mla(
            query=sc["query_hist"],
            kv_cache=sc["kv_cache"],
            indices=sc["indices"],
            lengths=sc["lengths"],
            workspace=sc["workspace"],
            counter=sc["counter"],
            bmm1_scale=sc["bmm1_scale"],
            bmm2_scale=sc["bmm2_scale"],
            sinks=None,
            out=hist_out_buf,
            lse=hist_lse_buf,
            return_lse=True,
        )
        dfly_block_attn_merge(
            query=sc["query_bf16"],
            block_kv=sc["block_kv"],
            hist_out=hist_out_buf,
            hist_lse=hist_lse_buf,
            sinks=sc["sinks"],
            softmax_scale=DEFAULT_SOFTMAX_SCALE,
            block_width=sc["block_width"],
            out=out_buf,
        )

    # Warmup outside capture so Triton JIT and FlashInfer cubins settle.
    _run_chain()
    eager_out = out_buf.clone()

    hist_out_buf.zero_()
    hist_lse_buf.zero_()
    out_buf.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_chain()

    # Replay 1: identical inputs -> bit-exact to eager.
    graph.replay()
    torch.cuda.synchronize()
    assert bool((out_buf == eager_out).all()), "graph replay diverged from eager output"

    # Replay 2: mutate inputs in-place and compare against exact concatenated FP32 reference.
    sc2 = _build_e2e_scenario(
        batch_size=batch_size,
        heads=heads,
        kv_dtype=kv_dtype,
        num_pages=256,
        seed=999 + batch_size,
    )
    sc["query_bf16"].copy_(sc2["query_bf16"])
    sc["query_hist"].copy_(sc2["query_hist"])
    sc["block_kv"].copy_(sc2["block_kv"])
    sc["indices"].copy_(sc2["indices"])
    sc["lengths"].copy_(sc2["lengths"])
    sc["sinks"].copy_(sc2["sinks"])
    out_buf.zero_()

    graph.replay()
    torch.cuda.synchronize()

    ref2 = _concatenated_attention_fp32(
        query=sc["query_bf16"],
        kv_cache=sc["kv_cache"],
        indices=sc["indices"],
        lengths=sc["lengths"],
        block_kv=sc["block_kv"],
        sinks=sc["sinks"],
        softmax_scale=DEFAULT_SOFTMAX_SCALE,
        block_width=sc["block_width"],
        kv_dequant_scale=sc["kv_dequant_scale"],
    )
    cos, rel_rms, p999 = _distribution_metrics(out_buf, ref2)
    if kv_dtype == torch.bfloat16:
        assert_within_ulp(out_buf, ref2, **_E2E_BF16_BAND)
        assert cos >= _E2E_BF16_MIN_COS
    else:
        assert rel_rms <= _E2E_FP8_MAX_REL_RMS
        assert p999 <= _E2E_FP8_MAX_P999_REL
        assert cos >= _E2E_FP8_MIN_COS
    assert not bool(sc["counter"].any())


def test_is_valid_guards_silent_failures():
    """Demonstrate measured silent failures unguarded, then verify ``is_valid`` refuses each."""
    base_spec = dict(batch_size=2, heads=8, block_width=6, sinks=True)

    # 1. Non-contiguous last dimension on query silently reads wrong stride.
    kw_nc = _build_merge_args(base_spec, seed=101)
    q_t = kw_nc["query"].transpose(1, 2).contiguous().transpose(1, 2)  # stride(-1) == heads != 1
    assert q_t.stride(-1) != 1
    kw_nc["query"] = q_t
    unguarded_nc = dfly_block_attn_merge(**kw_nc)
    ref_nc = dfly_block_attn_merge.reference(**kw_nc)
    _, rel_rms_nc, _ = _distribution_metrics(unguarded_nc, ref_nc)
    assert rel_rms_nc > 0.05, "expected non-contiguous last dim to silently corrupt output"
    with pytest.raises(AssertionError, match="query last dimension must be contiguous"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_nc)

    # 2. NaN or +inf in hist_lse silently produces NaN output.
    for bad_val, pattern in ((float("nan"), "NaN"), (float("inf"), r"\+inf")):
        kw_bad_lse = _build_merge_args(base_spec, seed=102)
        kw_bad_lse["hist_lse"][0, 0] = bad_val
        unguarded_bad = dfly_block_attn_merge(**kw_bad_lse)
        assert not bool(torch.isfinite(unguarded_bad[0, 0]).all()), (
            f"expected unguarded {bad_val} hist_lse to produce NaN"
        )
        with pytest.raises(AssertionError, match=pattern):
            with validating(dfly_block_attn_merge):
                dfly_block_attn_merge(**kw_bad_lse)

    # 3. rows not divisible by block_width silently computes a truncated last block.
    kw_trunc = _build_merge_args(base_spec, seed=103)
    kw_trunc["query"] = kw_trunc["query"][:10]
    kw_trunc["block_kv"] = kw_trunc["block_kv"][:10]
    kw_trunc["hist_out"] = kw_trunc["hist_out"][:10]
    kw_trunc["hist_lse"] = kw_trunc["hist_lse"][:10]
    unguarded_trunc = dfly_block_attn_merge(**kw_trunc)
    assert unguarded_trunc.shape == (10, 8, KV_LORA_RANK)
    with pytest.raises(AssertionError, match="multiple of block_width"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_trunc)

    # 4. FP8 query (without scale) silently runs unscaled if unguarded.
    kw_fp8q = _build_merge_args(base_spec, seed=104)
    kw_fp8q["query"] = kw_fp8q["query"].to(torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="query must be bfloat16"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_fp8q)

    # 5. Short sinks, wrong trailing dims, bad block_width, non-finite scale, shape mismatch.
    kw_sink = _build_merge_args(base_spec, seed=105)
    kw_sink["sinks"] = kw_sink["sinks"][:4]
    with pytest.raises(AssertionError, match="sinks"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_sink)

    kw_dim = _build_merge_args(base_spec, seed=106)
    kw_dim["block_kv"] = kw_dim["block_kv"][:, :512].contiguous()
    with pytest.raises(AssertionError, match="block_kv"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_dim)

    kw_bw = _build_merge_args(base_spec, seed=107)
    kw_bw["block_width"] = 0
    with pytest.raises(AssertionError, match="block_width"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_bw)

    kw_scale = _build_merge_args(base_spec, seed=108)
    kw_scale["softmax_scale"] = float("nan")
    with pytest.raises(AssertionError, match="softmax_scale"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_scale)

    kw_out = _build_merge_args(base_spec, seed=109)
    kw_out["out"] = torch.empty((12, 8, 256), dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(AssertionError, match="out must be BF16"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_out)

    kw_lse_dtype = _build_merge_args(base_spec, seed=110)
    kw_lse_dtype["hist_lse"] = kw_lse_dtype["hist_lse"].to(torch.bfloat16)
    with pytest.raises(AssertionError, match="hist_lse must be FP32"):
        with validating(dfly_block_attn_merge):
            dfly_block_attn_merge(**kw_lse_dtype)
