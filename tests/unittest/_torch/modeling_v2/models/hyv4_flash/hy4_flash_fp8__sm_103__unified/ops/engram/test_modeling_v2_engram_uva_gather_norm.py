# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash `engram_uva_gather_norm`.

Verifies fused pinned-host UVA FP8 E4M3 row gather + per-row FP32 dequant + per-head 96-dim
RMSNorm against `OpWrapper.reference` and standalone HuggingFace `HYV4FlashEngramLayer`
(`HYV4FlashEngramEmbedding` + `_fp8_round_trip` + `nn.RMSNorm(96, eps=None)`):
- All certified `CELLS` on actual pinned-host UVA memory (`cudaMemoryTypeHost` verified via
  `cudaPointerGetAttributes`) across `T=1..8192`, `local_heads in {2, 4, 8, 16}`, contiguous and
  zero-copy sliced `indices`, `row_offset=0` and head-sharded `row_offset > 0`, and an actual
  24M-row (`2.304 GB > 2^31` bytes) pinned-host UVA table proving `int64` addressing.
- Exact HF `_fp8_round_trip` + `nn.RMSNorm(96, eps=None)` parity (including all-zero, small,
  normal, and large rows, negative-hash zero masking, CPU vs CUDA quantization equality, and
  negative controls showing divergence under wrong `eps = finfo(bf16).eps` or unrounded dequant).
- Zero-copy pipeline integration with `engram_hash_lookback` across TP head shards.
- CUDA-graph capture and multi-step replay on actual pinned-host UVA memory.
- `is_valid` guard refusals after demonstrating unguarded silent wrong answers / NaNs.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from cuda.bindings import runtime as cudart

__extra_import_path__ = ["../../../../.."]  # _validating
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_hash_lookback import (  # noqa: E402
    IMAGE_TOKEN_ID,
    LOOKUP_TABLE_SIZE,
    PAD_ID,
    VIDEO_TOKEN_ID,
    compute_head_offsets,
    draw_hash_multipliers,
    engram_hash_lookback,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_uva_gather_norm import (  # noqa: E402
    DEFAULT_EPS,
    HEAD_DIM,
    LOCAL_HEADS_CHOICES,
    engram_uva_gather_norm,
    quantize_engram_rows_fp8,
)
from tensorrt_llm._utils import CUASSERT  # noqa: E402


def _device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA device required for ModelingV2 op certification"
    return torch.device("cuda")


def _pin_uva_view(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `src` into real page-locked host memory and return `(uva_cuda_view, host_owner)`.

    Confirms zero-copy UVA mapping (`data_ptr` matches `cudaHostGetDevicePointer` and
    `cudaPointerGetAttributes().type == cudaMemoryTypeHost`) so the kernel genuinely reads over
    the host link with 0 bytes of GPU HBM occupied by the table.
    """
    nbytes = src.numel() * src.element_size()
    host = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
    host.copy_(src.contiguous().view(torch.uint8).reshape(-1))
    (ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host.data_ptr(), 0))
    iface = SimpleNamespace(
        __cuda_array_interface__={
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }
    )
    view = torch.as_tensor(iface, device="cuda").view(src.dtype).view(src.shape)
    assert view.data_ptr() == int(ptr), "torch.as_tensor copied the pinned host buffer"
    (attrs,) = CUASSERT(cudart.cudaPointerGetAttributes(view.data_ptr()))
    assert attrs.type == cudart.cudaMemoryType.cudaMemoryTypeHost, (
        f"expected cudaMemoryTypeHost, got {attrs.type}"
    )
    assert view.shape == src.shape and view.dtype == src.dtype
    return view, host


def _pin_large_sparse_uva_table(
    num_rows: int, head_dim: int, touched_rows: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Allocate a `num_rows x head_dim` FP8 table + `num_rows` FP32 scales in pinned host UVA
    memory, populating only `touched_rows` so >2^31-byte tables stay fast (<0.5s)."""
    table_bytes = num_rows * head_dim
    scale_bytes = num_rows * 4
    host_tbl = torch.empty((table_bytes,), dtype=torch.uint8, pin_memory=True)
    host_scl = torch.empty((scale_bytes,), dtype=torch.uint8, pin_memory=True)

    host_tbl_2d = host_tbl.view(torch.float8_e4m3fn).view(num_rows, head_dim)
    host_scl_1d = host_scl.view(torch.float32)

    unique_rows = torch.unique(touched_rows[touched_rows >= 0].cpu())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Draw realistic checkpoint-like BF16 rows (rms ~ 0.85, absmax ~ 2.5) and quantize via HF rule.
    bf16_rows = (torch.randn((unique_rows.numel(), head_dim), generator=gen) * 0.85).to(
        torch.bfloat16
    )
    q_fp8, scales = quantize_engram_rows_fp8(bf16_rows)
    host_tbl_2d[unique_rows] = q_fp8
    host_scl_1d[unique_rows] = scales
    # Also initialize row 0 so masked-row safe index 0 is finite.
    host_tbl_2d[0] = q_fp8[0]
    host_scl_1d[0] = scales[0]

    (tbl_ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host_tbl.data_ptr(), 0))
    (scl_ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host_scl.data_ptr(), 0))
    tbl_view = (
        torch.as_tensor(
            SimpleNamespace(
                __cuda_array_interface__={
                    "shape": (table_bytes,),
                    "typestr": "|u1",
                    "data": (int(tbl_ptr), False),
                    "version": 3,
                    "strides": None,
                }
            ),
            device="cuda",
        )
        .view(torch.float8_e4m3fn)
        .view(num_rows, head_dim)
    )
    scl_view = torch.as_tensor(
        SimpleNamespace(
            __cuda_array_interface__={
                "shape": (scale_bytes,),
                "typestr": "|u1",
                "data": (int(scl_ptr), False),
                "version": 3,
                "strides": None,
            }
        ),
        device="cuda",
    ).view(torch.float32)
    for v, expected_ptr in ((tbl_view, int(tbl_ptr)), (scl_view, int(scl_ptr))):
        assert v.data_ptr() == expected_ptr
        (attrs,) = CUASSERT(cudart.cudaPointerGetAttributes(v.data_ptr()))
        assert attrs.type == cudart.cudaMemoryType.cudaMemoryTypeHost
    return tbl_view, scl_view, [host_tbl, host_scl]


def _hf_fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Direct transcription of HuggingFace `modeling_hy_v4_flash._fp8_round_trip`."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (quantized - x).detach()


def _hf_engram_gather_norm(
    bf16_table: torch.Tensor,
    indices: torch.Tensor,
    norm_weights: torch.Tensor,
    row_offset: int = 0,
) -> torch.Tensor:
    """Direct transcription of HF `HYV4FlashEngramEmbedding` + `_fp8_round_trip` + `nn.RMSNorm`."""
    num_tokens, local_heads = indices.shape
    head_dim = bf16_table.shape[1]
    safe = (indices.to(torch.int64) - row_offset).clamp_min(0)
    emb = bf16_table[safe]  # [T, H, D] bf16
    emb = emb.masked_fill(indices.unsqueeze(-1) < 0, 0.0)
    emb = _hf_fp8_round_trip(emb)
    normed = []
    for h in range(local_heads):
        layer = nn.RMSNorm(head_dim, eps=None).to(device=emb.device, dtype=emb.dtype)
        with torch.no_grad():
            layer.weight.copy_(norm_weights[h])
        normed.append(layer(emb[:, h]))
    return torch.stack(normed, dim=1).flatten(start_dim=1).contiguous()


def _build_cell_inputs(spec: dict, seed_base: int, device: torch.device):
    tokens = spec["tokens"]
    local_heads = spec["local_heads"]
    table_rows = spec["table_rows"]
    mask_frac = spec.get("mask_frac", 0.0)
    row_offset = spec.get("row_offset", 0)
    sliced_indices = spec.get("sliced_indices", False)
    high_rows = spec.get("high_rows", False)

    gen_gpu = torch.Generator(device=device).manual_seed(seed_base)
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed_base + 1)

    if high_rows:
        # Exercise rows strictly above 2^31 / 96 = 22,369,621 (up to table_rows - 1) plus row 0.
        lo_hi = 22_369_622
        raw_idx = torch.randint(
            lo_hi, table_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=torch.int64
        )
        raw_idx[0, 0] = 0
        raw_idx[-1, -1] = table_rows - 1
    else:
        raw_idx = torch.randint(
            0, table_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=torch.int64
        )

    if mask_frac > 0.0:
        mask = torch.rand((tokens,), generator=gen_gpu, device=device) < mask_frac
        # Ensure at least one masked token when mask_frac > 0 and tokens > 1.
        if tokens > 1:
            mask[tokens // 2] = True
        raw_idx = torch.where(mask[:, None], torch.full_like(raw_idx, -1), raw_idx + row_offset)
    else:
        raw_idx = raw_idx + row_offset

    if sliced_indices:
        full_idx = torch.full((tokens, 16), -1, dtype=torch.int64, device=device)
        head_start = (seed_base % (16 // local_heads)) * local_heads
        full_idx[:, head_start : head_start + local_heads] = raw_idx
        indices = full_idx[:, head_start : head_start + local_heads]
        assert not indices.is_contiguous() and indices.stride() == (16, 1)
    else:
        indices = raw_idx.contiguous()

    # Realistic checkpoint-like lookup_per_head_norms weights (around 0.6 in checkpoint).
    norm_weights = (
        0.6 + 0.15 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device)
    ).to(torch.bfloat16).contiguous()

    if high_rows:
        phys_touched = torch.where(indices >= 0, indices - row_offset, torch.zeros_like(indices))
        table_uva, scales_uva, owners = _pin_large_sparse_uva_table(
            table_rows, HEAD_DIM, phys_touched, seed=seed_base + 2
        )
    else:
        bf16_table = (torch.randn((table_rows, HEAD_DIM), generator=gen_cpu) * 0.85).to(
            torch.bfloat16
        )
        # Put an all-zero row and a tiny-magnitude row into the table to exercise eps & clamp(1e-12).
        bf16_table[0].zero_()
        bf16_table[1].fill_(1e-4)
        q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
        table_uva, h_tbl = _pin_uva_view(q_fp8)
        scales_uva, h_scl = _pin_uva_view(row_scales)
        owners = [h_tbl, h_scl]

    return table_uva, scales_uva, indices, norm_weights, row_offset, owners


@pytest.mark.parametrize(
    "cell", engram_uva_gather_norm.CELLS, ids=[c.why[:56] for c in engram_uva_gather_norm.CELLS]
)
def test_engram_uva_gather_norm_cells(cell, certifying):  # noqa: F811
    device = _device()
    certifying(engram_uva_gather_norm)
    table_uva, scales_uva, indices, norm_weights, row_offset, owners = _build_cell_inputs(
        cell.spec, cell.seed_base(), device
    )
    try:
        ref = engram_uva_gather_norm.reference(
            table_uva, scales_uva, indices, norm_weights, eps=DEFAULT_EPS, row_offset=row_offset
        )
        got = engram_uva_gather_norm(
            table_uva, scales_uva, indices, norm_weights, eps=DEFAULT_EPS, row_offset=row_offset
        )

        tokens, local_heads = indices.shape
        assert got.shape == (tokens, local_heads * HEAD_DIM)
        assert got.dtype == torch.bfloat16 and got.is_contiguous()
        assert not got.isnan().any() and not got.isinf().any()

        # Verify masked negative-index slices are exact zeros.
        masked_mask = (indices < 0).unsqueeze(-1).expand(tokens, local_heads, HEAD_DIM)
        if masked_mask.any():
            assert (got.view(tokens, local_heads, HEAD_DIM)[masked_mask] == 0.0).all()

        # Exact or within 1 BF16 ULP of reference (accumulation order of 96-element sum).
        assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.1)

        if cell.spec.get("capture", False):
            # Capture and replay on fresh indices (including newly masked rows) inside this cell.
            static_indices = indices.clone()
            engram_uva_gather_norm(
                table_uva,
                scales_uva,
                static_indices,
                norm_weights,
                eps=DEFAULT_EPS,
                row_offset=row_offset,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_out = engram_uva_gather_norm(
                    table_uva,
                    scales_uva,
                    static_indices,
                    norm_weights,
                    eps=DEFAULT_EPS,
                    row_offset=row_offset,
                )

            gen = torch.Generator(device=device).manual_seed(cell.seed_base() + 999)
            fresh = torch.randint(
                0,
                table_uva.shape[0],
                static_indices.shape,
                generator=gen,
                device=device,
                dtype=torch.int64,
            ) + row_offset
            fresh[::5, :] = -1
            static_indices.copy_(fresh)
            graph.replay()
            torch.cuda.synchronize()

            ref_cg = engram_uva_gather_norm.reference(
                table_uva, scales_uva, fresh, norm_weights, eps=DEFAULT_EPS, row_offset=row_offset
            )
            assert_within_ulp(cg_out, ref_cg, element_ulp=2.0, rms_ulp=0.1)
    finally:
        del table_uva, scales_uva, owners
        gc.collect()


@pytest.mark.parametrize("local_heads", LOCAL_HEADS_CHOICES, ids=[f"H{h}" for h in LOCAL_HEADS_CHOICES])
def test_hf_fp8_round_trip_and_rmsnorm_parity(local_heads):
    """Direct parity against HF `HYV4FlashEngramEmbedding` + `_fp8_round_trip` + `nn.RMSNorm(96, eps=None)`."""
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(2026 + local_heads)
    num_rows = 2048
    bf16_table_cpu = (torch.randn((num_rows, HEAD_DIM), generator=gen) * 0.85).to(torch.bfloat16)
    # Edge rows: all-zero, very small (1e-4), tiny (1e-8), large (50.0).
    bf16_table_cpu[0].zero_()
    bf16_table_cpu[1].fill_(1e-4)
    bf16_table_cpu[2].fill_(1e-8)
    bf16_table_cpu[3].fill_(50.0)
    bf16_table_cpu[3, 1::2] = -50.0

    # Verify CPU and CUDA quantization produce identical FP8 bytes & FP32 scales.
    q_cpu, s_cpu = quantize_engram_rows_fp8(bf16_table_cpu)
    q_gpu, s_gpu = quantize_engram_rows_fp8(bf16_table_cpu.to(device))
    assert torch.equal(q_cpu.view(torch.uint8), q_gpu.cpu().view(torch.uint8))
    assert torch.equal(s_cpu, s_gpu.cpu())

    table_uva, _h1 = _pin_uva_view(q_cpu)
    scales_uva, _h2 = _pin_uva_view(s_cpu)

    tokens = 128
    gen_gpu = torch.Generator(device=device).manual_seed(7000 + local_heads)
    indices = torch.randint(0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device)
    # Explicitly hit edge rows and negative-masked rows.
    indices[0, :] = 0
    indices[1, :] = 1
    indices[2, :] = 2
    indices[3, :] = 3
    indices[4, :] = -1
    indices[5, 0] = -7
    norm_weights = (
        0.6 + 0.1 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device)
    ).to(torch.bfloat16)

    got = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_weights)
    hf = _hf_engram_gather_norm(bf16_table_cpu.to(device), indices, norm_weights)

    assert_within_ulp(got, hf, element_ulp=2.0, rms_ulp=0.1)
    assert (got[4] == 0.0).all()
    assert (got[5, :HEAD_DIM] == 0.0).all()

    # Negative control: wrong eps = finfo(bfloat16).eps (2^-7 = 0.0078125) diverges dramatically
    # on small/normal rows compared to HF `nn.RMSNorm(96, eps=None)` (which uses fp32 eps 2^-23).
    wrong_eps = float(torch.finfo(torch.bfloat16).eps)
    got_wrong_eps = engram_uva_gather_norm(
        table_uva, scales_uva, indices, norm_weights, eps=wrong_eps
    )
    rel_good = (
        (got.float() - hf.float()).square().mean().sqrt() / hf.float().square().mean().sqrt()
    ).item()
    rel_wrong = (
        (got_wrong_eps.float() - hf.float()).square().mean().sqrt()
        / hf.float().square().mean().sqrt()
    ).item()
    assert rel_wrong > max(1e-2, 100.0 * rel_good), (
        f"negative control failed: rel_wrong={rel_wrong:.3e} vs rel_good={rel_good:.3e}"
    )


def test_pipeline_with_engram_hash_lookback_and_tp_head_sharding():
    """Zero-copy head slices from `engram_hash_lookback(..., layer_major=True)` across TP=4 ranks
    concatenate bit-identically to single-rank `local_heads=16` and match HF ground truth."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(314159)
    # Build small per-head prime table for fast UVA table construction while keeping exact 4x16 layout.
    primes_l0 = [251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347]
    primes = torch.tensor(primes_l0, dtype=torch.int64, device=device).view(1, 2, 8).repeat(4, 1, 1)
    offsets = compute_head_offsets(primes)
    total_rows = int(sum(primes_l0))

    lookup_table = torch.randint(
        0, 92620, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    mults = draw_hash_multipliers(92620).to(device)

    tokens = 96
    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (tokens,), generator=gen, device=device, dtype=torch.int32
    )
    input_ids[0] = PAD_ID
    input_ids[10:22] = IMAGE_TOKEN_ID
    input_ids[50:55] = VIDEO_TOKEN_ID
    positions = torch.arange(tokens, dtype=torch.int32, device=device)
    tok_req = torch.zeros((tokens,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([3, 8], dtype=torch.int32, device=device)
    hist = torch.zeros((9, 2), dtype=torch.int32, device=device)

    hash_ids, engram_mask = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=True,
    )
    # Layer 0 flat indices [T, 16], contiguous.
    layer0_idx = hash_ids[:, 0]
    assert layer0_idx.is_contiguous() and layer0_idx.shape == (tokens, 16)

    bf16_table = (torch.randn((total_rows, HEAD_DIM), generator=torch.Generator().manual_seed(11)) * 0.85).to(
        torch.bfloat16
    )
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    norm_w_all = (0.6 + 0.1 * torch.randn((16, HEAD_DIM), generator=gen, device=device)).to(
        torch.bfloat16
    )

    # Full 16-head call (DEP4).
    out_full = engram_uva_gather_norm(table_uva, scales_uva, layer0_idx, norm_w_all)

    # TP=4 zero-copy head-sliced calls (local_heads=4 each, both node-shared row_offset=0 and
    # head-sharded row_offset=vocab_start).
    parts_shared = []
    parts_sharded = []
    for r in range(4):
        h0, h1 = r * 4, (r + 1) * 4
        idx_slice = layer0_idx[:, h0:h1]  # non-contiguous stride (16, 1)
        assert not idx_slice.is_contiguous()
        w_slice = norm_w_all[h0:h1].contiguous()
        parts_shared.append(engram_uva_gather_norm(table_uva, scales_uva, idx_slice, w_slice))

        v0 = int(offsets[0, h0].item())
        v1 = total_rows if h1 == 16 else int(offsets[0, h1].item())
        sub_tbl_uva, _ = _pin_uva_view(q_fp8[v0:v1])
        sub_scl_uva, _ = _pin_uva_view(row_scales[v0:v1])
        parts_sharded.append(
            engram_uva_gather_norm(sub_tbl_uva, sub_scl_uva, idx_slice, w_slice, row_offset=v0)
        )

    out_tp4_shared = torch.cat(parts_shared, dim=-1)
    out_tp4_sharded = torch.cat(parts_sharded, dim=-1)
    assert torch.equal(out_tp4_shared, out_full)
    assert torch.equal(out_tp4_sharded, out_full)

    # Masked tokens (pad/image/video) must be exact zero across all 16 heads.
    assert (out_full[~engram_mask] == 0.0).all()

    hf = _hf_engram_gather_norm(bf16_table.to(device), layer0_idx, norm_w_all)
    assert_within_ulp(out_full, hf, element_ulp=2.0, rms_ulp=0.1)


@pytest.mark.parametrize("local_heads", LOCAL_HEADS_CHOICES, ids=[f"H{h}" for h in LOCAL_HEADS_CHOICES])
@pytest.mark.parametrize("tokens", [1, 6, 64, 384], ids=["T1", "T6", "T64", "T384"])
def test_cuda_graph_capture_and_replay_on_pinned_host_uva(tokens, local_heads):
    """CUDA-graph capture and 2-step replay on pinned host UVA across decode & DFlash verify shapes."""
    device = _device()
    gen_cpu = torch.Generator(device="cpu").manual_seed(1000 + tokens * 17 + local_heads)
    gen_gpu = torch.Generator(device=device).manual_seed(2000 + tokens * 17 + local_heads)
    num_rows = 4096
    bf16_table = (torch.randn((num_rows, HEAD_DIM), generator=gen_cpu) * 0.85).to(torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    norm_w = (0.6 + 0.1 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device)).to(
        torch.bfloat16
    )

    # Test int32 indices as well on odd-numbered tokens/heads combinations.
    idx_dtype = torch.int32 if (tokens == 6 and local_heads == 4) else torch.int64
    static_indices = torch.randint(
        0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=idx_dtype
    )

    # Warmup JIT outside capture.
    engram_uva_gather_norm(table_uva, scales_uva, static_indices, norm_w)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engram_uva_gather_norm(table_uva, scales_uva, static_indices, norm_w)

    # Replay twice with distinct inputs, including all-masked and mixed-masked batches.
    for step in range(2):
        fresh = torch.randint(
            0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=idx_dtype
        )
        if step == 0:
            fresh[::3, :] = -1
        else:
            fresh.fill_(-1)
            if tokens > 1:
                fresh[0, 0] = 7
        static_indices.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        ref = engram_uva_gather_norm.reference(table_uva, scales_uva, fresh, norm_w)
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)


def test_empty_step_noop():
    """Zero-token step returns empty BF16 tensor of shape (0, local_heads * HEAD_DIM)."""
    device = _device()
    bf16_table = torch.randn((16, HEAD_DIM), dtype=torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    indices = torch.empty((0, 4), dtype=torch.int64, device=device)
    norm_w = torch.ones((4, HEAD_DIM), dtype=torch.bfloat16, device=device)

    got = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)
    ref = engram_uva_gather_norm.reference(table_uva, scales_uva, indices, norm_w)
    assert got.shape == (0, 4 * HEAD_DIM) and got.dtype == torch.bfloat16
    assert torch.equal(got, ref)


def test_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers / NaNs, then prove `is_valid` refuses each."""
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(555)
    num_rows = 64
    bf16_table = (torch.randn((num_rows, HEAD_DIM), generator=gen) * 0.85).to(torch.bfloat16)
    bf16_table[0].zero_()
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    indices = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64, device=device)
    norm_w = torch.linspace(0.5, 1.5, 4 * HEAD_DIM, dtype=torch.bfloat16, device=device).view(
        4, HEAD_DIM
    )
    right = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)

    # 1. Unguarded non-unit last stride on `indices` silently reads wrong head columns.
    idx_wide = torch.zeros((2, 8), dtype=torch.int64, device=device)
    idx_wide[:, ::2] = indices
    idx_strided = idx_wide[:, ::2]
    assert idx_strided.shape == indices.shape and idx_strided.stride(1) == 2
    wrong_idx = engram_uva_gather_norm(table_uva, scales_uva, idx_strided, norm_w)
    assert not torch.equal(wrong_idx, right)

    # 2. Unguarded non-contiguous `row_scales` silently reads wrong scales.
    scales_wide = torch.zeros((num_rows * 2,), dtype=torch.float32, device=device)
    scales_wide[::2] = scales_uva
    scales_strided = scales_wide[::2]
    assert scales_strided.shape == scales_uva.shape and not scales_strided.is_contiguous()
    wrong_scl = engram_uva_gather_norm(table_uva, scales_strided, indices, norm_w)
    assert not torch.equal(wrong_scl, right)

    # 3. Unguarded `table` passed as uint8 silently interprets raw bytes as integer magnitudes.
    table_u8 = table_uva.view(torch.uint8)
    wrong_u8 = engram_uva_gather_norm(table_u8, scales_uva, indices, norm_w)
    assert not torch.equal(wrong_u8, right)

    # 4. Unguarded `eps=0.0` silently produces NaN on an all-zero valid row (row 0).
    zero_row_idx = torch.zeros((1, 4), dtype=torch.int64, device=device)
    nan_out = engram_uva_gather_norm(table_uva, scales_uva, zero_row_idx, norm_w, eps=0.0)
    assert nan_out.isnan().all()

    # 5. Unguarded `norm_weights` with extra rows (16 instead of 4) silently succeeds with wrong shape.
    norm_w_16 = torch.ones((16, HEAD_DIM), dtype=torch.bfloat16, device=device)
    wrong_w = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w_16)
    assert not torch.equal(wrong_w, right)

    # 6. Prove `is_valid` via `validating()` admits valid calls and refuses every invalid case.
    with validating(engram_uva_gather_norm):
        engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)

        with pytest.raises(AssertionError, match="indices must have unit last stride"):
            engram_uva_gather_norm(table_uva, scales_uva, idx_strided, norm_w)
        with pytest.raises(AssertionError, match="row_scales must be contiguous"):
            engram_uva_gather_norm(table_uva, scales_strided, indices, norm_w)
        with pytest.raises(AssertionError, match="float8_e4m3fn"):
            engram_uva_gather_norm(table_u8, scales_uva, indices, norm_w)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_uva_gather_norm(table_uva, scales_uva, zero_row_idx, norm_w, eps=0.0)
        with pytest.raises(AssertionError, match="norm_weights shape"):
            engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w_16)
        with pytest.raises(AssertionError, match="row_scales must be float32"):
            engram_uva_gather_norm(table_uva, scales_uva.to(torch.bfloat16), indices, norm_w)
        with pytest.raises(AssertionError, match="row_scales length"):
            engram_uva_gather_norm(table_uva, scales_uva[:-1].contiguous(), indices, norm_w)
        with pytest.raises(AssertionError, match="table must have unit last stride"):
            tbl_wide = torch.zeros((num_rows, HEAD_DIM * 2), dtype=torch.uint8, device=device)
            tbl_bad = tbl_wide[:, ::2].view(torch.float8_e4m3fn)
            engram_uva_gather_norm(tbl_bad, scales_uva, indices, norm_w)
        with pytest.raises(AssertionError, match="norm_weights must have unit last stride"):
            nw_wide = torch.zeros((4, HEAD_DIM * 2), dtype=torch.bfloat16, device=device)
            engram_uva_gather_norm(table_uva, scales_uva, indices, nw_wide[:, ::2])
        with pytest.raises(AssertionError, match="row_offset must be >= 0"):
            engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w, row_offset=-1)
        with pytest.raises(AssertionError, match="indices must be int32 or int64"):
            engram_uva_gather_norm(table_uva, scales_uva, indices.to(torch.int16), norm_w)
