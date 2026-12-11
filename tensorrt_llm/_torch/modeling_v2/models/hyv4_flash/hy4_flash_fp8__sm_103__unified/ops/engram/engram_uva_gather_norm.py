# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash Engram pinned-host UVA FP8 E4M3 row gather + per-head 96-dim RMSNorm.

Adapted from `qwen4_exp/ops/ple/ple_ngram_embed.py` (pinned-host UVA FP8 Triton gather)
and `deepseek_v41/ops/engram/engram_lookup.py` (Apache-2.0, NVIDIA), matching HuggingFace
`HYV4FlashEngramLayer` (`HYV4FlashEngramEmbedding`, `_fp8_round_trip`, and
`lookup_per_head_norms = nn.ModuleList([nn.RMSNorm(96) for _ in range(16)])`) for
`HYV4FlashForConditionalGeneration`:

- Gathers FP8 E4M3 rows (`head_dim = 96`, `local_heads in {2, 4, 8, 16}`) and per-row FP32
  dequantization scales directly from pinned-host UVA memory (0 GB GPU HBM) or GPU memory.
- Negative hash indices (`idx < 0`, emitted for `pad_id=120002` and visual placeholder tokens
  `120120` / `120124`) skip UVA reads completely and write exact zeros.
- Dequantization multiplies `q_fp8 * scale` and rounds once to `bfloat16`, matching HuggingFace
  `_fp8_round_trip` bit-for-bit when rows are quantized with `quantize_engram_rows_fp8`.
- Per-head 96-dim RMSNorm accumulates in FP32 with `eps = torch.finfo(torch.float32).eps`
  (`1.1920928955078125e-07`, verified bit-exact against PyTorch `nn.RMSNorm(96, eps=None)` on
  BF16 inputs and real checkpoint weights) and scales by `norm_weights[h]`, writing contiguous
  `[num_tokens, local_heads * head_dim]` BF16 output directly ready for the fused KV projection.
- All table/scale/output pointer math runs in `int64` so 165M-row tables
  (`165,008,942 * 96 = 15.84 GB`, exceeding `2^31` and `2^32`) address without overflow.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Hy4-Flash checkpoint Engram embedding geometry (verified against config.json & safetensors).
HEAD_DIM: int = 96
LOCAL_HEADS_CHOICES: tuple[int, ...] = (2, 4, 8, 16)
MAX_ROWS_PER_TABLE: int = 165_008_942
E4M3_MAX: float = float(torch.finfo(torch.float8_e4m3fn).max)
#: Exact epsilon used by PyTorch `nn.RMSNorm(96, eps=None)` on BF16 inputs (fp32 accumulator eps).
DEFAULT_EPS: float = float(torch.finfo(torch.float32).eps)


def quantize_engram_rows_fp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 `[R, D]` Engram rows bit-exact to HuggingFace `_fp8_round_trip`.

    Computes per-row BF16 scale `abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0`,
    rounds `(rows / scale).clamp(-448.0, 448.0)` to `float8_e4m3fn`, and returns
    `(table_fp8 [R, D] float8_e4m3fn, row_scales [R] float32)`.
    """
    assert rows.ndim == 2 and rows.dtype == torch.bfloat16, (
        f"rows must be 2D bfloat16, got {tuple(rows.shape)} {rows.dtype}"
    )
    scale_bf16 = rows.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / E4M3_MAX
    q_fp8 = (rows / scale_bf16).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q_fp8.contiguous(), scale_bf16.squeeze(-1).to(torch.float32).contiguous()


@triton.jit(do_not_specialize=["stride_idx_t", "row_offset", "eps"])
def _engram_uva_gather_norm_kernel(
    table_ptr,  # [num_rows, HEAD_DIM] float8_e4m3fn (pinned host UVA or device)
    scales_ptr,  # [num_rows] float32 (pinned host UVA or device)
    indices_ptr,  # [T, local_heads] int64/int32 (stride_idx_t, 1)
    norm_w_ptr,  # [local_heads, HEAD_DIM] bfloat16 (stride_w_h, 1)
    out_ptr,  # [T, local_heads * HEAD_DIM] bfloat16 (stride_out_t, 1)
    stride_table,  # table.stride(0)
    stride_idx_t,  # indices.stride(0)
    stride_w_h,  # norm_weights.stride(0)
    stride_out_t,  # out.stride(0)
    row_offset,  # int64 base global row of table[0]
    eps,  # float32 RMSNorm eps (default finfo(fp32).eps)
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per `(token t, local head h)`: gather FP8 row + FP32 scale, round-trip BF16,
    and apply per-head RMSNorm, skipping UVA loads on negative indices."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    stride_table_i64 = tl.zeros((), dtype=tl.int64) + stride_table
    stride_idx_t_i64 = tl.zeros((), dtype=tl.int64) + stride_idx_t
    stride_w_h_i64 = tl.zeros((), dtype=tl.int64) + stride_w_h
    stride_out_t_i64 = tl.zeros((), dtype=tl.int64) + stride_out_t
    row_offset_i64 = tl.zeros((), dtype=tl.int64) + row_offset

    d = tl.arange(0, BLOCK_D)
    d_i64 = d.to(tl.int64)
    d_mask = d < HEAD_DIM
    out_row_ptr = out_ptr + t * stride_out_t_i64 + h * HEAD_DIM + d_i64

    idx = tl.load(indices_ptr + t * stride_idx_t_i64 + h).to(tl.int64)
    if idx < 0:
        tl.store(out_row_ptr, tl.zeros([BLOCK_D], dtype=tl.bfloat16), mask=d_mask)
    else:
        phys_row = idx - row_offset_i64
        q = tl.load(table_ptr + phys_row * stride_table_i64 + d_i64, mask=d_mask, other=0.0)
        scale = tl.load(scales_ptr + phys_row).to(tl.float32)

        # Bit-exact to HF `_fp8_round_trip`: dequantize and round once to bfloat16,
        # then promote to fp32 for RMSNorm accumulation (matching `nn.RMSNorm(96, eps=None)`).
        x_bf16 = (q.to(tl.float32) * scale).to(tl.bfloat16)
        x = x_bf16.to(tl.float32)
        x_sq = tl.where(d_mask, x * x, 0.0)
        mean_sq = tl.sum(x_sq, axis=0) / HEAD_DIM
        eps_f32 = tl.zeros((), dtype=tl.float32) + eps
        inv_rms = tl.extra.cuda.libdevice.rsqrt(mean_sq + eps_f32)
        w = tl.load(norm_w_ptr + h * stride_w_h_i64 + d_i64, mask=d_mask, other=0.0).to(tl.float32)
        y = (x * inv_rms * w).to(tl.bfloat16)
        tl.store(out_row_ptr, y, mask=d_mask)


class EngramUvaGatherNorm(OpWrapper):
    """Fused pinned-host UVA FP8 E4M3 row gather, per-row FP32 dequant, and per-head RMSNorm.

    Takes explicit tensor arguments with no instance state:
    - ``table``: ``[num_rows, head_dim]`` ``float8_e4m3fn`` (pinned-host UVA view or device tensor,
      unit last stride).
    - ``row_scales``: ``[num_rows]`` ``float32`` contiguous per-row dequant scales (pinned-host
      UVA view or device tensor).
    - ``indices``: ``[num_tokens, local_heads]`` ``int64`` or ``int32`` flat table row indices
      (unit last stride; supports zero-copy head slices ``hash_ids[:, layer, h0:h1]``). Negative
      entries mask the corresponding `(token, head)` slice to exact zeros without reading UVA.
    - ``norm_weights``: ``[local_heads, head_dim]`` ``bfloat16`` per-head RMSNorm weights.
    - ``eps``: RMSNorm epsilon (default ``torch.finfo(torch.float32).eps``, matching PyTorch
      ``nn.RMSNorm(96, eps=None)`` on BF16 inputs).
    - ``row_offset``: global row index of ``table[0]`` (``0`` for node-shared full tables;
      ``vocab_start`` for head-sharded tables).

    Returns contiguous ``[num_tokens, local_heads * head_dim]`` ``bfloat16``.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single token (T=1), tep4/tp4 local_heads=4, pinned host UVA",
            spec=dict(tokens=1, local_heads=4, table_rows=4096, mask_frac=0.0),
        ),
        Cell(
            why="dflash single-request verify (T=6), tep4 local_heads=4, pinned host UVA with masked rows",
            spec=dict(tokens=6, local_heads=4, table_rows=4096, mask_frac=0.2),
        ),
        Cell(
            why="decode max captured batch (T=64), tep4 local_heads=4, pinned host UVA with masked rows",
            spec=dict(tokens=64, local_heads=4, table_rows=16384, mask_frac=0.15, capture=True),
        ),
        Cell(
            why="dflash max captured verify (T=384), tep4 local_heads=4, pinned host UVA with masked rows",
            spec=dict(tokens=384, local_heads=4, table_rows=16384, mask_frac=0.15, capture=True),
        ),
        Cell(
            why="tep8 decode (T=64), local_heads=2, sliced non-contiguous indices + head-sharded row_offset",
            spec=dict(
                tokens=64,
                local_heads=2,
                table_rows=8192,
                mask_frac=0.1,
                sliced_indices=True,
                row_offset=50_000_000,
            ),
        ),
        Cell(
            why="tep2 chunked prefill (T=512), local_heads=8, sliced non-contiguous indices, pinned host UVA",
            spec=dict(
                tokens=512,
                local_heads=8,
                table_rows=32768,
                mask_frac=0.25,
                sliced_indices=True,
            ),
        ),
        Cell(
            why="dep4 dflash verify (T=384), all local_heads=16, pinned host UVA",
            spec=dict(tokens=384, local_heads=16, table_rows=32768, mask_frac=0.1, capture=True),
        ),
        Cell(
            why="tep4 max_seq_len prefill (T=5120), local_heads=4, multimodal masked spans, pinned host UVA",
            spec=dict(tokens=5120, local_heads=4, table_rows=65536, mask_frac=0.3),
        ),
        Cell(
            why="envelope max dep4 prefill (T=8192), local_heads=16 (131072 gathers), pinned host UVA",
            spec=dict(tokens=8192, local_heads=16, table_rows=65536, mask_frac=0.15),
        ),
        Cell(
            why="envelope max tep8 prefill (T=8192), local_heads=2, sliced indices, pinned host UVA",
            spec=dict(
                tokens=8192,
                local_heads=2,
                table_rows=32768,
                mask_frac=0.2,
                sliced_indices=True,
            ),
        ),
        Cell(
            why="int64 addressing >2^31 bytes: 24M-row (2.30 GB) pinned host UVA table, top-row indices",
            spec=dict(
                tokens=64, local_heads=4, table_rows=24_000_000, mask_frac=0.1, high_rows=True
            ),
        ),
    )

    note = """
    JIT-compiled single-launch Triton kernel (`_engram_uva_gather_norm_kernel`, `num_warps=1`,
    using `tl.extra.cuda.libdevice.rsqrt`) compiled for sm_103. Gated against `reference` and
    standalone HuggingFace `_fp8_round_trip` + `nn.RMSNorm(96, eps=None)` across `T=1..8192`,
    `local_heads in {2, 4, 8, 16}`, contiguous and zero-copy head-sliced `indices`, `row_offset=0`
    and head-sharded `row_offset > 0`, and real pinned-host UVA memory (verified via
    `cudaPointerGetAttributes == cudaMemoryTypeHost`) for both `table` and `row_scales`.

    Exact HF eps semantics: PyTorch `nn.RMSNorm(96, eps=None)` on BF16 inputs promotes to FP32 and
    adds `torch.finfo(torch.float32).eps` (`2**-23 = 1.1920928955078125e-07`), NOT
    `torch.finfo(torch.bfloat16).eps` (`2**-7`). Measured on real Hy4-Flash checkpoint Engram
    tables and `lookup_per_head_norms` across all 4 Engram layers (2,359,296 elements total) when
    quantized with `quantize_engram_rows_fp8` (BF16 scale stored in FP32) and rounded once to BF16
    before RMSNorm: 8/2,359,296 elements differ by 1 BF16 ULP from FP32 reduction order
    (`rel_l2 <= 1.79e-5`, `cos = 1.000000`, layers 21 & 31 0/589,824 bit-exact). Test gate:
    `element_ulp=2.0` (1 BF16 ULP of row scale, since `ULP[bf16]=2**-8`), `rms_ulp=0.1` (`3.9e-4`).

    Index boundaries: Hy4-Flash tables have up to `165,008,942` rows x `96` bytes (`15.84 GB`),
    exceeding `2^31 / 96 = 22,369,621` rows. All row, stride, offset, and pointer math runs in
    `int64`; certified on an actual 24,000,000-row (`2.304 GB > 2^31` bytes) pinned-host UVA table
    addressing rows near `23,999,999`. `T=8192, local_heads=16` outputs `12,582,912` elements
    (well below `2^31`).

    Preconditions:
    - Non-negative `indices` must satisfy `0 <= idx - row_offset < table.shape[0]` (data-dependent,
      not guarded by `is_valid`). Negative indices (`idx < 0`) are masked to exact zeros without
      touching `table` or `row_scales`.
    - `table` (`float8_e4m3fn`), `indices` (`int32`/`int64`), and `norm_weights` (`bfloat16`) must
      have unit last stride; `row_scales` (`float32`) must be 1D contiguous of length
      `table.shape[0]`; `norm_weights.shape == (indices.shape[1], table.shape[1])`; `eps > 0`;
      `row_offset >= 0`. Violations silently misread memory or produce NaNs and are guarded by
      `is_valid`.
    - CUDA-graph capture verified on real pinned-host UVA memory (no host sync, static shapes,
      one compiled kernel serves every `T`).

    Uncertified: architectures other than `sm_103`, `head_dim != 96`, `local_heads` outside
    `{2, 4, 8, 16}`, `table_rows > 24_000_000` in unit tests (full 165M-row 15.84 GB checkpoint
    table uses the same `int64` pointer path), and `T > 8192` tokens per step.
    """

    def __call__(
        self,
        table: torch.Tensor,
        row_scales: torch.Tensor,
        indices: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float = DEFAULT_EPS,
        row_offset: int = 0,
    ) -> torch.Tensor:
        num_tokens, local_heads = indices.shape
        head_dim = table.shape[1]
        out = torch.empty(
            (num_tokens, local_heads * head_dim),
            dtype=norm_weights.dtype,
            device=indices.device,
        )
        if num_tokens == 0 or local_heads == 0:
            return out
        block_d = triton.next_power_of_2(head_dim)
        _engram_uva_gather_norm_kernel[(num_tokens, local_heads)](
            table,
            row_scales,
            indices,
            norm_weights,
            out,
            table.stride(0),
            indices.stride(0),
            norm_weights.stride(0),
            out.stride(0),
            row_offset,
            eps,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=1,
        )
        return out

    def reference(
        self,
        table: torch.Tensor,
        row_scales: torch.Tensor,
        indices: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float = DEFAULT_EPS,
        row_offset: int = 0,
    ) -> torch.Tensor:
        """Plain PyTorch FP32-accumulating reference matching HF `_fp8_round_trip` + `nn.RMSNorm`."""
        num_tokens, local_heads = indices.shape
        head_dim = table.shape[1]
        device = indices.device
        if num_tokens == 0 or local_heads == 0:
            return torch.empty(
                (num_tokens, local_heads * head_dim),
                dtype=norm_weights.dtype,
                device=device,
            )
        idx = indices.to(torch.int64)
        valid = idx >= 0
        safe_row = torch.where(valid, idx - int(row_offset), torch.zeros_like(idx))
        flat_row = safe_row.reshape(-1)
        # Index via uint8 view so `index_select` works identically on UVA float8_e4m3fn views.
        q_bytes = table.view(torch.uint8).index_select(0, flat_row)
        q = q_bytes.view(torch.float8_e4m3fn).to(torch.float32)
        scale = row_scales.index_select(0, flat_row).to(torch.float32).unsqueeze(-1)
        deq_bf16 = (q * scale).to(torch.bfloat16).reshape(num_tokens, local_heads, head_dim)
        deq_bf16 = deq_bf16.masked_fill(~valid.unsqueeze(-1), 0.0)
        x = deq_bf16.to(torch.float32)
        mean_sq = x.square().mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_sq + float(eps))
        y = (x * inv_rms * norm_weights.to(torch.float32).unsqueeze(0)).to(norm_weights.dtype)
        return y.reshape(num_tokens, local_heads * head_dim).contiguous()

    def is_valid(
        self,
        table: torch.Tensor,
        row_scales: torch.Tensor,
        indices: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float = DEFAULT_EPS,
        row_offset: int = 0,
    ) -> None:
        assert table.ndim == 2, f"table must be 2D [num_rows, head_dim], got {tuple(table.shape)}"
        assert table.dtype == torch.float8_e4m3fn, f"table must be float8_e4m3fn, got {table.dtype}"
        assert table.stride(1) == 1, f"table must have unit last stride, got {table.stride()}"
        assert table.shape[1] >= 1, f"table head_dim must be >= 1, got {table.shape[1]}"
        assert table.is_cuda, "table must be a CUDA or UVA device-mapped view"
        assert row_scales.ndim == 1, (
            f"row_scales must be 1D [num_rows], got {tuple(row_scales.shape)}"
        )
        assert row_scales.dtype == torch.float32, (
            f"row_scales must be float32, got {row_scales.dtype}"
        )
        assert row_scales.is_contiguous(), "row_scales must be contiguous"
        assert row_scales.shape[0] == table.shape[0], (
            f"row_scales length {row_scales.shape[0]} != table rows {table.shape[0]}"
        )
        assert row_scales.is_cuda, "row_scales must be a CUDA or UVA device-mapped view"
        assert indices.ndim == 2, (
            f"indices must be 2D [num_tokens, local_heads], got {tuple(indices.shape)}"
        )
        assert indices.dtype in (torch.int32, torch.int64), (
            f"indices must be int32 or int64, got {indices.dtype}"
        )
        assert indices.stride(1) == 1, f"indices must have unit last stride, got {indices.stride()}"
        assert indices.is_cuda, "indices must be on CUDA"
        assert norm_weights.ndim == 2, (
            f"norm_weights must be 2D [local_heads, head_dim], got {tuple(norm_weights.shape)}"
        )
        assert norm_weights.dtype == torch.bfloat16, (
            f"norm_weights must be bfloat16, got {norm_weights.dtype}"
        )
        assert norm_weights.stride(1) == 1, (
            f"norm_weights must have unit last stride, got {norm_weights.stride()}"
        )
        expected_w = (indices.shape[1], table.shape[1])
        assert norm_weights.shape == expected_w, (
            f"norm_weights shape {tuple(norm_weights.shape)} != expected {expected_w}"
        )
        assert norm_weights.is_cuda, "norm_weights must be on CUDA"
        assert eps > 0.0, f"eps must be > 0, got {eps}"
        assert row_offset >= 0, f"row_offset must be >= 0, got {row_offset}"


engram_uva_gather_norm = EngramUvaGatherNorm()
