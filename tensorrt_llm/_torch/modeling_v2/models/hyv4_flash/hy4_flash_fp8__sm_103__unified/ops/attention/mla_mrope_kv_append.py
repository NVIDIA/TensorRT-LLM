# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused GPT-J pair-rotated 1D/3D interleaved MRoPE + paged MLA latent KV cache append.

Implements Hy4-Flash's MLA rotary embedding and paged latent cache write in one Triton launch:

- GPT-J interleaved pair rotation ``(x[..., 0::2], x[..., 1::2])`` in FP32 on the trailing 64
  rotary dimensions of ``q`` (``q_pe``) and ``latent`` (``k_pe``), supporting both 1D text
  positions ``[T]`` and 3D multimodal MRoPE positions ``[3, T]`` with interleaved section
  ``[12, 10, 10]`` (bases ``1e7`` for sparse layers and ``1e4`` for SWA layers via the caller's
  FP32 ``cos_sin_cache``).
- Paged MLA latent KV cache append of ``[c_kv(512) | rope(k_pe)(64)]`` (576 dims,
  ``tokens_per_block=64``) through ``KVCacheManagerV2`` page tables into BF16 or FP8 E4M3
  pools (including strided multi-layer V2 views), supporting both linear full/sparse addressing
  (with ``BAD_PAGE_INDEX == -1`` skip) and circular SWA slot addressing (with optional
  ``seq_lens`` out-of-window prefix skip to prevent prefill slot collisions).
- Optional fused BF16 -> FP8 E4M3 query quantization (``q_out``) for the ``kv_fp8`` path,
  quantizing ``q_nope`` and FP32-rotated ``q_pe`` in one pass with saturation at ``+-448.0``.

Adapted from the in-tree Triton patterns in
``models/mistral_large4/ops/attention/ds_mla_rope_append.py`` (paged MLA latent append and
in-place ``q_pe`` RoPE) and ``models/qwen4_exp/ops/attention/qwen4_exp_qk_norm_rope.py``
(interleaved 3D MRoPE coordinate dispatch), matching HuggingFace
``HYV4FlashRotaryEmbedding`` / ``apply_rotary_pos_emb``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Hy4-Flash MLA latent geometry (verified against checkpoint config.json).
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
MLA_LATENT_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
TOKENS_PER_BLOCK = 64

#: Interleaved 3D MRoPE sections [T, H, W] (sum == 32 == QK_ROPE_HEAD_DIM // 2).
MROPE_SECTION: tuple[int, int, int] = (12, 10, 10)
SPARSE_ROPE_THETA = 10_000_000.0
SWA_ROPE_THETA = 10_000.0

#: Maximum finite magnitude representable in float8_e4m3fn.
FP8_E4M3_MAX = 448.0


def build_mrope_cos_sin_cache(
    max_position_embeddings: int,
    rope_theta: float,
    rope_dim: int = QK_ROPE_HEAD_DIM,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build FP32 ``[max_position_embeddings, rope_dim]`` ``[cos | sin]`` table matching HF
    ``HYV4FlashRotaryEmbedding.compute_default_rope_parameters`` bit-for-bit."""
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    positions = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = positions[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def _kv_cache_3d_view(kv_cache: torch.Tensor) -> torch.Tensor:
    """Zero-copy view of a 3D/4D/5D MLA SELFKONLY pool as ``[num_pages, tpb, 576]``.

    Preserves ``stride(0)`` (possibly strided across layers/extra buffers in KVCacheManagerV2)
    and ``stride(-2)`` (token stride).
    """
    if kv_cache.ndim == 3:
        return kv_cache
    if kv_cache.ndim == 4:
        # [num_pages, 1, tpb, 576]
        return kv_cache[:, 0, :, :]
    if kv_cache.ndim == 5:
        # KVCacheManagerV2 get_buffers: NHD [P, 1, tpb, 1, 576] or HND [P, 1, 1, tpb, 576]
        if kv_cache.shape[3] == 1:
            return kv_cache[:, 0, :, 0, :]
        return kv_cache[:, 0, 0, :, :]
    raise ValueError(
        f"kv_cache must be 3D, 4D, or 5D SELFKONLY MLA pool, got shape {tuple(kv_cache.shape)}"
    )


@triton.jit
def _load_mrope_cos_sin(
    pos_ptr,
    pos_stride_dim,
    t64,
    cos_sin_ptr,
    cs_stride,
    IS_MROPE_3D: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """Load the 32 FP32 (cos, sin) pairs for token ``t64`` under 1D or interleaved 3D MRoPE."""
    half = tl.arange(0, 32)
    if IS_MROPE_3D:
        p0 = tl.load(pos_ptr + t64)
        p1 = tl.load(pos_ptr + pos_stride_dim + t64)
        p2 = tl.load(pos_ptr + 2 * pos_stride_dim + t64)
        p = tl.where(
            (half % 3 == 1) & (half < 3 * S1),
            p1,
            tl.where((half % 3 == 2) & (half < 3 * S2), p2, p0),
        )
        row = cos_sin_ptr + p.to(tl.int64) * cs_stride
        cos = tl.load(row + half)
        sin = tl.load(row + 32 + half)
    else:
        p0 = tl.load(pos_ptr + t64).to(tl.int64)
        row = cos_sin_ptr + p0 * cs_stride
        cos = tl.load(row + half)
        sin = tl.load(row + 32 + half)
    return cos, sin


@triton.jit
def _mla_mrope_kv_append_kernel(
    q_ptr,
    q_stride_t,
    q_stride_h,
    q_out_ptr,
    qo_stride_t,
    qo_stride_h,
    latent_ptr,
    lat_stride_t,
    pos_ptr,
    pos_stride_dim,
    cos_sin_ptr,
    cs_stride,
    kv_ptr,
    kv_stride_page,
    kv_stride_tok,
    bt_ptr,
    bt_stride,
    bt_cols,
    req_ptr,
    kv_pos_ptr,
    kv_scale_ptr,
    q_scale_ptr,
    seq_lens_ptr,
    num_q_heads,
    cyclic_kv_cache_len,
    TPB: tl.constexpr,
    Q_NOPE_DIM: tl.constexpr,
    HAS_Q: tl.constexpr,
    Q_IS_FP8: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    IS_MROPE_3D: tl.constexpr,
    HAS_CYCLIC: tl.constexpr,
    HAS_SEQ_LENS: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    H_PER_PROG: tl.constexpr,
):
    t = tl.program_id(0)
    t64 = t.to(tl.int64)
    part = tl.program_id(1)
    rope_offs = tl.arange(0, 64)

    if part == 0:
        kv_pos = tl.load(kv_pos_ptr + t64)
        req = tl.load(req_ptr + t64)
        valid = (kv_pos >= 0) & (req >= 0)
        if HAS_CYCLIC:
            if HAS_SEQ_LENS:
                seq_len = tl.load(seq_lens_ptr + req.to(tl.int64), mask=valid, other=0)
                valid = valid & (kv_pos >= seq_len - cyclic_kv_cache_len)
            eff_pos = kv_pos % cyclic_kv_cache_len
        else:
            eff_pos = kv_pos
        block_col = eff_pos // TPB
        tok_in_block = eff_pos % TPB
        valid = valid & (block_col >= 0) & (block_col < bt_cols)
        page_id = tl.load(
            bt_ptr + req.to(tl.int64) * bt_stride + block_col.to(tl.int64),
            mask=valid,
            other=-1,
        )
        valid = valid & (page_id >= 0)
        if valid:
            dst_base = (
                kv_ptr
                + page_id.to(tl.int64) * kv_stride_page
                + tok_in_block.to(tl.int64) * kv_stride_tok
            )
            lat_row = latent_ptr + t64 * lat_stride_t
            c_offs = tl.arange(0, 512)
            if KV_IS_FP8:
                kv_scale = tl.load(kv_scale_ptr).to(tl.float32) if HAS_KV_SCALE else 1.0
                c_val = tl.load(lat_row + c_offs).to(tl.float32)
                if HAS_KV_SCALE:
                    c_val = c_val * kv_scale
                c_q = tl.clamp(c_val, -448.0, 448.0).to(tl.float8e4nv)
                tl.store(dst_base + c_offs, c_q)
            else:
                c_val = tl.load(lat_row + c_offs)
                tl.store(dst_base + c_offs, c_val)

            cos, sin = _load_mrope_cos_sin(
                pos_ptr, pos_stride_dim, t64, cos_sin_ptr, cs_stride, IS_MROPE_3D, S1, S2
            )
            k_raw = tl.load(lat_row + 512 + rope_offs).to(tl.float32)
            k0, k1 = tl.split(k_raw.reshape(32, 2))
            ky0 = k0 * cos - k1 * sin
            ky1 = k1 * cos + k0 * sin
            k_rot = tl.interleave(ky0, ky1)
            if KV_IS_FP8:
                if HAS_KV_SCALE:
                    k_rot = k_rot * kv_scale
                k_out = tl.clamp(k_rot, -448.0, 448.0).to(tl.float8e4nv)
            else:
                k_out = k_rot.to(tl.bfloat16)
            tl.store(dst_base + 512 + rope_offs, k_out)
    else:
        if HAS_Q:
            cos, sin = _load_mrope_cos_sin(
                pos_ptr, pos_stride_dim, t64, cos_sin_ptr, cs_stride, IS_MROPE_3D, S1, S2
            )
            h_base = (part - 1) * H_PER_PROG
            if Q_IS_FP8:
                q_scale = tl.load(q_scale_ptr).to(tl.float32) if HAS_Q_SCALE else 1.0
                h = h_base
                if h < num_q_heads:
                    q_row = q_ptr + t64 * q_stride_t + h.to(tl.int64) * q_stride_h
                    qo_row = q_out_ptr + t64 * qo_stride_t + h.to(tl.int64) * qo_stride_h
                    for base in tl.static_range(0, Q_NOPE_DIM, 512):
                        offs = base + tl.arange(0, 512)
                        mask = offs < Q_NOPE_DIM
                        v = tl.load(q_row + offs, mask=mask, other=0.0).to(tl.float32)
                        if HAS_Q_SCALE:
                            v = v * q_scale
                        tl.store(
                            qo_row + offs, tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv), mask=mask
                        )
                    q_raw = tl.load(q_row + Q_NOPE_DIM + rope_offs).to(tl.float32)
                    q0, q1 = tl.split(q_raw.reshape(32, 2))
                    qy0 = q0 * cos - q1 * sin
                    qy1 = q1 * cos + q0 * sin
                    q_rot = tl.interleave(qy0, qy1)
                    if HAS_Q_SCALE:
                        q_rot = q_rot * q_scale
                    tl.store(
                        qo_row + Q_NOPE_DIM + rope_offs,
                        tl.clamp(q_rot, -448.0, 448.0).to(tl.float8e4nv),
                    )
            else:
                for h_off in tl.static_range(H_PER_PROG):
                    h = h_base + h_off
                    if h < num_q_heads:
                        q_pe_ptr = (
                            q_ptr + t64 * q_stride_t + h.to(tl.int64) * q_stride_h + Q_NOPE_DIM
                        )
                        q_raw = tl.load(q_pe_ptr + rope_offs).to(tl.float32)
                        q0, q1 = tl.split(q_raw.reshape(32, 2))
                        qy0 = q0 * cos - q1 * sin
                        qy1 = q1 * cos + q0 * sin
                        tl.store(q_pe_ptr + rope_offs, tl.interleave(qy0, qy1).to(tl.bfloat16))


class MlaMropeKvAppend(OpWrapper):
    """Fused GPT-J 1D/3D interleaved MRoPE on MLA ``q_pe``/``k_pe`` + paged KV cache append.

    Rotates the trailing 64 dims of ``q`` (``q_pe``) and ``latent`` (``k_pe``) in FP32 using
    GPT-J pair rotation ``(2j, 2j+1)`` and interleaved 1D or 3D MRoPE ``[12, 10, 10]`` over
    the caller's FP32 ``cos_sin_cache`` (``[P, 64]``: 32 cos then 32 sin), and writes each
    token's ``[c_kv(512) | rope(k_pe)(64)]`` row into ``kv_cache`` (BF16 or FP8 E4M3,
    ``tokens_per_block=64``) via ``block_table[req_indices[t], eff_pos // 64]``.

    - When ``q_out is None``, ``q[..., -64:]`` is rotated in place in BF16 (``q[..., :-64]``
      untouched), and ``(q, kv_cache)`` is returned.
    - When ``q_out`` is an FP8 E4M3 tensor matching ``q.shape``, ``q`` is read-only and the
      full ``[q_nope | rope(q_pe)]`` row is quantized to FP8 E4M3 into ``q_out`` (saturated at
      ``+-448.0`` with optional ``q_scale_orig_quant``), and ``(q_out, kv_cache)`` is returned.
    - When ``q is None``, only the paged KV append runs and ``(None, kv_cache)`` is returned.
    - ``cyclic_kv_cache_len == 0`` uses linear logical block addressing (full/sparse and V2
      logical SWA tables where evicted entries are ``-1``); ``cyclic_kv_cache_len > 0`` wraps
      ``eff_pos = kv_positions[t] % cyclic_kv_cache_len`` (circular SWA) and, when ``seq_lens``
      is given, skips out-of-window prefix tokens ``kv_positions[t] < seq_lens[r] - cyclic``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, tep8 sparse (H=4), 1D RoPE theta=1e7, BF16 KV, CUDA graph",
            spec=dict(
                tokens=1,
                heads=4,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=128,
                captured=True,
            ),
        ),
        Cell(
            why="dflash verify 6 tokens (1 req x 6), tp4/tep4 sparse (H=8), 1D RoPE theta=1e7, BF16 KV, CUDA graph",
            spec=dict(
                tokens=6,
                heads=8,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=128,
                captured=True,
            ),
        ),
        Cell(
            why=(
                "decode max batch 64 tokens, tp4/tep4 SWA (H=16), circular SWA ring=512, "
                "theta=1e4, BF16 KV, CUDA graph"
            ),
            spec=dict(
                tokens=64,
                heads=16,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SWA_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=512,
                pool_blocks=256,
                captured=True,
            ),
        ),
        Cell(
            why=(
                "dflash verify max batch 384 tokens (64 req x 6), dep4 sparse (H=32), "
                "1D RoPE theta=1e7, BF16 KV, CUDA graph"
            ),
            spec=dict(
                tokens=384,
                heads=32,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=512,
                captured=True,
            ),
        ),
        Cell(
            why=(
                "chunked prefill 512 tokens, dep4 SWA (H=64), 3D MRoPE [12,10,10] theta=1e4, "
                "BF16 KV, non-identity kv_positions"
            ),
            spec=dict(
                tokens=512,
                heads=64,
                q_dim=576,
                mrope_3d=True,
                rope_theta=SWA_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=128,
                cached=37,
                captured=False,
            ),
        ),
        Cell(
            why="max_num_tokens prefill 8192 tokens, tp4/tep4 sparse (H=8), 3D MRoPE [12,10,10] theta=1e7, BF16 KV",
            spec=dict(
                tokens=8192,
                heads=8,
                q_dim=576,
                mrope_3d=True,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=256,
                cached=0,
                captured=False,
            ),
        ),
        Cell(
            why=(
                "kv_fp8 decode 64 tokens, tp4/tep4 sparse (H=8), FP8 E4M3 KV + FP8 q_out "
                "with non-unit scales, CUDA graph"
            ),
            spec=dict(
                tokens=64,
                heads=8,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="fp8",
                quant_q=True,
                kv_scale=0.5,
                q_scale=0.25,
                cyclic_len=0,
                pool_blocks=256,
                captured=True,
            ),
        ),
        Cell(
            why=(
                "kv_fp8 dflash verify 384 tokens, tp4/tep4 SWA (H=16), circular SWA ring=576, "
                "FP8 KV + FP8 q_out unit scale, CUDA graph"
            ),
            spec=dict(
                tokens=384,
                heads=16,
                q_dim=576,
                mrope_3d=False,
                rope_theta=SWA_ROPE_THETA,
                kv_dtype="fp8",
                quant_q=True,
                kv_scale=None,
                q_scale=None,
                cyclic_len=576,
                pool_blocks=512,
                captured=True,
            ),
        ),
        Cell(
            why=(
                "kv_fp8 max_num_tokens prefill 8192 tokens, dep4 SWA (H=64), 3D MRoPE theta=1e4, "
                "circular SWA ring=512 with seq_lens skip, FP8 KV + FP8 q_out"
            ),
            spec=dict(
                tokens=8192,
                heads=64,
                q_dim=576,
                mrope_3d=True,
                rope_theta=SWA_ROPE_THETA,
                kv_dtype="fp8",
                quant_q=True,
                kv_scale=0.75,
                q_scale=1.25,
                cyclic_len=512,
                pool_blocks=256,
                cached=0,
                captured=False,
            ),
        ),
        Cell(
            why="kv_fp8 unabsorbed query (q_dim=256, H=32) + BF16 q (q_out=None) over FP8 KV pool, 3D MRoPE theta=1e7",
            spec=dict(
                tokens=512,
                heads=32,
                q_dim=256,
                mrope_3d=True,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="fp8",
                quant_q=False,
                kv_scale=1.0,
                cyclic_len=0,
                pool_blocks=128,
                cached=128,
                captured=False,
            ),
        ),
        Cell(
            why="KV-only append (q=None) with BAD_PAGE_INDEX (-1) and negative kv_positions skip on strided V2 pool",
            spec=dict(
                tokens=64,
                heads=0,
                q_dim=576,
                mrope_3d=True,
                rope_theta=SPARSE_ROPE_THETA,
                kv_dtype="bf16",
                quant_q=False,
                cyclic_len=0,
                pool_blocks=128,
                strided_pool=True,
                skip_mask=True,
                captured=False,
            ),
        ),
    )

    note = """
    Tier 5 single-launch Triton kernel JIT-compiled for SM_103 (GB300). No autotuner; static
    grid ``(T, 1 + num_q_progs)`` where ``part == 0`` appends ``[c_kv | rope(k_pe)]`` into the
    paged MLA pool and ``part >= 1`` rotates (and optionally quantizes to FP8 E4M3) ``q``.
    ``H_PER_PROG`` is 1 for FP8 ``q_out`` (each program quantizes 576 elements) and 4 for BF16
    in-place ``q_pe`` (each program rotates 4 heads of 64 elements sharing one cos/sin load).

    Numerics (measured on SM_103 across all CELLS, real KVCacheManagerV2 hybrid sparse/SWA
    pools, and direct HF HYV4FlashRotaryEmbedding parity):
    - BF16 ``c_kv`` copy and untouched ``q_nope`` / pool slots / sibling V2 layers: bitwise
      identical to reference.
    - FP32-accumulated GPT-J MRoPE on ``q_pe`` and ``k_pe`` (BF16): measured max element error
      ``1.17 * 2^-8`` (``0.59`` BF16 step, within the ``2.0 * 2^-8 = 1.0`` BF16 step FMA room)
      and relative RMS ``<= 0.1 * 2^-8`` against both FP32 PyTorch reference and HF
      ``apply_rotary_pos_emb``.
    - FP8 E4M3 ``c_kv`` / ``k_pe`` / ``q_out``: within 1 E4M3 ULP (``rtol=2^-3``, ``atol=2^-9``),
      >= 99.9% bit-exact bytes, saturation clamped to ``[-448.0, 448.0]`` (0 NaNs on +-1200.0).
    - Eager latency on GB300 (SM_103): ``26.0-33.8 us`` at decode/verify (``T=1..384``),
      ``30.4 us`` at ``T=8192, H=8`` BF16, ``318.0 us`` at ``T=8192, H=64`` FP8 KV+Q.

    Index arithmetic and hard limits:
    - All pool, query, latent, block-table, and cos/sin offsets are computed in ``int64``, so
      pools exceeding ``2^31`` elements (~58k pages of 64 x 576 elements) never overflow int32.
    - ``position_ids`` index ``cos_sin_cache`` as integers (no FP32 conversion inside the kernel);
      ``build_mrope_cos_sin_cache`` uses FP32 positions up to ``max_position_embeddings = 1048576``
      (``2^20 << 2^24`` exact FP32 integer bound).
    - Tokens with ``kv_positions[t] < 0``, ``req_indices[t] < 0``, ``block_table[r, col] < 0``
      (``BAD_PAGE_INDEX``), or ``kv_positions[t] < seq_lens[r] - cyclic_kv_cache_len`` (when
      ``cyclic_kv_cache_len > 0`` and ``seq_lens`` is passed) skip the KV store without writing
      out of bounds while still rotating ``q``.

    CUDA graphs: captured at T in {1, 6, 64, 384} across BF16 and FP8 KV/Q, 1D and 3D MRoPE,
    full/sparse and circular SWA; replays bitwise match eager execution on rewritten inputs.

    Uncertified:
    - ``tokens_per_block != 64`` (Hy4-Flash uses ``tokens_per_block=64``; kernel parameterizes
      ``TPB`` generically, unmeasured at other page sizes).
    - ``qk_rope_head_dim != 64`` or ``kv_lora_rank != 512`` (fixed to Hy4-Flash MLA 512+64).
    - ``fp16`` activations or ``nvfp4`` / ``fp8_ds_mla`` KV pools.
    - Architectures other than ``SM_103``.
    - ``T > 8192`` (envelope ``max_num_tokens = 8192``).
    """

    def __call__(
        self,
        q: Optional[torch.Tensor],
        latent: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        req_indices: torch.Tensor,
        kv_positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
        kv_scale_orig_quant: Optional[torch.Tensor] = None,
        q_scale_orig_quant: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        cyclic_kv_cache_len: int = 0,
        mrope_section: tuple[int, int, int] = MROPE_SECTION,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        num_tokens = latent.shape[0]
        if num_tokens == 0:
            return (q_out if q_out is not None else q), kv_cache

        kv_3d = _kv_cache_3d_view(kv_cache)
        tpb = kv_3d.shape[1]
        has_q = q is not None
        q_is_fp8 = q_out is not None
        num_q_heads = q.shape[1] if has_q else 0
        q_nope_dim = (q.shape[2] - QK_ROPE_HEAD_DIM) if has_q else 0
        h_per_prog = 1 if q_is_fp8 else 4
        num_q_progs = triton.cdiv(num_q_heads, h_per_prog) if has_q else 0

        is_mrope_3d = position_ids.ndim == 2
        pos_stride_dim = position_ids.stride(0) if is_mrope_3d else 0
        kv_is_fp8 = kv_3d.dtype == torch.float8_e4m3fn
        has_kv_scale = kv_is_fp8 and (kv_scale_orig_quant is not None)
        has_q_scale = q_is_fp8 and (q_scale_orig_quant is not None)
        has_cyclic = cyclic_kv_cache_len > 0
        has_seq_lens = has_cyclic and (seq_lens is not None)

        _mla_mrope_kv_append_kernel[(num_tokens, 1 + num_q_progs)](
            q if has_q else latent,
            q.stride(0) if has_q else 0,
            q.stride(1) if has_q else 0,
            q_out if q_is_fp8 else latent,
            q_out.stride(0) if q_is_fp8 else 0,
            q_out.stride(1) if q_is_fp8 else 0,
            latent,
            latent.stride(0),
            position_ids,
            pos_stride_dim,
            cos_sin_cache,
            cos_sin_cache.stride(0),
            kv_3d,
            kv_3d.stride(0),
            kv_3d.stride(1),
            block_table,
            block_table.stride(0),
            block_table.shape[1],
            req_indices,
            kv_positions,
            kv_scale_orig_quant if has_kv_scale else cos_sin_cache,
            q_scale_orig_quant if has_q_scale else cos_sin_cache,
            seq_lens if has_seq_lens else kv_positions,
            num_q_heads,
            cyclic_kv_cache_len,
            TPB=tpb,
            Q_NOPE_DIM=q_nope_dim,
            HAS_Q=has_q,
            Q_IS_FP8=q_is_fp8,
            KV_IS_FP8=kv_is_fp8,
            HAS_KV_SCALE=has_kv_scale,
            HAS_Q_SCALE=has_q_scale,
            IS_MROPE_3D=is_mrope_3d,
            HAS_CYCLIC=has_cyclic,
            HAS_SEQ_LENS=has_seq_lens,
            S1=mrope_section[1],
            S2=mrope_section[2],
            H_PER_PROG=h_per_prog,
            num_warps=4,
        )
        return (q_out if q_is_fp8 else q), kv_cache

    def reference(
        self,
        q: Optional[torch.Tensor],
        latent: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        req_indices: torch.Tensor,
        kv_positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
        kv_scale_orig_quant: Optional[torch.Tensor] = None,
        q_scale_orig_quant: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        cyclic_kv_cache_len: int = 0,
        mrope_section: tuple[int, int, int] = MROPE_SECTION,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Plain PyTorch FP32 reference returning new ``(q_res, kv_res)`` without mutating inputs.

        ``q_out`` is only inspected for its presence (not read/mutated); when ``q_out`` is not
        None, ``q_res`` is returned in ``torch.float8_e4m3fn``.
        """
        num_tokens = latent.shape[0]
        kv_res = kv_cache.clone()
        if num_tokens == 0:
            if q is None:
                return None, kv_res
            if q_out is not None:
                return torch.empty_like(q_out), kv_res
            return q.clone(), kv_res

        device = latent.device
        half = QK_ROPE_HEAD_DIM // 2
        if position_ids.ndim == 2:
            j = torch.arange(half, device=device)
            coord = torch.zeros(half, dtype=torch.long, device=device)
            coord[(j % 3 == 1) & (j < 3 * mrope_section[1])] = 1
            coord[(j % 3 == 2) & (j < 3 * mrope_section[2])] = 2
            p = position_ids.long()[coord, :].t()  # [T, 32]
            cos = cos_sin_cache[p, j].float()
            sin = cos_sin_cache[p, half + j].float()
        else:
            p = position_ids.long()
            cos = cos_sin_cache[p, :half].float()
            sin = cos_sin_cache[p, half:].float()

        def rotate_gptj(pe: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            x = pe.float()
            x0 = x[..., 0::2]
            x1 = x[..., 1::2]
            y0 = x0 * c - x1 * s
            y1 = x1 * c + x0 * s
            return torch.stack((y0, y1), dim=-1).reshape_as(x)

        q_res: Optional[torch.Tensor]
        if q is None:
            q_res = None
        else:
            q_nope_dim = q.shape[-1] - QK_ROPE_HEAD_DIM
            q_pe_rot = rotate_gptj(q[..., q_nope_dim:], cos[:, None, :], sin[:, None, :])
            if q_out is not None:
                q_scale = (
                    1.0 if q_scale_orig_quant is None else q_scale_orig_quant.float().reshape(-1)[0]
                )
                q_fp32 = (
                    torch.cat([q[..., :q_nope_dim].float(), q_pe_rot], dim=-1)
                    if q_nope_dim > 0
                    else q_pe_rot
                )
                q_res = (
                    (q_fp32 * q_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                )
            else:
                q_res = q.clone()
                q_res[..., q_nope_dim:] = q_pe_rot.to(torch.bfloat16)

        kv_3d = _kv_cache_3d_view(kv_res)
        tpb = kv_3d.shape[1]
        c_kv = latent[:, :KV_LORA_RANK]
        k_pe_rot = rotate_gptj(latent[:, KV_LORA_RANK:], cos, sin)
        if kv_3d.dtype == torch.float8_e4m3fn:
            kv_scale = (
                1.0 if kv_scale_orig_quant is None else kv_scale_orig_quant.float().reshape(-1)[0]
            )
            kv_fp32 = torch.cat([c_kv.float(), k_pe_rot], dim=-1) * kv_scale
            kv_rows = kv_fp32.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        else:
            kv_rows = torch.cat([c_kv, k_pe_rot.to(torch.bfloat16)], dim=-1)

        kv_pos = kv_positions.long()
        req = req_indices.long()
        num_reqs, bt_cols = block_table.shape
        valid = (kv_pos >= 0) & (req >= 0) & (req < num_reqs)
        if cyclic_kv_cache_len > 0:
            if seq_lens is not None:
                sl = seq_lens.long()[req.clamp(min=0, max=seq_lens.shape[0] - 1)]
                valid = valid & (kv_pos >= sl - cyclic_kv_cache_len)
            eff_pos = kv_pos % cyclic_kv_cache_len
        else:
            eff_pos = kv_pos
        block_col = eff_pos // tpb
        tok_in_block = eff_pos % tpb
        valid = valid & (block_col >= 0) & (block_col < bt_cols)
        if num_reqs > 0 and bt_cols > 0:
            safe_req = req.clamp(min=0, max=num_reqs - 1)
            safe_col = block_col.clamp(min=0, max=bt_cols - 1)
            page_id = block_table[safe_req, safe_col].long()
            valid = valid & (page_id >= 0)
            if bool(valid.any()):
                v_pages = page_id[valid]
                v_toks = tok_in_block[valid]
                v_rows = kv_rows[valid]
                if kv_3d.dtype == torch.float8_e4m3fn:
                    kv_3d.view(torch.uint8)[v_pages, v_toks] = v_rows.view(torch.uint8)
                else:
                    kv_3d[v_pages, v_toks] = v_rows
        return q_res, kv_res

    def is_valid(
        self,
        q: Optional[torch.Tensor],
        latent: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        req_indices: torch.Tensor,
        kv_positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
        kv_scale_orig_quant: Optional[torch.Tensor] = None,
        q_scale_orig_quant: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        cyclic_kv_cache_len: int = 0,
        mrope_section: tuple[int, int, int] = MROPE_SECTION,
    ) -> None:
        assert latent.ndim == 2 and latent.shape[1] == MLA_LATENT_DIM, (
            f"latent must be [T, {MLA_LATENT_DIM}], got {tuple(latent.shape)}"
        )
        assert latent.dtype == torch.bfloat16 and latent.stride(1) == 1, (
            f"latent must be bfloat16 with unit last stride, got {latent.dtype}, stride {latent.stride()}"
        )
        num_tokens = latent.shape[0]

        kv_3d = _kv_cache_3d_view(kv_cache)
        assert kv_3d.dtype in (torch.bfloat16, torch.float8_e4m3fn), (
            f"kv_cache must be bfloat16 or float8_e4m3fn, got {kv_3d.dtype}"
        )
        assert kv_3d.shape[2] == MLA_LATENT_DIM and kv_3d.stride(2) == 1, (
            f"kv_cache trailing dim must be contiguous {MLA_LATENT_DIM}, "
            f"got shape {tuple(kv_3d.shape)} stride {kv_3d.stride()}"
        )
        assert kv_3d.shape[1] > 0, f"tokens_per_block must be positive, got {kv_3d.shape[1]}"

        if q is not None:
            assert q.ndim == 3 and q.shape[0] == num_tokens and q.shape[2] >= QK_ROPE_HEAD_DIM, (
                f"q must be [{num_tokens}, H, >= {QK_ROPE_HEAD_DIM}], got {tuple(q.shape)}"
            )
            assert q.dtype == torch.bfloat16 and q.stride(2) == 1, (
                f"q must be bfloat16 with unit last stride, got {q.dtype}, stride {q.stride()}"
            )
        if q_out is not None:
            assert q is not None, "q_out requires q to be provided"
            assert q_out.dtype == torch.float8_e4m3fn, (
                f"q_out must be float8_e4m3fn, got {q_out.dtype}"
            )
            assert q_out.shape == q.shape and q_out.stride(2) == 1, (
                f"q_out must match q.shape {tuple(q.shape)} with unit last stride, "
                f"got {tuple(q_out.shape)} stride {q_out.stride()}"
            )

        if kv_scale_orig_quant is not None:
            assert kv_3d.dtype == torch.float8_e4m3fn, (
                "kv_scale_orig_quant is only applied for float8_e4m3fn kv_cache"
            )
            assert (
                kv_scale_orig_quant.dtype == torch.float32 and kv_scale_orig_quant.numel() >= 1
            ), "kv_scale_orig_quant must be a non-empty float32 tensor"
        if q_scale_orig_quant is not None:
            assert q_out is not None, (
                "q_scale_orig_quant is only applied when q_out (FP8 query quantization) is provided"
            )
            assert q_scale_orig_quant.dtype == torch.float32 and q_scale_orig_quant.numel() >= 1, (
                "q_scale_orig_quant must be a non-empty float32 tensor"
            )

        assert (
            cos_sin_cache.ndim == 2
            and cos_sin_cache.shape[1] == QK_ROPE_HEAD_DIM
            and cos_sin_cache.dtype == torch.float32
            and cos_sin_cache.stride(1) == 1
        ), (
            f"cos_sin_cache must be float32 [P, {QK_ROPE_HEAD_DIM}] with unit last stride, "
            f"got {cos_sin_cache.dtype} {tuple(cos_sin_cache.shape)} stride {cos_sin_cache.stride()}"
        )

        assert len(mrope_section) == 3 and all(s >= 0 for s in mrope_section), (
            f"mrope_section must be 3 non-negative ints, got {mrope_section}"
        )
        assert sum(mrope_section) == QK_ROPE_HEAD_DIM // 2, (
            f"mrope_section must sum to {QK_ROPE_HEAD_DIM // 2}, got {mrope_section}"
        )
        assert 3 * mrope_section[1] <= QK_ROPE_HEAD_DIM // 2 and (
            3 * mrope_section[2] <= QK_ROPE_HEAD_DIM // 2
        ), f"interleaved H/W mrope_section exceeds 32 rotary pairs: {mrope_section}"

        assert position_ids.dtype in (torch.int32, torch.int64), (
            f"position_ids must be int32 or int64, got {position_ids.dtype}"
        )
        assert position_ids.shape in ((num_tokens,), (3, num_tokens)), (
            f"position_ids must be [{num_tokens}] or [3, {num_tokens}], got {tuple(position_ids.shape)}"
        )
        assert position_ids.stride(-1) == 1, "position_ids token dim must have unit stride"
        if num_tokens > 0 and not torch.cuda.is_current_stream_capturing():
            assert int(position_ids.min()) >= 0, "position_ids contains negative position"
            assert int(position_ids.max()) < cos_sin_cache.shape[0], (
                f"position_ids exceeds cos_sin_cache length {cos_sin_cache.shape[0]}"
            )

        assert (
            block_table.ndim == 2
            and block_table.dtype == torch.int32
            and block_table.stride(1) == 1
        ), (
            f"block_table must be int32 [num_seqs, max_blocks] with unit last stride, "
            f"got {block_table.dtype} {tuple(block_table.shape)} stride {block_table.stride()}"
        )
        assert (
            req_indices.shape == (num_tokens,)
            and req_indices.dtype == torch.int32
            and req_indices.stride(0) == 1
        ), (
            f"req_indices must be contiguous int32 [{num_tokens}], got {req_indices.dtype} {tuple(req_indices.shape)}"
        )
        assert (
            kv_positions.shape == (num_tokens,)
            and kv_positions.dtype == torch.int32
            and kv_positions.stride(0) == 1
        ), (
            f"kv_positions must be contiguous int32 [{num_tokens}], "
            f"got {kv_positions.dtype} {tuple(kv_positions.shape)}"
        )
        assert cyclic_kv_cache_len >= 0, (
            f"cyclic_kv_cache_len must be >= 0, got {cyclic_kv_cache_len}"
        )
        if cyclic_kv_cache_len > 0:
            needed_blocks = math.ceil(cyclic_kv_cache_len / kv_3d.shape[1])
            assert block_table.shape[1] >= needed_blocks, (
                f"circular SWA len {cyclic_kv_cache_len} needs >= {needed_blocks} block_table cols, "
                f"got {block_table.shape[1]}"
            )
        if seq_lens is not None:
            assert seq_lens.ndim == 1 and seq_lens.dtype == torch.int32, (
                f"seq_lens must be 1D int32, got {seq_lens.dtype} {tuple(seq_lens.shape)}"
            )
            assert seq_lens.shape[0] >= block_table.shape[0], (
                f"seq_lens length {seq_lens.shape[0]} < block_table rows {block_table.shape[0]}"
            )


mla_mrope_kv_append = MlaMropeKvAppend()

__all__ = [
    "FP8_E4M3_MAX",
    "KV_LORA_RANK",
    "MLA_LATENT_DIM",
    "MROPE_SECTION",
    "QK_ROPE_HEAD_DIM",
    "SPARSE_ROPE_THETA",
    "SWA_ROPE_THETA",
    "TOKENS_PER_BLOCK",
    "MlaMropeKvAppend",
    "build_mrope_cos_sin_cache",
    "mla_mrope_kv_append",
]
