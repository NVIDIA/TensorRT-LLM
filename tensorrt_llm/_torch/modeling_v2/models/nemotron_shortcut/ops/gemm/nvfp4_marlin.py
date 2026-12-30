# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Marlin W4A16 NVFP4 dense projection and routed-expert ops for Hopper (SM90).

Both ops multiply BF16 activations by NVFP4 weights in the Marlin layout. The weights
stay 4-bit in HBM. The kernels decode them in registers, multiply on BF16 tensor cores
and accumulate in FP32. The kernels are TensorRT-LLM ops:

* ``torch.ops.trtllm.marlin_nvfp4_gemm`` for a dense projection;
* ``torch.ops.trtllm.marlin_nvfp4_moe_gemm`` for the up and down projections of the
  routed experts. Two Triton kernels of this module group the token-slot pairs by expert
  in the format of ``torch.ops.trtllm.moe_align_block_size``, with the pairs of each
  expert in ascending order.

For steps with few tokens, the expert op runs the CuTe DSL kernels of
``kernels/nvfp4_marlin_sm90/tc_moe.py`` instead. They read the same Marlin banks and also
multiply on BF16 tensor cores. With a WGMMA config, steps with many tokens run the CuTe DSL
kernels of ``kernels/nvfp4_marlin_sm90/wgmma_moe.py``, which read the same banks and
multiply with ``wgmma``.

At load, ``torch.ops.trtllm.gptq_marlin_repack`` and the scale helpers of
``tensorrt_llm.quantization.utils.marlin_utils`` convert linear NVFP4 checkpoint weights
into the Marlin layout.

The result is not bit-identical to the linear W4A16 path of ``nvfp4_w4a16``:

* The E4M3 block scales become S0E5M3 bytes. The Marlin kernels decode a block whose E4M3
  scale is subnormal (below 2^-6) to zero; the TC and WGMMA expert kernels decode it
  exactly.
* ``weight_scale_2`` is rounded to BF16 and multiplied by 2^119, which cancels the
  exponent bias of the in-register E2M1 decode. The kernel rounds each FP32 sum to BF16
  and then multiplies it by this global scale in BF16.

So each ``reference`` decodes the Marlin operands that the kernel reads, not the linear
checkpoint values.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.quantization.utils import marlin_utils

from ...moe import grouped_experts_reference, soft_clamped_relu2
from ..spans import one_device, plain_bits, spans_apart
from .nvfp4_w4a16 import _E2M1_TABLE

_MARLIN_OPS = (
    "marlin_nvfp4_gemm",
    "marlin_nvfp4_moe_gemm",
    "gptq_marlin_repack",
)
#: Tile multiples of the Marlin NVFP4 kernels along N and K.
_N_ALIGN = 128
_K_ALIGN = 64
#: The E4M3 byte of 2^-6, the smallest normal E4M3 value.
_K_PAD_SCALE_BYTE = 0x08
_E4M3_MIN_NORMAL = 2.0**-6
#: The factor that `marlin_utils.nvfp4_marlin_process_global_scale` applies to a BF16 scale.
_GLOBAL_SCALE_BIAS = 2.0**119
#: Bytes of the vector loads of the Marlin GEMMs and of the ``cp.async`` copies of the WGMMA
#: expert kernels. The pointers that they read in this way must be aligned to it.
_VEC_BYTES = 16

#: One CTA of the Marlin routing kernels reads and sorts 2^10 token-slot pairs; the sort key
#: keeps the index of a pair among them in its low 10 bits.
_ROUTE_BLOCK_BITS = 10
_ROUTE_BLOCK = 1 << _ROUTE_BLOCK_BITS
#: Entries of the per-CTA expert counts that the align kernel reads in one step.
_ALIGN_TILE = 4096
#: The fewest histogram bins of the routing kernels: the histogram of Triton divides its
#: bins among the 32 lanes of a warp.
_MIN_ROUTE_BINS = 32
#: The most local experts of the Marlin MoE path. The routing kernels count the pairs of the
#: local experts and one sentinel expert in at most 1024 histogram bins. The limit is the
#: one of `moe_align_block_size`, whose CUDA kernel rounds this count up to a multiple of 32
#: and requires a result below 1024 (`moeAlignKernels.cu`).
_MOE_MAX_LOCAL_EXPERTS = 991

#: BF16 elements per thread step and threads per CTA of the activation kernel.
_ACT_VEC = 8
_ACT_THREADS = 256
#: Compiled activation launchers, keyed by (device index, columns).
_ACT_COMPILED: dict[tuple[int, int], Any] = {}
#: From this h / clamp up, the activation computes tanh through exp, which then loses at
#: most 3 bits of FP32 precision. Below it, the clamped value in BF16 is h.
_ACT_TANH_MIN = 1.0 / 16

#: Lock entries of the Marlin MoE GEMMs per SM: one for each CTA, at most 4 CTAs per SM.
_MOE_LOCKS_PER_SM = 4

#: Steps with at most this many tokens take the TC expert kernels. With few tokens, one CTA
#: sorts the token-slot pairs into groups by expert, and the TC kernels read the weights
#: once for each group. This avoids the block alignment and the row padding of the Marlin
#: MoE GEMMs.
_TC_MAX_TOKENS = 64
#: The most token-slot pairs of a TC step. The grouping kernel sorts all pairs in one CTA
#: and keeps the pair index in 10 bits of its sort key.
_TC_MAX_SLOTS = 1024
#: The TC kernels tile the N of each GEMM (inter for FC1, latent for FC2) in 64 columns.
_TC_ALIGN = 64
#: Token-slot pairs in one TC group, all of one expert.
_TC_GROUP_PAIRS = 8
#: Smallest pair block of the TC grouping kernel.
_TC_MIN_SORT_BLOCK = 16

#: Steps with at least this many tokens take the WGMMA expert kernels when the op gets a
#: WGMMA config. Single-GPU timings against the Marlin MoE GEMMs: from 64 to 160 tokens the
#: WGMMA kernels are 2-4% slower, from 192 to 512 within 2%, and from 1024 tokens on they are
#: faster, about 2x at 4096.
_WGMMA_MIN_TOKENS = 256
#: The pairs per routing block that the WGMMA kernels are compiled for.
_WGMMA_BLOCK_MS = (16, 32, 48, 64, 96, 128)
#: The pairs per routing block of a WGMMA step, by the mean pairs per expert slot: the first
#: entry whose limit the mean does not exceed, else 128. From 136 to 185 pairs per slot, an
#: expert fills two blocks either way, and blocks of 96 pad fewer rows.
_WGMMA_BLOCK_LIMITS = ((13, 16), (25, 32), (45, 48), (56, 64), (92, 96), (135, 128), (185, 96))


def has_marlin_nvfp4() -> bool:
    """Return whether this build registers the Marlin NVFP4 GEMM, MoE and repack ops."""
    return all(hasattr(torch.ops.trtllm, name) for name in _MARLIN_OPS)


def _aligned_activation(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` row-major at a 16-byte aligned address: ``x`` itself, or a copy.

    A contiguous view can start 2 bytes into its allocation, and ``contiguous`` keeps such a
    view. The kernels read the activation in vectors of up to 16 bytes from its pointer.
    """
    x = x.contiguous()
    return x.clone() if x.data_ptr() % _VEC_BYTES else x


def _marlin_weight_words(weight: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
    """Repack uint8 ``[N, K/2]`` E2M1 bytes into the int32 Marlin words ``[K/16, 2N]`` on CUDA.

    This is the only step of the repack that needs CUDA; the scale steps are plain torch.
    """
    return torch.ops.trtllm.gptq_marlin_repack(
        b_q_weight=weight.contiguous().view(torch.int32).T.contiguous(),
        perm=torch.empty(0, dtype=torch.int32, device=weight.device),
        size_k=size_k,
        size_n=size_n,
        num_bits=4,
        is_a_8bit=False,
    )


def _repack(
    weight: torch.Tensor,
    scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    size_n: int,
    size_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack uint8 ``[N, K/2]`` weights and uint8 ``[N, K/16]`` E4M3 scales as given."""
    marlin_weight = _marlin_weight_words(weight, size_n, size_k)
    # E4M3 values are exact in FP16. nvfp4_marlin_process_scales also converts to FP16.
    scale_kn = scale.view(torch.float8_e4m3fn).to(torch.half).T.contiguous()
    marlin_scale = marlin_utils.nvfp4_marlin_process_scales(
        marlin_utils.marlin_permute_scales(scale_kn, size_k, size_n, group_size=16)
    )
    global_scale = marlin_utils.nvfp4_marlin_process_global_scale(
        weight_scale_2.reshape(1).to(torch.bfloat16)
    )
    return marlin_weight, marlin_scale, global_scale


def repack_marlin_linear(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    size_n_pad: int,
    size_k_pad: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack one linear NVFP4 projection into the dense Marlin layout.

    Args:
        weight: uint8 ``[N, K/2]`` packed E2M1, element ``2i`` in the low nibble of byte ``i``.
        weight_scale: ``[N, K/16]`` E4M3 block scales, as uint8 or float8_e4m3fn.
        weight_scale_2: float32 global scale with one element.
        size_n_pad: N padded to a multiple of 128.
        size_k_pad: K padded to a multiple of 64.

    Returns:
        int32 ``[K_pad/16, 2*N_pad]`` weight words, float8_e4m3fn ``[K_pad/16, N_pad]``
        S0E5M3 scale bytes and the BF16 ``[1]`` global scale.
    """
    size_n, size_k = weight.shape[0], weight.shape[1] * 2
    if size_n_pad < size_n or size_k_pad < size_k or size_n_pad % _N_ALIGN or size_k_pad % _K_ALIGN:
        raise ValueError(
            f"Marlin padding ({size_n_pad}, {size_k_pad}) does not cover ({size_n}, {size_k}) "
            f"in multiples of ({_N_ALIGN}, {_K_ALIGN})"
        )
    scale = weight_scale.view(torch.uint8)
    if (size_n_pad, size_k_pad) != (size_n, size_k):
        weight = F.pad(weight, (0, (size_k_pad - size_k) // 2, 0, size_n_pad - size_n))
        # The padded K blocks of the real rows take the smallest normal E4M3 scale, not
        # zero: the S0E5M3 decode of Marlin needs a nonzero scale there. Their weights
        # are zero, so they add nothing. The padded rows are sliced off the output.
        scale = F.pad(scale, (0, (size_k_pad - size_k) // 16), value=_K_PAD_SCALE_BYTE)
        scale = F.pad(scale, (0, 0, 0, size_n_pad - size_n), value=0)
    return _repack(weight, scale, weight_scale_2, size_n_pad, size_k_pad)


def repack_marlin_expert_slice(
    weight: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack one linear NVFP4 expert into the Marlin MoE layout, without padding.

    Args:
        weight: uint8 ``[N, K/2]`` packed E2M1; N must be a multiple of 128 and K of 64.
        weight_scale: ``[N, K/16]`` E4M3 block scales, as uint8 or float8_e4m3fn.
        weight_scale_2: float32 global scale with one element.

    Returns:
        int64 ``[K/16, N]`` weight words, int32 ``[K/16, N/4]`` S0E5M3 scale bytes and the
        BF16 scalar global scale.
    """
    size_n, size_k = weight.shape[0], weight.shape[1] * 2
    if size_n % _N_ALIGN or size_k % _K_ALIGN:
        raise ValueError(
            f"Marlin MoE needs N % {_N_ALIGN} == 0 and K % {_K_ALIGN} == 0, "
            f"got N={size_n}, K={size_k}"
        )
    marlin_weight, marlin_scale, global_scale = _repack(
        weight, weight_scale.view(torch.uint8), weight_scale_2, size_n, size_k
    )
    return marlin_weight.view(torch.int64), marlin_scale.view(torch.int32), global_scale[0]


def _dequant_marlin_nvfp4_2d(
    weight: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    size_n: int,
    size_k: int,
    *,
    flush_subnormal: bool = True,
) -> torch.Tensor:
    """Decode one Marlin NVFP4 matrix to FP32 ``[size_n, size_k]`` in plain torch.

    ``weight`` holds the int32 words ``[size_k/16, 2*size_n]`` (or the same bytes as int64),
    ``scale`` the S0E5M3 bytes ``[size_k/16, size_n]`` (or the same bytes as int32), and
    ``global_scale`` the BF16 output of ``nvfp4_marlin_process_global_scale``. With
    ``flush_subnormal``, a block with a subnormal E4M3 scale decodes to zero, as in the
    Marlin kernels; without it, the block decodes exactly, as in the TC expert kernels. All
    arithmetic is exact.
    """
    device = weight.device
    k_tiles, n_tiles = size_k // 16, size_n // 64
    words = weight.contiguous().view(torch.int32).view(k_tiles, n_tiles, 32, 4).to(torch.int64)
    # A word holds eight nibbles in the order [0, 2, 4, 6, 1, 3, 5, 7].
    nibbles = torch.stack([(words >> (4 * i)) & 0xF for i in range(8)], dim=-1)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
    values = lut[nibbles[..., [0, 4, 1, 5, 2, 6, 3, 7]]]  # [k_tiles, n_tiles, 32, 4, 8]

    # Place each lane's values at its m16n8k16 B-fragment coordinates in a 16 x 64 tile.
    lane = torch.arange(32, device=device)
    k_rel = ((lane % 4) * 2)[:, None] + torch.tensor([0, 1, 8, 9], device=device)  # [32, 4]
    n_rel = torch.arange(4, device=device)[None, :] * 16 + (lane // 4)[:, None]  # [32, 4]
    k_idx = torch.arange(k_tiles, device=device)[:, None, None, None, None] * 16
    k_idx = (k_idx + k_rel[None, None, :, None, :]).expand(k_tiles, n_tiles, 32, 4, 4)
    n_idx = torch.arange(n_tiles, device=device)[None, :, None, None, None] * 64
    n_idx = (n_idx + n_rel[None, None, :, :, None]).expand(k_tiles, n_tiles, 32, 4, 4)
    w_kn = torch.empty((size_k, size_n), dtype=torch.float32, device=device)
    w_kn[k_idx, n_idx] = values[..., :4]
    w_kn[k_idx, n_idx + 8] = values[..., 4:]

    # Invert nvfp4_marlin_process_scales (bits 14..7 of the FP16 value of sf * 2^7, with
    # pairs swapped) and then marlin_permute_scales, giving [size_k/16, size_n].
    raw = scale.contiguous().view(torch.uint8)
    sf = (raw.to(torch.int32) << 7).to(torch.int16).view(torch.half).float() / 2**7
    sf = sf.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(raw.shape)
    perm, perm_single = marlin_utils.get_scale_perms()
    perm = perm if size_k > 16 else perm_single
    inverse = torch.argsort(torch.tensor(perm, device=device))
    sf = sf.reshape(-1, len(perm))[:, inverse].reshape(size_k // 16, size_n)
    if flush_subnormal:
        sf = torch.where(sf < _E4M3_MIN_NORMAL, 0.0, sf)

    gs = global_scale.float().reshape(()) / _GLOBAL_SCALE_BIAS
    return (w_kn * sf.repeat_interleave(16, dim=0) * gs).T.contiguous()


class Nvfp4MarlinGemm(OpWrapper):
    """``bf16(x @ dequant(W).T)`` for BF16 ``x`` ``[M, size_k]`` and a dense Marlin NVFP4 weight."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="two rows; N=192 pads to 256 and each output row keeps only its 192 columns",
            spec=dict(rows=2, n=192, k=128),
        ),
        Cell(
            why="prefill rows past one 128-row tile with N and K already aligned",
            spec=dict(rows=129, n=256, k=256),
        ),
        Cell(
            why="K=80 pads to 128: zero activation columns meet the 0x08-scaled zero weights",
            spec=dict(rows=4, n=128, k=80),
        ),
    )

    note = """
    Preconditions: `x` BF16 `[M, size_k]`, size_k a multiple of 16. `weight` int32
    `[size_k_pad/16, 2*size_n_pad]`, `scale` float8_e4m3fn `[size_k_pad/16, size_n_pad]`
    (S0E5M3 bytes) and `global_scale` BF16 `[1]` from `repack_marlin_linear`; size_n_pad a
    multiple of 128 at or above size_n, size_k_pad a multiple of 64 at or above size_k. The
    kernel reads `weight` and `scale` in 16-byte vectors, so both are 16-byte aligned.

    Numerics: blocks with a subnormal E4M3 scale decode to zero. The kernel accumulates in
    FP32 without split-K FP32 reduction, rounds the sum to BF16 and multiplies it by the
    BF16 global scale. `reference` decodes the same operands exactly and rounds once.

    Hard limits
      x        the kernel reads a row-major, 16-byte aligned `x`; the op copies one that is
               not. K padding copies `x` into a zero-padded `[M, size_k_pad]` buffer
      output   row-contiguous `[M, size_n]`, because a collective can read it as raw
               memory; with N padding the op copies the first size_n columns of an
               `[M, size_n_pad]` buffer
      scale_2  the checkpoint weight_scale_2 times 2^119 must stay finite in BF16
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, size_n))
        if size_k_pad == size_k:
            xp = _aligned_activation(x)
        else:
            xp = F.pad(x, (0, size_k_pad - size_k))
        out = torch.ops.trtllm.marlin_nvfp4_gemm(
            xp,
            weight,
            scale_a=None,
            scale_b=scale,
            alpha=None,
            weight_global_scale=global_scale,
            bias=None,
            out_dtype=x.dtype,
            size_n=size_n_pad,
            size_k=size_k_pad,
        )
        return out if size_n_pad == size_n else out[:, :size_n].contiguous()

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
    ) -> torch.Tensor:
        """Decode the padded Marlin weight exactly, multiply in true FP32, round once."""
        if x.shape[0] == 0:
            return x.new_empty((0, size_n))
        w = _dequant_marlin_nvfp4_2d(weight, scale, global_scale, size_n_pad, size_k_pad)
        with true_fp32_matmul():
            return (x.float() @ w[:size_n, :size_k].T).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
    ) -> None:
        # The kernel reads the weight, scale and global scale through raw pointers at the
        # padded sizes it is given; it checks neither shapes, strides nor dtypes of them.
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert x.shape[1] == size_k and size_k % 16 == 0
        assert size_n_pad >= size_n and size_n_pad % _N_ALIGN == 0
        assert size_k_pad >= size_k and size_k_pad % _K_ALIGN == 0
        assert weight.dtype == torch.int32 and weight.is_contiguous()
        assert weight.shape == (size_k_pad // 16, size_n_pad * 2)
        assert scale.dtype == torch.float8_e4m3fn and scale.is_contiguous()
        assert scale.shape == (size_k_pad // 16, size_n_pad)
        assert global_scale.dtype == torch.bfloat16 and global_scale.numel() == 1
        # The kernel reads the weight and scale words in 16-byte vectors from their pointers.
        # The op copies an activation that is not aligned.
        assert weight.data_ptr() % _VEC_BYTES == 0 and scale.data_ptr() % _VEC_BYTES == 0, (
            "the Marlin kernel reads 16-byte aligned weight and scale words"
        )
        assert plain_bits(x, weight, scale, global_scale), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        assert one_device(x, weight, scale, global_scale), (
            "the kernel reads every tensor on one device"
        )


def _moe_block_size(num_tokens: int) -> int:
    """Rows per expert block of the Marlin MoE GEMM for a step with ``num_tokens`` tokens.

    With few tokens per expert, a small block pads fewer rows. With many, a large block
    applies each decoded weight tile to more rows.
    """
    if num_tokens <= 160:
        return 8
    if num_tokens <= 640:
        return 16
    if num_tokens <= 1536:
        return 32
    if num_tokens < 4096:
        return 48
    return 64


@triton.jit(
    do_not_specialize=[
        "num_pairs",
        "first_local",
        "num_local",
        "sorted_len",
        "num_blocks",
        "fill_span",
    ],
    do_not_specialize_on_alignment=[
        "ids_ptr",
        "scores_ptr",
        "local_ids_ptr",
        "local_scores_ptr",
        "counts_ptr",
        "sorted_ids_ptr",
        "block_experts_ptr",
    ],
)
def _marlin_route_count_kernel(
    ids_ptr,
    scores_ptr,
    local_ids_ptr,
    local_scores_ptr,
    counts_ptr,
    sorted_ids_ptr,
    block_experts_ptr,
    num_pairs,
    first_local,
    num_local,
    sorted_len,
    num_blocks,
    fill_span,
    BLOCK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    """Route one block of pairs, count its pairs of each expert and fill the outputs.

    A remote pair takes the sentinel expert ``num_local`` with score 0. Row ``program_id``
    of ``counts`` holds the pairs of each expert in this block of pairs. The program also
    sets its ``fill_span`` entries of ``sorted_ids`` to the padding value ``num_pairs`` and
    of ``block_experts`` to 0; `_marlin_align_kernel` then writes the pairs and the experts
    of the used blocks over them.
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    idx = pid * BLOCK + offs
    mask = idx < num_pairs
    expert = tl.load(ids_ptr + idx, mask=mask, other=0) - first_local
    score = tl.load(scores_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    local = (expert >= 0) & (expert < num_local)
    local_id = tl.where(local, expert, num_local).to(tl.int32)
    tl.store(local_ids_ptr + idx, local_id, mask=mask)
    tl.store(local_scores_ptr + idx, tl.where(local, score, 0.0), mask=mask)
    counts = tl.histogram(local_id, NUM_BINS, mask=mask)
    tl.store(counts_ptr + pid * NUM_BINS + tl.arange(0, NUM_BINS), counts)

    pad = tl.zeros((BLOCK,), dtype=tl.int32) + num_pairs
    zero = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(0, fill_span, BLOCK):
        rel = start + offs
        pos = pid * fill_span + rel
        tl.store(sorted_ids_ptr + pos, pad, mask=(rel < fill_span) & (pos < sorted_len))
        tl.store(block_experts_ptr + pos, zero, mask=(rel < fill_span) & (pos < num_blocks))


@triton.jit(do_not_specialize=["num_pairs", "num_local", "num_programs", "block"])
def _marlin_align_kernel(
    local_ids_ptr,
    counts_ptr,
    sorted_ids_ptr,
    block_experts_ptr,
    num_local_padded_ptr,
    num_pairs,
    num_local,
    num_programs,
    block,
    BLOCK: tl.constexpr,
    BLOCK_BITS: tl.constexpr,
    NUM_BINS: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Write each pair of one block of pairs at its sorted position.

    Expert ``e`` owns ``cdiv(count_e, block) * block`` entries of ``sorted_ids``, in expert
    order. Its pairs come first, in ascending pair index: the position of a pair is the start
    of its expert, plus the pairs of its expert in the blocks of pairs before it, plus the
    pairs of its expert before it in its own block. Each program reads all rows of
    ``counts``, so the position depends only on the routing, and no program waits for
    another. The pair at the start of a block of rows writes the expert of that block.
    """
    pid = tl.program_id(0)
    bins = tl.arange(0, NUM_BINS)
    rows = tl.arange(0, ROWS)
    total = tl.zeros((NUM_BINS,), dtype=tl.int32)
    before = tl.zeros((NUM_BINS,), dtype=tl.int32)
    for start in range(0, num_programs, ROWS):
        row = start + rows
        tile = tl.load(
            counts_ptr + row[:, None] * NUM_BINS + bins[None, :],
            mask=(row < num_programs)[:, None],
            other=0,
        )
        total += tl.sum(tile, axis=0)
        before += tl.sum(tl.where((row < pid)[:, None], tile, 0), axis=0)
    own = tl.load(counts_ptr + pid * NUM_BINS + bins)
    padded = (total + block - 1) // block * block
    expert_start = tl.cumsum(padded, axis=0) - padded
    # The position of the first pair of each expert in this block of pairs, less its index
    # among the sorted pairs of this block.
    base = expert_start + before - (tl.cumsum(own, axis=0) - own)
    if pid == 0:
        # The sentinel expert sorts last, so its start is the end of the local blocks.
        local_end = tl.sum(tl.where(bins == num_local, expert_start, 0), axis=0)
        tl.store(num_local_padded_ptr, local_end)

    offs = tl.arange(0, BLOCK)
    idx = pid * BLOCK + offs
    # Lanes past the last pair take expert NUM_BINS and sort last.
    expert = tl.load(local_ids_ptr + idx, mask=idx < num_pairs, other=NUM_BINS)
    key = tl.sort((expert << BLOCK_BITS) | offs)
    s_expert = key >> BLOCK_BITS
    valid = s_expert <= num_local
    pos = tl.gather(base, tl.minimum(s_expert, NUM_BINS - 1), axis=0) + offs
    tl.store(sorted_ids_ptr + pos, pid * BLOCK + (key & (BLOCK - 1)), mask=valid)
    tl.store(block_experts_ptr + pos // block, s_expert, mask=valid & (pos % block == 0))


def _marlin_route_align(
    expert_ids: torch.Tensor, scores: torch.Tensor, ep_rank: int, num_local: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route the token-slot pairs and sort them into Marlin MoE blocks of ``block`` rows.

    Returns FP32 ``local_scores`` ``[M, topk]``, 0 for a remote pair, and the int32
    ``sorted_ids``, ``block_experts`` and ``num_local_padded`` that
    ``marlin_nvfp4_moe_gemm`` reads. They have the format of ``moe_align_block_size`` over
    ``num_local + 1`` experts, the last one the sentinel of the remote pairs:

    * ``sorted_ids`` ``[M * topk + (num_local + 1) * block]``: for each expert in order,
      ``cdiv(count, block)`` blocks that hold its pair indices and then the padding value
      ``M * topk``; the padding value after the last block.
    * ``block_experts`` ``[cdiv(len(sorted_ids), block)]``: the expert of each block, 0
      after the last block.
    * ``num_local_padded`` ``[1]``: the entries of the blocks of the local experts.

    ``moe_align_block_size`` orders the pairs of one expert by atomic adds, so the block
    of a pair can change from call to call, and with it the split-K of the Marlin GEMMs
    for the pair. Here the pairs of each expert are in ascending pair index, so the outputs
    depend only on ``expert_ids``. Two kernels with one CTA per 1024 pairs write them; no
    output size depends on the routing.
    """
    num_tokens, topk = expert_ids.shape
    num_pairs = num_tokens * topk
    device = expert_ids.device
    programs = max(1, triton.cdiv(num_pairs, _ROUTE_BLOCK))
    bins = max(_MIN_ROUTE_BINS, triton.next_power_of_2(num_local + 1))
    sorted_len = num_pairs + (num_local + 1) * block
    num_blocks = triton.cdiv(sorted_len, block)
    local_ids = torch.empty(num_pairs, dtype=torch.int32, device=device)
    local_scores = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    counts = torch.empty((programs, bins), dtype=torch.int32, device=device)
    sorted_ids = torch.empty(sorted_len, dtype=torch.int32, device=device)
    block_experts = torch.empty(num_blocks, dtype=torch.int32, device=device)
    num_local_padded = torch.empty(1, dtype=torch.int32, device=device)
    _marlin_route_count_kernel[(programs,)](
        expert_ids.contiguous(),
        scores.contiguous(),
        local_ids,
        local_scores,
        counts,
        sorted_ids,
        block_experts,
        num_pairs,
        ep_rank * num_local,
        num_local,
        sorted_len,
        num_blocks,
        triton.cdiv(sorted_len, programs),
        BLOCK=_ROUTE_BLOCK,
        NUM_BINS=bins,
        num_warps=4,
    )
    _marlin_align_kernel[(programs,)](
        local_ids,
        counts,
        sorted_ids,
        block_experts,
        num_local_padded,
        num_pairs,
        num_local,
        programs,
        block,
        BLOCK=_ROUTE_BLOCK,
        BLOCK_BITS=_ROUTE_BLOCK_BITS,
        NUM_BINS=bins,
        ROWS=max(1, _ALIGN_TILE // bins),
        num_warps=4,
    )
    return local_scores, sorted_ids, block_experts, num_local_padded


@functools.cache
def _activation_launcher() -> Any:
    """Import CuTe DSL, define the activation kernel and return its JIT launcher.

    This runs at the first compile, so an import of this module does not import CuTe DSL.
    The CuTe DSL preprocessor compiles the kernel source again and resolves its names in
    the module globals. The ``global`` statement keeps these names out of a closure.
    """
    global cuda_driver, cutlass, cute, from_dlpack, _clamped_relu2_mul_kernel
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    @cute.kernel
    def _clamped_relu2_mul_kernel(
        g_in: cute.Tensor,
        g_out: cute.Tensor,
        g_score: cute.Tensor,
        n_rows: cutlass.Int32,
        clamp: cutlass.Float32,
        inv_clamp: cutlass.Float32,
        cols: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        if row < n_rows:
            score = g_score[row]
            col = tidx * _ACT_VEC
            while col < cols:
                r_in = cute.make_rmem_tensor((_ACT_VEC,), cutlass.BFloat16)
                r_out = cute.make_rmem_tensor((_ACT_VEC,), cutlass.BFloat16)
                for v in cutlass.range_constexpr(_ACT_VEC):
                    r_in[v] = g_in[row, col + v]
                for v in cutlass.range_constexpr(_ACT_VEC):
                    h = cutlass.Float32(r_in[v])
                    z = h * inv_clamp
                    if z > cutlass.Float32(0.0):
                        # Round the clamped value and its square to BF16 as clamped_relu2 does.
                        # For z below 1/16, clamp * tanh(z) is h * (1 - d) with
                        # 0 < d < z^2 / 3 < 2^-9. This is less than half the BF16 spacing below
                        # the BF16 value h, so the clamped value is h, as in the TC kernels.
                        # Above, tanh(z) = (1 - e^(-2z)) / (1 + e^(-2z)). Below, 1 - e^(-2z)
                        # cancels; it is 0 when e^(-2z) rounds to 1 in FP32.
                        limited = h
                        if z >= cutlass.Float32(_ACT_TANH_MIN):
                            e = cute.math.exp(cutlass.Float32(-2.0) * z)
                            th = (cutlass.Float32(1.0) - e) / (cutlass.Float32(1.0) + e)
                            limited = cutlass.Float32(cutlass.BFloat16(clamp * th))
                        squared = cutlass.Float32(cutlass.BFloat16(limited * limited))
                        r_out[v] = cutlass.BFloat16(squared * score)
                    else:
                        r_out[v] = cutlass.BFloat16(0.0)
                for v in cutlass.range_constexpr(_ACT_VEC):
                    g_out[row, col + v] = r_out[v]
                col = col + _ACT_THREADS * _ACT_VEC

    @cute.jit
    def launch(
        g_in: cute.Tensor,
        g_out: cute.Tensor,
        g_score: cute.Tensor,
        n_rows: cutlass.Int32,
        clamp: cutlass.Float32,
        inv_clamp: cutlass.Float32,
        cols: cutlass.Constexpr,
        stream,
    ):
        _clamped_relu2_mul_kernel(g_in, g_out, g_score, n_rows, clamp, inv_clamp, cols).launch(
            grid=(n_rows, 1, 1), block=(_ACT_THREADS, 1, 1), stream=stream
        )

    return launch


def _clamped_relu2_mul(x: torch.Tensor, scores: torch.Tensor, clamp: float) -> torch.Tensor:
    """Return ``bf16(clamped_relu2(x, clamp).float() * scores[:, None])`` in one kernel.

    ``x`` is BF16 ``[R, C]`` with C a multiple of 8 and 16-byte aligned rows; ``scores`` is
    FP32 ``[R]``.
    """
    rows, cols = x.shape
    out = torch.empty_like(x)
    launch = _activation_launcher()
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    t_in = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    t_out = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    t_score = from_dlpack(scores, assumed_align=4).mark_layout_dynamic(leading_dim=0)
    args = (cutlass.Int32(rows), cutlass.Float32(clamp), cutlass.Float32(1.0 / clamp))
    key = (x.device.index, cols)
    compiled = _ACT_COMPILED.get(key)
    if compiled is None:
        compiled = cute.compile(launch, t_in, t_out, t_score, *args, cols, stream)
        _ACT_COMPILED[key] = compiled
    compiled(t_in, t_out, t_score, *args, stream)
    return out


@dataclass(frozen=True)
class Nvfp4MarlinTcMoeWorkspace:
    """Buffers of the TC expert kernels, for steps with up to ``max_slots`` token-slot pairs.

    The kernels write each entry before they read it, so the buffers need no start value.
    One workspace serves every MoE layer, because the layers run one after another on one
    stream.
    """

    #: int32 ``[sort block]``: the expert and the group-start flag of each sorted pair.
    tmp_exp: torch.Tensor
    tmp_flag: torch.Tensor
    #: int32 ``[max_slots]``: the expert and the pair count of each group.
    grp_exp: torch.Tensor
    grp_cnt: torch.Tensor
    #: ``[8 * max_slots]``: int32 token, int32 pair index and FP32 score of each pair, at
    #: ``8 * group + position``.
    grp_tok: torch.Tensor
    grp_slot: torch.Tensor
    grp_scr: torch.Tensor
    #: int32 ``[1]``: the number of groups.
    num_grps: torch.Tensor
    #: BF16 ``[max_slots * max_inter]``: the activation of each pair, which FC1 writes and
    #: FC2 reads, with the pair index as row.
    activation: torch.Tensor


def make_tc_workspace(
    max_slots: int, max_inter: int, device: torch.device | str
) -> Nvfp4MarlinTcMoeWorkspace:
    """Allocate uninitialized TC buffers for ``max_slots`` pairs and ``max_inter`` columns."""
    # The grouping kernel reads and writes a power-of-two block of pairs.
    block = max(_TC_MIN_SORT_BLOCK, triton.next_power_of_2(max_slots))
    groups = max_slots * _TC_GROUP_PAIRS

    def empty(numel: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
        return torch.empty(numel, dtype=dtype, device=device)

    return Nvfp4MarlinTcMoeWorkspace(
        tmp_exp=empty(block),
        tmp_flag=empty(block),
        grp_exp=empty(max_slots),
        grp_cnt=empty(max_slots),
        grp_tok=empty(groups),
        grp_slot=empty(groups),
        grp_scr=empty(groups, torch.float32),
        num_grps=empty(1),
        activation=empty(max_slots * max_inter, torch.bfloat16),
    )


@functools.cache
def _tc_moe() -> ModuleType:
    """Import the TC expert kernels at their first use.

    The kernel module imports CuTe DSL, so an import of this module does not import it.
    """
    from ...kernels.nvfp4_marlin_sm90 import tc_moe

    return tc_moe


def precompile_tc_experts(device: torch.device) -> None:
    """Compile the TC kernels of `Nvfp4MarlinExperts` on ``device``.

    Call this at load, before CUDA graph capture. A TC call before it raises RuntimeError.
    """
    _tc_moe().precompile(device)


def _uses_tc(num_tokens: int, topk: int, inter: int, latent: int) -> bool:
    """Return whether `Nvfp4MarlinExperts` with a TC workspace runs TC kernels for this shape."""
    return (
        num_tokens <= _TC_MAX_TOKENS
        and num_tokens * topk <= _TC_MAX_SLOTS
        and inter % _TC_ALIGN == 0
        and latent % _TC_ALIGN == 0
    )


@dataclass(frozen=True)
class Nvfp4MarlinWgmmaMoeConfig:
    """Load-time settings of the WGMMA expert kernels; the op runs them only when it gets one."""

    #: EP ranks of the expert banks. A rank holds one bank of slots, so the deployment has
    #: ``slots * ep_size`` slots, and the op picks the pairs per routing block from the mean
    #: pairs per slot.
    ep_size: int
    #: SMs of the device. The persistent kernels launch at most the CTAs that fit on them.
    num_sms: int


@functools.cache
def _wgmma_moe() -> ModuleType:
    """Import the WGMMA expert kernels at their first use.

    The kernel module imports CuTe DSL, so an import of this module does not import it.
    """
    from ...kernels.nvfp4_marlin_sm90 import wgmma_moe

    return wgmma_moe


def precompile_wgmma_experts(device: torch.device, local_experts: Iterable[int]) -> None:
    """Compile the WGMMA kernels of `Nvfp4MarlinExperts` and their routing on ``device``.

    ``local_experts`` holds the expert slots per rank of the Marlin banks; the routing kernels
    compile for each count on a one-token routing. Call this at load, before CUDA graph
    capture. A WGMMA call before it raises RuntimeError.
    """
    _wgmma_moe().precompile(device)
    with torch.cuda.device(device):
        expert_ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
        scores = torch.zeros((1, 1), dtype=torch.float32, device=device)
        for num_local in sorted(set(local_experts)):
            _marlin_route_align(expert_ids, scores, 0, num_local, _WGMMA_BLOCK_MS[0])


def _uses_wgmma(num_tokens: int, inter: int, latent: int) -> bool:
    """Return whether `Nvfp4MarlinExperts` with a WGMMA config runs WGMMA kernels for this shape.

    FC1 tiles ``inter`` and FC2 tiles ``latent`` in 128 columns, and both tile K in 64 or
    128. Marlin banks have both dimensions in multiples of 128.
    """
    return num_tokens >= _WGMMA_MIN_TOKENS and inter % _N_ALIGN == 0 and latent % _N_ALIGN == 0


def _wgmma_block_m(num_tokens: int, topk: int, num_slots: int) -> int:
    """Return the pairs per routing block of a WGMMA step over ``num_slots`` expert slots."""
    pairs = num_tokens * topk
    for limit, block_m in _WGMMA_BLOCK_LIMITS:
        if pairs <= limit * num_slots:
            return block_m
    return 128


def _expert_branch(
    num_tokens: int,
    topk: int,
    inter: int,
    latent: int,
    tc_workspace: Nvfp4MarlinTcMoeWorkspace | None,
    wgmma: Nvfp4MarlinWgmmaMoeConfig | None,
) -> str:
    """Return the kernels that `Nvfp4MarlinExperts` runs for a shape: "tc", "wgmma" or "marlin"."""
    if tc_workspace is not None and _uses_tc(num_tokens, topk, inter, latent):
        return "tc"
    if wgmma is not None and _uses_wgmma(num_tokens, inter, latent):
        return "wgmma"
    return "marlin"


def _min_moe_locks(device: torch.device) -> int:
    """Return the lock entries that the Marlin MoE GEMMs can use on ``device``.

    A device without SMs, such as ``meta``, counts as one SM.
    """
    if device.type != "cuda":
        return _MOE_LOCKS_PER_SM
    return _MOE_LOCKS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def _fp32_slot_experts_reference(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """`grouped_experts_reference` with the FP32 down output of each slot, as the TC and WGMMA
    kernels add it: no BF16 rounding before the FP32 sum over the slots."""
    num_tokens, latent = x.shape
    num_local, topk = up.shape[0], expert_ids.shape[1]
    out = torch.zeros((num_tokens, latent), dtype=torch.float32, device=x.device)
    ids = expert_ids.tolist()
    base = ep_rank * num_local
    for tok in range(num_tokens):
        x_row = x[tok : tok + 1].float()
        for slot in range(topk):
            local_e = ids[tok][slot] - base
            if 0 <= local_e < num_local:
                h = (x_row @ up[local_e].float().T).to(x.dtype)
                a = (soft_clamped_relu2(h, clamp).float() * scores[tok, slot].float()).to(x.dtype)
                out[tok] += (a.float() @ down[local_e].float().T)[0]
    return out


class Nvfp4MarlinExperts(OpWrapper):
    """Ungated routed experts on Marlin NVFP4 banks; returns the FP32 sum over the slots.

    Per local slot: ``h = bf16(x @ up.T)``, ``a = bf16(clamped_relu2(h, clamp) * score)``,
    ``y = a @ down.T``, which the Marlin kernels round to BF16; the op sums ``y`` over the
    top-k slots in FP32. Slots routed to another EP rank contribute zero.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TC: EP>1 rank with mixed local/remote routing and inactive local experts",
            spec=dict(tokens=5, num_local=4, ep_rank=1, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="TC: EP>1 rank where every slot routes remotely, so the sum adds only FC1's zeros",
            spec=dict(
                tokens=2, num_local=4, ep_rank=1, topk=2, inter=128, latent=128, all_remote=True
            ),
        ),
        Cell(
            why="TC with CUDA graph padding: every slot of the last 2 of 6 tokens has expert id "
            "-1, one below the first local id of EP rank 0, so those rows are zero",
            spec=dict(tokens=6, num_local=4, ep_rank=0, topk=2, inter=128, latent=128, padding=2),
        ),
        Cell(
            why="TC with cancelling slots: expert 1 negates the down weights of expert 0. The "
            "second score of a token is the first times 1 + 2^-7, so the slots are about 128 "
            "and 129 times their sum. "
            "A BF16 rounding of each slot before the sum then moves the sum by many ulps. "
            "Clamp 2^30 and global scales of 0.25 keep FC1 and the activation exact",
            spec=dict(
                tokens=16,
                num_local=2,
                ep_rank=0,
                topk=2,
                inter=128,
                latent=128,
                clamp=2.0**30,
                cancel=True,
            ),
        ),
        Cell(
            why="Marlin at M=16 without a TC workspace, as with moe_disable_finalize_fusion: "
            "EP1 full local routing; clamp 2^30 makes each h / clamp so small that "
            "1 - exp(-2 h / clamp) cancels in FP32",
            spec=dict(
                tokens=16,
                num_local=4,
                ep_rank=0,
                topk=2,
                inter=128,
                latent=128,
                tc=False,
                clamp=2.0**30,
            ),
        ),
        Cell(
            why="TC at its largest M=64; each expert has 32 pairs, which fill four groups of 8",
            spec=dict(tokens=64, num_local=4, ep_rank=0, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="TC at its largest sort of 1024 pairs, with 200 group rows: FC1 has 6 x 200 and "
            "FC2 4 x 200 CTAs, at least 792, so both run 4 warps per CTA",
            spec=dict(tokens=64, num_local=72, ep_rank=0, topk=16, inter=384, latent=256),
        ),
        Cell(
            why="Marlin at M=65, above the TC limit: EP>1 rank with mixed local/remote routing "
            "and inactive local experts",
            spec=dict(tokens=65, num_local=4, ep_rank=1, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="Marlin: EP>1 rank where every slot routes remotely, so no Marlin block runs",
            spec=dict(
                tokens=65, num_local=4, ep_rank=1, topk=2, inter=128, latent=128, all_remote=True
            ),
        ),
        Cell(
            why="Marlin at M=65 with CUDA graph padding: every slot of the last 9 tokens has "
            "expert id -1, one below the first local id of EP rank 0, so those rows are zero",
            spec=dict(tokens=65, num_local=4, ep_rank=0, topk=2, inter=128, latent=128, padding=9),
        ),
        Cell(
            why="Marlin: 2200 token-slot pairs take three CTAs of the routing kernels and "
            "moe_block_size 32; EP>1 rank with mixed local/remote routing, so each CTA puts "
            "its pairs after those of the same expert in the CTAs before it",
            spec=dict(tokens=1100, num_local=4, ep_rank=1, topk=2, inter=128, latent=128),
        ),
        Cell(
            why="Marlin: as above with inter 640 and latent 384, where both GEMMs split K "
            "differently for the blocks of one expert; repeated calls give the same bits only "
            "if the routing puts each pair in the same block",
            spec=dict(tokens=1100, num_local=4, ep_rank=1, topk=2, inter=640, latent=384),
        ),
        Cell(
            why="Marlin at M=255 with a WGMMA config, one token below the WGMMA limit: EP>1 "
            "rank with mixed local/remote routing",
            spec=dict(
                tokens=255, num_local=16, ep_rank=1, topk=2, inter=640, latent=384, wgmma_ep=4
            ),
        ),
        Cell(
            why="Marlin at M=256 without a WGMMA config, as with the WGMMA switch off",
            spec=dict(tokens=256, num_local=16, ep_rank=1, topk=2, inter=640, latent=384),
        ),
        Cell(
            why="WGMMA at its smallest M=256: blocks of 16 pairs (8 per slot); FC1 has 2 "
            "warpgroups and K step 128, FC2 1 warpgroup, K step 128 and 5 K steps over a ring "
            "of 4; EP>1 rank with mixed local/remote routing and an inactive local expert",
            spec=dict(
                tokens=256, num_local=16, ep_rank=1, topk=2, inter=640, latent=384, wgmma_ep=4
            ),
        ),
        Cell(
            why="WGMMA, blocks of 32 pairs; clamp 2^30 puts every activation below "
            "h / clamp = 1/16, where the kernels use relu(h) as the clamped value",
            spec=dict(
                tokens=300,
                num_local=16,
                ep_rank=0,
                topk=4,
                inter=384,
                latent=256,
                wgmma_ep=4,
                clamp=2.0**30,
            ),
        ),
        Cell(
            why="WGMMA, blocks of 48 pairs: FC1 K step 64 over a ring of 6 stages, FC2 1 "
            "warpgroup; EP>1 rank with mixed local/remote routing",
            spec=dict(
                tokens=320, num_local=8, ep_rank=1, topk=4, inter=640, latent=384, wgmma_ep=4
            ),
        ),
        Cell(
            why="WGMMA, blocks of 64 pairs: both GEMMs have 2 warpgroups, K step 64, 5 stages "
            "and the ALU-pipe weight decode",
            spec=dict(
                tokens=400, num_local=8, ep_rank=0, topk=4, inter=384, latent=384, wgmma_ep=4
            ),
        ),
        Cell(
            why="WGMMA, blocks of 96 pairs (m64n96k16): 6 stages and 10 FC2 K steps; EP>1 rank "
            "with mixed local/remote routing",
            spec=dict(
                tokens=256, num_local=4, ep_rank=1, topk=2, inter=640, latent=384, wgmma_ep=2
            ),
        ),
        Cell(
            why="WGMMA, blocks of 128 pairs: each expert fills four blocks; a config of one SM "
            "launches at most 2 CTAs, so each CTA loops over many tiles and reuses its stages",
            spec=dict(
                tokens=1024,
                num_local=8,
                ep_rank=0,
                topk=4,
                inter=256,
                latent=128,
                wgmma_ep=4,
                wgmma_sms=1,
            ),
        ),
        Cell(
            why="WGMMA: EP>1 rank where every slot routes remotely, so no tile runs and the "
            "slot sum adds nothing",
            spec=dict(
                tokens=300,
                num_local=4,
                ep_rank=1,
                topk=2,
                inter=128,
                latent=128,
                all_remote=True,
                wgmma_ep=2,
            ),
        ),
        Cell(
            why="WGMMA at M=256 with CUDA graph padding: every slot of the last 56 tokens has "
            "expert id -1, one below the first local id of EP rank 0, so those rows are zero",
            spec=dict(
                tokens=256,
                num_local=4,
                ep_rank=0,
                topk=2,
                inter=128,
                latent=128,
                wgmma_ep=2,
                padding=56,
            ),
        ),
    )

    note = """
    Preconditions: `x` BF16 `[M, latent]`; `expert_ids` int32 and `scores` `[M, topk]` with
    global expert ids, `num_local * ep_rank` the first local one. Each local expert has an
    int32 global id. The banks come from `repack_marlin_expert_slice`: up int64
    `[E, latent/16, inter]`, int32 `[E, latent/16, inter/4]`, BF16 `[E]`; down int64
    `[E, inter/16, latent]`, int32 `[E, inter/16, latent/4]`, BF16 `[E]`; inter and latent
    multiples of 128; E at most 991. The weights are 16-byte aligned. The scales are 16-byte
    aligned, or 8-byte aligned for a step of the TC kernels.
    `workspace` is a zeroed, contiguous int32 lock buffer on the device of `x`, with at least
    4 entries per SM of that device; the kernel leaves it zeroed. `tc_workspace` is None or
    comes from `make_tc_workspace(_TC_MAX_SLOTS, max_inter, device)` with max_inter at or
    above inter; it needs no start value. The kernels write the locks and the TC buffers, so
    these share no byte with each other or with an operand. `clamp` is finite and above zero.
    `x`, `scores` and the banks hold finite values: a kernel can give a finite value where
    `reference` gives NaN, as for an infinite score and a zero activation.
    `wgmma` is None or a `Nvfp4MarlinWgmmaMoeConfig` with the EP size of the banks and the SM
    count of the device of `x`.

    Selection by shape: with a TC workspace, a step with at most 64 tokens and at most 1024
    token-slot pairs, with inter and latent multiples of 64, runs the TC kernels of
    `kernels/nvfp4_marlin_sm90/tc_moe.py`. One CTA sorts the pairs into groups of at most 8
    pairs of one expert; FC1 and FC2 run one CTA for each 64-column tile and group. This
    avoids the block alignment and the row padding of the Marlin MoE GEMMs. FC1 and FC2
    each run 8 warps per CTA for a grid of fewer than 792 CTAs, else 4. With a WGMMA
    config, a step with at least 256 tokens runs the WGMMA kernels of
    `kernels/nvfp4_marlin_sm90/wgmma_moe.py`: persistent FC1 and FC2 over (block of pairs,
    N tile), and a Triton kernel that sums the slots of each token. `_wgmma_block_m` picks
    16 to 128 pairs per block from the mean pairs per expert slot. Other steps run the
    Marlin kernels. Two Triton kernels with one CTA per 1024 token-slot pairs prepare the
    routing of the Marlin and WGMMA kernels: the first maps remote pairs to a sentinel
    expert and counts the pairs of each expert in its CTA, the second sorts the pairs into
    blocks of rows of one expert, in the format of `moe_align_block_size`. `_moe_block_size`
    picks the rows per expert block of the Marlin kernels from M.

    Numerics, Marlin: both GEMMs reduce split-K partial sums in FP32, round to BF16 and
    multiply by the BF16 global scale; blocks with a subnormal E4M3 scale decode to zero.
    The activation rounds the clamped value, its square and the scored result to BF16, as
    `moe.clamped_relu2` does. It computes tanh through exp; for h / clamp below 1/16 it uses
    h as the clamped value, which is the BF16 value of clamp * tanh(h / clamp) there. The
    sum over the slots is in FP32. The GEMMs split K by the place of a block in their grid,
    so the bits of a pair depend on the block that holds it. The routing keeps the pairs of
    each expert in ascending pair index, so the blocks depend only on the routing, and two
    calls on the same input give the same bits, with or without a CUDA graph.

    Numerics, TC: FC1 multiplies its FP32 sum by the global scale in FP32 and rounds once to
    BF16. The activation rounds at the same points as above; it computes tanh with
    tanh.approx.f32, and for h / clamp below 1/16 it uses relu(h) as the clamped value. FC2
    does not round the result of a slot to BF16. It stores the FP32 result of each slot,
    and the op adds them over the slots with the same FP32 sum as the Marlin branch; remote
    slots add zero. The order of that sum depends only on the shape, so two calls on the
    same input give the same bits, with or without a CUDA graph. FC1 and FC2 split K into
    8 classes of K tiles and add the class sums in class order for 4 and 8 warps per CTA,
    each pair has its own MMA column, and the order of the slot sum of an output element
    depends only on topk. So the row of a token gets the same bits at every M of the TC
    branch, whatever the other rows hold.

    Numerics, WGMMA: the weights, the global scale, the activation and the FP32 result of
    each slot are as in the TC kernels; each output column adds its K products in K order
    in FP32. FC2 stores the result of each slot in the row of its pair index, and a Triton
    kernel adds the rows of the local slots of each token in slot order; remote slots add
    zero. No sum splits K, so the bits of a pair do not depend on the block that holds it,
    and two calls on the same input give the same bits, with or without a CUDA graph.

    Numerics, subnormal block scales: the TC and WGMMA kernels decode a block with a
    subnormal E4M3 scale exactly, and the Marlin kernels decode it to zero. So the same
    weights can give different results on the branches, for example for M <= 64 and for
    M > 64, or for M < 256 and for M >= 256 with a WGMMA config. `reference` decodes the
    block as the branch that the shape, `tc_workspace` and `wgmma` select.

    With FORCE_DETERMINISTIC=1 the ModelCore does not use the Marlin layout, so this op does
    not run. With moe_disable_finalize_fusion the ModelCore gives no TC workspace and no
    WGMMA config, so each step runs the Marlin kernels and every M decodes subnormal block
    scales to zero.

    Hard limits
      x           the kernels read a row-major, 16-byte aligned `x`; the op copies one that
                  is not
      activation  the Marlin activation is compiled once per (device, inter) at the first
                  call; call it before a CUDA graph capture
      TC kernels  `precompile_tc_experts` compiles them at load; a TC call before it raises
                  RuntimeError
      WGMMA       `precompile_wgmma_experts` compiles them at load; a WGMMA call before it
                  raises RuntimeError. A step allocates an activation buffer of at most
                  (M * topk + (E + 1) * 128) x inter BF16 and a pair buffer of
                  M * topk x latent FP32; FC1 needs M * latent * 2 below 2^31
      scale_2     each expert's weight_scale_2 times 2^119 must stay finite in BF16
    """

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        up_global_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_global_scale: torch.Tensor,
        workspace: torch.Tensor,
        tc_workspace: Nvfp4MarlinTcMoeWorkspace | None,
        ep_rank: int,
        clamp: float,
        wgmma: Nvfp4MarlinWgmmaMoeConfig | None = None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.float()
        x = _aligned_activation(x)
        num_tokens, topk = expert_ids.shape
        num_local = up_weight.shape[0]
        latent, inter = x.shape[1], up_weight.shape[2]
        branch = _expert_branch(num_tokens, topk, inter, latent, tc_workspace, wgmma)
        if branch == "tc":
            return _tc_moe().run(
                x,
                expert_ids,
                scores,
                up_weight,
                up_scale,
                up_global_scale,
                down_weight,
                down_scale,
                down_global_scale,
                ep_rank,
                clamp,
                tc_workspace,
            )
        if branch == "wgmma":
            block_m = _wgmma_block_m(num_tokens, topk, num_local * wgmma.ep_size)
            # The same routing as the Marlin kernels, in blocks of block_m pairs. The WGMMA
            # kernels run only the blocks of the local experts.
            local_scores, sorted_ids, block_experts, num_local_padded = _marlin_route_align(
                expert_ids, scores, ep_rank, num_local, block_m
            )
            return _wgmma_moe().run(
                x,
                expert_ids,
                local_scores,
                sorted_ids,
                block_experts,
                num_local_padded,
                up_weight,
                up_scale,
                up_global_scale,
                down_weight,
                down_scale,
                down_global_scale,
                ep_rank,
                clamp,
                block_m,
                wgmma.num_sms,
            )
        block = _moe_block_size(num_tokens)
        # Remote pairs go to the sentinel expert `num_local` with score 0; its blocks sort
        # last, and the GEMMs read only the blocks before them.
        local_scores, sorted_ids, block_experts, num_local_padded = _marlin_route_align(
            expert_ids, scores, ep_rank, num_local, block
        )

        # Marlin writes no row of a remote pair, so those rows of g1 and g2 stay zero.
        g1 = torch.ops.trtllm.marlin_nvfp4_moe_gemm(
            x,
            up_weight,
            b_scales=up_scale,
            global_scale=up_global_scale,
            workspace=workspace,
            sorted_token_ids=sorted_ids,
            expert_ids=block_experts,
            num_tokens_past_padded=num_local_padded,
            topk_weights=local_scores,
            moe_block_size=block,
            top_k=topk,
            mul_topk_weights=False,
            size_n=inter,
            size_k=latent,
            out_dtype=x.dtype,
            use_fp32_reduce=True,
        )
        hidden = _clamped_relu2_mul(g1, local_scores.view(-1), clamp)
        # The rows of `hidden` are the token-slot pairs, so the down GEMM with top_k=1
        # reuses the same sorted pairs and expert blocks.
        g2 = torch.ops.trtllm.marlin_nvfp4_moe_gemm(
            hidden,
            down_weight,
            b_scales=down_scale,
            global_scale=down_global_scale,
            workspace=workspace,
            sorted_token_ids=sorted_ids,
            expert_ids=block_experts,
            num_tokens_past_padded=num_local_padded,
            topk_weights=local_scores.view(-1, 1),
            moe_block_size=block,
            top_k=1,
            mul_topk_weights=False,
            size_n=latent,
            size_k=inter,
            out_dtype=x.dtype,
            use_fp32_reduce=True,
        )
        return g2.view(num_tokens, topk, latent).sum(1, dtype=torch.float32)

    def reference(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        up_global_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_global_scale: torch.Tensor,
        workspace: torch.Tensor,
        tc_workspace: Nvfp4MarlinTcMoeWorkspace | None,
        ep_rank: int,
        clamp: float,
        wgmma: Nvfp4MarlinWgmmaMoeConfig | None = None,
    ) -> torch.Tensor:
        """Decode every local expert exactly to FP32 and run a plain-torch expert loop.

        The decode of a block with a subnormal E4M3 scale follows the branch that the shape,
        ``tc_workspace`` and ``wgmma`` select: zero for Marlin, the exact value for TC and
        WGMMA. The loop rounds the down output of each slot to BF16 for Marlin and keeps it in
        FP32 for TC and WGMMA. ``workspace`` holds kernel locks, ``tc_workspace`` kernel
        buffers and ``wgmma`` launch settings; the reference reads none of them.
        """
        del workspace
        if x.shape[0] == 0:
            return x.float()
        num_tokens, topk = expert_ids.shape
        latent, inter = x.shape[1], up_weight.shape[2]
        branch = _expert_branch(num_tokens, topk, inter, latent, tc_workspace, wgmma)
        flush = branch == "marlin"
        experts = range(up_weight.shape[0])
        up = torch.stack(
            [
                _dequant_marlin_nvfp4_2d(
                    up_weight[e],
                    up_scale[e],
                    up_global_scale[e],
                    inter,
                    latent,
                    flush_subnormal=flush,
                )
                for e in experts
            ]
        )
        down = torch.stack(
            [
                _dequant_marlin_nvfp4_2d(
                    down_weight[e],
                    down_scale[e],
                    down_global_scale[e],
                    latent,
                    inter,
                    flush_subnormal=flush,
                )
                for e in experts
            ]
        )
        loop = grouped_experts_reference if flush else _fp32_slot_experts_reference
        with true_fp32_matmul():
            return loop(x, expert_ids, scores, up, down, ep_rank, clamp)

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scale: torch.Tensor,
        up_global_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_global_scale: torch.Tensor,
        workspace: torch.Tensor,
        tc_workspace: Nvfp4MarlinTcMoeWorkspace | None,
        ep_rank: int,
        clamp: float,
        wgmma: Nvfp4MarlinWgmmaMoeConfig | None = None,
    ) -> None:
        # The MoE kernel checks the weight and scale dtypes only. It reads the global scales
        # as BF16 and the banks at the sizes it is given, so a wrong dtype or shape there,
        # or columns the activation kernel cannot tile, give a wrong result.
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert expert_ids.ndim == 2 and scores.shape == expert_ids.shape
        assert expert_ids.shape[0] == x.shape[0]
        # The Marlin routing reads the ids in their own dtype. The TC grouping and the WGMMA
        # slot sum convert them to int32, so an int64 id of 2**32 is remote in one kernel and
        # expert 0 in another. Every kernel and the reference read an int32 id as the same
        # value, so the ids need no range check: an id outside this rank is remote.
        assert expert_ids.dtype == torch.int32, "the kernels read the expert ids as int32"
        num_local = up_weight.shape[0]
        latent, inter = x.shape[1], up_weight.shape[2]
        num_tokens, topk = expert_ids.shape
        branch = _expert_branch(num_tokens, topk, inter, latent, tc_workspace, wgmma)
        assert 0 < num_local <= _MOE_MAX_LOCAL_EXPERTS
        assert inter % _N_ALIGN == 0 and latent % _N_ALIGN == 0
        assert up_weight.dtype == down_weight.dtype == torch.int64
        assert up_scale.dtype == down_scale.dtype == torch.int32
        assert up_weight.shape == (num_local, latent // 16, inter)
        assert up_scale.shape == (num_local, latent // 16, inter // 4)
        assert down_weight.shape == (num_local, inter // 16, latent)
        assert down_scale.shape == (num_local, inter // 16, latent // 4)
        # The TC kernels read the banks through raw pointers without strides.
        banks = (up_weight, up_scale, down_weight, down_scale)
        assert all(bank.is_contiguous() for bank in banks)
        # Every branch reads the weights in 16-byte vectors from the bank pointers. The Marlin
        # GEMMs and the WGMMA cp.async read the scales in 16 bytes, the TC kernels in 8 bytes.
        # The op copies an activation that is not aligned.
        assert all(w.data_ptr() % _VEC_BYTES == 0 for w in (up_weight, down_weight)), (
            "the kernels read 16-byte aligned weights"
        )
        scale_align = 8 if branch == "tc" else _VEC_BYTES
        assert all(s.data_ptr() % scale_align == 0 for s in (up_scale, down_scale)), (
            f"the {branch} kernels read {scale_align}-byte aligned scales"
        )
        assert up_global_scale.dtype == down_global_scale.dtype == torch.bfloat16
        assert up_global_scale.shape == down_global_scale.shape == (num_local,)
        assert up_global_scale.is_contiguous() and down_global_scale.is_contiguous()
        operands = (x, expert_ids, scores, *banks, up_global_scale, down_global_scale)
        assert plain_bits(*operands), (
            "the kernels read the stored bits: no negated or conjugated view"
        )
        # The Marlin MoE GEMMs read and write the locks through a raw pointer, one lock for
        # each CTA, on the device of x.
        assert workspace.dtype == torch.int32 and workspace.ndim == 1
        assert workspace.is_contiguous()
        assert workspace.numel() >= _min_moe_locks(x.device)
        buffers = [workspace]
        if tc_workspace is not None:
            # The TC kernels read and write the workspace through raw pointers. Each field
            # must hold the entries of a step with _TC_MAX_SLOTS pairs at this inter.
            slots, groups = _TC_MAX_SLOTS, _TC_MAX_SLOTS * _TC_GROUP_PAIRS
            for name, dtype, numel in (
                ("tmp_exp", torch.int32, slots),
                ("tmp_flag", torch.int32, slots),
                ("grp_exp", torch.int32, slots),
                ("grp_cnt", torch.int32, slots),
                ("grp_tok", torch.int32, groups),
                ("grp_slot", torch.int32, groups),
                ("grp_scr", torch.float32, groups),
                ("num_grps", torch.int32, 1),
                ("activation", torch.bfloat16, slots * inter),
            ):
                field = getattr(tc_workspace, name)
                assert field.dtype == dtype and field.is_contiguous(), name
                assert field.numel() >= numel, name
                buffers.append(field)
            # FC1 stores and FC2 loads two BF16 activations in one 4-byte word.
            assert tc_workspace.activation.data_ptr() % 4 == 0, (
                "the TC kernels store and load the activation in 4-byte words"
            )
        assert one_device(*operands, *buffers), "the kernels read every tensor on one device"
        # The kernels write the locks and the TC buffers while they read the operands. Meta
        # tensors have no memory, and the data pointer of each one is 0.
        if x.device.type != "meta":
            for i, buffer in enumerate(buffers):
                assert all(spans_apart(buffer, t) for t in (*operands, *buffers[:i])), (
                    "the locks and the TC buffers share no byte with each other or an operand"
                )
            # In the split-K reduction of a Marlin MoE GEMM, each CTA waits until its lock
            # counts the CTAs before it from zero. Another start value makes the CTAs wait
            # forever or reduce out of order.
            assert not bool(workspace[: _min_moe_locks(x.device)].any()), (
                "the Marlin MoE GEMMs start from zeroed locks"
            )
        if branch == "wgmma":
            # FC1 computes the byte offset of each token row of x in 32-bit signed integers;
            # a larger offset reads another row.
            assert num_tokens * latent * x.element_size() < 2**31
        # The Marlin, TC and WGMMA activations agree with clamped_relu2 only for a finite clamp
        # above zero.
        assert ep_rank >= 0 and math.isfinite(clamp) and clamp > 0
        # The kernels subtract the first local id from an int32 id in 32-bit arithmetic. The
        # difference can wrap to a local expert if the global id of a local expert does not
        # fit in int32.
        assert (ep_rank + 1) * num_local <= 2**31, "each local expert has an int32 global id"


nvfp4_marlin_mm = Nvfp4MarlinGemm()
nvfp4_marlin_experts = Nvfp4MarlinExperts()
