# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 generation attention on the SM103 sparse MLA core.

Generation tiles of 64 query heads per rank (attention DP) with E4M3 staging on SM103 that the backend
routes here (``CSA2TrtllmAttention.gen_fmha_serves``) run this core instead of the fused decode or the native
generation cubin: the same FP8 query, BMM scales, sink and staged E4M3 rows. Both staging pools of such a
tile are one allocation and the staging publishes the extra pool's indices as rows of that bank, so the core
reads every row through one base address. When the precompiled SM103 CUDA op
``torch.ops.trtllm.csa2_sparse_gen_fmha`` is available, it runs with exact FP32 online softmax (E4M3 P,
scale 448); otherwise it falls back to the CuTe DSL kernel (``kernels/blackwell/sparse_mla``). The core
writes the BF16 output the native kernel writes, or the grouped MXFP8 O-A input that output quantizes to.
"""

from __future__ import annotations

import functools

import torch

HEADS = 64
HEAD_DIM = 512
# The core's per-token list buffer: 128 SWA rows + 512 selected rows.
LIST_COLUMNS = 640
# The core copies each list in whole tiles of this many keys.
LIST_TILE = 64


@functools.cache
def gen_fmha_device_supported(device_index: int) -> bool:
    """The core reads its row maxima with ``tcgen05.ld.red``, which needs sm_103."""
    return torch.cuda.get_device_capability(device_index) == (10, 3)


def _gen_fmha_sm103_op_supported(device_index: int) -> bool:
    """Whether the precompiled SM103 exact-softmax ``csa2_sparse_gen_fmha`` op is available.

    Relies on the C++ per-(device, CUDA context generation) cache rather than a duplicate Python cache.
    """
    if not gen_fmha_device_supported(device_index):
        return False
    if not hasattr(torch.ops.trtllm, "csa2_sparse_gen_fmha_supported"):
        return False
    with torch.cuda.device(device_index):
        return bool(torch.ops.trtllm.csa2_sparse_gen_fmha_supported())


def gen_fmha_fits(heads: int, width: int) -> bool:
    """Whether the core serves ``heads`` query heads over ``width``-column staging lists."""
    return heads == HEADS and width <= LIST_COLUMNS and width % LIST_TILE == 0


def staging_bank(metadata) -> tuple[int, int] | None:
    """``(base address, extra pool's first row)`` of a tile whose E4M3 pools ``CSA2TrtllmMetadata``
    allocated as one bank (``gen_fmha_bank``), in 512-byte rows from the primary pool's base; else None."""
    bank: tuple[torch.Tensor, int] | None = metadata.gen_fmha_bank
    if bank is None or bank[0].dtype != torch.float8_e4m3fn:
        return None
    backing, extra_row = bank
    return backing.data_ptr(), extra_row


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.numel() == 0:
        return 0, 0
    max_off = 0
    for dim in range(tensor.dim()):
        stride = tensor.stride(dim)
        if stride < 0:
            raise ValueError("gen_fmha: negative tensor strides are unsupported")
        if tensor.size(dim) > 1:
            max_off += (tensor.size(dim) - 1) * stride
    begin = tensor.data_ptr()
    return begin, begin + (max_off + 1) * tensor.element_size()


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


def validate_gen_fmha_output(
    q: torch.Tensor,
    tokens: int,
    heads: int,
    output: torch.Tensor,
    metadata,
    device_index: int | None = None,
    *,
    sinks: torch.Tensor | None = None,
    projected_quant_q: torch.Tensor | None = None,
) -> None:
    """Validate a caller-supplied BF16 output BEFORE staging mutates ``q`` in place.

    The native SM103 op supports padded non-overlapping BF16 strides; the CuTe fallback writes a
    packed layout using only the output base pointer, so padded BF16 destinations are rejected when
    falling back to CuTe instead of silently overwriting padding.
    """
    if tokens == 0:
        return
    dev = q.device
    if device_index is None:
        device_index = dev.index if dev.index is not None else torch.cuda.current_device()
    if (
        not output.is_cuda
        or output.device != dev
        or output.dtype != torch.bfloat16
        or output.is_neg()
        or output.data_ptr() % 16 != 0
    ):
        raise ValueError(
            "gen_fmha BF16 output must be non-negated, 16-byte aligned CUDA BF16 on the query device"
        )
    shape = tuple(output.shape)
    if shape == (tokens, heads * HEAD_DIM):
        if output.stride(1) != 1 or (
            tokens > 1 and (output.stride(0) < heads * HEAD_DIM or output.stride(0) % 8 != 0)
        ):
            raise ValueError("gen_fmha 2D BF16 output has invalid or overlapping strides")
        packed = output.is_contiguous()
    elif shape == (tokens, heads, HEAD_DIM):
        if (
            output.stride(2) != 1
            or output.stride(1) < HEAD_DIM
            or output.stride(1) % 8 != 0
            or (
                tokens > 1
                and (output.stride(0) < heads * output.stride(1) or output.stride(0) % 8 != 0)
            )
        ):
            raise ValueError("gen_fmha 3D BF16 output has invalid or overlapping strides")
        packed = output.is_contiguous()
    else:
        raise ValueError(
            f"gen_fmha BF16 output shape {shape} does not match ({tokens}, {heads}, {HEAD_DIM})"
        )
    out_range = _tensor_byte_range(output)
    live_inputs: list[torch.Tensor | None] = [
        q,
        projected_quant_q,
        sinks,
        metadata.gen_fmha_bank[0] if metadata.gen_fmha_bank is not None else None,
        metadata.prepared_indices[:tokens] if metadata.prepared_indices is not None else None,
        metadata.prepared_lens[:tokens] if metadata.prepared_lens is not None else None,
        getattr(metadata, "mla_bmm1_scale", None),
        getattr(metadata, "mla_bmm2_scale", None),
    ]
    for tensor in live_inputs:
        if tensor is not None and _ranges_overlap(out_range, _tensor_byte_range(tensor)):
            raise ValueError("gen_fmha BF16 output must not alias live inputs")
    if not _gen_fmha_sm103_op_supported(device_index) and not packed:
        raise ValueError(
            "gen_fmha CuTe fallback requires a packed contiguous BF16 output (padded strides "
            "require the precompiled sm_103a native engine)"
        )


def _can_use_sm103_op(
    q8: torch.Tensor,
    bank: tuple[torch.Tensor, int] | None,
    indices: torch.Tensor,
    lens: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    sinks: torch.Tensor | None,
    output: torch.Tensor | None,
    mxfp8: tuple[torch.Tensor, ...] | None,
    device_index: int,
) -> bool:
    """Return True iff every operand meets the native ``csa2_sparse_gen_fmha`` layout & alignment contract."""
    tokens = q8.shape[0]
    dev = q8.device
    if (
        not q8.is_cuda
        or q8.dtype != torch.float8_e4m3fn
        or q8.is_neg()
        or not q8.is_contiguous()
        or q8.data_ptr() % 16 != 0
        or q8.shape[1:] != (HEADS, HEAD_DIM)
        or bank is None
        or not _gen_fmha_sm103_op_supported(device_index)
    ):
        return False
    backing = bank[0]
    if (
        not backing.is_cuda
        or backing.device != dev
        or backing.dtype != torch.float8_e4m3fn
        or backing.is_neg()
        or not backing.is_contiguous()
        or backing.data_ptr() % 16 != 0
        or backing.numel() < HEAD_DIM
    ):
        return False
    if (
        not indices.is_cuda
        or indices.device != dev
        or indices.dtype != torch.int32
        or indices.is_neg()
        or indices.dim() != 2
        or indices.size(1) <= 0
        or (indices.size(1) > 1 and indices.stride(1) != 1)
        or indices.data_ptr() % 16 != 0
        or (tokens > 1 and (indices.stride(0) < indices.size(1) or indices.stride(0) % 4 != 0))
    ):
        return False
    if (
        not lens.is_cuda
        or lens.device != dev
        or lens.dtype != torch.int32
        or lens.is_neg()
        or lens.dim() != 1
        or (lens.size(0) > 1 and lens.stride(0) != 1)
    ):
        return False
    if (
        not bmm1_scale.is_cuda
        or bmm1_scale.device != dev
        or bmm1_scale.is_neg()
        or not bmm1_scale.is_contiguous()
        or bmm1_scale.numel() < 2
        or not bmm2_scale.is_cuda
        or bmm2_scale.device != dev
        or bmm2_scale.is_neg()
        or not bmm2_scale.is_contiguous()
        or bmm2_scale.numel() < 1
    ):
        return False
    if sinks is not None and (
        not sinks.is_cuda
        or sinks.device != dev
        or sinks.dtype != torch.float32
        or sinks.is_neg()
        or not sinks.is_contiguous()
        or sinks.numel() != HEADS
    ):
        return False
    if mxfp8 is not None:
        if len(mxfp8) != 4:
            return False
        out_fp8, out_scale, positions, rope_table = mxfp8
        return (
            all(
                t.is_cuda and t.device == dev and not t.is_neg() and t.is_contiguous()
                for t in mxfp8
            )
            and out_fp8.dtype == torch.float8_e4m3fn
            and out_fp8.shape == (8, tokens, HEADS // 8 * HEAD_DIM)
            and out_fp8.data_ptr() % 32 == 0
            and out_scale.dtype == torch.uint8
            and out_scale.data_ptr() % 16 == 0
            and out_scale.numel() == 8 * ((tokens + 127) // 128 * 128) * 128
            and positions.dtype in (torch.int32, torch.int64)
            and positions.dim() == 1
            and positions.size(0) >= tokens
            and rope_table.dtype == torch.float32
            and rope_table.data_ptr() % 16 == 0
            and rope_table.numel() > 0
            and rope_table.numel() % 64 == 0
        )
    return (
        output is not None
        and output.is_cuda
        and output.device == dev
        and output.dtype == torch.bfloat16
        and not output.is_neg()
        and output.shape == q8.shape
        and output.data_ptr() % 16 == 0
        and output.stride(2) == 1
        and output.stride(1) >= HEAD_DIM
        and output.stride(1) % 8 == 0
        and (
            tokens <= 1
            or (output.stride(0) >= HEADS * output.stride(1) and output.stride(0) % 8 == 0)
        )
    )


def gen_sparse_attention(
    q8: torch.Tensor,
    metadata,
    sinks: torch.Tensor,
    output: torch.Tensor | None,
    mxfp8: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """Attend ``q8`` (E4M3 ``[T, 64, 512]``) over each token's published staging rows into ``output``
    (BF16 ``[T, 64, 512]``), reading the tile's ``prepared_indices`` / ``prepared_lens`` (bank rows)
    and BMM scales. With ``mxfp8`` = (E4M3 ``[8, T, 4096]``, UE8M0 scales, int32 positions, inverse-RoPE
    cos / sin), the core writes the grouped MXFP8 O-A input there instead (``epi="rope_mxfp8"``)."""
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    tokens = q8.shape[0]
    if tokens == 0:
        return
    device_index = q8.device.index if q8.device.index is not None else torch.cuda.current_device()
    bank = metadata.gen_fmha_bank
    indices = metadata.prepared_indices[:tokens]
    lens = metadata.prepared_lens[:tokens]
    if _can_use_sm103_op(
        q8,
        bank,
        indices,
        lens,
        metadata.mla_bmm1_scale,
        metadata.mla_bmm2_scale,
        sinks,
        output,
        mxfp8,
        device_index,
    ):
        backing = bank[0]
        bank_rows = backing.numel() // HEAD_DIM
        bank_2d = (
            backing.view(torch.uint8).view(-1)[: bank_rows * HEAD_DIM].view(bank_rows, HEAD_DIM)
        )
        target_out = mxfp8[0] if mxfp8 is not None else output
        torch.ops.trtllm.csa2_sparse_gen_fmha(
            bank_2d,
            q8,
            indices,
            lens,
            metadata.mla_bmm1_scale,
            metadata.mla_bmm2_scale,
            sinks,
            target_out,
            mxfp8[1] if mxfp8 is not None else None,
            mxfp8[2] if mxfp8 is not None else None,
            mxfp8[3] if mxfp8 is not None else None,
            bool(TRTLLM_ENABLE_PDL),
        )
        return

    if mxfp8 is None:
        if output is None:
            raise ValueError(
                "gen_fmha CuTe fallback requires a BF16 output tensor when mxfp8 is None"
            )
        validate_gen_fmha_output(q8, tokens, HEADS, output, metadata, device_index=device_index)
        if not output.is_contiguous():
            raise ValueError("gen_fmha CuTe fallback requires a packed contiguous BF16 output")
        if sinks is not None and _ranges_overlap(
            _tensor_byte_range(output), _tensor_byte_range(sinks)
        ):
            raise ValueError("gen_fmha BF16 output must not alias sinks")

    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.launch_gb300 import (
        sparse_mla_attention_gb300,
    )

    base, _ = staging_bank(metadata)
    # BMM1's second entry is Q dequant x KV dequant x softmax scale x log2(e); BMM2 is the KV dequant.
    # With PDL the core waits for staging before reading its outputs. Large native StageCD grids
    # release this dependent when the staging CTAs exit.
    sparse_mla_attention_gb300(
        q8,
        base,
        metadata.prepared_indices[:tokens],
        metadata.prepared_lens[:tokens],
        sinks,
        metadata.mla_bmm1_scale[1:],
        metadata.mla_bmm2_scale,
        output,
        pdl=TRTLLM_ENABLE_PDL,
        **(
            {}
            if mxfp8 is None
            else dict(
                epi="rope_mxfp8",
                out_fp8=mxfp8[0],
                out_scale=mxfp8[1],
                positions=mxfp8[2],
                rope_table=mxfp8[3],
            )
        ),
    )
