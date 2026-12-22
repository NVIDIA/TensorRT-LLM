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
    if device_index == torch.cuda.current_device():
        return bool(torch.ops.trtllm.csa2_sparse_gen_fmha_supported())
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


def validate_gen_fmha_pre_staging(
    q: torch.Tensor,
    tokens: int,
    heads: int,
    output: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    projected_quant_q: torch.Tensor | None = None,
) -> None:
    """Lightweight pre-staging check for a caller-supplied BF16 output in ``_forward_gen_fmha``.

    Requires a packed contiguous, 16-byte-aligned, non-negated BF16 output matching ``q``'s shape on
    ``q``'s device whose byte range does not overlap ``q``, ``projected_quant_q`` (which staging may
    rescale in place), or ``sinks``. Metadata-owned bank, index, length, and scale buffers are
    validated after staging by the native op's ``checkNoOutputAlias`` or by ``validate_gen_fmha_output``
    on the CuTe fallback.
    """
    if tokens == 0:
        return
    if (
        not output.is_cuda
        or output.device != q.device
        or output.dtype != torch.bfloat16
        or output.is_neg()
        or output.data_ptr() % 16 != 0
    ):
        raise ValueError(
            "gen_fmha BF16 output must be non-negated, 16-byte aligned CUDA BF16 on the query device"
        )
    shape = tuple(output.shape)
    if shape != (tokens, heads * HEAD_DIM) and shape != (tokens, heads, HEAD_DIM):
        raise ValueError(
            f"gen_fmha BF16 output shape {shape} does not match ({tokens}, {heads}, {HEAD_DIM})"
        )
    if not output.is_contiguous():
        raise ValueError("gen_fmha BF16 output must be packed contiguous BF16")
    out_begin = output.data_ptr()
    out_range = (out_begin, out_begin + output.numel() * 2)
    for tensor in (q, projected_quant_q, sinks):
        if tensor is not None and _ranges_overlap(out_range, _tensor_byte_range(tensor)):
            raise ValueError("gen_fmha BF16 output must not alias live inputs")


def validate_gen_fmha_output(
    q: torch.Tensor,
    tokens: int,
    heads: int,
    output: torch.Tensor,
    metadata,
    *,
    sinks: torch.Tensor | None = None,
) -> None:
    """Validate a BF16 destination for the CuTe DSL fallback (which takes only the base pointer)."""
    if tokens == 0:
        return
    validate_gen_fmha_pre_staging(q, tokens, heads, output, sinks=sinks)
    out_begin = output.data_ptr()
    out_range = (out_begin, out_begin + output.numel() * 2)
    live_inputs: list[torch.Tensor | None] = [
        metadata.gen_fmha_bank[0] if metadata.gen_fmha_bank is not None else None,
        metadata.prepared_indices[:tokens] if metadata.prepared_indices is not None else None,
        metadata.prepared_lens[:tokens] if metadata.prepared_lens is not None else None,
        getattr(metadata, "mla_bmm1_scale", None),
        getattr(metadata, "mla_bmm2_scale", None),
    ]
    for tensor in live_inputs:
        if tensor is not None and _ranges_overlap(out_range, _tensor_byte_range(tensor)):
            raise ValueError("gen_fmha BF16 output must not alias live inputs")


def _can_use_sm103_op(
    mxfp8: tuple[torch.Tensor, ...] | None,
    device_index: int,
) -> bool:
    """Return True when ``gen_sparse_attention`` should dispatch to the native SM103 op.

    Checks SM103 op availability and the two relaxed alignments that CuTe accepts
    but the native epilogue rejects (16B-only ``out_fp8`` or 4B-only ``rope_table``).
    C++ ``TORCH_CHECK`` validates all other operands so invalid inputs fail closed.
    """
    if not _gen_fmha_sm103_op_supported(device_index):
        return False
    if mxfp8 is not None:
        out_fp8, _out_scale, _positions, rope_table = mxfp8
        if (
            isinstance(out_fp8, torch.Tensor)
            and out_fp8.is_cuda
            and out_fp8.data_ptr() % 32 != 0
            and out_fp8.data_ptr() % 16 == 0
        ) or (
            isinstance(rope_table, torch.Tensor)
            and rope_table.is_cuda
            and rope_table.data_ptr() % 16 != 0
            and rope_table.data_ptr() % 4 == 0
        ):
            return False
    return True


def _validate_cute_fallback(
    q8: torch.Tensor,
    tokens: int,
    metadata,
    indices: torch.Tensor,
    lens: torch.Tensor,
    sinks: torch.Tensor | None,
    output: torch.Tensor | None,
    mxfp8: tuple[torch.Tensor, ...] | None,
) -> int:
    """Validate all operands before invoking ``sparse_mla_attention_gb300`` and return bank base ptr."""
    dev = q8.device
    if (
        not q8.is_cuda
        or q8.dtype != torch.float8_e4m3fn
        or q8.is_neg()
        or not q8.is_contiguous()
        or q8.data_ptr() % 16 != 0
        or q8.shape[1:] != (HEADS, HEAD_DIM)
    ):
        raise ValueError(
            "gen_fmha CuTe fallback requires non-negated, 16-byte aligned contiguous CUDA E4M3 Q "
            f"[T, {HEADS}, {HEAD_DIM}]"
        )
    bank = metadata.gen_fmha_bank
    if bank is None or not isinstance(bank[0], torch.Tensor):
        raise ValueError("gen_fmha CuTe fallback requires an E4M3 gen_fmha_bank")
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
        raise ValueError(
            "gen_fmha CuTe fallback requires a non-negated, 16-byte aligned contiguous CUDA E4M3 "
            "bank with at least one 512-element row on the query device"
        )
    if (
        not indices.is_cuda
        or indices.device != dev
        or indices.dtype != torch.int32
        or indices.is_neg()
        or indices.dim() != 2
        or indices.size(0) < tokens
        or indices.size(1) <= 0
        or indices.size(1) > LIST_COLUMNS
        or indices.stride(1) != 1
        or indices.data_ptr() % 16 != 0
        or indices.stride(0) < indices.size(1)
        or indices.stride(0) % LIST_TILE != 0
    ):
        raise ValueError(
            f"gen_fmha CuTe fallback requires non-negated, 16-byte aligned CUDA int32 indices "
            f"[>=T, 1..{LIST_COLUMNS}] with unit column stride and {LIST_TILE}-element-multiple "
            "row stride on the query device"
        )
    if (
        not lens.is_cuda
        or lens.device != dev
        or lens.dtype != torch.int32
        or lens.is_neg()
        or lens.dim() != 1
        or lens.size(0) < tokens
        or (lens.size(0) > 1 and lens.stride(0) != 1)
    ):
        raise ValueError(
            "gen_fmha CuTe fallback requires non-negated contiguous CUDA int32 lengths [>=T] on "
            "the query device"
        )
    bmm1_scale = metadata.mla_bmm1_scale
    bmm2_scale = metadata.mla_bmm2_scale
    if (
        bmm1_scale is None
        or not bmm1_scale.is_cuda
        or bmm1_scale.device != dev
        or bmm1_scale.dtype != torch.float32
        or bmm1_scale.is_neg()
        or not bmm1_scale.is_contiguous()
        or bmm1_scale.numel() < 2
        or bmm2_scale is None
        or not bmm2_scale.is_cuda
        or bmm2_scale.device != dev
        or bmm2_scale.dtype != torch.float32
        or bmm2_scale.is_neg()
        or not bmm2_scale.is_contiguous()
        or bmm2_scale.numel() < 1
    ):
        raise ValueError(
            "gen_fmha CuTe fallback requires non-negated contiguous CUDA float32 BMM scales on "
            "the query device"
        )
    if (
        sinks is None
        or not sinks.is_cuda
        or sinks.device != dev
        or sinks.dtype != torch.float32
        or sinks.is_neg()
        or not sinks.is_contiguous()
        or sinks.numel() != HEADS
    ):
        raise ValueError(
            f"gen_fmha CuTe fallback requires non-negated contiguous CUDA float32 sinks [{HEADS}] "
            "on the query device"
        )
    if mxfp8 is None:
        if output is None:
            raise ValueError(
                "gen_fmha CuTe fallback requires a BF16 output tensor when mxfp8 is None"
            )
        validate_gen_fmha_output(q8, tokens, HEADS, output, metadata, sinks=sinks)
        return backing.data_ptr()

    out_fp8, out_scale, positions, rope_table = mxfp8
    if not all(
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.device == dev
        and not t.is_neg()
        and t.is_contiguous()
        for t in mxfp8
    ):
        raise ValueError(
            "gen_fmha CuTe fallback MXFP8 tensors must be non-negated contiguous CUDA tensors on "
            "the query device"
        )
    if (
        out_fp8.dtype != torch.float8_e4m3fn
        or tuple(out_fp8.shape) != (8, tokens, HEADS // 8 * HEAD_DIM)
        or out_fp8.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"gen_fmha CuTe fallback requires 16-byte aligned E4M3 out_fp8 [8, {tokens}, "
            f"{HEADS // 8 * HEAD_DIM}]"
        )
    expected_scale_numel = 8 * ((tokens + 127) // 128 * 128) * 128
    if (
        out_scale.dtype != torch.uint8
        or out_scale.numel() != expected_scale_numel
        or out_scale.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"gen_fmha CuTe fallback requires 16-byte aligned uint8 out_scale [{expected_scale_numel}]"
        )
    if positions.dtype != torch.int32 or positions.dim() != 1 or positions.size(0) < tokens:
        raise ValueError("gen_fmha CuTe fallback requires contiguous CUDA int32 positions [>=T]")
    if (
        rope_table.dtype != torch.float32
        or rope_table.numel() == 0
        or rope_table.numel() % 64 != 0
        or rope_table.data_ptr() % 4 != 0
    ):
        raise ValueError(
            "gen_fmha CuTe fallback requires non-empty contiguous CUDA float32 rope_table "
            "(64 values per position)"
        )
    out_fp8_range = _tensor_byte_range(out_fp8)
    out_scale_range = _tensor_byte_range(out_scale)
    if _ranges_overlap(out_fp8_range, out_scale_range):
        raise ValueError("gen_fmha MXFP8 out_fp8 and out_scale must not alias")
    for tensor in (
        q8,
        backing,
        indices,
        lens,
        bmm1_scale,
        bmm2_scale,
        sinks,
        positions,
        rope_table,
    ):
        in_range = _tensor_byte_range(tensor)
        if _ranges_overlap(out_fp8_range, in_range) or _ranges_overlap(out_scale_range, in_range):
            raise ValueError("gen_fmha MXFP8 outputs must not alias live inputs")
    return backing.data_ptr()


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
    cos / sin), the core writes the grouped MXFP8 O-A input there instead (``epi="rope_mxfp8"``).

    Bank staging must clear ``metadata.prepared_counter`` before each call, including graph replays.
    The dynamic CuTe schedule reuses that reset. Metadata without a counter selects static scheduling.
    """
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    tokens = q8.shape[0]
    if tokens == 0:
        return
    if not q8.is_cuda:
        raise ValueError("gen_fmha Q must be a CUDA tensor")
    if sinks is not None and not sinks.is_cuda:
        raise ValueError("gen_fmha sinks must be a CUDA tensor")
    if mxfp8 is not None and len(mxfp8) != 4:
        raise ValueError(
            "gen_fmha mxfp8 must be a 4-tuple (out_fp8, out_scale, positions, rope_table)"
        )
    if mxfp8 is None and output is None:
        raise ValueError("gen_fmha requires a BF16 output tensor when mxfp8 is None")
    device_index = q8.device.index if q8.device.index is not None else torch.cuda.current_device()
    bank = metadata.gen_fmha_bank
    indices = metadata.prepared_indices[:tokens]
    lens = metadata.prepared_lens[:tokens]
    if _can_use_sm103_op(mxfp8, device_index):
        if bank is None or not isinstance(bank[0], torch.Tensor):
            raise ValueError("gen_fmha requires an E4M3 gen_fmha_bank")
        backing = bank[0]
        if backing.dtype != torch.float8_e4m3fn or not backing.is_contiguous():
            raise ValueError("gen_fmha bank backing tensor must be contiguous float8_e4m3fn")
        bank_rows = backing.numel() // HEAD_DIM
        if backing.dim() == 2 and backing.size(1) == HEAD_DIM:
            bank_2d = backing
        elif backing.numel() == bank_rows * HEAD_DIM:
            bank_2d = backing.view(bank_rows, HEAD_DIM)
        else:
            bank_2d = backing.view(-1)[: bank_rows * HEAD_DIM].view(bank_rows, HEAD_DIM)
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

    base = _validate_cute_fallback(q8, tokens, metadata, indices, lens, sinks, output, mxfp8)

    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.launch_gb300 import (
        sparse_mla_attention_gb300,
    )

    # BMM1's second entry is Q dequant x KV dequant x softmax scale x log2(e); BMM2 is the KV dequant.
    # With PDL the core waits for staging before reading its outputs. Large native StageCD grids
    # release this dependent when the staging CTAs exit.
    sparse_mla_attention_gb300(
        q8,
        base,
        indices,
        lens,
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
                work_counter=getattr(metadata, "prepared_counter", None),
                counter_is_zero=True,
                out_fp8=mxfp8[0],
                out_scale=mxfp8[1],
                positions=mxfp8[2],
                rope_table=mxfp8[3],
            )
        ),
    )
