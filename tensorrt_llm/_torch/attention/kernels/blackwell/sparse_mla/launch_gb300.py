# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host entry of the sm_103 sparse MLA attention (``kernel_gb300.py``)."""

from __future__ import annotations

import torch

_COMPILED: dict = {}


def sparse_mla_attention_gb300(
    q: torch.Tensor,
    bank_ptr: int,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sinks: torch.Tensor,
    scale: torch.Tensor,
    vscale: torch.Tensor,
    out: torch.Tensor | None,
    *,
    epi: str = "stm",
    positions: torch.Tensor | None = None,
    rope_table: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    pdl: bool = False,
    work_counter: torch.Tensor | None = None,
    counter_is_zero: bool = False,
) -> None:
    """Attention of ``q`` ``[T, 64, 512]`` E4M3 over each token's bank rows ``indices[t, :lengths[t]]``.

    ``bank_ptr`` is the base address of the ``[R, 512]`` E4M3 bank rows; ``indices`` is ``[T, W]`` int32 with
    W <= 640 and a row stride that is a multiple of 64 (entries past the length are ignored), ``lengths``
    ``[T]`` int32; ``sinks`` ``[64]`` FP32 logits; ``scale`` FP32 q_dequant * kv_dequant * softmax_scale *
    log2(e) and ``vscale`` FP32 kv_dequant. ``epi="stm"`` writes ``out`` ``[T, 64, 512]`` BF16.

    ``epi="rope_mxfp8"`` writes ``grouped_output_mxfp8``'s input instead, bit for bit what
    ``inverse_rope_mxfp8(out, positions, rope_table, 8)`` gives on the BF16 O: ``out_fp8`` E4M3 ``[8, T, 4096]`` and
    ``out_scale`` uint8 ``[8 * align128(T) * 128]``, per group the CUTLASS-swizzled UE8M0 scales of 1x32 blocks
    (padding rows zero), from ``positions`` int32 ``[T]`` and the layer's inverse-RoPE ``rope_table`` FP32
    ``[max_pos, 2, 32]`` (cos, sin).

    Align Q and indices to 16 bytes. Require 1 <= W <= min(row stride, 640) and 0 <= lengths[t] <= W.
    The kernel reads unit-stride lengths. The caller must bound each length before launch.
    On SM103, ``rope_mxfp8`` with 32-byte aligned ``out_fp8`` selects direct stores.
    Widths up to 128 select SWA. Wider lists select the global kernel.
    The global kernel uses dynamic scheduling with ``work_counter`` and at least 512 tokens.
    Supply a private 32-bit integer on the query device for each concurrent launch. The kernel returns it to zero.
    Set ``counter_is_zero`` only if the caller guarantees zero on each launch and replay.
    Static schedules ignore both arguments.

    ``pdl``: launch with a programmatic edge to the preceding kernel; the kernel's setup runs before it waits for
    that kernel, and it releases its dependents after its last store.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import kernel_gb300 as _k

    tokens = q.shape[0]
    if q.dtype != torch.float8_e4m3fn or q.shape[1:] != (_k.HEADS, _k.DIM) or not q.is_contiguous():
        raise ValueError("Q must be a contiguous [T, 64, 512] E4M3 tensor")
    if epi not in ("stm", "rope_mxfp8"):
        raise ValueError("epi must be 'stm' or 'rope_mxfp8'")
    if bank_ptr % 16:
        raise ValueError("bank_ptr must be 16-byte aligned")
    if indices.dtype != torch.int32 or indices.dim() != 2 or indices.shape[0] < tokens:
        raise ValueError("indices must be an int32 [T, W] tensor")
    width = indices.stride(0)
    logical_width = indices.shape[1]
    # The kernel copies each list in whole tiles of KEYS entries.
    if (
        indices.stride(1) != 1
        or width % _k.KEYS
        or not 0 < logical_width <= min(width, _k.LIST_COLS)
    ):
        raise ValueError(
            f"indices require unit column stride, row stride divisible by {_k.KEYS}, "
            f"and 1 <= width <= min(row stride, {_k.LIST_COLS}). "
            f"Got shape {tuple(indices.shape)}, stride {indices.stride()}"
        )
    if q.data_ptr() % 16 or indices.data_ptr() % 16:
        raise ValueError("Q and indices must be 16-byte aligned")
    if (
        lengths.dtype != torch.int32
        or lengths.ndim != 1
        or lengths.shape[0] < tokens
        or lengths.stride(0) != 1
    ):
        raise ValueError(
            f"lengths require int32, rank 1, unit stride and at least {tokens} entries. "
            f"Got {lengths.dtype}, shape {tuple(lengths.shape)}, stride {lengths.stride()}"
        )
    rope = epi == "rope_mxfp8"
    scale_m = (tokens + 127) // 128 * 128
    if rope:
        if (
            positions is None
            or positions.dtype != torch.int32
            or positions.shape[0] < tokens
            or not positions.is_contiguous()
        ):
            raise ValueError("rope_mxfp8 needs int32 positions [T]")
        if (
            rope_table is None
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
            or rope_table.numel() % 64
        ):
            raise ValueError("rope_mxfp8 needs the FP32 [max_pos, 2, 32] inverse-RoPE table")
        if (
            out_fp8 is None
            or out_fp8.dtype != torch.float8_e4m3fn
            or tuple(out_fp8.shape) != (8, tokens, 4096)
            or not out_fp8.is_contiguous()
        ):
            raise ValueError("rope_mxfp8 needs out_fp8 E4M3 [8, T, 4096]")
        if (
            out_scale is None
            or out_scale.dtype != torch.uint8
            or out_scale.numel() != 8 * scale_m * 128
            or not out_scale.is_contiguous()
        ):
            raise ValueError("rope_mxfp8 needs out_scale uint8 [8 * align128(T) * 128]")
        for t_ in (out_fp8, out_scale):
            if t_.data_ptr() % 16:
                raise ValueError("rope_mxfp8 outputs must be 16-byte aligned")
    # A strided view may end at the last logical index. Only materialize padding
    # when a whole-tile load could cross the allocation. Never read lengths on the host.
    padding = -logical_width % _k.KEYS
    if padding:
        end = indices.storage_offset() + (tokens - 1) * width + logical_width + padding
        if end * indices.element_size() > indices.untyped_storage().nbytes():
            indices = torch.nn.functional.pad(indices[:tokens], (0, padding), value=-1)
            width = indices.stride(0)
    gmem = cute.AddressSpace.gmem
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    major, minor = torch.cuda.get_device_capability(q.device)
    arch = f"sm_{major}{minor}"
    # Both direct epilogues store 32 bytes per instruction. A sliced output can
    # meet the TMA contract without meeting this stronger alignment.
    direct = rope and (major, minor) == (10, 3) and out_fp8.data_ptr() % 32 == 0
    dyn_steal = False
    if not direct:
        kernel = _k.SparseMlaAttentionGB300
        options = dict(epi=epi)
    elif logical_width <= _k.SparseMlaSwa128SM103.list_cols:
        kernel = _k.SparseMlaSwa128SM103
        options = {}
    else:
        kernel = _k.SparseMlaGlobalSM103
        dyn_steal = tokens >= kernel.min_dynamic_tokens and work_counter is not None
        options = dict(dyn_steal=dyn_steal)
    inputs = (
        make_ptr(cutlass.Float8E4M3FN, q.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, bank_ptr, gmem, assumed_align=16),
        make_ptr(cutlass.Int32, indices.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Int32, lengths.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Float32, sinks.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Float32, scale.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Float32, vscale.data_ptr(), gmem, assumed_align=4),
    )
    outputs = (
        make_ptr(cutlass.Int32, (positions if rope else lengths).data_ptr(), gmem, assumed_align=4),
        make_ptr(
            cutlass.Float32, (rope_table if rope else scale).data_ptr(), gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Uint8,
            (out_fp8 if rope else q).data_ptr(),
            gmem,
            assumed_align=32 if direct else 16,
        ),
        make_ptr(cutlass.Float32, (out_scale if rope else scale).data_ptr(), gmem, assumed_align=4),
    )
    launch = (
        cutlass.Int32(tokens),
        cutlass.Int32(width),
        cutlass.Int32(scale_m),
        cutlass.Int32(min(tokens, sms)),
        cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    if direct:
        # Static specializations never dereference this argument.
        counter_or_placeholder = lengths
        if dyn_steal:
            if (
                work_counter.dtype not in (torch.uint32, torch.int32)
                or work_counter.device != q.device
                or work_counter.numel() != 1
            ):
                raise ValueError("work_counter must be one 32-bit integer on the Q device")
            counter_or_placeholder = work_counter
        args = (
            *inputs,
            *outputs,
            make_ptr(cutlass.Int32, counter_or_placeholder.data_ptr(), gmem, assumed_align=4),
            *launch,
        )
    else:
        out_ptr = make_ptr(
            cutlass.BFloat16, (out_fp8 if rope else out).data_ptr(), gmem, assumed_align=16
        )
        args = (*inputs, out_ptr, *outputs, *launch)
    key = (arch, kernel, epi, bool(pdl), dyn_steal)
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the sm_103 sparse MLA kernel before CUDA graph capture")
        op = kernel(arch, pdl=pdl, **options)
        fn = _COMPILED[key] = cute.compile(op, *args)
    if dyn_steal and not counter_is_zero:
        # Standalone calls must capture the reset. Staging clears the counter
        # before the dependency wait completes and needs no intervening fill.
        work_counter.zero_()
    fn(*args)
