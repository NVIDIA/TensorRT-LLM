# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Uniform six-token verification on the NVFP4 DEP generation target."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.attention.mla_decode_plan import compile_dep_generation, run_dep_generation
from .dsa_prefill_share import disagg_role


def supports_dep_mapping(mapping) -> bool:
    return (
        mapping is not None
        and mapping.pp_size == 1
        and mapping.enable_attention_dp
        and mapping.tp_size in (24, 28, 32, 40)
        and (not mapping.moe_tp_ep_user_specified or mapping.moe_ep_size == mapping.tp_size)
    )


def _qualified_verify_rows(tp_size: int, rows: int) -> bool:
    return (tp_size in (24, 28) and 120 <= rows <= 216) or (
        tp_size in (28, 32, 40) and 60 <= rows <= 96
    )


# Compiled handles are per CUDA device. A first capture on an unprepared device uses native FMHA.
_PREPARED = {}


def prepare_dep_sparse_mla(device: torch.device):
    """Prepare the specialization in eager warmup and reuse its handle during graph capture."""
    if device in _PREPARED:
        return _PREPARED[device]
    if torch.cuda.is_current_stream_capturing():
        return None
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor, properties.multi_processor_count) != (10, 3, 152):
        kernel = None
    else:
        try:
            from cutlass.experimental import task_scheduling  # noqa: F401
            from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel  # noqa: F401
        except ImportError:
            kernel = None
        else:
            kernel = compile_dep_generation(device)
    _PREPARED[device] = kernel
    return kernel


def try_dep_sparse_mla(metadata, layer_idx, quant, indices, scale1, scale2, out) -> bool:
    manager = metadata.kv_cache_manager
    if (
        manager is None
        or not supports_dep_mapping(manager.mapping)
        or getattr(manager, "use_fp4", False)
        or disagg_role() != "generation"
    ):
        return False
    rows = out.shape[0]
    lengths = metadata.kv_lens_cuda_runtime
    if (
        not _qualified_verify_rows(manager.mapping.tp_size, rows)
        or rows != 6 * metadata.num_seqs
        or lengths.shape != (metadata.num_seqs,)
        or getattr(metadata, "is_ragged_verify", False)
        or metadata.is_spec_dec_tree
        or metadata.num_contexts
        or metadata.is_cross
        or quant is None
        or quant.shape != (rows, 128, 576)
        or quant.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or not quant.is_contiguous()
        or indices.shape != (rows, 2048)
        or indices.dtype != torch.int32
        or indices.stride(1) != 1
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or scale1 is None
        or scale2 is None
        or scale1.shape != (2,)
        or scale2.shape != (1,)
        or scale1.dtype != torch.float32
        or scale2.dtype != torch.float32
        or out.device.type != "cuda"
        or out.shape != (rows, 128 * 512)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or not scale1.is_contiguous()
        or not scale2.is_contiguous()
        or out.device != quant.device
        or quant.device != lengths.device
        or lengths.device != indices.device
        or indices.device != scale1.device
        or scale1.device != scale2.device
    ):
        return False
    metadata._ensure_pool_view_cached()
    pool = (
        manager.k31_layer_latent(layer_idx)
        if getattr(manager, "_k31_layer_latents", False)
        else metadata._cached_pool_view
    )
    if (
        pool is None
        or pool.device != out.device
        or pool.shape[-1] != 576
        or not pool.is_contiguous()
        or pool.dtype not in (torch.uint8, torch.int8, torch.float8_e4m3fn)
    ):
        return False
    if prepare_dep_sparse_mla(out.device) is None:
        return False
    k31_dep_sparse_mla(
        quant.view(torch.float8_e4m3fn),
        pool.view(torch.float8_e4m3fn),
        indices,
        lengths,
        scale1,
        scale2,
        out,
    )
    return True


class K31DepSparseMla(OpWrapper):
    """Ordered sparse attention over a native E4M3 pool for six queries per request.

    Each query attends through its causal prefix of at most 2048 physical indices. Missing
    physical rows within that prefix supply zero K/V, as in the native generation FMHA.
    The 128-head FP8 query and BF16 output retain their physical strides, including padding
    heads. The RoPE op supplies the FP32 softmax and output scales on device.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="10-request verification and a partially populated Top-K", spec=dict(batch=10)),
        Cell(
            why="12-request single-wave verification and a partially populated Top-K",
            spec=dict(batch=12),
        ),
        Cell(why="13-request verification and a partially populated Top-K", spec=dict(batch=13)),
        Cell(why="20-request verification and a partially populated Top-K", spec=dict(batch=20)),
        Cell(why="first width above two waves of two-CTA tiles", spec=dict(batch=26)),
        Cell(why="192-row verification with an inactive request", spec=dict(batch=32)),
        Cell(why="216-row verification with a partially populated Top-K", spec=dict(batch=36)),
    )

    def __call__(self, query, pool, indices, lengths, softmax_scale, output_scale, out):
        kernel = compile_dep_generation(query.device)
        run_dep_generation(kernel, query, pool, indices, lengths, softmax_scale, output_scale, out)
        return out

    def reference(self, query, pool, indices, lengths, softmax_scale, output_scale, out):
        # The caller owns the output. Entirely inactive requests leave their storage untouched.
        rows, heads, _ = query.shape
        kv = pool.view(torch.uint8).reshape(-1, 576)
        for row in range(rows):
            limit = min(2048, int(lengths[row // 6]) - 5 + row % 6)
            if limit <= 0:
                continue
            selected = indices[row, :limit].long()
            values = kv[selected.clamp_min(0)].view(torch.float8_e4m3fn).float()
            values = torch.where(selected[:, None] >= 0, values, 0.0)
            scores = (query[row].float() @ values.T) * softmax_scale[0]
            out.view(rows, heads, 512)[row] = (
                scores.softmax(dim=-1) @ values[:, :512]
            ) * output_scale
        return out


k31_dep_sparse_mla = K31DepSparseMla()
