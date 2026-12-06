# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA top-k index -> KV-pool slot remap of a generation step as a PDL kernel (SM103).

The DSA backend's grouped remap (``transform_local_topk_and_prepare_pool_view_grouped``) maps each full-indexer
layer's top-k token positions to global KV-pool slots for every member of its indexer-share group with the C++
``convertReqIndexToGlobalGroupedKernel``: ``out[g, t, c] = block_table[req[t], tok // B] * F + tok % B +
layer_ids[g] * B`` for ``tok = topk[t, c]``, -1 for a negative token, a block past the table or a negative table
entry. That kernel launches without PDL, so on the decode step's chain it starts only after the top-k ended (nsys,
DEP32 c4: +1.0 us launch gap, then 2.0 us) and the sparse MLA behind it launches late too.

``convert_grouped`` is the same integer map in one Triton kernel launched with PDL: it waits (``griddepcontrol.wait``)
before its first load, releases its dependents right after, then maps and stores. Every output is the C++ kernel's by
construction (the same int32 arithmetic on the same inputs, same grid: one program per (token, 256 columns, member)),
checked equal on random and edge inputs. Generation calls only; every other call (context, no
PDL, unexpected dtypes / ranks) runs the C++ op.
"""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

_BLOCK = 256
_engaged = {"cv": 0}


@triton.jit
def _convert_grouped_kernel(
    req_ptr,
    bt_ptr,
    ti_ptr,
    lid_ptr,
    out_ptr,
    n_topk,
    max_blocks,
    block_size,
    stride_factor,
    bt_s0,
    bt_s1,
    ti_s0,
    ti_s1,
    out_sg,
    out_s0,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    t = tl.program_id(0)
    cb = tl.program_id(1)
    g = tl.program_id(2)
    if PDL:
        # Every input is a predecessor's output or a step input: nothing is read before the wait.
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    col = cb * BLOCK + tl.arange(0, BLOCK)
    live = col < n_topk
    req = tl.load(req_ptr + t).to(tl.int64)
    tok = tl.load(ti_ptr + t.to(tl.int64) * ti_s0 + col.to(tl.int64) * ti_s1, mask=live, other=-1)
    layer = tl.load(lid_ptr + g)
    blk = tok // block_size
    ok = (tok >= 0) & (blk < max_blocks)
    base = tl.load(bt_ptr + req * bt_s0 + blk.to(tl.int64) * bt_s1, mask=live & ok, other=-1)
    res = tl.where(
        ok & (base >= 0), base * stride_factor + (tok % block_size + layer * block_size), -1
    )
    tl.store(out_ptr + g.to(tl.int64) * out_sg + t.to(tl.int64) * out_s0 + col, res, mask=live)


def convert_grouped(
    req_idx, block_table, topk_indices, block_size: int, stride_factor: int, layer_ids
) -> torch.Tensor:
    """``torch.ops.trtllm.convert_req_index_to_global_grouped`` (same arguments, same output) with PDL."""
    num_tokens, n_topk, group = req_idx.shape[0], topk_indices.shape[1], layer_ids.shape[0]
    out = torch.empty((group, num_tokens, n_topk), dtype=torch.int32, device=topk_indices.device)
    if num_tokens == 0 or n_topk == 0 or group == 0:
        return out
    _convert_grouped_kernel[(num_tokens, triton.cdiv(n_topk, _BLOCK), group)](
        req_idx,
        block_table,
        topk_indices,
        layer_ids,
        out,
        n_topk,
        block_table.shape[1],
        block_size,
        stride_factor,
        block_table.stride(0),
        block_table.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK=_BLOCK,
        PDL=True,
        num_warps=_BLOCK // 32,
        launch_pdl=True,
    )
    return out


def _usable(req_idx, block_table, topk_indices, layer_ids) -> bool:
    return (
        all(
            x.is_cuda and x.dtype == torch.int32
            for x in (req_idx, block_table, topk_indices, layer_ids)
        )
        and req_idx.dim() == 1
        and block_table.dim() == 2
        and topk_indices.dim() == 2
        and layer_ids.dim() == 1
        and req_idx.is_contiguous()
        and layer_ids.is_contiguous()
    )


def install_pdl_index_convert() -> bool:
    """Route the DSA backend's grouped remap of generation calls through ``convert_grouped`` (idempotent)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import backend as dsa_backend

    builtin = dsa_backend.transform_local_topk_and_prepare_pool_view_grouped
    if getattr(builtin, "_la5_cv", False):
        return True

    def grouped(topk_indices, attn_metadata, layer_ids, page_index_scale, is_generation=False):
        if not is_generation or not get_env_enable_pdl():
            return builtin(topk_indices, attn_metadata, layer_ids, page_index_scale, is_generation)
        assert topk_indices.dtype == torch.int32
        attn_metadata._ensure_pool_view_cached()
        block_table = attn_metadata._cached_block_table_gen
        req_idx = attn_metadata._cached_req_idx_gen
        if not _usable(req_idx, block_table, topk_indices, layer_ids):
            return builtin(topk_indices, attn_metadata, layer_ids, page_index_scale, is_generation)
        tpb = attn_metadata._cached_tokens_per_block
        _engaged["cv"] += 1
        if _engaged["cv"] == 1:
            # warning level: the one line that shows the PDL remap engaged in runs logging at WARNING
            logger.warning(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: DSA top-k -> KV-pool slot remap as a PDL kernel, "
                f"{topk_indices.shape[0]} rows x {layer_ids.shape[0]} layers"
            )
        return convert_grouped(
            req_idx, block_table, topk_indices, tpb, page_index_scale * tpb, layer_ids
        )

    grouped._la5_cv = True
    dsa_backend.transform_local_topk_and_prepare_pool_view_grouped = grouped
    return True
