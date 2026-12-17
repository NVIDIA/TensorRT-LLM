# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this target's native ops, built from its csrc/.

The loader imports this module right after the target is found in the family library, so a fake for an op the
library does not define fails the load.
"""

import torch

# The target's own torch namespace, where its csrc/ registers its ops (TRTLLM_MV2_TORCH_NS); named here so the fakes
# do not depend on the family's routing.
_NS = "mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_tp8"


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_router_tc_rows")
def _router_tc_rows_fake(x, w, sf_scale, pdl):
    m, k = x.shape
    out = x.new_empty((m, w.shape[0]), dtype=torch.float32)
    if sf_scale is None:
        return [out]
    return [
        out,
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty((m * (k // 16),), dtype=torch.uint8),
    ]


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_draft_splitk_seq")
def _draft_splitk_seq_fake(x, w, y, split, pdl):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_draft_od_seq")
def _draft_od_seq_fake(x, w, y, pdl, flags, ws_mc, rank, world, maxt):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_mc_allreduce_norm_ordered")
def _mc_allreduce_norm_ordered_fake(
    x,
    x2,
    residual,
    norm_w,
    eps,
    ws_uc,
    ws_mc_ptr,
    flags,
    rank,
    world,
    cluster,
    pdl,
    maxt,
    prepushed,
    opts,
    b1,
    b1_scale,
    b1_qs,
    quant,
):
    outs = [torch.empty_like(residual), torch.empty_like(residual)]
    if quant:
        m, h = residual.shape
        outs.append(residual.new_empty((m, h), dtype=torch.float8_e4m3fn))
        outs.append(residual.new_empty(((m + 127) // 128 * 128 * (h // 32),), dtype=torch.uint8))
    return outs


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_sparse_decode_lc8")
def _sparse_decode_lc8_fake(
    q,
    k,
    v,
    k_block_scale,
    v_block_scale,
    k_global_scale,
    v_global_scale,
    topk,
    block_table,
    seq_lens,
    out,
    q8,
    sf,
    num_sf_k_tiles,
    decode_query_len,
    sm_scale,
    linear_softmax,
    pdl,
    prewait,
):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_block_residual")
def _block_residual_fake(target_probs, draft, slot_ids, draft_tokens, residual, flags):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_block_emit")
def _block_emit_fake(
    target_probs, draft, slot_ids, draft_tokens, mass, flags, seed, offset, weights, accepted_len
):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_block_assemble")
def _block_assemble_fake(draft_tokens, accepted_len, emitted, out_tokens, out_counts, vocab):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp8_select_token_major")
def _select_token_major_fake(scores, row_n, out, rows_per_head, heads, release_dependents):
    return None
