# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this target's native ops, built from its csrc/.

The loader imports this module right after the target is found in the family library, so a fake for an op the
library does not define fails the load.
"""

import torch

# The target's own torch namespace, where its csrc/ registers its ops (TRTLLM_MV2_TORCH_NS); named here so the fakes
# do not depend on the family's routing.
_NS = "mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_103_tp4"


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_router_tc_rows")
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


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_producer_nvfp4_idxk")
def _producer_nvfp4_idxk_fake(
    packed,
    kv_data,
    kv_scale,
    index_k,
    out_cache_loc,
    kv_quant_scale,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    pdl,
    early,
):
    t = packed.shape[0]
    return [
        packed.new_empty((t, 16, 128), dtype=torch.float8_e4m3fn),
        packed.new_empty((t, 1, 128), dtype=torch.float8_e4m3fn),
    ]


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_draft_ar_norm")
def _draft_ar_norm_fake(
    x, residual, weight, eps, weight_bias, ws_uc, ws_mc_ptr, flags, rank, world, maxt, pdl
):
    return torch.empty_like(x)


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_sparse_decode_lc")
def _sparse_decode_lc_fake(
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
    use_pdl,
    btsmem,
):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_select_token_major")
def _select_token_major_fake(scores, row_n, out, rows_per_head, heads, release_dependents):
    return None


@torch.library.register_fake(f"{_NS}::minimax_m31_tp4_topp_renorm_resident")
def _topp_renorm_resident_fake(probs, top_p, workspace, out, ctas_per_row):
    return None


def _host_query(name: str) -> None:
    """Ops that answer a host-side question at setup (workspace size, CTAs per row); tracing never runs them."""

    def fake(*args, **kwargs):
        raise NotImplementedError(f"{_NS}::{name} is a setup-time query; call it outside tracing")

    torch.library.register_fake(f"{_NS}::{name}")(fake)


_host_query("minimax_m31_tp4_topp_renorm_resident_ctas")
_host_query("minimax_m31_tp4_topp_renorm_resident_ws_bytes")
