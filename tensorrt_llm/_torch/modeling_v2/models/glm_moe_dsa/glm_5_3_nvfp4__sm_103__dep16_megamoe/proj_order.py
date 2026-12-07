# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 DSA token-wise projections with ``q_b_proj`` right behind the q_a norm (this target's attention layers).

The built-in ``forward_dsa_proj`` runs, on the main stream, ``q_a_layernorm`` -> (join the aux stream's
``kv_a_layernorm``) -> ``torch.cat([compressed_kv, k_pe])`` -> ``q_b_proj``. The cat is a PyTorch kernel without a
programmatic (PDL) launch, so ``q_b_proj`` -- a 67 MB weight stream on ``stream_gemm`` here, which issues its weight
ring before its dependency wait -- cannot launch until the cat has finished, and pays its full HBM ramp in series.

Here ``q_b_proj`` runs inside the main-stream branch right after ``q_a_layernorm`` (its only input), and the cat runs
on the aux stream right after ``kv_a_layernorm`` (its input), before the same join. The same kernels on the same
inputs: outputs are bit for bit the built-in ones. Everything after the projections is the built-in path.
"""

from typing import List

import torch

from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm.logger import logger

_PATCHED = False


def _forward_dsa_proj_qb_first(
    self, position_ids, hidden_states, attn_metadata
) -> List[torch.Tensor]:
    from tensorrt_llm._torch.attention.backends.sparse.dsa.module import should_use_short_mha

    assert self.mqa is not None, "DSA is only supported in MQA mode"
    q, compressed_kv, k_pe = self.kv_a_proj_with_mqa(hidden_states).split(
        [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], -1
    )

    def _q_branch():
        q_norm, qr = self._q_a_layernorm_maybe_fused(q, return_norm_out=True)
        return self.q_b_proj(q_norm), qr

    def _kv_branch():
        kv = self.kv_a_layernorm(compressed_kv)
        return kv, torch.concat([kv, k_pe], dim=-1)

    (q, qr), (compressed_kv, latent_cache) = maybe_execute_in_parallel(
        _q_branch, _kv_branch, self.ln_events[0], self.ln_events[1], self.aux_stream
    )

    use_short_mha_for_ctx = should_use_short_mha(self, attn_metadata, position_ids)
    if use_short_mha_for_ctx and attn_metadata.num_generations == 0:
        return [q, compressed_kv, k_pe, latent_cache]
    if self.mqa.indexer is None:
        return [q, compressed_kv, k_pe, latent_cache]
    q_fp8, k_fp8, k_scale, weights, q_scale = self.mqa.indexer.pre_indexer_proj(
        qr, hidden_states, position_ids
    )
    return [q, compressed_kv, k_pe, latent_cache, q_fp8, k_fp8, k_scale, weights, q_scale]


def _install() -> None:
    """Route ``forward_dsa_proj`` (both its eager caller and the custom-op caller hold it by name) through a dispatcher
    that takes the reordered form for layers this target marked, and the built-in for every other layer."""
    global _PATCHED
    if _PATCHED:
        return
    from tensorrt_llm._torch.attention.backends.sparse.dsa import custom_ops as dsa_ops
    from tensorrt_llm._torch.attention.backends.sparse.dsa import module as dsa_module

    builtin = dsa_module.forward_dsa_proj

    def forward_dsa_proj(self, position_ids, hidden_states, attn_metadata):
        if getattr(self, "_qb_before_cat", False):
            return _forward_dsa_proj_qb_first(self, position_ids, hidden_states, attn_metadata)
        return builtin(self, position_ids, hidden_states, attn_metadata)

    forward_dsa_proj.__doc__ = builtin.__doc__
    dsa_module.forward_dsa_proj = forward_dsa_proj
    dsa_ops.forward_dsa_proj = forward_dsa_proj
    _PATCHED = True


def enable_qb_before_cat(model: torch.nn.Module) -> int:
    """Mark every DSA MLA layer of ``model`` with the built-in projection layout (fused [q_a | kv_a], a q_b
    projection, an aux stream) for the reordered projections; returns the number of layers."""
    from tensorrt_llm._torch.attention.mla import MLA

    count = 0
    for module in model.modules():
        if not isinstance(module, MLA):
            continue
        sparse = getattr(getattr(module, "mqa", None), "sparse_params", None)
        if (
            getattr(sparse, "algorithm", None) != "dsa"
            or getattr(module, "is_lite", True)
            or not getattr(module, "fuse_qkv_a_proj", False)
            or getattr(module, "q_b_proj", None) is None
        ):
            continue
        module._qb_before_cat = True
        count += 1
    if count:
        _install()
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16: q_b_proj ahead of the latent concat on {count} DSA layers"
        )
    return count


__all__ = ["enable_qb_before_cat"]
