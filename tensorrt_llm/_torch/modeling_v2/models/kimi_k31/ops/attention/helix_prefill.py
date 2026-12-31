# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helix sparse MLA (DSA) prefill of the general target's context rows.

Under Helix CP every rank receives the whole context chunk, but a context token's latent KV and indexer key are
stored only on the rank that owns the token's KV page (``helix_context_local_slots``; page ``b`` belongs to rank
``b % cp_size``). The prefill therefore cannot read a request's tokens back from the paged cache, and it does not
take the Helix decode path (:func:`helix.helix_mla_attention`), whose CP combine merges partial attention over
key shards. Instead (:func:`forward_context_sparse_attn_helix`):

* the chunk's own latent KV and indexer keys come from this pass's projections, which every rank holds for every
  context token;
* every rank scores every context row in the engine indexer over the chunk's keys (the same Top-K on every rank);
* each rank runs the absorbed sparse attention for its own ``num_heads_tp / cp_size`` heads
  (:data:`helix_sparse_prefill_mla`, FlashMLA) over the chunk's latent KV.

A request with cached tokens (chunked prefill, block reuse) is not supported yet: its history is stored owner-only
across the ranks.

The rank's head shard of the output is the input of the Helix output projection (row-parallel over TP x CP), so
context rows skip the Helix combine. Only a deployment with Helix CP imports this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.helix_prefill_kv import (
    copy_head_rows,
    rebase_topk_to_compact_kv,
)
from tensorrt_llm._utils import nvtx_range

try:
    from tensorrt_llm.flash_mla import flash_mla_sparse_fwd
except ImportError:
    flash_mla_sparse_fwd = None

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

#: Query head counts FlashMLA sparse prefill runs, smallest first.
FLASH_MLA_HEADS = (64, 128)
#: The Top-K width FlashMLA sparse prefill takes must be a multiple of its kernel's Top-K block: 64 for the 64-head
#: kernel, 128 for the 128-head one. A multiple of 128 suits both.
FLASH_MLA_TOPK_BLOCK = 128


def _flash_mla_heads(heads: int) -> int:
    """The FlashMLA sparse prefill head count that ``heads`` query heads pad to."""
    for padded in FLASH_MLA_HEADS:
        if heads <= padded:
            return padded
    raise NotImplementedError(
        f"Helix DSA prefill runs at most {FLASH_MLA_HEADS[-1]} query heads per rank, not {heads}"
    )


class HelixSparsePrefillMLA(OpWrapper):
    """One rank's heads of the absorbed sparse MLA over a compact BF16 latent KV.

    ``q_heads`` ``[n, H, qk_nope + qk_rope]``, ``w_uk`` ``[H, kv_lora, qk_nope]`` (K absorption),
    ``w_uv`` ``[H, v_head, kv_lora]`` (V absorption), ``kv`` ``[rows, 1, kv_lora + qk_rope]`` BF16 and
    ``indices`` ``[n, 1, K]`` int32 rows of ``kv`` (-1 = none); writes ``out`` ``[n, H, v_head]``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(
            why=f"Kimi K3.1's 96 heads over Helix CP {cp}",
            spec=dict(heads=96 // cp, nope=128, rope=64, kv_lora=512, v_head=128, topk=2048),
        )
        for cp in (2, 4, 8)
    )
    note = (
        "FlashMLA sparse prefill runs 64 or 128 query heads per call: the padding heads are computed and dropped, "
        "so a rank with fewer heads pays for 64 (every K3.1 cell: 48 heads or fewer)."
    )

    def __call__(
        self,
        q_heads: torch.Tensor,
        w_uk: torch.Tensor,
        w_uv: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        n, heads, _ = q_heads.shape
        kv_lora, nope = w_uk.shape[1], w_uk.shape[2]
        q_nope, q_pe = q_heads.split([nope, q_heads.shape[2] - nope], dim=-1)
        # FlashMLA computes every head independently and the padding heads' outputs are sliced off below; they are
        # zeroed so the kernel never reads uninitialized memory.
        q_concat = q_heads.new_empty(n, _flash_mla_heads(heads), kv.shape[-1])
        q_concat[:, heads:].zero_()
        bmm_out(
            q_nope.transpose(0, 1),
            w_uk.transpose(1, 2),
            q_concat[:, :heads, :kv_lora].transpose(0, 1),
        )
        copy_head_rows(q_pe, q_concat[:, :heads, kv_lora:])
        # A Top-K width off the block (a user index_topk) is padded with unused (-1) indices.
        topk = indices.shape[-1]
        padded_topk = -(-topk // FLASH_MLA_TOPK_BLOCK) * FLASH_MLA_TOPK_BLOCK
        if padded_topk != topk:
            indices = torch.nn.functional.pad(indices, (0, padded_topk - topk), value=-1)
        latent = flash_mla_sparse_fwd(q_concat, kv, indices, softmax_scale)[0]
        bmm_out(latent[:, :heads].transpose(0, 1), w_uv.transpose(1, 2), out.transpose(0, 1))
        return out

    def reference(
        self,
        q_heads: torch.Tensor,
        w_uk: torch.Tensor,
        w_uv: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Per row: softmax over the selected rows of the absorbed query's scores, then the V absorption. ``out``
        is ignored (the result is returned)."""
        kv_lora, nope = w_uk.shape[1], w_uk.shape[2]
        with true_fp32_matmul():
            q_nope, q_pe = q_heads.float().split([nope, q_heads.shape[2] - nope], dim=-1)
            query = torch.cat((torch.einsum("nhd,hkd->nhk", q_nope, w_uk.float()), q_pe), dim=-1)
            rows = kv.float().squeeze(1)
            result = torch.empty(
                q_heads.shape[0],
                q_heads.shape[1],
                w_uv.shape[1],
                dtype=torch.float32,
                device=q_heads.device,
            )
            for row, selected in enumerate(indices.squeeze(1).long()):
                keys = rows[selected[selected >= 0]]
                probs = (query[row] @ keys.T * softmax_scale).softmax(-1)
                latent = probs @ keys[:, :kv_lora]
                result[row] = torch.einsum("hk,hvk->hv", latent, w_uv.float())
        return result.to(q_heads.dtype)


helix_sparse_prefill_mla = HelixSparsePrefillMLA()


def _check_supported(
    mla: nn.Module,
    attn_metadata: "DSAtrtllmAttentionMetadata",
    indexer_intermediates: List[torch.Tensor],
) -> None:
    if flash_mla_sparse_fwd is None:
        raise NotImplementedError("Helix DSA prefill needs FlashMLA sparse prefill")
    indexer = mla.mqa.indexer
    if indexer is None or not indexer_intermediates:
        raise NotImplementedError("Helix DSA prefill needs this layer's own indexer Top-K")
    if indexer.use_fp4 or getattr(indexer, "use_bf16", False):
        raise NotImplementedError("Helix DSA prefill needs FP8 indexer keys")
    if getattr(mla.mqa, "has_fp4_kv_cache", False) or mla.kv_cache_dtype in (
        "fp8_ds_mla",
        "nvfp4_ds_mla",
    ):
        raise NotImplementedError("Helix DSA prefill supports BF16 and per-tensor FP8 KV caches")
    if getattr(mla.mqa, "has_fp8_kv_cache", False) and not _kv_scale_is_unity(mla.mqa):
        raise NotImplementedError("Helix DSA prefill needs a unit FP8 KV scale")
    if attn_metadata.helix_context_local_slots is None:
        raise RuntimeError("Helix DSA prefill needs the owner-only context KV slots")


def _kv_scale_is_unity(backend: "DSATrtllmAttention") -> bool:
    """The DSA backend's latent append quantizes FP8 with scale 1; the gathered history and the chunk's FP8 round
    trip assume the same. Checked once per layer (one host read, in the eager prefill)."""
    cached = getattr(backend, "_helix_prefill_unity_kv_scale", None)
    if cached is None:
        scale = backend.kv_scale_orig_quant
        cached = (
            bool(float(scale.reshape(-1)[0].item()) == 1.0)
            if torch.is_tensor(scale)
            else scale == 1.0
        )
        backend._helix_prefill_unity_kv_scale = cached
    return cached


@nvtx_range("k31_helix_sparse_prefill")
def forward_context_sparse_attn_helix(
    mla: nn.Module,
    q: torch.Tensor,
    latent_cache: torch.Tensor,
    attn_metadata: "DSAtrtllmAttentionMetadata",
    output: torch.Tensor,
    indexer_intermediates: List[torch.Tensor],
) -> torch.Tensor:
    """Helix sparse MLA prefill of the context rows of ``mla`` (a ``K31MLA`` under Helix; see the module docstring).

    ``q`` ``[T, num_heads_tp * (qk_nope + qk_rope)]`` and ``latent_cache`` ``[T, kv_lora + qk_rope]`` hold every
    context token of the batch; writes this rank's head shard ``[T, num_heads_tp_cp * v_head]`` into ``output``.
    """
    _check_supported(mla, attn_metadata, indexer_intermediates)
    num_tokens = q.shape[0]
    num_contexts = attn_metadata.num_contexts
    if any(attn_metadata.kv_cache_params.num_cached_tokens_per_seq[:num_contexts]):
        raise NotImplementedError(
            "Helix DSA prefill of requests with cached tokens (chunked prefill, block reuse) is not supported yet"
        )

    # Owner-only append of the chunk's latent KV. The kernel also applies RoPE (K3.1's identity table) to q_pe and to
    # k_pe in latent_cache, in place, for every token. q holds the layer's unpadded heads.
    mla.mqa.mla_rope_append_paged_kv_assign_q(
        q, latent_cache, attn_metadata, is_generation=False, num_heads=mla.num_heads_tp
    )

    # Request-local Top-K of every context row over the chunk's keys.
    topk = mla.mqa.indexer.forward_from_projected(
        attn_metadata, q, indexer_intermediates, is_generation=False
    )

    # The attention reads the values the cache stores (FP8 round trip, unit scale).
    chunk_kv = latent_cache[:num_tokens]
    if getattr(mla.mqa, "has_fp8_kv_cache", False):
        chunk_kv = chunk_kv.to(torch.float8_e4m3fn).to(torch.bfloat16)
    kv = chunk_kv.contiguous().unsqueeze(1)
    indices = rebase_topk_to_compact_kv(
        topk[:num_tokens], attn_metadata.req_idx_per_token[:num_tokens], attn_metadata.ctx_kv_indptr
    )

    heads = mla.num_heads_tp_cp
    first = mla.mapping.cp_rank * heads
    q_heads = q.view(num_tokens, mla.num_heads_tp, mla.qk_head_dim)[:, first : first + heads]
    # Under Helix v_b_proj holds this rank's heads only (the weight loader slices them).
    w_uv = mla.v_b_proj
    assert w_uv.shape[0] == heads, (tuple(w_uv.shape), heads)
    helix_sparse_prefill_mla(
        q_heads,
        mla.k_b_proj_trans[first : first + heads],
        w_uv,
        kv,
        indices,
        mla.softmax_scale,
        output.view(num_tokens, heads, mla.v_head_dim),
    )
    return output
