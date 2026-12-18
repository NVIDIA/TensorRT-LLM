# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused GQA DSpark drafter & post-verify preparation for SM103 DEP (TP=1 drafter)."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.splitk_chunked import (
    dspark_fused_gate_up_silu_enabled,
    dspark_gate_up_swiglu_config,
    permute_gate_up_weight,
    run_chunked_splitk_swiglu,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.dspark_mlp_exchange import (
    exchange_mlp_columns,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.k31_dspark_gqa_ops import (
    DSPARK_SWA_MAX_BLOCK_SIZE,
    DSPARK_SWA_MAX_M,
    DSPARK_SWA_MAX_WINDOW,
    K31DSparkSwaScratch,
    K31GqaBlockPlacement,
    _allreduce_tp_size,
    _fused_add_rmsnorm,
    build_layer_pool_ptrs,
    dspark_swa_attn_enabled,
    k31_dspark_linear_ar_add_rmsnorm,
    k31_dspark_post_verify_prepare,
    k31_dspark_swa_attn,
    k31_gqa_ctx_kv_norm_rope_scatter,
    k31_gqa_qk_norm_rope_append,
    resolve_swa_tactic,
)
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
from tensorrt_llm._torch.speculative.dflash import (
    dflash_allocated_ctx_limit,
    dflash_noise_block_embedding,
    dflash_rebased_ctx_view,
)
from tensorrt_llm.logger import logger

from ..gemm.grouped_bf16_linear import k31_grouped_bf16_linear

#: Opt-in (default on) toggle for fused GQA DSpark drafter on SM103 DEP.
ENV_DEP_FUSED_DSPARK = "TRTLLM_K31_NV_DEP_FUSED_DSPARK"


def dep_fused_dspark_enabled() -> bool:
    """Whether the fused TP=1 GQA DSpark drafter is enabled on SM103 DEP (default on)."""
    return os.environ.get(ENV_DEP_FUSED_DSPARK, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _is_cuda_stream_capturing(is_cuda: bool) -> bool:
    return is_cuda and torch.cuda.is_current_stream_capturing()


def normalize_hnd_layer_caches(layer_kv_caches) -> Optional[tuple[torch.Tensor, ...]]:
    """Normalize a layer list/tuple or stacked ``[L, pages, 2, nkv, page, hd]`` cache."""
    if isinstance(layer_kv_caches, torch.Tensor):
        if layer_kv_caches.ndim != 6:
            return None
        return tuple(layer_kv_caches.unbind(0))
    if isinstance(layer_kv_caches, (list, tuple)) and layer_kv_caches:
        if all(isinstance(c, torch.Tensor) for c in layer_kv_caches):
            return tuple(layer_kv_caches)
    return None


def _linear_is_unquantized(linear: Optional[nn.Module]) -> bool:
    if linear is None:
        return False
    quant_config = getattr(linear, "quant_config", None)
    if quant_config is not None:
        layer_quant_mode = getattr(quant_config, "layer_quant_mode", None)
        if layer_quant_mode is not None and layer_quant_mode.has_any_quant(exclude_kv_cache=True):
            return False
    if getattr(linear, "_weights_created", False) and getattr(linear, "has_any_quant", False):
        return False
    return True


_DRAFT_MLP_EXCHANGE_ELEMS_PER_ROW = 4 * 14336 + 7168


def _use_direct_mlp_exchange(group, owner_rows: int) -> bool:
    """Whether ``group`` can run the disjoint direct column exchange for ``owner_rows`` rows/rank."""
    if getattr(group, "draft_column_flags", None) is None:
        return False
    output = getattr(group, "output", None)
    return output is None or output.numel() >= owner_rows * _DRAFT_MLP_EXCHANGE_ELEMS_PER_ROW


class _K31TrayDraftLogitsProcessor(nn.Module):
    """Temporary draft logits processor routing DSpark drafter LM-head projections through
    ``k31_adp_vocab_logits``.

    Uses the 4-GPU tray / attention-DP vocab-parallel head when the step's generation rows qualify,
    falling back cleanly to the wrapped ``LogitsProcessor``.
    """

    def __init__(self, inner: nn.Module, worker, draft_model, spec_metadata):
        super().__init__()
        self._inner = inner
        self._worker = worker
        self._draft_model = draft_model
        self._spec_metadata = spec_metadata

    def uniform_mlp_group(self, batch: int, block_size: int):
        """Return the KDA workspace when all four peers run the same five-token draft block."""
        spec = self._spec_metadata
        if (
            not 4 <= batch <= 12
            or block_size != 5
            or spec is None
            or spec.is_ragged_verify
            or spec.runtime_draft_len != block_size
        ):
            return None
        group = self._draft_model.model_config.extra_attrs.get("kimi_k31_nvfp4_kda_verify_group")
        draft_rows = batch * block_size
        if getattr(group, "qkvg_owner_ptrs", None) is None or group.max_rows < draft_rows:
            return None
        # Direct exchange writes disjoint intermediate + down buffers into group.output.
        # The gather/collect fallback broadcasts 14,336-wide rows through the 7,168-wide gathered buffer.
        if not _use_direct_mlp_exchange(group, draft_rows) and group.max_rows < 2 * draft_rows:
            return None
        start = group.first_rank
        for attr, expected in (
            ("all_rank_num_seqs", batch),
            ("all_rank_num_gens", batch),
            ("all_rank_draft_lens", block_size),
            ("all_rank_num_tokens", batch * (block_size + 1)),
        ):
            counts = getattr(spec, attr, None)
            if (
                counts is None
                or len(counts) != getattr(group, "verify_metadata_width", 32)
                or list(counts[start : start + 4]) != [expected] * 4
            ):
                return None
        return group

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        if return_context_logits and not kwargs and self._spec_metadata is not None:
            logits = self._worker._k31_tray_head_logits(
                hidden_states,
                lm_head,
                self._inner,
                self._draft_model,
                self._spec_metadata,
                self._spec_metadata.runtime_draft_len,
            )
            if logits is not None:
                if not getattr(self._worker, "_k31_tray_draft_head_logged", False):
                    self._worker._k31_tray_draft_head_logged = True
                    logger.info(
                        f"K3.1 DEP DSpark: vocab-parallel drafter LM head active "
                        f"(rows={hidden_states.shape[0]}, K={self._spec_metadata.runtime_draft_len})"
                    )
                return logits
        return self._inner(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits=return_context_logits,
            **kwargs,
        )


def _four_peer_mlp_activation(group, mlp, x: torch.Tensor) -> torch.Tensor:
    """Compute one quarter of the gate and up channels for all four owners with the full K."""
    counts = (x.shape[0],) * 4
    inputs, outputs = group.gather(x, counts, 3584)
    weights = mlp.gate_up_proj.weight.view(2, 14336, 7168)
    weight = weights[:, group.rank * 3584 : (group.rank + 1) * 3584]
    local = inputs.new_empty((inputs.shape[0], 7168))
    torch.bmm(
        inputs.expand(2, -1, -1),
        weight.transpose(1, 2),
        out=local.view(-1, 2, 3584).transpose(0, 1),
    )
    activated = mlp._apply_activation(local)
    if _use_direct_mlp_exchange(group, x.shape[0]):
        return exchange_mlp_columns(group, activated, x.shape[0], replicate=True)
    outputs[group.rank].copy_(activated)
    return torch.cat(group.collect(counts, outputs), dim=1)


def _four_peer_mlp_down(
    group, x: torch.Tensor, weight: torch.Tensor, *, owner_rows: Optional[int] = None
) -> torch.Tensor:
    """Project full intermediate rows through each peer's quarter of the output channels."""
    rows = (
        owner_rows
        if owner_rows is not None
        else (
            x.shape[0] // 4
            if getattr(group, "draft_column_flags", None) is not None and x.shape[0] % 4 == 0
            else x.shape[0]
        )
    )
    if _use_direct_mlp_exchange(group, rows):
        shard = torch.mm(x, weight.chunk(4)[group.rank].t())
        return exchange_mlp_columns(group, shard, rows, replicate=False)
    counts = (x.shape[0],) * 4
    inputs, outputs = group.gather(x, counts, 1792)
    torch.mm(inputs, weight.chunk(4)[group.rank].t(), out=outputs[group.rank])
    return torch.cat(group.collect(counts, outputs), dim=1)


def dspark_tray_draft_head_enabled() -> bool:
    """Whether DEP DSpark routes its drafter LM-head logits through ``k31_adp_vocab_logits``."""
    return os.environ.get("TRTLLM_K31_DEP_DRAFT_HEAD_VP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


class K31DepGqaDSparkForCausalLM(GQADSparkForCausalLM):
    """Fused TP=1 GQA DSpark drafter for SM103 DEP generation servers.

    Replaces the unfused stock ``GQADSparkForCausalLM`` 5-layer loop with:
    - single-launch ``k31_gqa_ctx_kv_norm_rope_scatter`` for post-verify context KV writes;
    - single-launch ``k31_dspark_swa_attn`` (QK-Norm + RoPE + paged KV append + SWA) for small
      batches (``B <= 6`` on ``head_dim=128, nq=32`` where microbenchmarks confirm a 1.6x win over
      ``k31_gqa_qk_norm_rope_append + trtllm-gen``), and ``k31_gqa_qk_norm_rope_append`` + PDL
      ``trtllm-gen`` for larger batches (``B > 6``, 2.6x faster than stock);
    - fused ``k31_dspark_linear_ar_add_rmsnorm`` (``F.linear`` + ``flashinfer_fused_add_rmsnorm``)
      across all 10 ``o_proj`` / ``down_proj`` sublayers;
    - optional fused ChunkedSplitK ``gate_up + SiLU`` for ``M <= 64`` when faster.
    """

    _tp_fusions = False
    _group_wide_k5_heads = False
    _dep28_grouped_output = False
    _swa_hpc_override = False
    _k31_layer_pool_ptrs: Optional[torch.Tensor] = None
    _k31_layer_pool_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
    _k31_fused_layers_enabled: bool = True
    _k31_swa_attn_enabled: bool = True

    def __init__(
        self,
        draft_config,
        *,
        dflash_attention_backend: str = "AUTO",
        spec_mask_token_id: Optional[int] = None,
    ):
        super().__init__(
            draft_config,
            dflash_attention_backend=dflash_attention_backend,
            spec_mask_token_id=spec_mask_token_id,
        )
        self._k31_layer_pool_ptrs: Optional[torch.Tensor] = None
        self._k31_layer_pool_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
        self._k31_swa_scratch: Optional[K31DSparkSwaScratch] = None
        self._k31_gate_up_perm_weights: dict[tuple[int, int, int], torch.Tensor] = {}
        self._k31_fused_logged = False
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DSPARK_FUSED_LAYERS=0
        # or TRTLLM_K31_DEP_FUSED_DSPARK=0 to bisect fused 5-layer GQA DSpark vs stock forward.
        self._k31_fused_layers_enabled = (
            dep_fused_dspark_enabled()
            and os.environ.get("TRTLLM_K31_DSPARK_FUSED_LAYERS", "1") != "0"
        )
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DSPARK_SWA_ATTN=0 to disable.
        self._k31_swa_attn_enabled = dspark_swa_attn_enabled()
        # Leave unset for the narrow k5 schedule. An explicit override takes precedence.
        self._swa_hpc_override = bool(os.environ.get("TRTLLM_K31_DSPARK_SWA_HPC"))
        ops = self._dflash_trtllm_gen_ops
        if ops is not None and get_env_enable_pdl():
            base_decode = ops.batch_decode_with_kv_cache

            def _decode_with_pdl(*args, **kwargs):
                kwargs["enable_pdl"] = True
                return base_decode(*args, **kwargs)

            self._dflash_trtllm_gen_ops = replace(ops, batch_decode_with_kv_cache=_decode_with_pdl)

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        loaded = super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)
        self._k31_layer_pool_ptrs = None
        self._k31_layer_pool_ptrs_key = None
        self._k31_swa_scratch = None
        self._k31_gate_up_perm_weights = {}
        return loaded

    def _resolve_k31_swa_scratch(
        self,
        max_reqs: int,
        num_heads: int,
        head_dim: int,
        hpc: int,
        m_pad: int,
        nsplit: int,
        device: torch.device,
    ) -> Optional[K31DSparkSwaScratch]:
        if nsplit <= 1:
            return None
        scratch = getattr(self, "_k31_swa_scratch", None)
        if (
            scratch is not None
            and scratch.device == device
            and scratch.supports(max_reqs, num_heads, head_dim, hpc, m_pad, nsplit)
        ):
            return scratch
        if _is_cuda_stream_capturing(device.type == "cuda"):
            return None
        alloc_reqs = max(max_reqs, scratch.max_reqs if scratch is not None else 0)
        alloc_splits = max(nsplit, scratch.max_nsplit if scratch is not None else 0)
        alloc_m = max(DSPARK_SWA_MAX_M, m_pad, scratch.max_m if scratch is not None else 0)
        scratch = K31DSparkSwaScratch(
            alloc_reqs, num_heads, head_dim, alloc_splits, device, max_m=alloc_m
        )
        self._k31_swa_scratch = scratch
        return scratch

    def _resolve_k31_gate_up_perm_weight(
        self, layer_idx: int, weight: torch.Tensor, cta_m: int
    ) -> Optional[torch.Tensor]:
        cache = getattr(self, "_k31_gate_up_perm_weights", None)
        if cache is None:
            cache = {}
            self._k31_gate_up_perm_weights = cache
        key = (layer_idx, int(weight.data_ptr()), cta_m)
        cached = cache.get(key)
        if cached is not None:
            return cached
        if _is_cuda_stream_capturing(weight.is_cuda):
            return None
        perm = permute_gate_up_weight(weight.detach(), cta_m)
        cache[key] = perm
        return perm

    @staticmethod
    def _k31_mlp_can_fuse_gate_up_silu(mlp: nn.Module, x: torch.Tensor) -> bool:
        if (
            not dspark_fused_gate_up_silu_enabled()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not x.is_contiguous()
            or x.data_ptr() % 32 != 0
            or getattr(mlp, "split_gate_up", False)
        ):
            return False
        gate_up = getattr(mlp, "gate_up_proj", None)
        down_proj = getattr(mlp, "down_proj", None)
        if (
            not _linear_is_unquantized(gate_up)
            or getattr(gate_up, "bias", None) is not None
            or getattr(gate_up, "gather_output", False)
            or getattr(down_proj, "has_fp8_qdq", False)
            or getattr(down_proj, "has_w4a8_nvfp4_fp8", False)
        ):
            return False
        weight = getattr(gate_up, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
        ):
            return False
        if getattr(mlp, "activation", F.silu) != F.silu:
            return False
        if getattr(mlp, "swiglu_limit", None) not in (None, float("inf")):
            return False
        if getattr(mlp, "swiglu_alpha", None) not in (None, 1.0):
            return False
        if getattr(mlp, "swiglu_beta", None) not in (None, 0.0):
            return False
        return True

    def _resolve_k31_layer_pool_ptrs(
        self,
        caches: tuple[torch.Tensor, ...],
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        device = caches[0].device
        if device.type != "cuda":
            return None
        num_layers = len(caches)
        key = (device, tuple(int(c.data_ptr()) for c in caches))
        if (
            layer_pool_ptrs is not None
            and layer_pool_ptrs.ndim == 1
            and layer_pool_ptrs.shape[0] == num_layers
            and layer_pool_ptrs.dtype == torch.int64
            and layer_pool_ptrs.is_contiguous()
            and layer_pool_ptrs.device == device
        ):
            if not _is_cuda_stream_capturing(True):
                self._k31_layer_pool_ptrs = layer_pool_ptrs
                self._k31_layer_pool_ptrs_key = key
            return layer_pool_ptrs
        if self._k31_layer_pool_ptrs is not None and self._k31_layer_pool_ptrs_key == key:
            return self._k31_layer_pool_ptrs
        if _is_cuda_stream_capturing(True):
            return None
        ptrs = build_layer_pool_ptrs(caches)
        self._k31_layer_pool_ptrs = ptrs
        self._k31_layer_pool_ptrs_key = key
        return ptrs

    def _can_use_k31_ctx_kv_scatter(
        self,
        layer_kv_caches,
        *,
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> bool:
        if not dep_fused_dspark_enabled():
            return False
        caches = normalize_hnd_layer_caches(layer_kv_caches)
        if caches is None:
            return False
        if self._fused_kv_weight is None:
            if _is_cuda_stream_capturing(caches[0].is_cuda):
                return False
            self._build_fused_kv_buffers()
        if self._fused_kv_weight is None:
            return False
        num_layers = self._num_attn_layers
        num_kv_heads = self._num_kv_heads
        head_dim = self._head_dim
        if (
            num_layers <= 0
            or num_kv_heads <= 0
            or head_dim % 2 != 0
            or not _is_power_of_two(head_dim)
            or len(caches) != num_layers
        ):
            return False
        weight_dtype = self._fused_kv_weight.dtype
        pool0 = caches[0]
        for cache in caches:
            if (
                cache.ndim != 5
                or cache.shape[1] != 2
                or cache.shape[2] != num_kv_heads
                or cache.shape[4] != head_dim
                or cache.stride(4) != 1
                or cache.stride() != pool0.stride()
                or cache.dtype != weight_dtype
            ):
                return False
        if self._k_norm_stacked is not None and (
            self._k_norm_stacked.shape != (num_layers, head_dim)
            or self._k_norm_stacked.stride(1) != 1
        ):
            return False
        if self._cos_sin_cache_fp32 is None and _is_cuda_stream_capturing(pool0.is_cuda):
            return False
        cos_sin_cache = self._get_cos_sin_cache()
        if (
            not self._is_neox
            or cos_sin_cache is None
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.stride(1) != 1
        ):
            return False
        if pool0.is_cuda and (
            self._resolve_k31_layer_pool_ptrs(caches, layer_pool_ptrs=layer_pool_ptrs) is None
        ):
            return False
        return True

    def k31_precompute_and_scatter_context_kv(
        self,
        projected_hidden: torch.Tensor,
        positions: torch.Tensor,
        store_pages: torch.Tensor,
        store_offsets: torch.Tensor,
        store_mask: torch.Tensor,
        layer_kv_caches,
        *,
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> bool:
        if not self._can_use_k31_ctx_kv_scatter(layer_kv_caches, layer_pool_ptrs=layer_pool_ptrs):
            return False
        caches = normalize_hnd_layer_caches(layer_kv_caches)
        assert caches is not None
        pool_ptrs = self._resolve_k31_layer_pool_ptrs(caches, layer_pool_ptrs=layer_pool_ptrs)
        if caches[0].is_cuda and pool_ptrs is None:
            return False

        weight_dtype = self._fused_kv_weight.dtype
        x = projected_hidden
        input_ln_eps = getattr(self, "_input_ln_eps", None)
        if input_ln_eps is not None:
            ph = x.float()
            ph = ph * torch.rsqrt(ph.pow(2).mean(-1, keepdim=True) + input_ln_eps)
            x = ph.to(weight_dtype)
        elif x.dtype != weight_dtype:
            x = x.to(weight_dtype)

        num_tokens = x.shape[0]
        kv_proj = F.linear(x, self._fused_kv_weight, self._fused_kv_bias)
        kv_raw = kv_proj.view(
            num_tokens, self._num_attn_layers, 2, self._num_kv_heads, self._head_dim
        )
        eps = 1e-6 if self._k_norm_eps is None else float(self._k_norm_eps)
        k31_gqa_ctx_kv_norm_rope_scatter(
            kv_raw,
            self._k_norm_stacked,
            self._get_cos_sin_cache(),
            positions,
            store_pages,
            store_offsets,
            store_mask,
            caches,
            eps=eps,
            layer_pool_ptrs=pool_ptrs,
            group_wide_k5_heads=self._group_wide_k5_heads,
        )
        return True

    def _can_use_fused_dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        ctx_kv_cache,
        ctx_page_table,
    ) -> bool:
        if (
            not self._k31_fused_layers_enabled
            or self.dflash_attention_backend != "TRTLLM"
            or ctx_kv_cache is None
            or ctx_page_table is None
            or self.has_block_conv
            or not self._is_neox
            or self._dflash_trtllm_gen_ops is None
            or not noise_embedding.is_cuda
            or noise_embedding.dtype != torch.bfloat16
            or not self.model.layers
        ):
            return False
        if self._fused_kv_weight is None:
            if _is_cuda_stream_capturing(noise_embedding.is_cuda):
                return False
            self._build_fused_kv_buffers()
        if not self._rope_initialized:
            if _is_cuda_stream_capturing(noise_embedding.is_cuda):
                return False
            self._init_rope()
        if self._cos_sin_cache_fp32 is None and _is_cuda_stream_capturing(noise_embedding.is_cuda):
            return False
        layer0 = self.model.layers[0]
        attn0 = layer0.self_attn
        if (
            attn0.head_dim not in (64, 128)
            or not hasattr(layer0.mlp, "gate_up_proj")
            or not hasattr(layer0.mlp, "down_proj")
            or getattr(layer0.mlp, "split_gate_up", False)
            or getattr(attn0.o_proj, "weight", None) is None
            or getattr(layer0.mlp.down_proj, "weight", None) is None
            or attn0.o_proj.weight.dtype != torch.bfloat16
            or layer0.mlp.down_proj.weight.dtype != torch.bfloat16
            or self._post_attention_gate.__func__ is not GQADSparkForCausalLM._post_attention_gate
        ):
            return False
        for layer_idx in range(len(self.model.layers)):
            causal, _ = self._resolve_block_attention(layer_idx)
            if not causal:
                return False
        return True

    def dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        query_positions: torch.Tensor,
        num_ctx_per_req: torch.Tensor,
        ctx_k_cache=None,
        ctx_v_cache=None,
        ctx_cache_batch_idx: Optional[torch.Tensor] = None,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
        **kwargs,
    ) -> torch.Tensor:
        if not self._can_use_fused_dflash_forward(noise_embedding, ctx_kv_cache, ctx_page_table):
            return super().dflash_forward(
                noise_embedding=noise_embedding,
                query_positions=query_positions,
                num_ctx_per_req=num_ctx_per_req,
                ctx_k_cache=ctx_k_cache,
                ctx_v_cache=ctx_v_cache,
                ctx_cache_batch_idx=ctx_cache_batch_idx,
                ctx_kv_cache=ctx_kv_cache,
                ctx_page_table=ctx_page_table,
                block_placement=block_placement,
                **kwargs,
            )

        B, block_size, hidden_dim = noise_embedding.shape
        num_tokens = B * block_size
        layer0 = self.model.layers[0]
        attn0 = layer0.self_attn
        q_size = attn0.q_size
        head_dim = attn0.head_dim
        num_heads_per_rank = attn0.num_heads
        num_kv_heads_per_rank = attn0.num_key_value_heads

        max_batch_size = ctx_page_table.size(0)
        self._prepare_dflash_trtllm_gen_buffers(
            noise_embedding.dtype,
            noise_embedding.device,
            max_batch_size,
            block_size,
            num_heads_per_rank,
            num_kv_heads_per_rank,
            head_dim,
        )
        if (
            isinstance(block_placement, K31GqaBlockPlacement)
            and block_placement.seq_lens_after.shape[0] == B
            and block_placement.block_pages.shape[0] == num_tokens
            and block_placement.block_offsets.shape[0] == num_tokens
            and block_placement.query_positions_i32.shape[0] == num_tokens
        ):
            seq_lens_after = block_placement.seq_lens_after
            block_tables = (
                ctx_page_table[:B]
                if block_placement.direct_block_tables
                else ctx_page_table.index_select(0, ctx_cache_batch_idx.to(torch.long))
            )
            pages_per_slot = block_tables.size(1)
            page_size = ctx_kv_cache[0].size(-2)
            max_seq_len = pages_per_slot * page_size
            block_pages = block_placement.block_pages
            block_offsets = block_placement.block_offsets
            query_positions_i32 = block_placement.query_positions_i32
        else:
            cache_seqlens_i32 = num_ctx_per_req[:B].to(torch.int32)
            cache_batch_idx_i32 = ctx_cache_batch_idx.to(torch.int32)
            seq_lens_after = cache_seqlens_i32 + block_size
            block_tables = ctx_page_table.index_select(0, cache_batch_idx_i32.long())
            pages_per_slot = block_tables.size(1)
            page_size = ctx_kv_cache[0].size(-2)
            max_seq_len = pages_per_slot * page_size

            append_positions = (cache_seqlens_i32.view(-1, 1) + self._dflash_block_offsets).to(
                torch.int32
            )
            block_page_idx = torch.div(append_positions, page_size, rounding_mode="floor").long()
            block_pages = (
                block_tables.gather(1, block_page_idx).reshape(-1).to(torch.int32).contiguous()
            )
            block_offsets = (append_positions % page_size).reshape(-1).to(torch.int32).contiguous()
            query_positions_i32 = query_positions.reshape(-1).to(torch.int32).contiguous()
        cos_sin_cache = self._get_cos_sin_cache()

        out_flat = noise_embedding.new_empty((num_tokens, num_heads_per_rank, head_dim))
        res_flat = noise_embedding.reshape(num_tokens, hidden_dim).clone()
        hs_normed_flat = layer0.input_layernorm(res_flat)
        trtllm_gen_ops = self._dflash_trtllm_gen_ops
        bmm1_scale = head_dim**-0.5
        num_layers = len(self.model.layers)

        # Keep fused SWA for narrow hd=64 batches (B <= 6) and delegate wider batches to trtllm-gen.
        use_swa_attn = (
            self._k31_swa_attn_enabled
            and noise_embedding.is_cuda
            and block_size <= DSPARK_SWA_MAX_BLOCK_SIZE
            and _is_power_of_two(page_size)
            and (
                (head_dim == 64 and (B <= 6 or trtllm_gen_ops is None))
                or (head_dim == 128 and B <= 6 and num_heads_per_rank >= 4)
            )
        )
        use_pdl = get_env_enable_pdl()
        if not self._k31_fused_logged:
            self._k31_fused_logged = True
            logger.info(
                f"K3.1 NVFP4 DEP DSpark: fused 5-layer drafter active "
                f"(B={B}, blk={block_size}, nq={num_heads_per_rank}, nkv={num_kv_heads_per_rank}, "
                f"hd={head_dim}, swa={use_swa_attn}, pdl={use_pdl}, "
                f"placement={isinstance(block_placement, K31GqaBlockPlacement)})"
            )

        def _can_group_bf16_proj(proj, x: torch.Tensor, expected_shape: tuple[int, int]) -> bool:
            qcfg = getattr(proj, "quant_config", None)
            w = getattr(proj, "weight", None)
            return (
                (qcfg is None or getattr(qcfg, "quant_algo", None) is None)
                and getattr(proj, "bias", None) is None
                and isinstance(w, torch.Tensor)
                and w.is_cuda
                and w.device == x.device
                and w.dtype == torch.bfloat16
                and w.is_contiguous()
                and tuple(w.shape) == expected_shape
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
            )

        mlp_group = None
        processor = getattr(self, "logits_processor", None)
        if (
            isinstance(processor, _K31TrayDraftLogitsProcessor)
            and num_layers == 5
            and not torch.is_grad_enabled()
        ):
            mlp_group = processor.uniform_mlp_group(B, block_size)
        if mlp_group is not None and not all(
            _can_group_bf16_proj(layer.mlp.gate_up_proj, hs_normed_flat, (28672, 7168))
            and _can_group_bf16_proj(layer.mlp.down_proj, hs_normed_flat, (7168, 14336))
            and _allreduce_tp_size(getattr(layer.mlp.down_proj, "all_reduce", None)) <= 1
            for layer in self.model.layers
        ):
            mlp_group = None
        grouped_wide = (
            getattr(self, "_dep24_grouped_wide", False)
            and 21 <= B <= 32
            and block_size == 5
            and noise_embedding.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        for layer_idx, layer in enumerate(self.model.layers):
            attn_mod = layer.self_attn
            if (
                grouped_wide
                and B != 30
                and _can_group_bf16_proj(attn_mod.qkv_proj, hs_normed_flat, (8192, 7168))
            ):
                qkv_query = k31_grouped_bf16_linear(
                    hs_normed_flat, attn_mod.qkv_proj.weight, groups=2
                )
            else:
                qkv_query = attn_mod.qkv_proj(hs_normed_flat)
            if qkv_query.stride(-1) != 1:
                qkv_query = qkv_query.contiguous()
            q_norm_w = attn_mod.q_norm.weight if self._has_qk_norm else None
            k_norm_w = attn_mod.k_norm.weight if self._has_qk_norm else None
            q_norm_eps = float(attn_mod.q_norm.variance_epsilon) if self._has_qk_norm else 1e-6
            k_norm_eps = (
                float(attn_mod.k_norm.variance_epsilon) if self._has_qk_norm else q_norm_eps
            )
            layer_cache = ctx_kv_cache[layer_idx]
            _, window_size = self._resolve_block_attention(layer_idx)
            window_left = window_size[0]
            ran_fused_swa = False
            if (
                use_swa_attn
                and 0 <= window_left < DSPARK_SWA_MAX_WINDOW
                and layer_cache.is_cuda
                and layer_cache.dtype == torch.bfloat16
                and block_tables.stride(-1) == 1
            ):
                hpc_v, m_pad, _, bn_v, tiles_v, nsplit, warps_v = resolve_swa_tactic(
                    num_heads_per_rank,
                    num_kv_heads_per_rank,
                    head_dim,
                    B,
                    block_size,
                    window_left + 1,
                )
                if (
                    mlp_group is not None
                    and B in (5, 6)
                    and block_size == 5
                    and (num_heads_per_rank, num_kv_heads_per_rank, head_dim) == (96, 16, 64)
                    and (hpc_v, m_pad, bn_v, tiles_v, nsplit, warps_v) == (3, 16, 256, 1, 8, 4)
                    and not self._swa_hpc_override
                ):
                    # All six heads in the GQA group use the same cached K and V.
                    hpc_v, m_pad = 6, 32
                if m_pad <= DSPARK_SWA_MAX_M:
                    swa_scratch = self._resolve_k31_swa_scratch(
                        max(max_batch_size, B),
                        num_heads_per_rank,
                        head_dim,
                        hpc_v,
                        m_pad,
                        nsplit,
                        noise_embedding.device,
                    )
                    if nsplit == 1 or swa_scratch is not None:
                        k31_dspark_swa_attn(
                            qkv_query,
                            q_norm_w,
                            k_norm_w,
                            cos_sin_cache,
                            query_positions_i32,
                            layer_cache,
                            block_tables,
                            seq_lens_after,
                            block_pages,
                            block_offsets,
                            num_heads=num_heads_per_rank,
                            num_kv_heads=num_kv_heads_per_rank,
                            head_dim=head_dim,
                            block_size=block_size,
                            window_left=window_left,
                            eps=q_norm_eps,
                            k_eps=k_norm_eps,
                            scale=bmm1_scale,
                            out=out_flat,
                            scratch=swa_scratch,
                            use_pdl=use_pdl,
                            block_n=bn_v,
                            tiles=tiles_v,
                            hpc=hpc_v,
                            num_warps=warps_v,
                        )
                        ran_fused_swa = True
            if not ran_fused_swa:
                q_flat = k31_gqa_qk_norm_rope_append(
                    qkv_query,
                    q_norm_w,
                    k_norm_w,
                    cos_sin_cache,
                    query_positions_i32,
                    block_pages,
                    block_offsets,
                    layer_cache,
                    num_heads=num_heads_per_rank,
                    num_kv_heads=num_kv_heads_per_rank,
                    head_dim=head_dim,
                    eps=q_norm_eps,
                    folded_layout=False,
                    group_wide_k5_heads=self._group_wide_k5_heads and block_size == 5,
                )
                trtllm_gen_ops.batch_decode_with_kv_cache(
                    query=q_flat,
                    kv_cache=(layer_cache[:, 0], layer_cache[:, 1]),
                    workspace_buffer=self._dflash_trtllm_gen_workspace,
                    block_tables=block_tables,
                    seq_lens=seq_lens_after,
                    max_seq_len=max_seq_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=1.0,
                    window_left=window_left,
                    out=out_flat,
                    sinks=None,
                    enable_pdl=use_pdl,
                    kv_layout="HND",
                    backend="trtllm-gen",
                    q_len_per_req=block_size,
                    max_q_len=None,
                    cum_seq_lens_q=None,
                    kv_cache_sf=None,
                    uses_shared_paged_kv_idx=True,
                    bmm1_scale_log2=None,
                    return_lse=False,
                    multi_ctas_kv_counter_buffer=self._dflash_trtllm_gen_counters,
                )
            attn_output = out_flat.view(num_tokens, q_size)

            post_ln = layer.post_attention_layernorm
            mlp_in, res_flat = k31_dspark_linear_ar_add_rmsnorm(
                attn_output,
                attn_mod.o_proj.weight,
                res_flat,
                post_ln.weight,
                float(post_ln.variance_epsilon),
                getattr(attn_mod.o_proj, "all_reduce", None),
                bias=attn_mod.o_proj.bias,
                group_output=grouped_wide and self._dep28_grouped_output,
            )
            # TP=1 DSpark gate_up has N=28672 (H=7168, I=14336): measured on JHB 2713547 that
            # cuBLAS + _apply_activation beats generic ChunkedSplitK SwiGLU by 28-48 us/5L across
            # B=1..9, so only fuse gate_up+SiLU for narrower sharded shapes (N <= 4096).
            mlp_act = None
            gu_w = layer.mlp.gate_up_proj.weight
            if gu_w.shape[0] <= 4096 and self._k31_mlp_can_fuse_gate_up_silu(layer.mlp, mlp_in):
                swiglu_cfg = dspark_gate_up_swiglu_config(
                    mlp_in.shape[0], gu_w.shape[0], gu_w.shape[1]
                )
                if swiglu_cfg is not None:
                    w_perm = self._resolve_k31_gate_up_perm_weight(layer_idx, gu_w, swiglu_cfg[0])
                    if w_perm is not None:
                        mlp_act = torch.empty(
                            (mlp_in.shape[0], gu_w.shape[0] // 2),
                            dtype=torch.bfloat16,
                            device=mlp_in.device,
                        )
                        run_chunked_splitk_swiglu(
                            mlp_in.detach(), w_perm.t(), mlp_act, use_pdl, swiglu_cfg
                        )
            if mlp_group is not None:
                mlp_act = _four_peer_mlp_activation(mlp_group, layer.mlp, mlp_in)
            if mlp_act is None:
                gate_up_out = (
                    k31_grouped_bf16_linear(mlp_in, layer.mlp.gate_up_proj.weight, groups=8)
                    if grouped_wide
                    and B >= 26
                    and _can_group_bf16_proj(layer.mlp.gate_up_proj, mlp_in, (28672, 7168))
                    else layer.mlp.gate_up_proj(mlp_in)
                )
                mlp_act = layer.mlp._apply_activation(gate_up_out)
            next_ln = (
                self.model.layers[layer_idx + 1].input_layernorm
                if layer_idx + 1 < num_layers
                else self.model.norm
            )
            if mlp_group is not None:
                down = _four_peer_mlp_down(
                    mlp_group, mlp_act, layer.mlp.down_proj.weight, owner_rows=mlp_in.shape[0]
                )
                hs_normed_flat, res_flat = _fused_add_rmsnorm(
                    down, res_flat, next_ln.weight, float(next_ln.variance_epsilon)
                )
            else:
                hs_normed_flat, res_flat = k31_dspark_linear_ar_add_rmsnorm(
                    mlp_act,
                    layer.mlp.down_proj.weight,
                    res_flat,
                    next_ln.weight,
                    float(next_ln.variance_epsilon),
                    getattr(layer.mlp.down_proj, "all_reduce", None),
                    bias=layer.mlp.down_proj.bias,
                    group_output=grouped_wide and self._dep28_grouped_output,
                )

        return hs_normed_flat


def prepare_dep_dspark_fused_inputs(
    worker,
    *,
    accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    attn_metadata,
    spec_metadata,
    draft_model: nn.Module,
    total_target_tokens: int,
) -> Optional[dict]:
    """Fused post-verify bookkeeping + paged context KV scatter for SM103 DEP generation steps.

    Returns the drafter input dict when preconditions hold, or ``None`` so the caller falls back
    to the base ``prepare_1st_drafter_inputs`` implementation.
    """
    num_contexts = attn_metadata.num_contexts
    batch_size = attn_metadata.num_seqs
    num_gens = batch_size - num_contexts
    if (
        not dep_fused_dspark_enabled()
        or num_gens <= 0
        or worker._fused_gen_prepare_applies(spec_metadata)
        or not worker._ctx_paged
        or worker._ctx_kv_buf is None
        or getattr(draft_model, "lilicorr", None) is not None
        or not hasattr(draft_model, "k31_precompute_and_scatter_context_kv")
        or not hasattr(draft_model, "_can_use_k31_ctx_kv_scatter")
        or not hasattr(draft_model, "fc")
        or not hasattr(draft_model, "hidden_norm")
        or getattr(draft_model, "_kv_factor", 2) != 2
        or spec_metadata.captured_hidden_states is None
        or spec_metadata.runtime_draft_len + 1 != worker._draft_tokens_per_req
        or not draft_model._can_use_k31_ctx_kv_scatter(
            worker._ctx_kv_buf, layer_pool_ptrs=getattr(worker, "_k31_ctx_kv_ptrs", None)
        )
    ):
        return None

    captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
    if captured_hs is None:
        return None

    if worker._resolved_mask_token_id is None:
        if (
            hasattr(worker.spec_config, "mask_token_id")
            and worker.spec_config.mask_token_id is not None
        ):
            worker._resolved_mask_token_id = worker.spec_config.mask_token_id
        elif hasattr(draft_model, "mask_token_id"):
            worker._resolved_mask_token_id = draft_model.mask_token_id
        elif hasattr(draft_model.model, "mask_token_id"):
            worker._resolved_mask_token_id = draft_model.model.mask_token_id
        else:
            return None
    mask_token_id = worker._resolved_mask_token_id
    embed_tokens = draft_model.draft_model_full.model.embed_tokens
    trained_mask_embedding = (
        getattr(draft_model, "mask_token_embedding", None)
        if mask_token_id == getattr(draft_model, "mask_token_id", None)
        else None
    )

    gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
    gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]
    total_tokens_per_req = worker._draft_tokens_per_req
    K = spec_metadata.runtime_draft_len
    K_plus_1 = K + 1
    block_size = worker._compute_block_size
    slots = worker._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens]
    device = slots.device
    page_table = (
        worker._ctx_block_tables if worker._ctx_block_tables is not None else worker._ctx_page_table
    )
    can_fuse_bookkeeping = (
        num_contexts == 0
        and not worker._ctx_unified_cache
        and gen_accepted_tokens.stride(-1) == 1
        and page_table is not None
        and page_table.ndim == 2
        and page_table.shape[1] >= 1
        and page_table.stride(-1) == 1
        and (
            worker._ctx_block_tables is None
            or (
                worker._ctx_block_tables_read is not None
                and worker._ctx_block_tables_read.shape[1] == page_table.shape[1]
                and worker._ctx_block_tables_read.stride(-1) == 1
                and worker._ctx_block_counts is not None
                and worker._ctx_base_pages is not None
            )
        )
        and (not worker._has_unified_draft_cache() or worker._ctx_position_offset is not None)
    )
    if can_fuse_bookkeeping:
        embed_weight = None
        mask_row = None
        if (
            type(embed_tokens) is nn.Embedding
            and embed_tokens.padding_idx is None
            and embed_tokens.weight.ndim == 2
            and embed_tokens.weight.stride(1) == 1
            and embed_tokens.weight.device == device
        ):
            if trained_mask_embedding is not None:
                if (
                    trained_mask_embedding.ndim == 1
                    and trained_mask_embedding.stride(0) == 1
                    and trained_mask_embedding.shape[0] == embed_tokens.weight.shape[1]
                    and trained_mask_embedding.dtype == embed_tokens.weight.dtype
                    and trained_mask_embedding.device == device
                ):
                    embed_weight = embed_tokens.weight
                    mask_row = trained_mask_embedding
            elif 0 <= int(mask_token_id) < embed_tokens.weight.shape[0]:
                embed_weight = embed_tokens.weight
                mask_row = embed_tokens.weight[int(mask_token_id)]

        prep = k31_dspark_post_verify_prepare(
            gen_num_accepted,
            gen_accepted_tokens,
            slots,
            worker._ctx_len,
            page_table,
            attn_metadata._seq_lens_cuda,
            page_size=worker._ctx_page_size,
            block_size=block_size,
            width=K_plus_1,
            max_ctx=worker._max_ctx,
            dummy_slot=worker._dummy_slot,
            block_counts=worker._ctx_block_counts if worker._ctx_block_tables is not None else None,
            base_pages=worker._ctx_base_pages if worker._ctx_block_tables is not None else None,
            page_table_read=(
                worker._ctx_block_tables_read if worker._ctx_block_tables is not None else None
            ),
            ctx_position_offset=(
                worker._ctx_position_offset if worker._has_unified_draft_cache() else None
            ),
            embed_weight=embed_weight,
            mask_row=mask_row,
        )
        attn_metadata._seq_lens[:num_gens] = total_tokens_per_req
        noise_embed_2d = (
            prep.noise_embedding
            if prep.noise_embedding is not None
            else dflash_noise_block_embedding(
                embed_tokens, prep.bonus, mask_token_id, block_size, trained_mask_embedding
            )
        )
        gen_start = attn_metadata.num_ctx_tokens
        gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
        proj_flat = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
        draft_model.k31_precompute_and_scatter_context_kv(
            proj_flat,
            prep.ctx_positions_i32,
            prep.store_pages_i32,
            prep.store_offsets_i32,
            prep.store_mask,
            worker._ctx_kv_buf,
            layer_pool_ptrs=getattr(worker, "_k31_ctx_kv_ptrs", None),
        )
        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embed_2d,
            "query_positions": prep.query_positions,
            "num_ctx_per_req": prep.num_ctx,
            "ctx_k_cache": worker._ctx_k_buf,
            "ctx_v_cache": worker._ctx_v_buf,
            "ctx_cache_batch_idx": (
                prep.gen_rows if worker._ctx_block_tables is not None else slots
            ),
            "first_prev_tokens": prep.bonus,
            "ctx_kv_cache": worker._ctx_kv_buf,
            "ctx_page_table": (
                worker._ctx_block_tables_read
                if worker._ctx_block_tables is not None
                else worker._ctx_page_table
            ),
            "block_placement": prep.block_placement,
        }

    # Mixed context+gen fallback with fused KV scatter.
    gen_rows_out = torch.arange(
        num_contexts, num_contexts + num_gens, dtype=torch.long, device=device
    )
    bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
    bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

    ctx_len_gen = worker._ctx_len[slots]
    j_block = torch.arange(block_size, dtype=torch.long, device=device)
    offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device=device)
    ctx_len_now = (ctx_len_gen + gen_num_accepted.long()).clamp_(max=worker._max_ctx)
    query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
    ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
    if worker._has_unified_draft_cache() and worker._ctx_position_offset is not None:
        pos_off = worker._ctx_position_offset[slots].unsqueeze(1)
        query_position_ids = query_position_ids + pos_off
        ctx_position_ids = ctx_position_ids + pos_off

    noise_embed_2d = dflash_noise_block_embedding(
        embed_tokens, bonus, mask_token_id, block_size, trained_mask_embedding
    )
    gen_start = attn_metadata.num_ctx_tokens
    gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
    proj_flat = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))

    gen_num_accepted_long = gen_num_accepted.long()
    col_idx = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
    write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
    if worker._ctx_block_tables is not None:
        gen_capacity = worker._ctx_block_counts[gen_rows_out] * worker._ctx_page_size
        write_mask = write_mask & (col_idx < gen_capacity.unsqueeze(1))
        col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
        rows_long = gen_rows_out.unsqueeze(1).expand(-1, K_plus_1).reshape(-1)
        page_table = worker._ctx_block_tables
    else:
        write_mask = write_mask & (col_idx < worker._max_ctx)
        col_idx = col_idx.clamp(min=0, max=max(worker._max_ctx - 1, 0))
        rows_long = slots.unsqueeze(1).expand(-1, K_plus_1).reshape(-1)
        page_table = worker._ctx_page_table

    col_flat = col_idx.reshape(-1)
    page_size = worker._ctx_page_size
    max_pages = page_table.shape[1]
    page_pos = (col_flat // page_size).clamp(0, max(max_pages - 1, 0))
    store_pages = page_table[rows_long, page_pos].to(torch.int32)
    store_offsets = (col_flat % page_size).to(torch.int32)
    store_mask = write_mask.reshape(-1)
    pos_flat = ctx_position_ids.reshape(-1).to(torch.int32)

    if not draft_model.k31_precompute_and_scatter_context_kv(
        proj_flat,
        pos_flat,
        store_pages,
        store_offsets,
        store_mask,
        worker._ctx_kv_buf,
        layer_pool_ptrs=getattr(worker, "_k31_ctx_kv_ptrs", None),
    ):
        return None

    worker._advance_ctx_len(slots, gen_num_accepted_long)
    num_ctx_per_req_t = worker._ctx_len[slots]
    ctx_page_table = worker._ctx_page_table
    if worker._ctx_block_tables is not None:
        allocated = dflash_allocated_ctx_limit(
            worker._ctx_block_counts, worker._ctx_page_size, block_size
        )
        if worker._ctx_unified_cache:
            worker._check_block_within_allocation(
                num_ctx_per_req_t, allocated[gen_rows_out], block_size
            )
        num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
        worker._ctx_block_tables_read[gen_rows_out], num_ctx_per_req_t = dflash_rebased_ctx_view(
            worker._ctx_block_tables[gen_rows_out],
            worker._ctx_base_pages[slots],
            num_ctx_per_req_t,
            worker._ctx_page_size,
        )
        ctx_page_table = worker._ctx_block_tables_read

    attn_metadata._seq_lens_cuda[num_contexts : num_contexts + num_gens] = total_tokens_per_req
    attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = total_tokens_per_req

    return {
        "lilicorr_anchor": None,
        "noise_embedding": noise_embed_2d,
        "query_positions": query_position_ids.long(),
        "num_ctx_per_req": num_ctx_per_req_t,
        "ctx_k_cache": worker._ctx_k_buf,
        "ctx_v_cache": worker._ctx_v_buf,
        "ctx_cache_batch_idx": gen_rows_out if worker._ctx_block_tables is not None else slots,
        "first_prev_tokens": bonus,
        "ctx_kv_cache": worker._ctx_kv_buf,
        "ctx_page_table": ctx_page_table,
        "block_placement": None,
    }


__all__ = [
    "ENV_DEP_FUSED_DSPARK",
    "K31DepGqaDSparkForCausalLM",
    "_K31TrayDraftLogitsProcessor",
    "dep_fused_dspark_enabled",
    "dspark_tray_draft_head_enabled",
    "normalize_hnd_layer_caches",
    "prepare_dep_dspark_fused_inputs",
]
