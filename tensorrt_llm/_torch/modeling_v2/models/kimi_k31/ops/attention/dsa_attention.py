# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3.1 DSA sparse MLA attention: the backend declaration and the per-layer attention object.

``K31DSABackend`` is the engine's DSA backend class with the package's metadata class, which the engine builds every
step; a target declares it (``RuntimeHooks.attention_backend_cls``). ``K31MLAAttention`` is the per-layer object the
MLA module calls (``mla.mqa``). It owns the DSA indexer, the identity RoPE table (K3.1 is NoPE) and the attention
call's fixed arguments, and runs one phase of the absorbed sparse MLA: the indexer's Top-K as pool rows, then the
catalog ``thop_attention`` with the arguments the TRT-LLM attention op takes on this path (an FP8 or BF16 latent pool,
separate Q, the latent cache appended in the op, no FlashMLA, no sinks, no paged-context FMHA).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, List, Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType,
    GraphVariant,
    MLAParams,
    PositionalEmbeddingParams,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
from tensorrt_llm._torch.modeling_v2.catalog.attention.mla_rope_append_paged_kv_assign_q import (
    mla_rope_append_paged_kv_assign_q,
)
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.identity_rope import (
    get_identity_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_indexer_graph import (
    is_nvfp4_dep_module,
    resolve_dep_indexer_graph_variant,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_sparse_mla import (
    try_dep_sparse_mla,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import (
    K31Indexer,
    transform_local_topk_and_prepare_pool_view,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
    resolve_key_shard_graph_variant,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
    K31DSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import k31_dsa_params
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.sparse import cache_levels_of
from tensorrt_llm._torch.utils import get_model_extra_attrs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.functional import RotaryScalingType
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

#: The causal mask type of the attention op.
_MASK_CAUSAL = 1
#: SMs whose MLA kernels take a skip-correction threshold; elsewhere it is 0 (off).
_SKIP_CORRECTION_SMS = (100, 103)


class K31PerfDSAtrtllmAttentionMetadata(K31DSAtrtllmAttentionMetadata):
    """The DSA metadata of the SM 10.3 perf targets (``_k31_perf``)."""

    _k31_perf = True


class K31DSABackend(DSATrtllmAttention):
    """The DSA backend class the targets declare (``RuntimeHooks.attention_backend_cls``): the engine's DSA backend
    with the package's metadata class. The MLA layers attend through ``K31MLAAttention``, not instances of it."""

    Metadata = K31DSAtrtllmAttentionMetadata

    @classmethod
    def support_fused_rope(cls) -> bool:
        return True

    @classmethod
    def support_mla(cls) -> bool:
        return True

    @classmethod
    def support_fp4_kv_cache(cls) -> bool:
        return False


class K31PerfDSABackend(K31DSABackend):
    """The SM 10.3 perf targets' declared DSA backend class: their metadata class and decode graph variants."""

    Metadata = K31PerfDSAtrtllmAttentionMetadata

    @classmethod
    def decode_graph_variants(
        cls,
        *,
        kv_cache_manager: Any,
        model: torch.nn.Module,
        mapping,
        sm_count_fn: Callable[[], int],
    ) -> List[GraphVariant]:
        variants = list(
            super().decode_graph_variants(
                kv_cache_manager=kv_cache_manager,
                model=model,
                mapping=mapping,
                sm_count_fn=sm_count_fn,
            )
        )
        key_shard_variant = resolve_key_shard_graph_variant(
            kv_cache_manager=kv_cache_manager,
            mapping=mapping,
            sm_count_fn=sm_count_fn,
            allow_capture_passes=not variants,
            separate_full_index_band=isinstance(model, torch.nn.Module)
            and any(
                getattr(layer, "_route_history", None) is not None for layer in model.modules()
            ),
        )
        if key_shard_variant is not None:
            variants.append(key_shard_variant)
        dep_indexer_variant = resolve_dep_indexer_graph_variant(
            kv_cache_manager, mapping, allow_capture_passes=not variants
        )
        if dep_indexer_variant is not None and any(is_nvfp4_dep_module(m) for m in model.modules()):
            variants.append(dep_indexer_variant)
        return variants


def attention_backend_for(backend_name: str, sparse_params, perf: bool = False) -> Optional[type]:
    """The package's backend class for the engine's backend name and sparse parameters (the perf targets' with
    ``perf``), or None unless they are the TRTLLM DSA ones; ``K31MLAAttention`` checks its arguments with it. The
    targets declare their class in ``RuntimeHooks.attention_backend_cls``."""
    if backend_name.upper() == "TRTLLM" and getattr(sparse_params, "algorithm", None) == "dsa":
        return K31PerfDSABackend if perf else K31DSABackend
    return None


def _skip_correction_threshold(threshold: float) -> float:
    threshold = float(threshold)
    if threshold <= 0.0:
        return 0.0
    sm = get_sm_version()
    if sm in _SKIP_CORRECTION_SMS:
        return threshold
    logger.warning_once(
        f"Skip-correction is supported only on SM100 and SM103; disabling it on SM{sm}.",
        key="skip_correction_unsupported_sm",
    )
    return 0.0


def _write_identity_rope_values(cos_sin: torch.Tensor) -> None:
    """Overwrite an interleaved (cos, sin) table with cos = 1, sin = 0: the MLA rope kernels' rotation becomes a
    copy (K3.1 is NoPE). The write reaches device memory before any other stream reads the table."""
    if hasattr(cos_sin, "_k31_identity_mapping"):
        return
    flat = cos_sin.reshape(-1)
    with torch.no_grad():
        flat[0::2] = 1.0
        flat[1::2] = 0.0
    if cos_sin.is_cuda:
        torch.cuda.synchronize(cos_sin.device)


class K31MLAAttention:
    """One K3.1 MLA layer's DSA sparse attention (``mla.mqa``): extracted glue, not an engine class.

    ``num_heads`` query heads (the padded per-rank heads), one latent KV head of ``kv_lora_rank +
    qk_rope_head_dim`` channels, an FP8 or BF16 latent pool. ``forward`` runs one phase (context or generation rows)
    with the same kernels, in the same order and with the same arguments as the engine's TRT-LLM attention backend on
    this path: the indexer's Top-K and its pool-row remap, then the attention op (its FMHA selection serves every K3.1
    call with the thop op).
    """

    #: The SM 10.3 perf targets' attention: its indexer runs the perf Top-K paths and a generation call's decode
    #: Top-K writes ordered pool rows directly.
    _k31_perf = False
    #: Pool rows a caller already predicted for the next call (set and cleared by the caller around ``forward``):
    #: that call attends over them instead of running the indexer again.
    _k31_predicted_topk: Optional[torch.Tensor] = None
    #: Scratch FP8 KV pool pointer populated by two-level ``cache_levels.gather_rows`` for the current call.
    _k31_aux_kv_cache_pool_ptr: Optional[int] = None

    is_mla_enable = True
    is_nope = True

    _dep_sparse_target = False
    indexer_cls = K31Indexer
    paged_generation_topk = False

    def __init__(
        self,
        backend_name: str,
        layer_idx: int,
        num_heads: int,
        *,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        hidden_size: int,
        predicted_tokens_per_seq: int,
        q_scaling: float,
        pos_embd_params: PositionalEmbeddingParams,
        quant_config: Optional[QuantConfig],
        sparse_params,
        dtype: Optional[torch.dtype],
        aux_stream: Optional[torch.cuda.Stream],
        kv_cache_dtype: str = "auto",
        skip_correction_threshold: float = 0.0,
        perf: bool = False,
        logits_pdl: bool = True,
    ) -> None:
        if attention_backend_for(backend_name, sparse_params) is None:
            raise ValueError(
                "the Kimi K3.1 MLA attends through the TRTLLM backend's DSA sparse attention only"
            )
        if kv_cache_dtype == "fp8_ds_mla":
            raise ValueError(
                "the Kimi K3.1 MLA latent KV cache is the paged FP8 one, not fp8_ds_mla"
            )
        self._verify_tensor_mla = None
        self._k31_perf = self._k31_perf or perf
        self.paged_generation_topk = self.paged_generation_topk or perf
        self.layer_idx = layer_idx
        self.local_layer_idx: Optional[int] = None
        self.num_heads = num_heads
        self.num_kv_heads = 1
        self.head_dim = kv_lora_rank + qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        # The absorbed attention's value head is the latent; the rope tail is appended to the latent cache.
        self.v_head_dim = kv_lora_rank
        self.rope_append = True
        self.predicted_tokens_per_seq = predicted_tokens_per_seq
        self.q_scaling = q_scaling or 1.0
        self.sparse_params = k31_dsa_params(sparse_params)
        self.skip_correction_threshold = _skip_correction_threshold(skip_correction_threshold)

        # The rope table the MLA rope kernels read: the shape of the configured RoPE, identity values.
        self.position_embedding_type = int(pos_embd_params.type)
        self.rope_params = pos_embd_params.rope
        self._dep_sparse_target = is_nvfp4_dep_module(self)
        self._identity_rope_tables = None
        if (
            self._dep_sparse_target
            and self._k31_perf
            and self.rope_params.dim == 64
            and self.rope_params.duplicate_data
            and self.rope_params.scale_type == RotaryScalingType.none
            and self.rope_params.max_positions >= 131072
        ):
            attrs = get_model_extra_attrs()
            if attrs is not None:
                # Captured pointers stay valid across growth and layer replacement. The
                # executor clears the model's graphs before releasing model-owned objects.
                self._identity_rope_tables = attrs.setdefault("k31_dep_identity_rope_tables", {})
        self.rotary_inv_freq, self.rotary_cos_sin = self._identity_rope_constants()
        if self.rotary_cos_sin is None:
            raise RuntimeError("the Kimi K3.1 MLA needs a RoPE table shape (rope dim > 0)")
        _write_identity_rope_values(self.rotary_cos_sin)
        self.skip_softmax_stat = torch.zeros(2, dtype=torch.uint32, device="cuda")
        # Layer-level FP8 KV-cache scales of 1.0: the op always receives valid scale pointers.
        self.kv_cache_scaling_factor = torch.ones(1, dtype=torch.float32, device="cuda")
        self.kv_scale_quant_orig = self.kv_cache_scaling_factor
        self.kv_scale_orig_quant = 1.0 / self.kv_cache_scaling_factor
        self.update_quant_config(quant_config)

        # Cross-layer indexer sharing: only "full" layers own an indexer; "shared" layers reuse the previous full
        # layer's Top-K (``metadata.shared_topk_indices``).
        self.is_full_indexer_layer = getattr(self.sparse_params, "is_full_indexer_layer", True)
        self.indexer = None
        if self.is_full_indexer_layer:
            self.indexer = self.indexer_cls(
                MLAParams(
                    q_lora_rank=q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=qk_rope_head_dim,
                    qk_nope_head_dim=qk_nope_head_dim,
                    v_head_dim=kv_lora_rank,
                    rope_append=True,
                    predicted_tokens_per_seq=predicted_tokens_per_seq,
                    hidden_size=hidden_size,
                ),
                self.sparse_params,
                dtype=dtype,
                layer_idx=layer_idx,
                aux_stream=aux_stream,
            )
            self.indexer._k31_perf = perf
            self.indexer._k31_logits_pdl = logits_pdl

    def update_quant_config(self, quant_config: Optional[QuantConfig]) -> None:
        self.quant_config = quant_config or QuantConfig()
        layer_quant_mode = self.quant_config.layer_quant_mode
        self.quant_mode = int(layer_quant_mode)
        self.has_fp8_kv_cache = layer_quant_mode.has_fp8_kv_cache()
        if layer_quant_mode.has_fp4_kv_cache():
            raise ValueError("the Kimi K3.1 MLA latent KV cache is FP8 or BF16, not NVFP4")

    def get_local_layer_idx(self, metadata: K31DSAtrtllmAttentionMetadata) -> int:
        if self.local_layer_idx is not None:
            return self.local_layer_idx
        if metadata.kv_cache_manager is None:
            return self.layer_idx
        self.local_layer_idx = metadata.kv_cache_manager.layer_offsets[self.layer_idx]
        return self.local_layer_idx

    def _k31_pool_pointers(
        self, metadata: K31DSAtrtllmAttentionMetadata, default: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Select this layer’s native pointer table when the MLA pages are contiguous."""
        manager = metadata.kv_cache_manager
        if getattr(manager, "_k31_layer_latents", False):
            return manager.k31_latent_pointer_table(self.get_local_layer_idx(metadata))
        return default

    def _identity_rope_constants(self):
        rope = self.rope_params
        if self._identity_rope_tables is not None:
            table = get_identity_rope_table(
                self._identity_rope_tables, rope.max_positions, rope.dim
            )
            if table is not None:
                # Inverse frequencies of the unscaled recipe are independent of position count.
                inverse, _ = replace(rope, max_positions=1).create_rope_const_params()
                return inverse, table
        return rope.create_rope_const_params()

    def ensure_rope_table_size(self, required_max_positions: int) -> None:
        """Grow the identity rope table to ``required_max_positions`` (the rope kernels index it up to the longest
        sequence); a regenerated table is rewritten to identity values."""
        rope = self.rope_params
        floats_per_position = rope.dim * (2 if rope.duplicate_data else 1)
        table_max_positions = self.rotary_cos_sin.numel() // floats_per_position
        # Peers can share RopeParams; growing a peer does not resize this Tensor.
        if required_max_positions <= min(rope.max_positions, table_max_positions):
            return
        rope.max_positions = max(rope.max_positions, table_max_positions, required_max_positions)
        if required_max_positions > table_max_positions:
            self.rotary_inv_freq, self.rotary_cos_sin = self._identity_rope_constants()
        _write_identity_rope_values(self.rotary_cos_sin)

    def mla_rope_append_paged_kv_assign_q(
        self, q: torch.Tensor, latent_cache: torch.Tensor, metadata: K31DSAtrtllmAttentionMetadata
    ) -> None:
        """The context rows' latent append to the paged pool and the RoPE of ``q``'s rope columns (identity), through
        the catalog ``mla_rope_append_paged_kv_assign_q`` with the arguments of the engine's DSA backend (an FP8 or
        BF16 pool: no NVFP4 KV scale, beam width 1)."""
        kv_cache_manager = metadata.kv_cache_manager
        assert kv_cache_manager is not None
        mla_rope_append_paged_kv_assign_q(
            q,
            latent_cache,
            metadata.num_contexts,
            metadata.ctx_cached_token_indptr,
            metadata.ctx_kv_indptr,
            metadata.max_ctx_seq_len,
            self.rotary_cos_sin,
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.kv_lora_rank,
            metadata.kv_cache_block_offsets,
            self._k31_pool_pointers(metadata, kv_cache_manager.kv_cache_pool_pointers),
            kv_cache_manager.kv_cache_pool_mapping,
            None,
            kv_cache_manager.mla_kv_cache_residual_dim,
            self.get_local_layer_idx(metadata),
            kv_cache_manager.tokens_per_block,
            kv_cache_manager.max_seq_len,
            1,
            self.quant_mode,
        )

    def _gather_cache_levels(
        self,
        cache_levels,
        metadata: K31DSAtrtllmAttentionMetadata,
        topk_indices: torch.Tensor,
        is_generation: bool,
    ) -> torch.Tensor:
        fwd_args = SimpleNamespace(
            sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)
        )
        gathered = cache_levels.gather_rows(self, metadata, topk_indices, fwd_args, is_generation)
        self._k31_aux_kv_cache_pool_ptr = fwd_args.sparse_runtime_params.aux_kv_cache_pool_ptr
        return gathered

    def sparse_attn_predict(
        self,
        q: torch.Tensor,
        metadata: K31DSAtrtllmAttentionMetadata,
        is_generation: bool,
        sparse_backend_args,
    ) -> torch.Tensor:
        """This call's attended pool rows: the DSA indexer's Top-K (or the shared layer's, or the caller's
        prediction) remapped from request-local positions to pool rows."""
        self._k31_aux_kv_cache_pool_ptr = None
        if self._k31_predicted_topk is not None:
            return self._k31_predicted_topk
        phase_start = metadata.num_ctx_tokens if is_generation else 0
        phase_end = metadata.num_tokens if is_generation else metadata.num_ctx_tokens
        shared_topk_indices = metadata.shared_topk_indices
        cache_levels = cache_levels_of(metadata)
        needs_two_level_gather = cache_levels is not None and cache_levels.needs_gather(
            is_generation
        )
        indexer = self.indexer
        if indexer is None:
            topk_indices = shared_topk_indices[phase_start:phase_end]
        else:
            indexer._gen_rows_paged = False
            indexer._gen_pool_remap = None
            if self.paged_generation_topk and is_generation and shared_topk_indices is None:
                metadata._ensure_pool_view_cached()
                scale, layer_offset = metadata.kv_cache_manager.get_primary_pool_page_index_params(
                    self.get_local_layer_idx(metadata)
                )
            if (
                self._k31_perf
                and is_generation
                and shared_topk_indices is None
                and not needs_two_level_gather
                and metadata._cached_block_table_gen is not None
            ):
                tpb = metadata._cached_tokens_per_block
                indexer._gen_pool_remap = (
                    metadata._cached_block_table_gen,
                    tpb,
                    scale * tpb,
                    layer_offset,
                )
            try:
                topk_indices = indexer.forward_from_projected(
                    metadata,
                    q,
                    sparse_backend_args.indexer_intermediates,
                    is_generation=is_generation,
                )
            finally:
                indexer._gen_pool_remap = None
            if shared_topk_indices is not None:
                shared_topk_indices[
                    phase_start : phase_start + topk_indices.shape[0],
                    : topk_indices.shape[1],
                ].copy_(topk_indices)
            if needs_two_level_gather:
                return self._gather_cache_levels(
                    cache_levels, metadata, topk_indices, is_generation
                )
            if indexer._gen_rows_paged:
                # The decode Top-K already wrote ordered pool rows.
                return topk_indices
        if needs_two_level_gather:
            return self._gather_cache_levels(cache_levels, metadata, topk_indices, is_generation)
        topk_indices_global, _ = transform_local_topk_and_prepare_pool_view(
            topk_indices,
            metadata,
            self.get_local_layer_idx(metadata),
            is_generation,
            sort_prefill=getattr(indexer, "_sort_fp8_prefill_topk", False)
            or getattr(indexer, "_dep_fp4_prefill", False),
            sort_partial_prefill=getattr(indexer, "sort_partial_prefill", False),
            sort_partial_prefill_12k=getattr(indexer, "sort_partial_prefill_12k", False),
            radix_remap=getattr(indexer, "_prefill_radix_remap", None),
        )
        return topk_indices_global

    def forward(
        self,
        q: torch.Tensor,
        metadata: K31DSAtrtllmAttentionMetadata,
        *,
        attention_input_type: AttentionInputType,
        latent_cache: torch.Tensor,
        q_pe: torch.Tensor,
        sparse_backend_args=None,
        out_scale: Optional[torch.Tensor] = None,
        cu_q_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None,
        fmha_scheduler_counter: Optional[torch.Tensor] = None,
        mla_bmm1_scale: Optional[torch.Tensor] = None,
        mla_bmm2_scale: Optional[torch.Tensor] = None,
        quant_q_buffer: Optional[torch.Tensor] = None,
        sparse_attn_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The latent attention output ``[rows, num_heads * kv_lora_rank]`` of ``q`` (``[rows, num_heads *
        (kv_lora_rank + qk_rope_head_dim)]``, the absorbed query) for one phase's rows.

        Context rows: the op rotates ``q_pe``, appends ``latent_cache`` to the pool and attends. Generation rows:
        ``mla_rope_generation`` already appended the latent and filled the scheduler buffers, the BMM scales and the
        FP8 query (``cu_q_seqlens`` .. ``quant_q_buffer``)."""
        if out_scale is not None:
            raise ValueError("the Kimi K3.1 MLA attention output is not quantized")
        if metadata.enable_flash_mla:
            raise ValueError("the Kimi K3.1 MLA does not run FlashMLA")
        is_generation = attention_input_type == AttentionInputType.generation_only
        if not is_generation and attention_input_type != AttentionInputType.context_only:
            raise ValueError("the MLA attention runs context-only or generation-only calls")
        # The MLA context attends separate Q / KV, not through the paged-context FMHA.
        metadata.use_paged_context_fmha = False
        output = q.new_empty((q.size(0), self.num_heads * self.kv_lora_rank))
        if cu_q_seqlens is None:
            cu_q_seqlens = metadata.cu_q_seqlens
        if cu_kv_seqlens is None:
            cu_kv_seqlens = metadata.cu_kv_seqlens

        if sparse_attn_indices is None:
            sparse_attn_indices = self.sparse_attn_predict(
                q, metadata, is_generation, sparse_backend_args
            )
        aux_kv_cache_pool_ptr = self._k31_aux_kv_cache_pool_ptr
        self._k31_aux_kv_cache_pool_ptr = None

        local_layer_idx = self.get_local_layer_idx(metadata)
        if local_layer_idx == 0 and (
            metadata.spec_bl_tree_first_sparse_mask_offset_kv is not None
            and metadata._seq_lens_cuda is not None
        ):
            metadata.update_blackwell_first_sparse_mask_offset()
        self.ensure_rope_table_size(metadata.max_seq_len)
        self.local_layer_idx = local_layer_idx
        if metadata.spec_decoding_bl_tree_mask is not None and local_layer_idx == 0:
            metadata.spec_decoding_bl_tree_mask.zero_()

        attention_window_size = None
        if metadata.kv_cache_manager is not None:
            attention_window_size = metadata.kv_cache_manager.max_attention_window_vec[
                local_layer_idx
            ]
        if attention_window_size is None:
            attention_window_size = metadata.max_seq_len
        if metadata.max_context_q_len_override is not None:
            raise ValueError("the Kimi K3.1 MLA has no encoder CUDA graphs")

        rope = self.rope_params
        if metadata.is_cuda_graph:
            metadata.workspace_reclaimable = False
        if (
            is_generation
            and metadata.num_seqs == 1
            and metadata.num_contexts == 0
            and getattr(metadata.kv_cache_manager, "_k31_layer_latents", False)
        ):
            from ...kernels.attention.sparse_tensor_verify import SparseTensorVerify

            if self._verify_tensor_mla is None:
                self._verify_tensor_mla = SparseTensorVerify()
            if self._verify_tensor_mla.try_run(
                quant_q_buffer,
                metadata.kv_cache_manager.k31_layer_latent(local_layer_idx),
                sparse_attn_indices,
                output,
                mla_bmm1_scale,
                mla_bmm2_scale,
                metadata.kv_lens_cuda_runtime,
            ):
                return output
        if (
            is_generation
            and self._dep_sparse_target
            and self.has_fp8_kv_cache
            and self.skip_correction_threshold == 0
            and try_dep_sparse_mla(
                metadata,
                local_layer_idx,
                quant_q_buffer,
                sparse_attn_indices,
                mla_bmm1_scale,
                mla_bmm2_scale,
                output,
            )
        ):
            return output

        thop_attention(
            q=q,
            k=None,
            v=None,
            output=output,
            output_sf=None,
            workspace=metadata.effective_workspace,
            sequence_length=metadata.kv_lens_cuda_runtime,
            host_past_key_value_lengths=metadata.kv_lens_runtime,
            host_total_kv_lens=metadata.host_total_kv_lens,
            context_lengths=metadata.prompt_lens_cuda_runtime,
            host_context_lengths=metadata.prompt_lens_cpu_runtime,
            host_request_types=metadata.host_request_types_runtime,
            max_context_q_len_override=None,
            kv_cache_block_offsets=metadata.kv_cache_block_offsets,
            host_kv_cache_pool_pointers=self._k31_pool_pointers(
                metadata, metadata.host_kv_cache_pool_pointers
            ),
            host_kv_cache_pool_mapping=metadata.host_kv_cache_pool_mapping,
            cache_indirection=metadata.cache_indirection,
            kv_scale_orig_quant=self.kv_scale_orig_quant,
            kv_scale_quant_orig=self.kv_scale_quant_orig,
            out_scale=None,
            rotary_inv_freq=self.rotary_inv_freq,
            rotary_cos_sin=self.rotary_cos_sin,
            latent_cache=latent_cache,
            q_pe=q_pe,
            block_ids_per_seq=metadata.block_ids_per_seq,
            attention_sinks=None,
            is_fused_qkv=False,
            update_kv_cache=True,
            predicted_tokens_per_seq=self.predicted_tokens_per_seq,
            local_layer_idx=local_layer_idx,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            tokens_per_block=metadata.tokens_per_block,
            max_num_requests=metadata.max_num_requests,
            max_context_length=metadata.max_context_length,
            max_seq_len=metadata.max_seq_len,
            attention_window_size=attention_window_size,
            beam_width=metadata.effective_beam_width,
            mask_type=_MASK_CAUSAL,
            quant_mode=self.quant_mode,
            q_scaling=self.q_scaling,
            position_embedding_type=self.position_embedding_type,
            rope_dim=rope.dim,
            rope_base=rope.theta,
            rope_scale_type=int(rope.scale_type),
            rope_scale=rope.scale,
            rope_short_m_scale=rope.short_m_scale,
            rope_long_m_scale=rope.long_m_scale,
            rope_max_positions=rope.max_positions,
            rope_original_max_positions=rope.original_max_positions,
            use_paged_context_fmha=metadata.use_paged_context_fmha,
            attention_input_type=int(attention_input_type),
            is_mla_enable=True,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            rope_append=self.rope_append,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=metadata.helix_position_offsets,
            helix_is_inactive_rank=metadata.helix_is_inactive_rank,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=metadata.is_spec_decoding_enabled,
            use_spec_decoding=metadata.use_spec_decoding,
            is_spec_dec_tree=metadata.is_spec_dec_tree,
            spec_decoding_generation_lengths=metadata.spec_decoding_generation_lengths,
            spec_decoding_position_offsets=get_spec_decoding_position_offsets(metadata),
            spec_decoding_packed_mask=metadata.spec_decoding_packed_mask,
            spec_decoding_bl_tree_mask_offset=metadata.spec_decoding_bl_tree_mask_offset,
            spec_decoding_bl_tree_mask=metadata.spec_decoding_bl_tree_mask,
            spec_bl_tree_first_sparse_mask_offset_kv=metadata.spec_bl_tree_first_sparse_mask_offset_kv,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=sparse_attn_indices,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=self.sparse_params.indices_block_size,
            num_sparse_topk=metadata.num_sparse_topk,
            sparse_attn_kv_lens=None,
            skip_softmax_threshold_scale_factor_prefill=0.0,
            skip_softmax_threshold_scale_factor_decode=0.0,
            skip_softmax_stat=self.skip_softmax_stat,
            cu_q_seqlens=cu_q_seqlens,
            cu_kv_seqlens=cu_kv_seqlens,
            fmha_scheduler_counter=fmha_scheduler_counter,
            mla_bmm1_scale=mla_bmm1_scale,
            mla_bmm2_scale=mla_bmm2_scale,
            quant_q_buffer=quant_q_buffer,
            flash_mla_tile_scheduler_metadata=metadata.flash_mla_tile_scheduler_metadata,
            flash_mla_num_splits=metadata.flash_mla_num_splits,
            num_contexts=metadata.num_contexts,
            num_ctx_tokens=metadata.num_ctx_tokens,
            trtllm_gen_jit_warmup=metadata.trtllm_gen_jit_warmup,
            aux_kv_cache_pool_ptr=aux_kv_cache_pool_ptr,
            is_cross=metadata.is_cross,
            cross_kv=None,
            relative_attention_bias=None,
            relative_attention_max_distance=0,
            spec_decoding_target_max_draft_tokens=metadata.max_total_draft_tokens,
            quant_scale_qkv=None,
            dsv4_inv_rope_cos_sin_cache=None,
            enable_dsv4_epilogue_fusion=False,
            max_num_sequences=metadata.max_num_sequences,
            force_prepare_spec_dec_tree_mask=metadata.force_prepare_spec_dec_tree_mask,
            kv_norm_weight=None,
            kv_norm_eps=1e-6,
            skip_correction_threshold=self.skip_correction_threshold,
        )
        return output
