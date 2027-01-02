# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' MSA backend on this ModelCore: the family's MSA classes with the decode path these workers run.

* `DepMsaSparseAttention` (the family's `MiniMaxM31MsaSparseAttention`): a pure-decode step over the NVFP4 index-K
  pages selects its blocks with the Q8KV4 decode indexer (`indexer`: score, then the token-major select); any other
  step (a context or mixed step) runs the family's indexer.
* `DepMsaMetadata`: a pure-decode step also stages the Q8KV4 indexer plan of its generation rows in `prepare()`.
* `DepMsaDecodeFmha` (the family's `M31MsaDecodeFmha`): a sparse layer's generation rows run the Q8KV4 sparse
  decode (`q8kv4_decode`), into its MXFP8 form when the layer asked for it (`Mxfp8OutputRequest`); a call outside
  the kernel's contract runs the stock sparse decode, logged once.
* `DepKVCacheManagerV2` (the family's `MiniMaxM31KVCacheManagerV2`): the decode producer writes the NVFP4 index-K
  pages itself, so no FP8 index-K sink is allocated or priced.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    default_sparse_layer_ids,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.cache_manager import (
    NVFP4_INDEX_K_DIM,
    MiniMaxM31KVCacheManagerV2,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
    MiniMaxM31MsaSparseAttention,
    MiniMaxM31MsaSparseAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_decode import M31MsaDecodeFmha
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_prefill import M31MsaPrefillFmha
from tensorrt_llm.logger import logger

from . import indexer as _indexer
from . import q8kv4_decode as _q8kv4_decode

_logged: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(f"[M3.1 DEP] {message}")


@dataclass
class Mxfp8OutputRequest:
    """A layer's request to receive its sparse decode output quantized to MXFP8, for its o_proj.

    The backend passes this request to the decode FMHA for one generation-only call of `rows` rows.
    When the Q8KV4 decode covers every row of the step in one call, it leaves the BF16 output unwritten,
    sets `output` to it, and sets `data` / `scales` to its MXFP8 form, bitwise equal to
    `trtllm::mxfp8_quantize(output, True)`. These are the kernel plan's buffers, valid until the next layer's decode.
    Otherwise the output is written as BF16 and `data` stays None.
    """

    rows: int
    output: Optional[torch.Tensor] = None
    data: Optional[torch.Tensor] = None
    scales: Optional[torch.Tensor] = None


@dataclass(kw_only=True, slots=True)
class _DepMsaForwardArgs(SparseBackendForwardArgs):
    msa_mxfp8_output: Mxfp8OutputRequest


class DepMsaDecodeFmha(M31MsaDecodeFmha):
    """The family's generation FMHA with the sparse layers on the Q8KV4 sparse decode."""

    def _run_sparse(
        self,
        params,
        kv_block_indexes: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.triton_sparse_decode import (
            minimax_m3_sparse_attn_decode,
        )
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
            msa_paged_kv,
        )

        attn = params.attn
        head_dim = attn.head_dim
        num_tokens = params.num_tokens
        manager = params.meta.kv_cache_manager
        if not manager.is_nvfp4_layer(attn.layer_idx):
            raise RuntimeError(
                f"MiniMax-M3.1 DEP layer {attn.layer_idx}: the sparse decode needs an NVFP4 KV cache layer"
            )
        dequant_scales = params.fwd.sparse_runtime_params.nvfp4_kv_dequant_scales
        if dequant_scales is None:
            raise RuntimeError("NVFP4 sparse decode requires dequantization scales")
        k_paged, v_paged = msa_paged_kv(manager, attn.layer_idx)
        k_scale, v_scale = dequant_scales
        scales = manager.get_block_scale_buffers(attn.layer_idx, "HND")
        decode_args = (
            params.query_input.view(num_tokens, attn.num_heads, head_dim),
            k_paged,
            v_paged,
            # The kernel reads the top-k table head-major and the select writes it token-major, so this is a view of
            # the select's table.
            kv_block_indexes[params.token_offset : params.token_offset + num_tokens].permute(
                1, 0, 2
            ),
            block_table,
            seq_lens,
        )
        decode_kwargs = dict(
            sm_scale=(head_dim**-0.5) / float(attn.q_scaling),
            output=params.output.view(num_tokens, attn.num_heads, head_dim),
            decode_query_len=params.input_seq_length,
            k_block_scale=scales[:, 0],
            v_block_scale=scales[:, 1],
            k_global_scale=k_scale,
            v_global_scale=v_scale,
        )
        plan_cache = params.meta.fmha_plan_caches.setdefault(_q8kv4_decode.PLAN_CACHE_KEY, {})
        args = params.fwd.sparse_backend_args
        request = args.msa_mxfp8_output if isinstance(args, _DepMsaForwardArgs) else None
        if request is not None and params.token_offset == 0 and int(num_tokens) == request.rows:
            quantized = _q8kv4_decode.try_decode_mxfp8(
                *decode_args, plan_cache=plan_cache, **decode_kwargs
            )
            if quantized is not None:
                request.output = params.output
                request.data, request.scales = quantized
                return
        if _q8kv4_decode.try_decode(*decode_args, plan_cache=plan_cache, **decode_kwargs):
            return
        # MV2-EXCEPTION(target): a call outside the Q8KV4 kernel's contract (decided by its shape and scales) runs the
        # stock sparse decode, which computes the same attention; the choice moves into the op with the op layer.
        _log_once(
            "q8kv4_decline",
            f"a sparse decode call outside the Q8KV4 kernel's contract ran the stock sparse decode (first: layer "
            f"{attn.layer_idx}, {int(num_tokens)} rows)",
        )
        minimax_m3_sparse_attn_decode(*decode_args, **decode_kwargs)


class DepMsaMetadata(MiniMaxM31MsaSparseAttentionMetadata):
    """The family's MSA step metadata; a pure-decode step over NVFP4 index-K also stages its Q8KV4 indexer plan."""

    _msa_q8kv4_plan: Optional[_indexer.Q8KV4Plan] = None

    def _build_step_plans(self) -> None:
        super()._build_step_plans()
        self._msa_q8kv4_plan = None
        if not self._msa_fields_ready or self._msa_params is None or not self._msa_runs_no_fmha():
            return
        if str(getattr(self.kv_cache_manager, "indexer_kv_dtype", "")) != "nvfp4":
            return
        self._stage_q8kv4_plan()

    def _stage_q8kv4_plan(self) -> None:
        """Look up (or build, outside capture) the Q8KV4 plan for this step's generation rows."""
        span = self._msa_decode_span
        row_first, row_last = int(span.row_first), int(self.num_seqs)
        block_table = self.msa_block_table[row_first:row_last]
        seq_lens = self.msa_seq_lens_cuda[row_first:row_last]
        params = self._msa_params
        num_index_heads = int(params.sharded_index_head_count(self.mapping))
        num_kv_heads = int(params.sharded_head_counts(self.mapping)[1])
        if not _indexer.q8kv4_supported(
            num_heads=num_index_heads,
            num_kv_heads=num_kv_heads,
            query_len=int(span.query_len),
            max_pages=int(block_table.shape[1]),
            capability=torch.cuda.get_device_capability(block_table.device),
        ):
            raise RuntimeError(
                "MiniMax-M3.1 NVFP4 index-K: the Q8KV4 decode indexer does not serve "
                f"{num_index_heads} index head(s) over {num_kv_heads} KV head(s), {span.query_len} query tokens and "
                f"{int(block_table.shape[1])} pages on this device."
            )
        self._msa_q8kv4_plan = _indexer.get_or_plan(
            self.fmha_plan_caches.setdefault(_indexer.PLAN_CACHE_KEY, {}),
            block_table=block_table,
            seq_lens=seq_lens,
            query_len=int(span.query_len),
            num_heads=num_index_heads,
        )

    @property
    def msa_q8kv4_plan(self) -> Optional[_indexer.Q8KV4Plan]:
        """This step's Q8KV4 plan over its generation rows (a pure-decode step over NVFP4 index-K), else None."""
        return self._msa_q8kv4_plan


class DepMsaSparseAttention(MiniMaxM31MsaSparseAttention):
    """The family's MSA backend whose pure-decode NVFP4 steps select blocks with the Q8KV4 decode indexer."""

    Metadata = DepMsaMetadata
    prepended_fmha_lib_classes = (DepMsaDecodeFmha, M31MsaPrefillFmha)
    msa_mxfp8_output: Mxfp8OutputRequest | None = None

    def sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata,
        forward_args: AttentionForwardArgs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        args = forward_args.sparse_backend_args
        if self.msa_mxfp8_output is not None and args is not None:
            forward_args.sparse_backend_args = _DepMsaForwardArgs(
                topk_indices=args.topk_indices,
                block_sparse_inputs=args.block_sparse_inputs,
                msa_mxfp8_output=self.msa_mxfp8_output,
            )
        return super().sparse_attn_predict(q, k, metadata, forward_args)

    def run_indexer(
        self,
        idx_q: torch.Tensor,
        idx_k: Optional[torch.Tensor],
        metadata,
        *,
        idx_sm_scale: Optional[float] = None,
        idx_k_prewritten: bool = False,
    ) -> torch.Tensor:
        """The selected blocks, [total_q, num_kv_heads, 16]: on a pure-decode step over NVFP4 index-K the Q8KV4
        decode indexer's token-major table, on any other step the family's selection."""
        plan = getattr(metadata, "msa_q8kv4_plan", None)
        if plan is None:
            return super().run_indexer(
                idx_q,
                idx_k,
                metadata,
                idx_sm_scale=idx_sm_scale,
                idx_k_prewritten=idx_k_prewritten,
            )
        config = self.attn_layer_config.m3_config
        num_tokens = int(idx_q.shape[0])
        idx_q_view = idx_q.view(num_tokens, config.num_index_heads, config.sparse_index_dim)
        if idx_q_view.dtype != torch.float8_e4m3fn or idx_k is not None:
            raise ValueError(
                "The MiniMax-M3.1 NVFP4 indexer requires fused FP8 index-Q and an already-populated index-K cache "
                "(live index-K must be None)."
            )
        data, scale = self._nvfp4_index_k(metadata)
        return _indexer.run_q8kv4(plan, idx_q_view, data, scale, layer_idx=self.layer_idx)

    def _nvfp4_index_k(self, metadata) -> Tuple[torch.Tensor, torch.Tensor]:
        """This layer's NVFP4 index-K pages as (E2M1 rows, E4M3 scales), split once per pool view."""
        raw = metadata.msa_idx_k_cache(self.layer_idx)
        key = (raw.data_ptr(), tuple(raw.shape), raw.stride())
        cached = self.__dict__.get("_dep_nvfp4_index_k")
        if cached is None or cached[0] != key:
            cached = (key, _indexer.split_nvfp4_index_k(raw))
            self.__dict__["_dep_nvfp4_index_k"] = cached
        return cached[1]


def _nvfp4_index_k_layers(model_config, mapping, num_layers, kwargs) -> int:
    """The sparse layers this rank holds whose index-K is NVFP4 (0 for another index-K dtype)."""
    sparse_config = getattr(model_config, "sparse_attention_config", None)
    if str(getattr(sparse_config, "indexer_kv_dtype", "bf16")) != "nvfp4":
        return 0
    config = model_config.pretrained_config
    config = getattr(config, "text_config", None) or config
    num_target_layers = int(num_layers if num_layers is not None else config.num_hidden_layers)
    local_layers = (
        list(mapping.pp_layers(num_target_layers))
        if mapping.pp_size > 1
        else list(range(num_target_layers))
    )
    sparse_layer_ids = kwargs.get("sparse_layer_ids")
    if sparse_layer_ids is None:
        sparse_layer_ids = default_sparse_layer_ids(config, num_target_layers)
    sparse_layer_ids = set(int(layer) for layer in sparse_layer_ids)
    return sum(1 for layer in local_layers if layer in sparse_layer_ids)


class DepKVCacheManagerV2(MiniMaxM31KVCacheManagerV2):
    """The family's KV cache manager without the FP8 index-K sink."""

    def _build_nvfp4_index_k_sink(self) -> None:
        """Build no sink, but check that the index-K pool addresses the main pool's pages (the producer writes both at
        the same slot)."""
        if not self._index_k_buffers:
            return
        kv_layout = self._main_kv_view_layout
        main_pages = {
            int(self.get_buffers(layer_idx, kv_layout).shape[0])
            for layer_idx in self._index_k_buffers
        }
        index_pages = {
            int(view.shape[0]) for view in self._index_k_buffers.values() if view is not None
        }
        if len(main_pages) != 1 or index_pages != main_pages:
            raise ValueError(
                "MiniMax M3.1 NVFP4 index-K needs the index-K pool to address the main pool's pages: main pages "
                f"{sorted(main_pages)}, index-K pages {sorted(index_pages)}"
            )

    @classmethod
    def _extra_bytes_per_token(cls, model_config, mapping, num_layers, kwargs) -> int:
        extra = super()._extra_bytes_per_token(model_config, mapping, num_layers, kwargs)
        if _nvfp4_index_k_layers(model_config, mapping, num_layers, kwargs):
            # The family prices one FP8 sink row per token on top of the NVFP4 pages.
            extra -= NVFP4_INDEX_K_DIM
        return extra


def use_dep_backend(module) -> bool:
    """Rebuild `module.attn`, the registry's MiniMax-M3 MSA backend, as `DepMsaSparseAttention` with the same
    arguments. Return whether it did."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention

    stock = getattr(module, "attn", None)
    if not isinstance(stock, MiniMaxM3MsaSparseAttention) or isinstance(
        stock, DepMsaSparseAttention
    ):
        return False
    attn_layer_config = stock.attn_layer_config
    backend = DepMsaSparseAttention(
        stock.layer_idx,
        stock.num_heads,
        stock.head_dim,
        stock.num_kv_heads,
        quant_config=stock.quant_config,
        q_scaling=attn_layer_config.q_scaling,
        pos_embd_params=None,
        skip_create_weights_in_init=True,
        sparse_params=stock.sparse_params,
        mla_params=None,
        attention_chunk_size=attn_layer_config.attention_chunk_size,
        dtype=None,
        aux_stream=None,
        kv_cache_dtype=attn_layer_config.kv_cache_dtype,
        skip_correction_threshold=0.0,
        gqa_decode=None,
        cache_context_plan=bool(getattr(stock, "cache_context_plan", False)),
    )
    backend.update_quant_config(stock.quant_config)
    module.attn = backend
    return True


def sparse_attention_classes() -> Any:
    """`RuntimeHooks.sparse_attention`: the family's MSA warmup steps."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import engine as _engine
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import SparseAttentionClasses

    return SparseAttentionClasses(
        warmup_scope=_engine.warmup_scope, indexer_prewarm=_engine.indexer_prewarm
    )


@contextlib.contextmanager
def mxfp8_output_request(attn_backend, request: Optional[Mxfp8OutputRequest]):
    """Set `request` on the backend for one attention call."""
    if request is None:
        yield
        return
    previous = attn_backend.msa_mxfp8_output
    attn_backend.msa_mxfp8_output = request
    try:
        yield
    finally:
        attn_backend.msa_mxfp8_output = previous


def runtime_hooks_fields() -> Dict[str, Any]:
    """The `RuntimeHooks` fields this area needs: the backend and KV cache manager classes the engine builds the step
    metadata and the KV cache from, and the family's MSA warmup steps."""
    return dict(
        sparse_attention=sparse_attention_classes(),
        attention_backend_cls=DepMsaSparseAttention,
        kv_cache_manager_cls=DepKVCacheManagerV2,
    )


__all__ = [
    "DepKVCacheManagerV2",
    "DepMsaDecodeFmha",
    "DepMsaMetadata",
    "DepMsaSparseAttention",
    "Mxfp8OutputRequest",
    "mxfp8_output_request",
    "runtime_hooks_fields",
    "use_dep_backend",
]
