# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TriAttention KV-cache compression: periodic physical KV eviction during generation.

Every ``beta`` confirmed tokens, cached tokens are scored with a trigonometric
importance score from offline calibration and tokens outside the top-``budget``
keep set are physically deleted; decode runs the model's standard attention over
the compacted cache. Kept keys keep their original RoPE rotation (no re-RoPE).
KV pools must be read with ``kv_layout="HND"``. Calibration comes from the
official tool (github.com/WeianMao/triattention) and is converted at load.
"""

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
import triton
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.logger import logger

from ...distributed import allgather
from ...distributed.communicator import Distributed
from ...memory_buffer_utils import Buffers, get_memory_buffers
from ...model_config import _get_kv_cache_layer_specs
from ...modules.top_k import TopK, TopKImplementation
from ...pyexecutor.config_utils import get_layer_attention_window
from ...speculative.interface import SpeculativeDecodingMode
from ..buffers import use_buffers
from ..token_eviction.compaction import DenseKVCompaction, KVLayout, build_dense_kv_layout
from ..token_eviction.manager import EvictionCapabilities, EvictionRequest, TokenEvictionManager
from .triattention_cute_score_fused import PADDED_HEAD_COLUMNS, build_score_pipeline
from .triattention_kernels import (
    compute_mean_phase,
    fold_union_ranks,
    reduce_per_head_scores,
    settle_ties,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import (
        KvCacheCompressionConfig,
        TriAttentionKvCacheCompressionConfig,
    )
    from tensorrt_llm.mapping import Mapping

    from ...pyexecutor.llm_request import LlmRequest
    from ...pyexecutor.scheduler import ScheduledRequests


# Required keys for the calibration ``.pt`` consumed by TriAttention.
_REQUIRED_CALIBRATION_KEYS = frozenset({"E_q", "E_q_norm", "omega", "freq_scale_sq"})

# Physical TopK rows follow the 256-token reduce/tie kernel tiles.
_SELECTION_WIDTH_ALIGNMENT = 256

# Match the first score exchange: count, request ID, prompt, source and compressed lengths.
_EMPTY_TP_PLAN = (0, 0, 0, 0, 0)
_FAILED_TP_PLAN = (-1,) * len(_EMPTY_TP_PLAN)

_MEAN_PHASE_MAX_POSITION = 1 << 24
_MEAN_PHASE_MAX_OFFSET = 1 << 16


def _find_vanilla_layer(*configs) -> int | None:
    """A layer may override the backend selected by its model."""
    from ...attention.backends import VanillaAttention

    for config in configs:
        for ref in getattr(config, "extra_attrs", {}).get("attn_layers", {}).values():
            layer = ref()
            name = getattr(layer, "attn_backend", None)
            if (name or "").upper() == "VANILLA" or isinstance(
                getattr(layer, "attn", None), VanillaAttention
            ):
                return layer.layer_idx
    return None


def _resolve_attention_windows(model, text_config, specs) -> dict[int, int | None]:
    """Resolve per-layer overrides before falling back to the generic text configuration."""
    windows = {i: spec.attention_window for i, spec in enumerate(specs or ())}
    if getattr(text_config, "model_type", None) == "exaone_moe":
        from ...models.modeling_exaone_moe import get_exaone_attention_window

        n = text_config.num_hidden_layers
        total = n + len(getattr(text_config, "mtp_layer_types", None) or ())
        for i in range(total):
            windows[i] = get_exaone_attention_window(text_config, i, i >= n)

    config = getattr(model, "model_config", None)
    for ref in getattr(config, "extra_attrs", {}).get("attn_layers", {}).values():
        layer = ref()
        if hasattr(layer, "attention_window_size"):
            windows[layer.layer_idx] = layer.attention_window_size
        elif hasattr(layer, "sliding_window"):
            windows[layer.layer_idx] = layer.sliding_window

    # Modeling V2 GPT-OSS uses the same mask for prefill and decode.
    decoder = getattr(model, "model", None)
    sliding = getattr(decoder, "sliding", None)
    if isinstance(sliding, (list, tuple)) and hasattr(decoder, "window"):
        for i, enabled in enumerate(sliding):
            windows[i] = decoder.window if enabled else None
    return windows


class TriAttentionCompressionManager(TokenEvictionManager):
    """KV-cache compression manager for periodic TriAttention eviction."""

    _failed_reclaim_batch_size = 0

    capabilities = EvictionCapabilities(
        kv_layouts=("dense_kv",),
        parallelism=("tp", "attention_dp", "pp"),
        supports_disaggregated_serving=True,
        supports_independent_draft_kv_cache=True,
    )

    @staticmethod
    def speculative_modes_for(
        config: "KvCacheCompressionConfig",
    ) -> tuple[SpeculativeDecodingMode, ...]:
        """Resolve the supported one-model modes before loading calibration."""
        if not config.supports_speculative_decoding():
            return ()
        return (
            SpeculativeDecodingMode.MTP,
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
            SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
        )

    def __init__(
        self,
        config: "TriAttentionKvCacheCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
        model: torch.nn.Module | None = None,
        mapping: Optional["Mapping"] = None,
        has_appended_mtp: bool = False,
    ) -> None:
        """Validate selector support before loading calibration or allocating buffers."""
        super().__init__(config, pretrained_config=pretrained_config)
        if config.budget > 16384:
            raise ValueError(
                f"TriAttention budget must be at most 16384 for the Blackwell TopK selector; "
                f"got {config.budget}"
            )
        model_config = getattr(model, "model_config", None)
        draft_config = getattr(model, "draft_config", None)
        for cfg in (model_config, draft_config):
            if (getattr(cfg, "attn_backend", None) or "").upper() == "VANILLA":
                raise ValueError("TriAttention does not support attn_backend='VANILLA'")
        self._vanilla_layer = _find_vanilla_layer(model_config, draft_config)
        if self._vanilla_layer is not None and (mapping is None or mapping.pp_size == 1):
            raise ValueError(
                f"TriAttention does not support VANILLA at layer {self._vanilla_layer}"
            )

        text_config = pretrained_config.get_text_config()
        if has_appended_mtp and getattr(text_config, "model_type", None) == "exaone_moe":
            raise ValueError(
                "TriAttention cannot score non-rotary EXAONE keys with appended MTP layers."
            )
        # The model describes global KV heads. Cache pools already contain the TP-local heads.
        specs = _get_kv_cache_layer_specs(model_config)
        self._attention_windows = _resolve_attention_windows(model, text_config, specs)
        heads = getattr(
            text_config, "num_key_value_heads", getattr(text_config, "num_attention_heads", None)
        )
        if specs:
            heads = [spec.num_kv_heads for spec in specs]
        if isinstance(heads, (tuple, list)) and mapping is not None and mapping.pp_size == 1:
            scored = []
            for i, count in enumerate(heads):
                if i not in self._attention_windows:
                    self._attention_windows[i] = get_layer_attention_window(text_config, i)
                if count and self._attention_windows[i] is None:
                    scored.append(count)
            heads = min(scored, default=None)
        self._global_kv_heads = heads
        self._prepared_generation_batch: Optional["ScheduledRequests"] = None
        self.budget = config.budget
        self.beta = config.beta
        self.eviction_mode = config.eviction_mode
        self.supported_speculative_modes = self.speculative_modes_for(config)
        if mapping is not None:
            self._validate_parallelism(mapping)
        if self.eviction_mode == "union" and not config.normalize_scores:
            logger.warning("TriAttention union mode enables score normalization")
        self.normalize_scores = self.eviction_mode == "union" or config.normalize_scores
        self.calibration_path = config.calibration_path
        self._load_calibration()

    def _validate_parallelism(self, mapping: "Mapping", layout: KVLayout | None = None) -> None:
        """Require all layers and query heads that contribute to each decision."""
        if mapping.pp_size > 1 and self.eviction_mode != "per_layer_perhead":
            raise ValueError(
                f"TriAttention {self.eviction_mode} requires cross-layer scores and does not "
                "support pipeline parallelism. Use per_layer_perhead for PP."
            )
        shared_tp = mapping.tp_size > 1 and mapping.tp_group_shares_requests
        if not shared_tp or self.eviction_mode == "union":
            return
        heads = self._global_kv_heads
        if isinstance(heads, (tuple, list)):
            # PP peers only know their own writers' windows. Check the resolved local layout
            # during the coordinated bind, before taking ownership of KV history.
            if layout is None:
                return
            heads = min(
                (heads[layout.global_layer_ids[i]] for i in layout.dense_layers), default=None
            )
        if heads is None or mapping.tp_size > heads:
            raise ValueError(
                f"TriAttention {self.eviction_mode} cannot score replicated KV heads. "
                f"TP size {mapping.tp_size} requires at least that many global KV heads "
                f"on each scored layer (minimum: {heads}). Use union for replicated heads."
            )

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: Optional[KVCacheManagerV2] = None,
    ) -> None:
        """Finalize state whose geometry is owned by the constructed KVCMs."""
        self.unbind_kv_cache_managers()
        # Only the owning PP rank can see a local override. Report it during coordinated binding.
        if self._vanilla_layer is not None:
            raise ValueError(
                f"TriAttention does not support VANILLA at layer {self._vanilla_layer}"
            )
        mapping = kv_cache_manager.mapping
        draft_layers = kv_cache_manager.draft_layer_ids
        if self.eviction_mode != "union" and (draft_kv_cache_manager is not None or draft_layers):
            raise ValueError("TriAttention requires eviction_mode='union' to compact draft KV")
        text_config = self.pretrained_config.get_text_config()
        if draft_kv_cache_manager is not None and (
            any(draft_kv_cache_manager.max_attention_window_vec or ())
            # Only appended draft layers share the target model's window schedule.
            or any(
                self._attention_windows.get(i)
                for i in draft_kv_cache_manager.pp_layers
                if i >= text_config.num_hidden_layers
            )
        ):
            raise ValueError("Dense draft compaction requires full-attention layers")
        max_draft_tokens = int(kv_cache_manager.max_total_draft_tokens)
        # Cover acceptance at the threshold and one resumed step.
        width = self.budget + self.beta + 2 * max_draft_tokens + 1
        alignment = _SELECTION_WIDTH_ALIGNMENT
        self._selection_width_capacity = triton.cdiv(width, alignment) * alignment
        shared_tp = mapping.tp_size > 1 and mapping.tp_group_shares_requests
        self.cross_rank_stages = ("scoring",) if shared_tp and self.eviction_mode == "union" else ()
        windows = self._attention_windows.copy()
        for layer in draft_layers:
            windows.setdefault(layer, None)
        layout = build_dense_kv_layout(
            kv_cache_manager,
            model_config=text_config,
            attention_windows=windows,
        )
        self._validate_parallelism(mapping, layout)
        longest_window = max(layout.sliding_layers, default=0)
        if self.budget < longest_window:
            raise ValueError(f"budget={self.budget} must cover sliding window {longest_window}")
        draft_layout = (
            build_dense_kv_layout(draft_kv_cache_manager)
            if draft_kv_cache_manager is not None
            else None
        )
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._request_capacity = kv_cache_manager.max_batch_size
        try:
            self._initialize_dense_kv(layout, draft_layout)
        except BaseException:
            self.unbind_kv_cache_managers()
            raise

    def _load_calibration(self) -> None:
        raw = torch.load(self.calibration_path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and _REQUIRED_CALIBRATION_KEYS <= set(raw):
            e_q = raw["E_q"]
            e_q_norm = raw["E_q_norm"]
            omega = raw["omega"]
            freq_scale_sq = raw["freq_scale_sq"]
        elif isinstance(raw, dict) and {"metadata", "stats"} <= set(raw):
            stats = raw["stats"]
            metadata = raw["metadata"]
            if "sampled_heads" in metadata:
                heads = [(int(layer), int(head)) for layer, head in metadata["sampled_heads"]]
            else:
                heads = [
                    (
                        int(key[len("layer") : key.index("_head")]),
                        int(key[key.index("_head") + len("_head") :]),
                    )
                    for key in stats
                ]
            num_layers = max(layer for layer, _ in heads) + 1
            num_heads = max(head for _, head in heads) + 1
            freq_count = int(next(iter(stats.values()))["q_mean_real"].numel())
            e_q = torch.zeros(num_layers, num_heads, freq_count, dtype=torch.complex64)
            e_q_norm = torch.zeros(num_layers, num_heads, freq_count, dtype=torch.float32)
            for layer, head in heads:
                head_stats = stats[f"layer{layer:02d}_head{head:02d}"]
                e_q[layer, head] = torch.complex(
                    head_stats["q_mean_real"].float(),
                    head_stats["q_mean_imag"].float(),
                )
                e_q_norm[layer, head] = head_stats["q_abs_mean"].float()

            config = self.pretrained_config.get_text_config()
            # transformers >= 5.5 folds rope_theta/rope_type into
            # rope_parameters, but the executor's config loader clears it for
            # models with default (unscaled) RoPE and keeps the canonical
            # value on config.rope_theta.
            rope_params = config.to_dict()["rope_parameters"]
            if rope_params is None:
                rope_params = {"rope_type": "default", "rope_theta": config.rope_theta}
            if all(isinstance(value, dict) for value in rope_params.values()):
                raise ValueError(
                    "TriAttention does not support per-layer-type rope parameters "
                    f"(model_type={config.model_type})"
                )
            rope_type = rope_params["rope_type"]
            if rope_type == "default":
                # "default" has no ROPE_INIT_FUNCTIONS entry.
                head_dim = freq_count * 2
                base = float(rope_params["rope_theta"])
                positions = torch.arange(0, head_dim, 2, dtype=torch.float32)
                omega = (1.0 / (base ** (positions / head_dim)))[:freq_count].clone()
                attention_scale_sq = 1.0
            else:
                inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_type](config, device="cpu")
                omega = inv_freq.to(torch.float32)[:freq_count].clone()
                attention_scale_sq = float(attention_factor) ** 2
            freq_scale_sq = torch.full((freq_count,), attention_scale_sq, dtype=torch.float32)
            logger.info(
                f"TriAttention: converted official calibration {self.calibration_path}"
                f" -> E_q[L={num_layers}, H={num_heads}, F={freq_count}]"
            )
        else:
            got = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
            raise ValueError(
                f"Unrecognized calibration at {self.calibration_path}: expected the "
                f"official {{metadata, stats}} layout or "
                f"{sorted(_REQUIRED_CALIBRATION_KEYS)}; got {got}."
            )

        self._freq_scale_sq = freq_scale_sq.to(dtype=torch.float32)
        self._omega = omega
        # Pre-split query stats + MLR coefficient, shapes [L, H, F].
        self._calibration_q_real = e_q.real.to(torch.float32).contiguous()
        self._calibration_q_imag = e_q.imag.to(torch.float32).contiguous()
        self._calibration_mlr_coef = (
            e_q_norm.to(torch.float32) - e_q.abs().to(torch.float32)
        ).contiguous()

    # ---- framework hooks (call order) ----

    def on_request_init(self, request: "LlmRequest", **kwargs) -> None:
        """Validate phase positions without allocating request-dependent storage."""
        super().on_request_init(request, **kwargs)
        max_position = int(request.py_prompt_len) + min(
            int(request.py_max_new_tokens),
            max(int(self.kv_cache_manager.max_seq_len) - int(request.py_prompt_len), 0),
        )
        # compute_mean_phase adds offsets through 2**16 in FP32. Every
        # integer through 2**24 (inclusive) must remain exactly representable.
        if max_position + _MEAN_PHASE_MAX_OFFSET > _MEAN_PHASE_MAX_POSITION:
            raise ValueError("TriAttention position exceeds the exact-FP32 phase range")

    def on_generation_step_begin(self, scheduled_batch: "ScheduledRequests", **kwargs) -> None:
        self._prepared_generation_batch = scheduled_batch

    def on_generation_step_end(self, scheduled_batch: "ScheduledRequests", **kwargs) -> None:
        # Overlap can reserve the next batch before the previous batch commits.
        prepared = self._prepared_generation_batch
        if prepared is scheduled_batch:
            self._prepared_generation_batch = None
        reserved_ids = (
            {r.py_request_id for r in prepared.generation_requests}
            if prepared is not None and prepared is not scheduled_batch
            else ()
        )
        active = [
            req
            for req in scheduled_batch.generation_requests
            if req.state not in (LlmRequestState.GENERATION_COMPLETE, LlmRequestState.CONTEXT_INIT)
        ]
        self.evict(active, reserved_ids=reserved_ids)

    def _crossed_eviction_boundary(self, request: "LlmRequest", logical_length: int) -> bool:
        # A resumed request can cross more than one interval.
        previous = self.budget + request.py_num_compressed_tokens
        return (logical_length - request.py_prompt_len) // self.beta > previous // self.beta

    def should_evict(self, request: "LlmRequest", source_length: int) -> bool:
        num_decode_tokens = source_length - int(request.py_prompt_len)
        if not self._crossed_eviction_boundary(
            request, source_length + request.py_num_compressed_tokens
        ):
            return False
        if num_decode_tokens > self._selection_width_capacity:
            raise RuntimeError(
                f"Request {request.py_request_id} TriAttention selection width "
                f"{num_decode_tokens} exceeds compiled capacity {self._selection_width_capacity}"
            )
        return True

    def evict(
        self, requests: Sequence["LlmRequest"], *, reserved_ids: Collection[int] = ()
    ) -> None:
        """Keep the prompt and the selected decode tokens, then return unused pages."""
        # TP peers share token progress. Local pages can be suspended or reserved for a retry.
        shared = "scoring" in self.cross_rank_stages
        group = None
        if shared and any(
            not req.is_dummy and self._crossed_eviction_boundary(req, req.max_beam_num_tokens - 1)
            for req in requests
        ):
            group = Distributed.get(self.kv_cache_manager.mapping)

        # Collection also records reservations that a suspended request could not release.
        try:
            candidates = self.collect_eviction_requests(requests, reserved_ids=reserved_ids)
        except Exception:
            if group is not None:
                group.tp_allgather_int64(_FAILED_TP_PLAN, prefer_cpu=True)
            raise
        if shared and group is None:
            return
        if not candidates:
            if (
                group is not None
                and group.tp_allgather_int64(_EMPTY_TP_PLAN, prefer_cpu=True).any()
            ):
                raise RuntimeError("TP ranks did not prepare the same eviction")
            return
        count = len(candidates)
        scores = self._batch_score_buffer(count)
        compaction = self.compaction
        consumer = self.kv_cache_manager._stream
        serial = count > 1 and scores is None
        batches = ([item] for item in candidates) if serial else (candidates,)

        # Keep ownership across serial rounds on the same stream. A different consumer
        # must see each move before resize can release that request's pages.
        with use_buffers(compaction.last_use, consumer=consumer) as stream:
            for batch in batches:
                destinations = [
                    range(item.request.py_prompt_len, item.request.py_prompt_len + self.budget)
                    for item in batch
                ]
                gathered = None
                if group is None:
                    compaction.prepare_inputs(batch, stream, destinations)
                    self._score_requests(len(batch), scores)
                else:
                    gathered = self._gather_tp_scores(group, batch, stream, destinations, count)
                last = batch[-1] is candidates[-1]
                try:
                    if gathered is not None:
                        fold_union_ranks(gathered, self._selection_scores_rows, request_count=1)
                    self._select_kept_ordinals(len(batch))
                    compaction.compact(len(batch))
                    if last:
                        break
                    if stream is not None and consumer != stream:
                        compaction.last_use.record(stream)
                        consumer.wait_event(compaction.last_use)
                    self.commit_eviction(batch, destinations)
                except Exception:
                    # A peer can already be waiting for the next request's scores.
                    if group is not None and not last:
                        group.tp_allgather_int64(_FAILED_TP_PLAN, prefer_cpu=True)
                    raise
        self.commit_eviction(batch, destinations)

    def _gather_tp_scores(
        self,
        group: Distributed,
        batch: list[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: list[range],
        request_count: int,
    ) -> torch.Tensor:
        """Agree on the current request before gathering its scores on the GPU."""
        (item,) = batch
        req = item.request
        plan = (
            request_count,
            req.py_request_id,
            req.py_prompt_len,
            item.source_length,
            req.py_num_compressed_tokens,
        )
        try:
            self.compaction.prepare_inputs(batch, stream, destinations)
            self._score_requests(1)
            # Preserve unsigned request IDs on the signed transport.
            local = np.asarray(plan, dtype=np.uint64).view(np.int64)
        except Exception:
            # A failed allocation must not require another GPU allocation.
            group.tp_allgather_int64(_FAILED_TP_PLAN, prefer_cpu=True)
            raise
        if (group.tp_allgather_int64(local, prefer_cpu=True) != local).any():
            raise RuntimeError("TP ranks did not prepare the same eviction")
        return allgather(self._selection_scores_rows[:1], self.kv_cache_manager.mapping, dim=0)

    def _batch_score_buffer(self, count: int) -> torch.Tensor | None:
        """TP union uses the resident row so peers issue the same sequence of collectives."""
        if count == 1 or "scoring" in self.cross_rank_stages:
            return None
        if count > self._request_capacity:
            raise ValueError("TriAttention request count exceeds batch capacity")
        scores = self._score_scratch
        # Always try the raw allocation. Avoid evicting unrelated buffers on consecutive
        # failures of the same size.
        skip_reclaim = self._failed_reclaim_batch_size == count
        self._failed_reclaim_batch_size = 0
        with torch.cuda.device_of(scores):
            for attempt in range(2):
                try:
                    buffer, _ = Buffers._allocate_raw(scores.nbytes * count)
                    return buffer.view(scores.dtype)
                except torch.OutOfMemoryError:
                    if attempt:
                        self._failed_reclaim_batch_size = count
                        break
                    if skip_reclaim or torch.cuda.is_current_stream_capturing():
                        break
                    if not get_memory_buffers()._evict_unreserved(device_index=scores.get_device()):
                        break
        logger.warning_once(
            f"Use serial eviction for {count} requests after allocation failure "
            f"(required bytes: {scores.nbytes * count})",
            key="triattention_batch_scores_oom",
        )
        return None

    def _score_requests(
        self, request_count: int, score_buffer: Optional[torch.Tensor] = None
    ) -> None:
        """Write local selection scores into resident outputs on the current stream."""
        # In-place refresh: the compiled score launches captured these pointers.
        compute_mean_phase(
            self.compaction.logical_lengths,
            self._phase_omega,
            self.compaction.source_lengths,
            self.compaction.prefix_lengths,
            self._mean_cos,
            self._mean_sin,
            self._decode_lengths_device,
            request_count=request_count,
        )
        scores = self._score_scratch if score_buffer is None else score_buffer
        self._launch_score(request_count, score_buffer)
        if self.eviction_mode != "union":
            reduce_per_head_scores(
                scores,
                self._decode_lengths_device,
                self.compaction.prefix_lengths,
                self._row_mean,
                self._row_inv_std,
                self._selection_scores_rows,
                self._selection_row_lengths,
                request_count=request_count,
                padded_head_columns=PADDED_HEAD_COLUMNS,
                score_token_capacity=self._score_token_capacity,
                per_layer=self.eviction_mode == "per_layer_perhead",
                normalize_scores=self.normalize_scores,
                compact_scores=True,
            )

    def _select_kept_ordinals(self, request_count: int) -> None:
        """Select top-k tokens and settle score ties into kept-ordinal rows."""
        rows = request_count * self._selection_rows_per_request
        # The trailing 1 is next_n: decode scores one query token per request.
        if request_count == 1:
            # Pin the warmed resident path to this specialization: caller-owned
            # outputs and REREAD need no spill buffer or adaptive kernel dispatch.
            from ...custom_ops.cute_dsl_custom_ops import CuteDSLTopKDecodeSingleCTARunner

            CuteDSLTopKDecodeSingleCTARunner.forward(
                input_values=self._selection_scores_rows[:rows],
                seq_lens=self._selection_row_lengths[:rows],
                top_k=self.budget,
                next_n=1,
                output_indices=self._provisional_rows[:rows],
                overflow_policy="REREAD",
            )
        else:
            self._selection_top_k(
                self._selection_scores_rows[:rows],
                self._provisional_rows[:rows],
                is_prefill=False,
                sequence_lengths=self._selection_row_lengths[:rows],
                scan_lengths=self._selection_row_lengths[:rows],
                next_n=1,
            )
        settle_ties(
            self._selection_scores_rows,
            self._selection_row_lengths,
            self.compaction.prefix_lengths,
            self._provisional_rows,
            self._kept_ordinal_rows,
            request_count=request_count,
            selection_rows_per_request=self._selection_rows_per_request,
        )

    # ---- persistent state + score runtime ----

    def _initialize_dense_kv(self, layout: KVLayout, draft_layout: KVLayout | None = None) -> None:
        """Compile scoring against the same views that will be used for movement."""
        draft_layers = self.kv_cache_manager.draft_layer_ids
        # Only full-attention target layers need calibration. The mover keeps the full layout.
        score_layout = layout
        if draft_layers or layout.sliding_layers:
            scored = [
                i for i in layout.dense_layers if layout.global_layer_ids[i] not in draft_layers
            ]
            if not scored:
                raise ValueError("TriAttention requires a full-attention target layer")
            score_layout = KVLayout(
                layer_pools=tuple(layout.layer_pools[i] for i in scored),
                layer_pool_ids=tuple(layout.layer_pool_ids[i] for i in scored),
                dense_layers=tuple(range(len(scored))),
                global_layer_ids=tuple(layout.global_layer_ids[i] for i in scored),
            )
        anchor_pool = score_layout.layer_pools[score_layout.dense_layers[0]]
        device = anchor_pool.device
        _, _, num_kv_heads, tokens_per_block, _ = anchor_pool.shape
        global_layers = score_layout.global_layer_ids
        if global_layers and max(global_layers) >= self._calibration_q_real.shape[0]:
            raise ValueError(
                f"TriAttention calibration has {self._calibration_q_real.shape[0]} layers, "
                f"but this PP rank references global layer {max(global_layers)}"
            )
        layer_ids = torch.as_tensor(global_layers, device=self._calibration_q_real.device)
        mapping = self.kv_cache_manager.mapping
        tp_size = int(mapping.tp_size) if mapping.tp_group_shares_requests else 1
        _, heads, num_freqs = self._calibration_q_real.shape
        if heads % tp_size:
            raise ValueError("TriAttention calibration heads must divide evenly across TP ranks")
        num_q_heads = heads // tp_size
        start = mapping.tp_rank * num_q_heads if tp_size > 1 else 0
        # A calibration row is indexed by global layer and global query head.
        self._score_q_real, self._score_q_imag, self._score_mlr_coef = (
            tensor.index_select(0, layer_ids)[:, start : start + num_q_heads]
            .to(device=device, dtype=torch.float32)
            .contiguous()
            for tensor in (
                self._calibration_q_real,
                self._calibration_q_imag,
                self._calibration_mlr_coef,
            )
        )
        self._phase_omega = self._omega.to(device=device, dtype=torch.float32).contiguous()
        self._num_layers = len(score_layout.dense_layers)
        self._num_q_heads = num_q_heads
        self._num_kv_heads = int(num_kv_heads)
        self._mean_cos = torch.empty(
            self._request_capacity, num_freqs, dtype=torch.float32, device=device
        )
        self._mean_sin = torch.empty_like(self._mean_cos)
        self._allocate_selection_buffers(device, tp_size=tp_size)
        round_size = 1 if "scoring" in self.cross_rank_stages else self._request_capacity
        self.compaction = DenseKVCompaction(
            self.kv_cache_manager,
            self.draft_kv_cache_manager,
            layout,
            kept_positions=self._kept_ordinal_rows,
            draft_layout=draft_layout,
            max_requests_per_round=round_size,
        )
        self._build_score_runtime(
            score_token_capacity=self._selection_width_capacity + 128, score_layout=score_layout
        )
        self._warmup_eviction()

        logger.info(
            f"TriAttention CuTe score configured: {self._num_q_heads}q/"
            f"{self._num_kv_heads}kv heads, {num_freqs} freqs, "
            f"{int(tokens_per_block)}-token pages"
        )

    def _warmup_eviction(self) -> None:
        """Launch the TP-local fallback before profiling, without reading or moving KV.

        Zero source lengths skip score page loads, and zero move offsets make
        target/draft compaction a no-op. Selection uses synthetic full-length
        zero scores so its normal execution path is initialized as well.
        This must run outside graph capture, before requests are admitted.
        """
        try:
            self._score_requests(1)
            self._selection_scores_rows.zero_()
            self._selection_row_lengths.fill_(self._selection_width_capacity)
            self._select_kept_ordinals(1)
            self.compaction.compact(1)
        finally:
            torch.cuda.current_stream(self._score_scratch.device).synchronize()

    def _allocate_selection_buffers(self, device: torch.device, *, tp_size: int) -> None:
        """Allocate fixed manager-lifetime TopK inputs and outputs."""
        self._selection_top_k = TopK(
            self.budget,
            decode_implementation=TopKImplementation.CUTE_DSL_RADIX,
        )
        request_capacity = self._request_capacity
        selection_width = self._selection_width_capacity
        union = self.eviction_mode == "union"
        self._selection_rows_per_request = (
            1
            if union
            else self._num_kv_heads
            * (self._num_layers if self.eviction_mode == "per_layer_perhead" else 1)
        )
        selection_rows = request_capacity * self._selection_rows_per_request
        selection_rect = selection_rows * selection_width
        if union:
            selection_rect = max(
                selection_rect,
                tp_size * request_capacity * selection_width,
            )
        if selection_rect >= 2**31:
            raise ValueError(f"selection rectangle overflows 32-bit indexing: {selection_rect}")

        self._decode_lengths_device = torch.full(
            (request_capacity,), selection_width, dtype=torch.int32, device=device
        )
        if union:
            self._selection_scores_rows = torch.empty(
                (request_capacity, selection_width),
                dtype=torch.float32,
                device=device,
            )
            self._selection_row_lengths = self._decode_lengths_device
        else:
            score_shape = (
                request_capacity,
                self._num_layers,
                self._num_q_heads,
                1,
            )
            self._row_mean = torch.empty(score_shape, dtype=torch.float32, device=device)
            self._row_inv_std = torch.empty_like(self._row_mean)
            self._selection_scores_rows = torch.empty(
                (selection_rows, selection_width),
                dtype=torch.float32,
                device=device,
            )
            self._selection_row_lengths = torch.full(
                (selection_rows,),
                selection_width,
                dtype=torch.int32,
                device=device,
            )

        self._provisional_rows = torch.zeros(
            (selection_rows, self.budget), dtype=torch.int32, device=device
        )
        self._kept_ordinal_rows = torch.empty_like(self._provisional_rows)

    def _build_score_runtime(
        self,
        *,
        score_token_capacity: int,
        score_layout: KVLayout,
        resident_requests: int = 1,
    ) -> None:
        """Compile against the same page-table snapshot as compaction."""
        self._score_freq_scale_sq = self._freq_scale_sq.to(self._mean_cos.device).contiguous()
        score_scratch, launch_score = build_score_pipeline(
            score_layout,
            block_offsets=self.compaction.block_offsets,
            source_lengths=self.compaction.source_lengths,
            prompt_lengths=self.compaction.prefix_lengths,
            mean_cos=self._mean_cos,
            mean_sin=self._mean_sin,
            q_real=self._score_q_real,
            q_imag=self._score_q_imag,
            mlr_coef=self._score_mlr_coef,
            freq_scale_sq=self._score_freq_scale_sq,
            score_token_capacity=score_token_capacity,
            union_scores=(self._selection_scores_rows if self.eviction_mode == "union" else None),
            compact_scores=True,
            resident_requests=resident_requests,
        )

        self._score_scratch = score_scratch
        self._score_token_capacity = score_token_capacity
        self._launch_score = launch_score

    def unbind_kv_cache_managers(self) -> None:
        if self.kv_cache_manager is None:
            return
        if getattr(self, "compaction", None) is not None:
            self.compaction.last_use.synchronize()
        # Drop per-binding views and compiled kernels. Keep the calibration for rebinding.
        self.compaction = self._launch_score = self._score_scratch = None
        self._score_q_real = self._score_q_imag = self._score_mlr_coef = None
        self._score_freq_scale_sq = self._phase_omega = self._mean_cos = self._mean_sin = None
        self._selection_top_k = self._selection_scores_rows = self._selection_row_lengths = None
        self._provisional_rows = self._kept_ordinal_rows = self._decode_lengths_device = None
        self._row_mean = self._row_inv_std = None
        self._prepared_generation_batch = None
        super().unbind_kv_cache_managers()
