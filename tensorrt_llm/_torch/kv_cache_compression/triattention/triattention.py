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

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Optional

import torch
import triton
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.logger import logger

from ...distributed import allgather
from ...memory_buffer_utils import get_memory_buffers
from ...modules.top_k import TopK, TopKImplementation
from ..buffers import use_buffers
from ..token_eviction.compaction import (
    DenseKVCompaction,
    build_dense_kv_layout,
    update_cache_lengths,
)
from ..token_eviction.manager import EvictionRequest, TokenEvictionManager
from .triattention_cute_score_fused import PADDED_HEAD_COLUMNS, build_score_pipeline
from .triattention_kernels import (
    compute_mean_phase,
    fold_union_ranks,
    reduce_per_head_scores,
    settle_ties,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import TriAttentionKvCacheCompressionConfig

    from ...pyexecutor.llm_request import LlmRequest
    from ...pyexecutor.scheduler import ScheduledRequests


# Required keys for the calibration ``.pt`` consumed by TriAttention.
_REQUIRED_CALIBRATION_KEYS = frozenset({"E_q", "E_q_norm", "omega", "freq_scale_sq"})

# Physical TopK rows follow the 256-token reduce/tie kernel tiles.
_SELECTION_WIDTH_ALIGNMENT = 256


_MEAN_PHASE_MAX_POSITION = 1 << 24
_MEAN_PHASE_MAX_OFFSET = 1 << 16


class TriAttentionCompressionManager(TokenEvictionManager):
    """KV-cache compression manager for periodic TriAttention eviction."""

    supported_kv_layouts = ("dense_kv",)
    supported_parallelism = ("tp", "attention_dp", "pp")
    supports_disaggregated_serving = True
    supports_independent_draft_kv_cache = True
    _prepared_generation_batch: Optional["ScheduledRequests"] = None

    # ---- construction ----

    def __init__(
        self,
        config: "TriAttentionKvCacheCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
    ) -> None:
        """Validate selector support before loading calibration or allocating buffers."""
        super().__init__(config, pretrained_config=pretrained_config)
        if config.budget > 16384:
            raise ValueError(
                f"TriAttention budget must be at most 16384 for the Blackwell TopK selector; "
                f"got {config.budget}"
            )
        self.budget = config.budget
        self.beta = config.beta
        self.eviction_mode = config.eviction_mode
        if self.eviction_mode == "union" and not config.normalize_scores:
            logger.warning("TriAttention union mode enables score normalization")
        self.normalize_scores = self.eviction_mode == "union" or config.normalize_scores
        # Prompt always pinned; budget counts decode tokens only.
        self.calibration_path = config.calibration_path
        self._load_calibration()

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: Optional[KVCacheManagerV2] = None,
    ) -> None:
        """Finalize state whose geometry is owned by the constructed KVCMs."""
        max_draft_tokens = int(kv_cache_manager.max_total_draft_tokens)
        # Crossing a cadence can overshoot by D accepted draft tokens; one
        # suspended due round may resume with another 1 + D confirmed tokens.
        required_selection_width = self.budget + self.beta + 2 * max_draft_tokens + 1
        self._selection_width_capacity = (
            triton.cdiv(required_selection_width, _SELECTION_WIDTH_ALIGNMENT)
            * _SELECTION_WIDTH_ALIGNMENT
        )
        mapping = kv_cache_manager.mapping
        share_scores = (
            self.eviction_mode == "union"
            and mapping.tp_size > 1
            and mapping.tp_group_shares_requests
        )
        self.cross_rank_stages = ("scoring",) if share_scores else ()
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._request_capacity = kv_cache_manager.max_batch_size
        self._initialize_dense_kv()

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
        active = (
            req
            for req in scheduled_batch.generation_requests
            if req.state not in (LlmRequestState.GENERATION_COMPLETE, LlmRequestState.CONTEXT_INIT)
        )
        self.evict(active, reserved_ids=reserved_ids)

    def should_evict(self, request: "LlmRequest", source_length: int) -> bool:
        # The last compact ended at budget + compressed_tokens. A suspended
        # request catches up when it crosses that watermark.
        num_decode_tokens = source_length - int(request.py_prompt_len)
        compressed = int(request.py_num_compressed_tokens)
        if (self.budget + compressed) // self.beta >= (num_decode_tokens + compressed) // self.beta:
            return False
        if num_decode_tokens > self._selection_width_capacity:
            raise RuntimeError(
                f"Request {request.py_request_id} TriAttention selection width "
                f"{num_decode_tokens} exceeds compiled capacity {self._selection_width_capacity}"
            )
        return True

    def evict(
        self, requests: Iterable["LlmRequest"], *, reserved_ids: Collection[int] = ()
    ) -> None:
        """Keep the prompt and the selected decode tokens, then return unused pages."""
        candidates = self.collect_eviction_requests(
            requests, reserved_ids=reserved_ids, num_selected_tokens=self.budget
        )
        if not candidates:
            return
        count = len(candidates)
        scores = self._batch_score_buffer(count)
        # On OOM, commit each request before the next one can fail.
        batches = ([item] for item in candidates) if count > 1 and scores is None else (candidates,)
        compaction = self.compaction
        for batch in batches:
            destinations = [
                range(item.request.py_prompt_len, item.request.py_prompt_len + self.budget)
                for item in batch
            ]
            with use_buffers(compaction.last_use, consumer=self.kv_cache_manager._stream) as stream:
                compaction.prepare_inputs(batch, stream, destinations)
                self.select_tokens(batch, score_buffer=scores)
                compaction.compact(len(batch))
            kept = [destination.stop for destination in destinations]
            update_cache_lengths(batch, kept, draft_tail_length=compaction.draft_tail_length)

    def _batch_score_buffer(self, count: int) -> torch.Tensor | None:
        """Use batch scores only when every rank sharing decisions can allocate them."""
        if count == 1:
            return None
        if count > self._request_capacity:
            raise ValueError("TriAttention request count exceeds batch capacity")
        scores = self._single_request_scores
        group = self.stage_group("scoring")
        try:
            # Keep the compiled single-request buffer intact and reuse extra rows on this stream.
            with torch.cuda.device_of(scores):
                stream = torch.cuda.current_stream()
                buffer = get_memory_buffers().get_buffer(
                    [scores.numel() * count],
                    scores.dtype,
                    buffer_name=f"kvcc_batch_scores_{stream.cuda_stream}",
                    reserve_buffer=False,
                )
        except torch.OutOfMemoryError:
            buffer = None
        except Exception:
            if group is not None:
                group.tp_allgather_int64([-1], prefer_cpu=True)
            raise

        # Every peer must issue the same number of score collectives, even on a local OOM.
        if group is not None:
            ready = group.tp_allgather_int64([int(buffer is not None)], prefer_cpu=True)
            if (ready < 0).any():
                raise RuntimeError("A TP peer failed to allocate the TriAttention score buffer")
            if not ready.all():
                buffer = None
        if buffer is not None:
            return buffer

        logger.warning_once(
            f"Use serial eviction for {count} requests after allocation failure "
            f"(required bytes: {scores.nbytes * count})",
            key="triattention_batch_scores_oom",
        )
        return None

    def select_tokens(
        self, batch: Sequence[EvictionRequest], *, score_buffer: torch.Tensor | None = None
    ) -> None:
        """Score locally, combine shared scores and select the retained positions."""
        request_count = len(batch)
        self._score_tokens(request_count, score_buffer)
        if "scoring" in self.cross_rank_stages:
            scores = self._selection_scores_rows
            gathered = allgather(scores[:request_count], self.kv_cache_manager.mapping, dim=0)
            fold_union_ranks(gathered, scores, request_count=request_count)
        self._select_topk_tokens(request_count)

    def _select_topk_tokens(self, request_count: int) -> None:
        """Select top-k and settle ties by lowest token index."""
        n = request_count * self._selection_rows_per_request
        scores, lengths = self._selection_scores_rows[:n], self._selection_row_lengths[:n]
        indices = self._provisional_rows[:n]
        if request_count == 1:
            # REREAD uses the warmed resident path without spill storage.
            from ...custom_ops.cute_dsl_custom_ops import CuteDSLTopKDecodeSingleCTARunner

            CuteDSLTopKDecodeSingleCTARunner.forward(
                scores, lengths, self.budget, 1, output_indices=indices, overflow_policy="REREAD"
            )
        else:
            self._selection_top_k(
                scores, indices, is_prefill=False, sequence_lengths=lengths, scan_lengths=lengths
            )
        settle_ties(
            scores,
            lengths,
            self.compaction.prefix_lengths,
            indices,
            self._kept_positions,
            request_count=request_count,
        )

    def _score_tokens(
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
        scores = self._single_request_scores if score_buffer is None else score_buffer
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

    # ---- persistent state + score runtime ----

    def _initialize_dense_kv(self) -> None:
        """Bind the local calibration and compile the score pipeline."""
        layout = build_dense_kv_layout(
            self.kv_cache_manager, model_config=self.pretrained_config.get_text_config()
        )
        if layout.swa_window is not None and self.budget < layout.swa_window:
            raise ValueError(
                f"TriAttention budget={self.budget} must cover the sliding window {layout.swa_window}"
            )
        anchor_pool = layout.layer_pools[layout.dense_layers[0]]
        self._device = device = anchor_pool.device
        _, _, num_kv_heads, tokens_per_block, _ = anchor_pool.shape
        global_layers = self.kv_cache_manager.pp_layers
        if global_layers and max(global_layers) >= self._calibration_q_real.shape[0]:
            raise ValueError(
                f"TriAttention calibration has {self._calibration_q_real.shape[0]} layers, "
                f"but this PP rank references global layer {max(global_layers)}"
            )
        layer_ids = torch.as_tensor(
            global_layers,
            device=self._calibration_q_real.device,
            dtype=torch.long,
        )
        q_real = self._calibration_q_real.index_select(0, layer_ids)
        q_imag = self._calibration_q_imag.index_select(0, layer_ids)
        mlr_coef = self._calibration_mlr_coef.index_select(0, layer_ids)
        mapping = self.kv_cache_manager.mapping
        tp_size = int(mapping.tp_size) if mapping.tp_group_shares_requests else 1
        if tp_size > 1:
            if q_real.shape[1] % tp_size:
                raise ValueError(
                    "TriAttention calibration heads must divide evenly across TP ranks"
                )
            local_q_heads = int(q_real.shape[1]) // tp_size
            heads = slice(mapping.tp_rank * local_q_heads, (mapping.tp_rank + 1) * local_q_heads)
            q_real, q_imag, mlr_coef = q_real[:, heads], q_imag[:, heads], mlr_coef[:, heads]
        q_real, q_imag, mlr_coef, self._freq_scale_sq = (
            tensor.to(device=device, dtype=torch.float32).contiguous()
            for tensor in (q_real, q_imag, mlr_coef, self._freq_scale_sq)
        )
        num_q_heads = int(q_real.shape[1])
        num_freqs = int(q_real.shape[2])
        self._score_q_real = q_real
        self._score_q_imag = q_imag
        self._score_mlr_coef = mlr_coef

        self._phase_omega = self._omega.to(device=device, dtype=torch.float32).contiguous()
        self._num_layers = len(layout.dense_layers)
        self._num_q_heads = num_q_heads
        self._num_kv_heads = int(num_kv_heads)
        self._allocate_score_buffers(tp_size=tp_size, num_freqs=num_freqs)
        self.compaction = DenseKVCompaction(
            self.kv_cache_manager,
            self.draft_kv_cache_manager,
            layout,
            kept_positions=self._kept_positions,
        )
        self._build_score_runtime(score_token_capacity=self._selection_width_capacity + 128)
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
        self._score_tokens(1)
        self._selection_scores_rows.zero_()
        self._selection_row_lengths.fill_(self._selection_width_capacity)
        self._select_topk_tokens(1)
        self.compaction.compact(1)
        torch.cuda.current_stream(self._single_request_scores.device).synchronize()

    def _allocate_score_buffers(self, *, tp_size: int, num_freqs: int) -> None:
        n, device = self._request_capacity, self._device
        self._mean_cos = torch.empty(n, num_freqs, dtype=torch.float32, device=device)
        self._mean_sin = torch.empty_like(self._mean_cos)
        union = self.eviction_mode == "union"
        layers = self._num_layers if self.eviction_mode == "per_layer_perhead" else 1
        self._selection_rows_per_request = 1 if union else layers * self._num_kv_heads
        rows = self._request_capacity * self._selection_rows_per_request
        width = self._selection_width_capacity
        if rows * width * (tp_size if union else 1) >= 2**31:
            raise ValueError("Selection rectangle overflows 32-bit indexing")
        self._selection_top_k = TopK(
            self.budget, decode_implementation=TopKImplementation.CUTE_DSL_RADIX
        )
        self._selection_scores_rows = torch.empty(rows, width, dtype=torch.float32, device=device)
        self._selection_row_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
        self._provisional_rows = torch.zeros((rows, self.budget), dtype=torch.int32, device=device)
        self._kept_positions = torch.empty_like(self._provisional_rows)
        if union:
            self._decode_lengths_device = self._selection_row_lengths
            return
        self._decode_lengths_device = torch.full((n,), width, dtype=torch.int32, device=device)
        self._row_mean = torch.empty(
            n, self._num_layers, self._num_q_heads, 1, dtype=torch.float32, device=device
        )
        self._row_inv_std = torch.empty_like(self._row_mean)

    def _build_score_runtime(
        self,
        *,
        score_token_capacity: int,
        resident_requests: int = 1,
    ) -> None:
        """Compile against the same page-table snapshot as compaction."""
        scores, launch_score = build_score_pipeline(
            self.compaction.layout,
            block_offsets=self.compaction.block_offsets,
            source_lengths=self.compaction.source_lengths,
            prompt_lengths=self.compaction.prefix_lengths,
            mean_cos=self._mean_cos,
            mean_sin=self._mean_sin,
            q_real=self._score_q_real,
            q_imag=self._score_q_imag,
            mlr_coef=self._score_mlr_coef,
            freq_scale_sq=self._freq_scale_sq,
            score_token_capacity=score_token_capacity,
            union_scores=(self._selection_scores_rows if self.eviction_mode == "union" else None),
            compact_scores=True,
            resident_requests=resident_requests,
        )

        self._single_request_scores = scores
        self._score_token_capacity = score_token_capacity
        self._launch_score = launch_score

    def shutdown(self) -> None:
        # Drain raw copies before releasing the host storage that backs them.
        if hasattr(self, "compaction"):
            self.compaction.last_use.synchronize()
        super().shutdown()
