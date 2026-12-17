# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded GDN checkpoint staging and ordered prefix-cache publication.

A context-only forward keeps the projections, attention and MLPs batched while
GDN layers stage recurrent states at periodic boundaries. Publication borrows
only the request's mutable native slot, reacquiring it after every cache change.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction
from tensorrt_llm.logger import logger

from .periodic_snapshot_plan import PeriodicSnapshotEntry, make_periodic_snapshot_entry

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

    from .cache_manager import Qwen35HybridCacheManager

_OPT_IN = "TRTLLM_GDN_INTERMEDIATE_CHECKPOINTS"
_MAX_ROWS = 16
_MAX_STAGING_BYTES = 512 << 20


class _CopySite(CopySiteEnum):
    SNAPSHOT_STATE = ("gdn.periodic.snapshot_state", Direction.D2D)
    SNAPSHOT_CONV = ("gdn.periodic.snapshot_conv", Direction.D2D)
    RESTORE_STATE = ("gdn.periodic.restore_state", Direction.D2D)
    METADATA = ("gdn.periodic.metadata", Direction.H2D)


SNAPSHOT_STATE = _CopySite.SNAPSHOT_STATE
SNAPSHOT_CONV = _CopySite.SNAPSHOT_CONV
RESTORE_STATE = _CopySite.RESTORE_STATE
METADATA = _CopySite.METADATA


class PeriodicSnapshotBatch(NamedTuple):
    """One context's host plan, per-segment device cu-seqlens and live slot."""

    entry: PeriodicSnapshotEntry
    cu_seqlens: tuple[torch.Tensor, ...]
    live_slot: int


def validate_periodic_snapshot_config(
    llm_args: TorchLlmArgs, mapping: Mapping, model_config: ModelConfig
) -> bool:
    """Validate the explicit experimental opt-in before cache allocation."""
    raw = os.environ.get(_OPT_IN, "0")
    if raw not in ("0", "1"):
        raise ValueError(f"{_OPT_IN} must be 0 or 1")
    if raw == "0":
        return False
    from tensorrt_llm._torch.sm120_decode_gate import is_sm120

    pc = model_config.pretrained_config
    text = getattr(pc, "text_config", None) or pc
    architectures = getattr(pc, "architectures", ()) or ()
    if (
        not is_sm120()
        or mapping.tp_size != 4
        or mapping.pp_size != 1
        or mapping.cp_size != 1
        or mapping.world_size != 4
        or mapping.enable_attention_dp
        or not architectures
        or architectures[0] not in ("Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration")
        or getattr(text, "hidden_size", None) != 5120
        or getattr(model_config.quant_config.quant_algo, "name", None) != "FP8_BLOCK_SCALES"
        or model_config.modeling_v2_target is not None
    ):
        raise ValueError(
            f"{_OPT_IN} currently requires built-in Qwen3.5/3.6-27B block-FP8 on SM120 TP4/PP1/CP1"
        )
    if (
        llm_args.prefill_cuda_graph_backend != "disabled"
        or llm_args.torch_compile_config is not None
    ):
        raise ValueError(
            f"{_OPT_IN} requires eager prefill (no torch.compile or prefill CUDA graphs)"
        )
    if os.environ.get("TLLM_USE_FLASHINFER_GDN_PREFILL", "1") != "1":
        raise ValueError(f"{_OPT_IN} requires FlashInfer GDN prefill")
    spec = llm_args.speculative_config
    if spec is not None and not (
        spec.spec_dec_mode.is_mtp_eagle_one_model()
        and spec.max_draft_len == 3
        and not getattr(spec, "speculative_model", None)
        and not getattr(spec, "use_dynamic_tree", False)
        and not getattr(spec, "draft_len_schedule", None)
    ):
        raise ValueError(f"{_OPT_IN} supports ordinary decoding or embedded linear MTP-3 only")
    cache = llm_args.kv_cache_config
    state = cache.mamba_state_config
    if (
        not cache.enable_block_reuse
        or cache.use_kv_cache_manager_v2 is not True
        or not llm_args.enable_chunked_prefill
        or state.periodic_snapshot_interval <= 0
        or state.additional_snapshot_offsets_from_start
        or state.additional_snapshot_offsets_from_end
    ):
        raise ValueError(
            f"{_OPT_IN} requires V2 chunked periodic block reuse without additional snapshot offsets"
        )
    return True


class GDNPeriodicSnapshots:
    """Per-manager scratch; no native cache slots are reserved by this helper."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.rows = 0
        self.entry: PeriodicSnapshotEntry | None = None
        self.request_id: int | None = None
        self._stage_ssm: torch.Tensor | None = None
        self._stage_conv: torch.Tensor | None = None
        self._staged_layers: set[int] = set()

    def setup(self, manager: Qwen35HybridCacheManager) -> None:
        if not self.enabled or manager.is_draft:
            return
        state = manager.kv_cache_config.mamba_state_config
        if (
            manager.is_disagg
            or manager.kv_connector_manager is not None
            or manager._state_layout.conv_state_layout != "q_k_v"
            or manager.local_num_mamba_layers == 0
            or manager.ssm_state_dtype not in (torch.float32, torch.bfloat16)
            or state.periodic_snapshot_interval % manager.tokens_per_block != 0
            or state.periodic_snapshot_interval < manager.conv_state_shape[-1]
        ):
            raise ValueError(
                f"{_OPT_IN} requires aligned local GDN states without disaggregation/connectors"
            )
        row_bytes = manager.local_num_mamba_layers * (manager.ssm_bytes + manager.conv_bytes)
        rows = min(_MAX_ROWS, _MAX_STAGING_BYTES // row_bytes)
        if rows < 2:
            raise ValueError(f"{_OPT_IN}: insufficient checkpoint staging capacity")
        # The layout depends only on shared model geometry, never rank-local free memory.
        # An allocation error fails initialization rather than changing one rank's schedule.
        device = manager.all_ssm_states[0].device
        self._stage_ssm = torch.empty(
            [manager.local_num_mamba_layers, rows, *manager.ssm_state_shape],
            dtype=manager.ssm_state_dtype,
            device=device,
        )
        self._stage_conv = torch.empty(
            [manager.local_num_mamba_layers, rows, *manager.conv_state_shape],
            dtype=manager.conv_state_dtype,
            device=device,
        )
        self.rows = rows
        logger.info(
            f"GDN intermediate checkpoints: {rows - 1} checkpoints, {rows * row_bytes / 2**20:.1f} MiB staging"
        )

    def propose(
        self, manager: Qwen35HybridCacheManager, request: LlmRequest
    ) -> PeriodicSnapshotEntry | None:
        if not self.rows or request.is_dummy_request or request.py_multimodal_data:
            return None
        if (
            request.context_current_position + request.context_remaining_length
            != request.prompt_len
        ):
            return None
        return make_periodic_snapshot_entry(
            request.context_current_position,
            request.prompt_len,
            request.expect_snapshot_points,
            manager.kv_cache_config.mamba_state_config.periodic_snapshot_interval,
            self.rows,
            manager.conv_state_shape[-1],
        )

    def plan_batch(self, manager: Qwen35HybridCacheManager, batch: ScheduledRequests) -> None:
        from tensorrt_llm._torch.pyexecutor.llm_request import get_draft_token_length

        if self.entry is not None:
            raise RuntimeError("An unfinished GDN checkpoint plan reached the next batch")
        marked = [req for req in batch.context_requests if req.py_mamba_periodic_snapshot_points]
        if not marked:
            return
        if (
            len(marked) != 1
            or len(batch.context_requests) != 1
            or batch.generation_requests
            or batch.encoder_requests
        ):
            raise RuntimeError(
                "GDN intermediate checkpoints require one context and no decode/encoder rows"
            )
        req = marked[0]
        points = req.py_mamba_periodic_snapshot_points
        req.py_mamba_periodic_snapshot_points = None
        entry = self.propose(manager, req)
        if (
            entry is None
            or entry.points != points
            or req.context_chunk_size != entry.end - entry.start
            or get_draft_token_length(req) != 0
        ):
            raise RuntimeError("GDN checkpoint geometry changed after scheduling")
        cache = manager.kv_cache_map[req.py_request_id]
        if (
            not cache.is_active
            or cache.history_length > entry.start
            or cache.num_committed_tokens > entry.start
        ):
            raise RuntimeError("GDN checkpoint plan has no compatible mutable cache")
        self.entry = entry
        self.request_id = req.py_request_id
        self._staged_layers.clear()

    def stage_views(self, layer_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._stage_ssm is not None and self._stage_conv is not None
        return self._stage_ssm[layer_offset], self._stage_conv[layer_offset]

    def mark_staged(self, layer_offset: int) -> None:
        if self.entry is None or layer_offset in self._staged_layers:
            raise RuntimeError("Unexpected or duplicate GDN checkpoint export")
        self._staged_layers.add(layer_offset)

    def clear(self) -> None:
        self.entry = None
        self.request_id = None
        self._staged_layers.clear()

    def cancel(self, manager: Qwen35HybridCacheManager, request_id: int) -> None:
        if self.request_id != request_id:
            return
        cache = manager.kv_cache_map.get(request_id)
        if cache is not None:
            cache.stop_committing()
        self.clear()

    def finish(self, manager: Qwen35HybridCacheManager, batch: ScheduledRequests) -> None:
        entry = self.entry
        if entry is None:
            return
        cache = manager.kv_cache_map.get(self.request_id)
        if cache is None:
            self.clear()
            raise RuntimeError("GDN checkpoint request was released before publication")
        success = False
        try:
            if (
                len(batch.context_requests) != 1
                or batch.context_requests[0].py_request_id != self.request_id
                or self._staged_layers != set(range(manager.local_num_mamba_layers))
                or not cache.is_active
            ):
                raise RuntimeError("Incomplete GDN checkpoint exports; no prefix may be published")
            req = batch.context_requests[0]
            assert self._stage_ssm is not None and self._stage_conv is not None
            pools = [*manager.all_ssm_states, *manager.all_conv_states]
            stages = [*self._stage_ssm.unbind(0), *self._stage_conv.unbind(0)]

            def live_slot() -> int:
                slot = cache.get_ssm_block_base_index(manager.ssm_layer_group_id)
                if slot < 0:
                    raise RuntimeError("GDN checkpoint publication lost its mutable state")
                return slot

            def stage_live(row: int) -> None:
                slot = live_slot()
                for pool, stage in zip(pools, stages):
                    device_copy.copy(SNAPSHOT_STATE, stage[row], pool[slot])
                device_copy.flush()

            def restore(row: int) -> None:
                slot = live_slot()
                for pool, stage in zip(pools, stages):
                    device_copy.copy(RESTORE_STATE, pool[slot], stage[row])
                device_copy.flush()

            if manager._cache_stream(req.py_request_id) != manager._stream.cuda_stream:
                raise RuntimeError("GDN checkpoint publication requires the execution stream")
            with torch.cuda.stream(manager._stream):
                stage_live(entry.final_row)
                try:
                    for row, point in enumerate(entry.points):
                        if cache.num_committed_tokens >= point or cache.history_length > point:
                            raise RuntimeError(
                                "GDN checkpoint cache frontier changed before publication"
                            )
                        if cache.history_length < point and not cache.resize(None, point):
                            raise RuntimeError("Cannot advance cache history to a GDN checkpoint")
                        restore(row)
                        cache.commit(
                            manager._augment_tokens_for_block_reuse(
                                manager._reuse_token_source(req),
                                req,
                                start=cache.num_committed_tokens,
                                end=point,
                            )
                        )
                        if cache.num_committed_tokens != point:
                            raise RuntimeError(
                                "GDN checkpoint commit did not reach its planned depth"
                            )
                        manager._count_snapshot_commit(req, point)
                finally:
                    restore(entry.final_row)
            success = True
        finally:
            if not success:
                # Normal request cleanup may attempt a last commit. The restored terminal
                # state must never be published at a partially advanced history frontier.
                cache.stop_committing()
            self.clear()

    def shutdown(self) -> None:
        self.clear()
        self.rows = 0
        self._stage_ssm = None
        self._stage_conv = None
