# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM hybrid cache manager for recurrent, latent KV, and indexer state."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    Kda2Fp4LayerCache,
    KDA2Fp4ReplayState,
    KDAIntermediateState,
    KDAMtpReplayState,
    KDAReplayState,
    _is_disagg_context_server,
    apply_kda_2fp4_state_layout,
    create_kda_replay_state,
    get_kda_replay_num_spec,
    kda_2fp4_states_bytes_per_layer,
    validate_kda_replay_sleep,
)
from tensorrt_llm._torch.modules.kimi_kda.replay_region import (
    REPLAY_STATE_REGION,
    KDA2Fp4LiveHistory,
    KDAReplayRegion,
)
from tensorrt_llm._torch.pyexecutor.config_utils import (
    extract_mamba_kv_cache_params,
    unwrap_glm5_next_text_config,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaLayerCache,
    _host_slots_to_device,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import RegionProvider
from tensorrt_llm._torch.pyexecutor.resource_manager import get_pp_layers
from tensorrt_llm._torch.virtual_memory import RestoreMode
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole

from .params import glm_kpool_cache_row_dim

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams


def glm_kpool_index_state_dim(model_config: ModelConfig) -> int:
    """BF16 values per token of a sparse layer's indexer cache row.

    A built model whose kernels lay the row out differently declares the width in
    ``model_config.extra_attrs["glm_kpool_index_state_dim"]``; otherwise the row is
    :func:`glm_kpool_cache_row_dim` of the checkpoint's ``index_head_dim``.
    """
    declared = model_config.extra_attrs.get("glm_kpool_index_state_dim")
    if declared is not None:
        return int(declared)
    config = unwrap_glm5_next_text_config(model_config.pretrained_config)
    return glm_kpool_cache_row_dim(int(config.index_head_dim))


class Glm5NextCacheManager(MambaHybridCacheManagerV2):
    """Manage KDA state, latent KV and indexer buffers in one V2 lifecycle.

    KDA uses the inherited recurrent/conv pools; sparse MLA uses SELFKONLY pages.
    An extra BF16 INDEX_KEY buffer stores [k | gate | pool key] per sparse layer.
    Registering it through _extra_buffers_per_layer shares allocation, reuse,
    release and disaggregated transfer with the base manager.
    """

    kda_context_only = False
    _kda_replay_region: KDAReplayRegion | KDA2Fp4LiveHistory | None = None
    _kda_mtp_replay = False
    _kda_2fp4 = False
    # Its sparse MLA backend does not write or read mixed-precision high layers.
    _supports_mixed_precision_kv = False

    @property
    @override
    def is_context_only_cache(self) -> bool:
        return self.kda_context_only is True

    @override
    def __init__(
        self,
        *args,
        sparse_layer_ids: Sequence[int] | None = None,
        index_state_dim: int = 0,
        kda_replay_num_spec: int | None = None,
        kda_draft_records: bool = False,
        kda_mtp_replay: bool = False,
        kda_2fp4_replay: bool = False,
        use_replay_state_update: bool = False,
        **kwargs,
    ) -> None:
        """Build the hybrid manager with one indexer buffer per sparse layer.

        Args:
            sparse_layer_ids: Global layer ids that carry an indexer buffer.
                Defaults to every attention layer in ``layer_mask``: each GLM
                attention layer, including appended MTP layers, is sparse.
            index_state_dim: BF16 width of one indexer cache row, see
                :func:`glm_kpool_index_state_dim`.
            kda_draft_records: With the KDA replay caches, keep the records of
                every draft of the last verify round (``kda_state_tok``) in
                place of the k / g / v / beta caches, for a model whose verify
                replays from them. The replay buffers then share the
                recurrent-state slot.
            kda_mtp_replay: Whether the model's KDA layers can verify drafts
                with the KDA MTP replay kernels instead of the fused verify.
            kda_2fp4_replay: Whether the recurrent states are packed 2FP4
                checkpoints replayed by ``KDA2Fp4ReplayState``
                (``kv_cache_config.mamba_state_config.kda_2fp4_replay``).
        """
        # Set before super().__init__: the base _build_base_config calls
        # _extra_buffers_per_layer, which reads both of these.
        if sparse_layer_ids is None:
            layer_mask = kwargs.get("layer_mask")
            if layer_mask is None:
                raise ValueError(
                    "Glm5NextCacheManager needs layer_mask or sparse_layer_ids "
                    "to place the indexer buffers"
                )
            sparse_layer_ids = [i for i, is_attention in enumerate(layer_mask) if is_attention]
        self.sparse_layer_ids = sorted(int(i) for i in sparse_layer_ids)
        self.index_state_dim = int(index_state_dim)
        if self.sparse_layer_ids and self.index_state_dim <= 0:
            raise ValueError(
                "glm5_next sparse layers need a positive index_state_dim "
                f"(got {self.index_state_dim})"
            )
        if use_replay_state_update:
            raise ValueError("GLM KDA does not support Mamba2 replay")
        self._mamba_ssm_stochastic_rounding = kwargs.pop("mamba_ssm_stochastic_rounding", False)
        self.kda_context_only = _is_disagg_context_server(kwargs.get("is_disagg", False))
        self._kda_is_disagg = bool(kwargs.get("is_disagg", False))
        self._requested_num_spec = kda_replay_num_spec
        self._requested_draft_records = kda_draft_records
        self._kda_mtp_replay = kda_mtp_replay
        self._kda_2fp4 = kda_2fp4_replay
        self._kda_replay: KDAReplayState | None = None
        self._kda_replay_region: KDAReplayRegion | KDA2Fp4LiveHistory | None = None
        kwargs.setdefault("conv_state_layout", "q_k_v")
        super().__init__(*args, **kwargs)

    @override
    def _initialize_spec_state(self) -> KDAIntermediateState | KDAReplayState | None:
        num_spec = self._requested_num_spec
        if num_spec is None:
            num_spec = get_kda_replay_num_spec(self.spec_config, manager_supports_replay=True)
        if self._kda_2fp4:
            return self._initialize_kda_2fp4_state()
        self.kda_context_only = self.kda_context_only and num_spec is not None
        if self.kda_context_only:
            return None
        if num_spec is not None:
            self._kda_replay = create_kda_replay_state(
                num_spec,
                self._state_layout,
                kda_mtp_replay=self._kda_mtp_replay,
                stochastic_rounding=self._mamba_ssm_stochastic_rounding,
                draft_records=self._requested_draft_records,
            )
            self._kda_replay.validate(self._state_layout)
            return self._kda_replay
        return KDAIntermediateState()

    @property
    def use_kda_replay_update(self) -> bool:
        return self._kda_replay is not None

    def get_replay_dummy_request_mask(self) -> torch.Tensor | None:
        """The batch-ordered dummy-request mask of the last state-index setup.

        The KDA MTP replay skips dummy rows; the buffer address stays fixed.
        """
        return self._dummy_request_mask

    @property
    def use_kda_mtp_replay(self) -> bool:
        return isinstance(self._kda_replay, KDAMtpReplayState)

    @override
    def validate_sleep_config(self, mode: RestoreMode) -> None:
        validate_kda_replay_sleep(self._kda_replay)
        super().validate_sleep_config(mode)

    @property
    def use_kda_2fp4_replay(self) -> bool:
        return self._kda_2fp4

    @property
    @override
    def promotes_final_contexts(self) -> bool:
        # 2FP4 decode reads the packed checkpoint that the prefill writes and the
        # history row that the prefill resets.
        return not self._kda_2fp4

    @property
    @override
    def commits_every_generation_step(self) -> bool:
        """Whether every generation step, drafts or not, needs ``update_mamba_states``.

        The KDA MTP replay and the 2FP4 DSpark verification verify one-token
        steps too and commit them after sampling.
        """
        replay = self._kda_replay
        return self.use_kda_mtp_replay or (
            isinstance(replay, KDA2Fp4ReplayState) and replay.verifies_drafts
        )

    def _initialize_kda_2fp4_state(self) -> KDA2Fp4ReplayState | None:
        """Pack the recurrent states as 2FP4 checkpoints and select their replay state.

        A disaggregated context worker keeps no replay history.
        """
        apply_kda_2fp4_state_layout(self)
        if self.kda_context_only:
            return None
        spec_config = self.spec_config
        self._kda_replay = KDA2Fp4ReplayState(
            None if spec_config is None else spec_config.tokens_per_gen_step
        )
        self._kda_replay.validate(self._state_layout)
        return self._kda_replay

    @override
    def mamba_layer_cache(self, layer_idx: int) -> MambaLayerCache:
        if self._kda_2fp4:
            state = self._kda_replay
            return (state.make_layer_cache if state is not None else Kda2Fp4LayerCache)(
                *(() if state is None else (self.mamba_layer_offsets[layer_idx],)),
                conv=self.get_conv_states(layer_idx),
                temporal=self.get_ssm_states(layer_idx),
            )
        return super().mamba_layer_cache(layer_idx)

    @override
    def _region_providers(self) -> Sequence[RegionProvider]:
        providers = super()._region_providers()
        if self._kda_replay is None or not self.mamba_pp_layers:
            return providers
        if isinstance(self._kda_replay, KDA2Fp4ReplayState):
            self._kda_replay_region = KDA2Fp4LiveHistory(
                self._kda_replay,
                self._state_layout,
                self._max_resident_sequences() + self._num_reserved_dummy_slots,
                scratch_row=self._kda_is_disagg,
            )
            return providers
        self._kda_replay_region = KDAReplayRegion(
            self._kda_replay,
            self._state_layout,
            self.layer_offsets,
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._kda_replay_region)

    @override
    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        buffers = super()._get_recurrent_buffer_configs(global_layer_id)
        if self._kda_replay_region is not None:
            buffers += self._kda_replay_region.shared_buffers(global_layer_id)
        return buffers

    @override
    def page_table_spec(self) -> PageTableSpec:
        """The KDA replay caches are generation-local and never move."""
        spec = super().page_table_spec()
        if self._kda_replay_region is None:
            return spec
        return replace(
            spec,
            untransferred_roles=spec.untransferred_roles | self._kda_replay_region.roles,
        )

    @override
    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        roles = super().get_disagg_ignored_roles()
        if self._kda_replay_region is not None:
            roles |= self._kda_replay_region.roles
        return roles

    @override
    def _setup_model_state(self) -> None:
        region = self._kda_replay_region
        if region is not None:
            region.bind(
                self._get_state_buffer,
                self.layer_offsets,
                self.get_region_group_ids(REPLAY_STATE_REGION),
                self._host_state_indices.shape[0],
                self.cuda_state_indices.device,
            )
        super()._setup_model_state()

    @property
    def replay_layer_group_id(self) -> int | None:
        region = self._kda_replay_region
        return region.group_id if region is not None else None

    @property
    def uses_replay_slots(self) -> bool:
        """Whether the replay buffers have slots of their own instead of the recurrent ones."""
        region = self._kda_replay_region
        return region is not None and region.has_own_slots

    @property
    def cuda_replay_state_indices(self) -> torch.Tensor:
        region = self._kda_replay_region
        return (
            region.cuda_indices(self.cuda_state_indices)
            if region is not None
            else self.cuda_state_indices
        )

    def get_replay_state_indices(
        self, request_ids: list[int] | None = None
    ) -> torch.Tensor | list[int]:
        if request_ids is None:
            return self.cuda_replay_state_indices
        region = self._kda_replay_region
        if region is None or not region.has_own_slots:
            # The replay buffers share the recurrent-state slots.
            return [self._request_id_to_state_index[rid] for rid in request_ids]
        return region.request_indices(request_ids)

    @override
    def _restore_memory_bindings(self) -> None:
        super()._restore_memory_bindings()
        if self._kda_replay_region is not None and self.local_num_mamba_layers:
            self._kda_replay_region.restore_indices(self.kv_cache_map)

    @override
    def _reset_context_mamba_slots(self, num_contexts: int) -> None:
        if self._kda_replay_region is None:
            super()._reset_context_mamba_slots(num_contexts)
        else:
            self._kda_replay_region.reset_context(
                num_contexts, self.cuda_state_indices, self._host_state_indices
            )

    @override
    def _update_model_state(self, batch: MambaAcceptanceBatch) -> None:
        if self._kda_replay_region is None:
            super()._update_model_state(batch)
        else:
            self._kda_replay_region.update(batch, self.cuda_state_indices)

    @override
    def shutdown(self) -> None:
        if self._kda_replay_region is not None:
            self._kda_replay_region.shutdown()
        super().shutdown()

    @override
    def _build_cache_config(self, config):
        if (
            self._kda_replay is not None
            and self.local_num_mamba_layers > 0
            and self.kv_cache_config.enable_kv_pool_rebalance
        ):
            raise ValueError(
                "KDA replay state binds its pool views and per-slot buffers once, "
                "and a rebalance can resize the pools past them: set "
                "kv_cache_config.enable_kv_pool_rebalance=False."
            )
        return super()._build_cache_config(config)

    @override
    def suspend_request(self, request) -> None:
        replay = self._kda_replay
        request_id = request.py_request_id
        cache = self.kv_cache_map.get(request_id)
        if (
            replay is not None
            and request_id in self._request_id_to_state_index
            and cache is not None
            and cache.is_active
        ):
            if request_id in replay.acceptance_pending:
                raise RuntimeError(
                    f"Request {request_id} is being suspended before update_resources "
                    "recorded the acceptance of its last verify in its KDA replay state"
                )
            if self._kda_replay_region is not None:
                self._kda_replay_region.suspend(
                    request_id, self._request_id_to_state_index[request_id], self._stream
                )
            if request_id in replay.unseeded_requests:
                # Its replay caches have not been seeded from the transferred
                # state. Forget its slot so a transfer completion does not seed
                # it while suspended; it is seeded when it resumes.
                replay.unseeded_requests.remove(request_id)
                replay.seed_on_resume.add(request_id)
                del self._request_id_to_state_index[request_id]
        super().suspend_request(request)

    @override
    def _setup_state_indices(self, requests, num_contexts: int = 0) -> None:
        super()._setup_state_indices(requests, num_contexts)
        if self._kda_replay_region is not None:
            self._kda_replay_region.prepare(
                requests,
                self.kv_cache_map,
                self.cuda_state_indices,
                self._host_state_indices,
                num_contexts,
                self._skips_steady_state_index_upload,
            )
        replay = self._kda_replay
        if replay is None or self.local_num_mamba_layers == 0:
            return
        replay.seed_on_resume.difference_update(
            request.py_request_id for request in requests[:num_contexts]
        )
        resumed = [
            request.py_request_id
            for request in requests[num_contexts:]
            if request.py_request_id in replay.seed_on_resume
        ]
        if resumed:
            replay.seed_on_resume.difference_update(resumed)
            with replay.on_cache_stream(self._stream):
                self._seed_kda_replay_slots(resumed)

    def _seed_kda_replay_slots(self, request_ids: list[int]) -> None:
        """Seed the replay state of requests whose recurrent state was transferred."""
        replay = self._kda_replay
        # Each request once, in state-slot order.
        request_ids = sorted(
            {
                request_id
                for request_id in request_ids
                if request_id in self._request_id_to_state_index
            },
            key=self._request_id_to_state_index.__getitem__,
        )
        if not request_ids:
            return
        device = replay.prev_num_accepted_tokens.device
        replay.seed_transferred_slots(
            _host_slots_to_device(
                [self._request_id_to_state_index[request_id] for request_id in request_ids],
                device,
            ),
            _host_slots_to_device(self.get_replay_state_indices(request_ids), device),
        )

    @override
    def prepare_resources(self, scheduled_batch) -> None:
        if self._kda_2fp4 and self.kda_context_only:
            # The packed-checkpoint forward reads no replay history here; only
            # attention-DP padding dummies may run as generation rows.
            if any(not request.is_dummy for request in scheduled_batch.generation_requests):
                raise ValueError(
                    "A KDA 2FP4 disaggregated context worker cannot run generation requests."
                )
        super().prepare_resources(scheduled_batch)
        replay = self._kda_replay
        if replay is None or self.local_num_mamba_layers == 0:
            return
        replay.unseeded_requests.update(
            request.py_request_id
            for request in scheduled_batch.context_requests
            if request.is_disagg_generation_init_state
        )
        if getattr(self.spec_config, "decoding_type", None) == "NGram":
            replay.acceptance_pending.update(
                request.py_request_id
                for request in scheduled_batch.generation_requests
                if not request.is_dummy
            )

    @override
    def revert_allocate_generation(self, request) -> None:
        if self._kda_replay is not None:
            self._kda_replay.acceptance_pending.discard(request.py_request_id)
        super().revert_allocate_generation(request)

    @override
    def free_resources(self, request, pin_on_release: bool = False) -> None:
        if self._kda_replay is not None:
            self._kda_replay.seed_on_resume.discard(request.py_request_id)
            self._kda_replay.acceptance_pending.discard(request.py_request_id)
            self._kda_replay.unseeded_requests.discard(request.py_request_id)
        if self._kda_replay_region is not None:
            self._kda_replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    @override
    def _extra_scratch_bytes_per_slot(self) -> int:
        if self._kda_replay is None or not self._kda_replay._stochastic_rounding:
            return 0
        return torch.int64.itemsize

    @override
    def _get_external_cache_bytes(self, cache) -> int:
        external = super()._get_external_cache_bytes(cache)
        if self._kda_replay is not None:
            external += self._kda_replay.external_gpu_bytes(self._state_layout)
        return external

    @override
    def _get_reserved_device_bytes(self) -> int:
        reserved = super()._get_reserved_device_bytes()
        if isinstance(self._kda_replay_region, KDA2Fp4LiveHistory):
            reserved += self._kda_replay_region.reserved_gpu_bytes()
        return reserved

    @classmethod
    @override
    def _states_bytes_per_layer(
        cls, params: MambaKVCacheParams, mapping: Mapping, *, kv_cache_config: KvCacheConfig
    ) -> int:
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            return kda_2fp4_states_bytes_per_layer(params, mapping)
        return super()._states_bytes_per_layer(params, mapping, kv_cache_config=kv_cache_config)

    @classmethod
    @override
    def _extra_state_bytes_per_rank(cls, model_config, mapping: Mapping, **kwargs) -> int:
        seed_bytes = KDAReplayState.estimate_seed_bytes_per_slot(model_config, mapping, **kwargs)
        if kwargs.get("kda_draft_records", False):
            # With the records, the replay state shares every recurrent-state slot
            # (KDAReplayState.replay_shares_state_slot).
            return seed_bytes + KDAReplayState.estimate_bytes_per_slot(
                model_config, mapping, **kwargs
            )
        return seed_bytes

    @override
    def _on_state_slots_relocated(self, old_slots: list[int], new_slots: list[int]) -> None:
        if self._kda_replay is None:
            return
        self._kda_replay.relocate_slots(old_slots, new_slots)
        self._kda_replay.refresh_seeds([new for old, new in zip(old_slots, new_slots) if old < 0])

    @override
    def update_mamba_states(
        self, attn_metadata, num_accepted_tokens, state_indices=None, accepted_leaf_positions=None
    ) -> None:
        if self.kda_context_only:
            return
        if state_indices is not None and self.uses_replay_slots:
            metadata = getattr(attn_metadata, "mamba_metadata", None)
            if getattr(metadata, "replay_state_indices", None) is None:
                raise RuntimeError("PRIVATE replay state needs mamba_metadata.replay_state_indices")
        super().update_mamba_states(
            attn_metadata, num_accepted_tokens, state_indices, accepted_leaf_positions
        )

    @override
    def update_resources(
        self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None
    ) -> None:
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)
        if (
            self.local_num_mamba_layers
            and self._kda_replay is not None
            and getattr(self.spec_config, "decoding_type", None) == "NGram"
        ):
            self._record_replay_request_acceptance(scheduled_batch)

    def _record_replay_request_acceptance(self, scheduled_batch: object) -> None:
        replay = self._kda_replay
        if replay.prev_num_accepted_tokens is None:
            return
        generation_requests = scheduled_batch.generation_requests
        replay.acceptance_pending.difference_update(
            request.py_request_id for request in generation_requests
        )
        drafted_requests = [
            request
            for request in generation_requests
            if request.py_draft_tokens is not None and len(request.py_draft_tokens) > 0
        ]
        if not drafted_requests:
            return
        if len(drafted_requests) != len(generation_requests):
            raise RuntimeError(
                "Mixed drafted/undrafted generation batch is not supported "
                "for KDA replay bookkeeping"
            )
        state_index_map = self._request_id_to_state_index
        dummy_map = self._request_id_to_is_dummy
        active_requests = [
            request for request in generation_requests if request.py_request_id in state_index_map
        ]
        if not active_requests:
            return
        device = replay.prev_num_accepted_tokens.device
        replay_indices = torch.tensor(
            self.get_replay_state_indices([request.py_request_id for request in active_requests]),
            dtype=torch.int32,
            device=device,
        )
        accepted_drafts = torch.tensor(
            [request.py_num_accepted_draft_tokens for request in active_requests],
            dtype=torch.int32,
            device=device,
        )
        is_dummy_request = torch.tensor(
            [dummy_map.get(request.py_request_id, False) for request in active_requests],
            dtype=torch.bool,
            device=device,
        )
        replay.record_acceptance(replay_indices, accepted_drafts, is_dummy_request)

    @override
    def on_state_transfer_complete(self, request_ids: list[int]) -> None:
        replay = self._kda_replay
        if replay is None or replay.prev_num_accepted_tokens is None:
            return
        replay.unseeded_requests.difference_update(request_ids)
        self._seed_kda_replay_slots(request_ids)

    def seed_kda_replay_caches_for_disagg_gen(self, request_ids: list[int]) -> None:
        """Compatibility entry point; the executor uses the generic transfer hook."""
        self.on_state_transfer_complete(request_ids)

    @override
    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        """One ``Role.INDEX_KEY`` buffer per sparse layer, keyed by local id."""
        return {
            self.layer_offsets[layer_id]: [
                BufferConfig(
                    role=Role.INDEX_KEY,
                    size=self.get_layer_bytes_per_token(
                        self.layer_offsets[layer_id], Role.INDEX_KEY
                    )
                    * tokens_per_block,
                )
            ]
            for layer_id in self.sparse_layer_ids
            if layer_id in self.layer_offsets
        }

    @override
    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        index_bytes = (
            self.index_state_dim * torch.bfloat16.itemsize
            if self.pp_layers[local_layer_idx] in self.sparse_layer_ids
            else 0
        )
        if data_role == Role.INDEX_KEY:
            return index_bytes
        cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return cache_bytes + index_bytes if data_role == Role.ALL else cache_bytes

    @override
    def _attention_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(local_layer_idx, Role.ALL)
            for local_layer_idx in range(self.num_local_layers)
        )

    @classmethod
    @override
    def get_cache_size_per_token(
        cls,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        tokens_per_block: int = 32,
        max_seq_len: int | None = None,
        **kwargs,
    ) -> tuple[int, int]:
        slope, fixed_cost = super().get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        spec_config = kwargs.get("spec_config")
        params = extract_mamba_kv_cache_params(
            model_config.pretrained_config,
            spec_config=spec_config,
            quant_config=model_config.quant_config,
        )
        kda_mask, attention_mask = params.get_layer_masks(
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        layer_mask = [kda or attention for kda, attention in zip(kda_mask, attention_mask)]
        local_layers, _ = get_pp_layers(
            sum(layer_mask), mapping, spec_config=spec_config, layer_mask=layer_mask
        )
        local_attention_layers = sum(attention_mask[layer] for layer in local_layers)
        # All GLM full-attention layers, including MTP layers, use the sparse indexer.
        # Indexer pages remain BF16 even when latent KV is quantized.
        index_bytes_per_token = (
            local_attention_layers
            * glm_kpool_index_state_dim(model_config)
            * torch.bfloat16.itemsize
        )
        state_config = kv_cache_config.mamba_state_config
        seq_limit = max_seq_len if max_seq_len is not None else float("inf")
        has_snapshots = kv_cache_config.enable_block_reuse and (
            0 < state_config.periodic_snapshot_interval <= seq_limit
            or any(
                offset <= seq_limit
                for offset in state_config.additional_snapshot_offsets_from_start
            )
            or any(
                offset < seq_limit for offset in state_config.additional_snapshot_offsets_from_end
            )
        )
        # V2 reserves one partial attention page per resident lineage when snapshots
        # are reachable. Include the indexer section of those retained pages.
        if has_snapshots:
            fixed_cost += (
                max_batch_size * mapping.pp_size * tokens_per_block * index_bytes_per_token
            )
        return slope + index_bytes_per_token, fixed_cost

    @classmethod
    @override
    def _estimate_fixed_region_bytes(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        **kwargs,
    ) -> int:
        if kv_cache_config.mamba_state_config.kda_2fp4_replay:
            # The 2FP4 histories live beside the pools (_estimate_reserved_device_bytes).
            return 0
        return KDAReplayRegion.estimate_fixed_bytes(
            model_config, mapping, max_batch_size, kv_cache_config.max_util_for_resume, **kwargs
        )

    @classmethod
    @override
    def _estimate_reserved_device_bytes(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        **kwargs,
    ) -> int:
        if not kv_cache_config.mamba_state_config.kda_2fp4_replay:
            return 0
        return KDA2Fp4ReplayState.estimate_reserved_bytes(
            model_config, mapping, max_batch_size, **kwargs
        )

    def get_index_state_buffer(self, layer_idx: int) -> torch.Tensor | None:
        """Paged indexer state for ``layer_idx``, NHD-shaped."""
        return self.get_index_k_buffer(
            layer_idx,
            num_heads=1,
            head_dim=self.index_state_dim,
            dtype=torch.bfloat16,
            kv_layout="NHD",
        )

    def get_batch_slot_tables(self, request_ids: Sequence[int]) -> list[list[int]]:
        """Return raw slot IDs shared by the sparse layers' latent and indexer views.

        PP ranks without local sparse layers return empty rows.
        """
        local_layers = [i for i in self.sparse_layer_ids if i in self.layer_offsets]
        if not local_layers:
            return [[] for _ in request_ids]
        pools = {self.layer_to_pool_mapping_dict[self.layer_offsets[i]] for i in local_layers}
        if len(pools) != 1:
            raise ValueError(
                f"glm5_next sparse layers span V2 layer groups {sorted(pools)}; "
                "the slot-indexed latent/index views require a single group"
            )
        return self.get_batch_cache_indices(
            list(request_ids), layer_idx=local_layers[0], raw_indices=True
        )

    def get_latent_state_buffer(self, layer_idx: int) -> torch.Tensor | None:
        """Return a slot-major [slots, tokens_per_block, num_kv_heads, head_dim] view.

        get_buffers exposes per-page strides. Coalesced layers instead share raw slot
        IDs, so fold the page converter's scale into the slot stride, matching the
        INDEX_KEY view. No payload is copied.
        """
        pages = self.get_buffers(layer_idx)
        if pages is None:
            return None
        flat = pages[:, 0]  # [pages, tokens, heads, dim]
        converter = self.impl.get_page_index_converter(self.layer_offsets[layer_idx], Role.KEY)
        # ``scale`` is the buffers-per-slot count of the coalesced pool;
        # ``within_slot`` is where this layer's buffer sits inside a slot.
        scale, within_slot = int(converter.scale), int(converter.layer_offset)
        kv_factor = int(self.kv_factor)
        if scale <= kv_factor:
            return flat
        if scale % kv_factor:
            raise ValueError(
                f"glm5_next layer {layer_idx}: page-index scale {scale} is not a "
                f"multiple of kv_factor {kv_factor}, so the latent pool has no "
                "slot-major view"
            )
        # ``get_buffers`` already folds the kv_factor axis in, so its dim 0
        # counts kv-aggregate pages and the slot stride is the scale in those
        # units. Slot counts are derived the way get_index_k_buffer derives
        # them, so both pools expose the same slot space.
        stride = scale // kv_factor
        slots = (flat.shape[0] + within_slot) // stride
        # Slot s lives at pool page ``within_slot + s * stride``; the last one
        # stays in range because a layer's offset inside a coalesced slot is
        # always smaller than the slot itself.
        if within_slot >= stride or (slots - 1) * stride >= flat.shape[0]:
            raise ValueError(
                f"glm5_next layer {layer_idx}: {slots} slots at stride {stride} do "
                f"not fit {flat.shape[0]} pages from slot offset {within_slot}"
            )
        return torch.as_strided(
            flat,
            size=(slots, *flat.shape[1:]),
            stride=(stride * flat.stride(0), *flat.stride()[1:]),
            storage_offset=flat.storage_offset(),
        )


def get_glm5_next_cache_params(config, *, spec_config=None, quant_config=None):
    """Resolve GLM KDA geometry and its required FP32 recurrent state."""
    from tensorrt_llm._torch.pyexecutor.config_utils import (
        build_mamba_kv_cache_params,
        get_glm5_next_layer_masks,
    )

    linear = unwrap_glm5_next_text_config(config).linear_attn_config
    attention, recurrent = get_glm5_next_layer_masks(config)
    params = build_mamba_kv_cache_params(
        config,
        state_size=linear["head_dim"],
        conv_kernel=linear["short_conv_kernel_size"],
        num_heads=linear["num_heads"],
        n_groups=linear["num_heads"],
        head_dim=linear["head_dim"],
        mamba_mask=recurrent,
        target_full_attn_mask=attention,
        spec_config=spec_config,
        quant_config=quant_config,
    )
    if params.mamba_ssm_cache_dtype != torch.float32:
        logger.info(
            f"glm5_next KDA: overriding mamba_ssm_cache_dtype "
            f"{params.mamba_ssm_cache_dtype} -> torch.float32"
        )
        params.mamba_ssm_cache_dtype = torch.float32
    return params
