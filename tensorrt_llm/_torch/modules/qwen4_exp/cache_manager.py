# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Optional

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.attention.backends.sparse.qsa.constants import (
    QSA_INDEX_K_CACHE_DTYPE,
    QSA_POSITION_CACHE_DTYPE,
    QSA_POSITION_COORDINATE_AXES,
    QSA_SPARSE_KV_CACHE_DTYPES,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.params import QSASparseParams
from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.modules.fla.cache_manager import (
    GDNIntermediateState,
    GDNMtpReplayState,
    GDNReplayState,
    ReplayStateUpdateMetadata,
    create_gdn_state,
    estimate_gdn_replay_bytes_per_slot,
    uses_gdn_fused_verify,
    uses_gdn_mtp_replay,
    validate_gdn_layout,
)
from tensorrt_llm._torch.modules.fla.cached_replay import CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
from tensorrt_llm._torch.modules.fla.inforward_snapshot import (
    InforwardSnapshotHost,
    InforwardSnapshots,
)
from tensorrt_llm._torch.modules.fla.replay_region import REPLAY_STATE_REGION, GDNReplayRegion
from tensorrt_llm._torch.modules.qwen4_exp.ple import PLESpeculativeRecord
from tensorrt_llm._torch.pyexecutor.config_utils import is_qwen4_exp, resolve_hf_torch_dtype
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    _get_local_mamba_cache_layout,
    _is_disagg_context_server,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec, Replicated
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import RegionProvider
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager,
    SpeculativeAcceptance,
    get_pp_layers,
)
from tensorrt_llm._utils import TensorWrapper, binding_to_torch_dtype, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, PageIndexMode

if TYPE_CHECKING:
    import transformers

    from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import QSASpeculativeRecord
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

# Storage-layout constants; model geometry comes from QSASparseParams.
_IDENTITY_PAGE_INDEX_EXPANSION = 1
_NVFP4_VALUES_PER_BYTE = 2
_NVFP4_BLOCK_SIZE = 16
_SIDE_PLANES_SIZE_STEP = 16
_INDEX_K_ELEMENT_BYTES = torch.empty((), dtype=QSA_INDEX_K_CACHE_DTYPE).element_size()
_POSITION_ELEMENT_BYTES = torch.empty((), dtype=QSA_POSITION_CACHE_DTYPE).element_size()

# Per-token RoPE/mRoPE coordinates used when raw index keys are compressed.
# They are request state shared by all local QSA layers.
QSA_INDEX_POSITION = DataRole("qsa_index_position")
QSA_SIDE_PLANES = DataRole("qsa_side_planes")
# Compact hot-tier QSA index (C1): per-sequence trailing raw keys (<=3 tokens/layer)
# and per-layer group-first coordinates, stored in PG1 alongside GDN/PLE recurrent state.
QSA_INDEX_TAIL_K = DataRole("qsa_index_tail_k")
QSA_INDEX_TAIL_POS = DataRole("qsa_index_tail_pos")

HOT_COMPACT_INDEX_ENV = "TRTLLM_QWEN4_EXP_HOT_COMPACT_INDEX"
_INDEX_KEY_FP8_ENV = "TRTLLM_QWEN4_EXP_INDEX_KEY_FP8"
_CTX_COLDIDX_ENV = "TRTLLM_QWEN4_EXP_CTX_COLDIDX"
_C1_COMPRESS_RATIO = 4
_C1_TAIL_TOKENS = _C1_COMPRESS_RATIO - 1  # 3
_C1_POS_INTS = 4  # (t, h, w, pad) -> 16 B aligned per layer


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "on", "yes")


def qsa_hot_compact_index_enabled() -> bool:
    return _env_on(HOT_COMPACT_INDEX_ENV)


def _qsa_c1_tail_bytes_per_slot(num_tail_layers: int, index_dim: int = 128) -> int:
    if num_tail_layers <= 0:
        return 0
    return num_tail_layers * (
        _C1_TAIL_TOKENS * index_dim * _INDEX_K_ELEMENT_BYTES
        + _C1_POS_INTS * _POSITION_ELEMENT_BYTES
    )


PLE_CONV_STATE = DataRole("ple_conv_state")
PLE_NGRAM_CONTEXT = DataRole("ple_ngram_context")


def get_qwen4_exp_ple_layer_mask(config: transformers.PretrainedConfig) -> list[bool]:
    """Return the decoder-layer mask for the one-based PLE layer IDs."""
    ple_layer_ids = list(getattr(config, "ple_layer_ids", None) or [])
    invalid_ids = [
        layer_id
        for layer_id in ple_layer_ids
        if not isinstance(layer_id, int)
        or isinstance(layer_id, bool)
        or not 1 <= layer_id <= config.num_hidden_layers
    ]
    if invalid_ids:
        raise ValueError(
            "ple_layer_ids must contain one-based decoder-layer IDs in "
            f"[1, {config.num_hidden_layers}], got {invalid_ids}"
        )
    if len(ple_layer_ids) != len(set(ple_layer_ids)):
        raise ValueError("ple_layer_ids must not contain duplicate layer IDs")
    if len(ple_layer_ids) > 1:
        # Qwen4ExpModel._prepare_ple_state currently resolves one shared state
        # tuple. Supporting multiple PLE layers requires separate per-layer
        # metadata and pools; removing only this guard would silently reuse state.
        raise ValueError(
            "Qwen4-Exp currently supports at most one PLE decoder layer, "
            f"got ple_layer_ids={ple_layer_ids}"
        )
    ple_layer_id_set = set(ple_layer_ids)
    return [(layer_id + 1) in ple_layer_id_set for layer_id in range(config.num_hidden_layers)]


@dataclasses.dataclass
class Qwen4ExpPLECacheParams:
    """Shapes and dtypes for PLE recurrent-state pools."""

    ple_layer_mask: list[bool]
    num_ple_layers: int
    short_conv_channels: int
    short_conv_state_len: int
    ngram_context_len: int
    conv_state_dtype: torch.dtype


def extract_qwen4_exp_ple_cache_params(
    config: transformers.PretrainedConfig,
) -> Qwen4ExpPLECacheParams:
    """Derive PLE recurrent-state pool dimensions from the model config."""
    ple_layer_mask = get_qwen4_exp_ple_layer_mask(config)
    hc_count = getattr(config, "hc_count", 1) or 1
    return Qwen4ExpPLECacheParams(
        ple_layer_mask=ple_layer_mask,
        num_ple_layers=sum(ple_layer_mask),
        short_conv_channels=hc_count * config.hidden_size,
        short_conv_state_len=(config.ple_conv_kernel_size - 1) * config.ngram_size,
        ngram_context_len=config.ngram_size - 1,
        conv_state_dtype=resolve_hf_torch_dtype(config) or torch.bfloat16,
    )


def _qwen4_exp_ple_state_bytes_per_rank(
    model_config,
    params,
    mapping,
    *,
    spec_config,
    use_separate_draft_kv_cache: bool,
) -> int:
    """Bytes this rank needs for Qwen4-Exp PLE recurrent state; 0 otherwise."""
    # The estimator is also called with minimal model-config stubs that carry no
    # `pretrained_config`; such a config is definitionally not Qwen4-Exp.
    pretrained_config = getattr(model_config, "pretrained_config", None)
    if pretrained_config is None or not is_qwen4_exp(pretrained_config):
        return 0
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        resolve_mamba_layer_masks,
    )
    from tensorrt_llm._torch.recurrent_state_spec import RecurrentStateSpec

    ple_params = extract_qwen4_exp_ple_cache_params(pretrained_config)
    if isinstance(params, RecurrentStateSpec):
        mamba_layer_mask, full_attention_layer_mask = resolve_mamba_layer_masks(
            params,
            spec_config=spec_config,
            is_draft=False,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
    else:
        mamba_layer_mask, full_attention_layer_mask = params.get_layer_masks(
            is_draft=False,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
    combined_layer_mask = [
        is_mamba or is_attention
        for is_mamba, is_attention in zip(mamba_layer_mask, full_attention_layer_mask)
    ]
    local_layer_indices, _ = get_pp_layers(
        sum(combined_layer_mask),
        mapping,
        spec_config=spec_config,
        layer_mask=combined_layer_mask,
    )
    local_ple_layers = sum(
        layer_id < len(ple_params.ple_layer_mask) and ple_params.ple_layer_mask[layer_id]
        for layer_id in local_layer_indices
    )
    ple_bytes_per_layer = (
        ple_params.short_conv_channels
        * ple_params.short_conv_state_len
        * ple_params.conv_state_dtype.itemsize
        + ple_params.ngram_context_len * torch.int64.itemsize
    )
    return local_ple_layers * ple_bytes_per_layer


class Qwen4ExpHybridCacheManager(InforwardSnapshotHost, MambaHybridCacheManagerV2):
    """Hybrid GDN/KV manager with lifecycle-coupled sparse side buffers.

    QSA adds a per-layer index-K cache and request-wide position coordinates.
    These buffers share the main K/V allocation, eviction, and prefix-reuse
    lifecycle. This manager owns GDN replay and PLE state, and the in-forward
    snapshots of both when the model implements the split, while the parent
    manages common pool allocation and request lifecycles.

    Index geometry is resolved from the same serving/checkpoint configuration
    as the indexer. A local fallback could otherwise give the indexer and its
    paged cache different shapes or page strides.
    """

    # Its QSA side buffers and get_buffers override do not support mixed-precision KV.
    _supports_mixed_precision_kv = False
    # Safe defaults for unit-test stubs constructed via object.__new__ without __init__.
    _hot_compact_index: bool = False
    _qsa_tail_num_layers: int = 0
    _qsa_tail_host_layer_id: Optional[int] = None
    _qsa_tail_k: Optional[torch.Tensor] = None
    _qsa_tail_pos: Optional[torch.Tensor] = None
    _inforward_stage_qsa_tail_k: Optional[torch.Tensor] = None
    _inforward_stage_qsa_tail_pos: Optional[torch.Tensor] = None
    mamba_metadata_cls = GDNMambaMetadata
    _replay_region: GDNReplayRegion | None = None
    _context_only = False
    # A model that implements the in-forward snapshot split opts in per instance
    # (inforward_snapshot_min_main).
    _supports_inforward_snapshot = False
    # The longest tail the model's split runs (inforward_snapshot_max_tail); 0: no limit.
    _inforward_max_tail_request = 0
    # Whether the model's GDN layers verify drafts with the fused kernels, which
    # commit in-layer at every batch size.
    gdn_fused_verify = False
    # Whether the model's GDN layers can verify drafts with the GDN MTP replay
    # kernels (modules/mamba/gdn_mixer.py) instead of the cached replay.
    gdn_mtp_replay = False

    # The parent opts in because its draft pool is attention-only. QSA's is
    # not: each draft layer adds a Role.INDEX_KEY buffer and a
    # QSA_INDEX_POSITION page, unvalidated for cross-request reuse.
    # KvCacheCreator reads this off the class, so dense Qwen4-Exp opts out too.
    _supports_draft_reuse_match_backoff = False

    @override
    def page_table_spec(self) -> PageTableSpec:
        """PLE state is computed from replicated inputs and index positions are request-wide
        coordinates, so every rank holds the same bytes; so do the packed side planes. They carry
        no head axis, which splitting them by the rank's KV heads would assume."""
        spec = super().page_table_spec()
        if self._replay_region is not None:
            spec = replace(
                spec, untransferred_roles=spec.untransferred_roles | self._replay_region.roles
            )
        roles = (
            PLE_CONV_STATE,
            PLE_NGRAM_CONTEXT,
            QSA_INDEX_POSITION,
            QSA_SIDE_PLANES,
            QSA_INDEX_TAIL_K,
            QSA_INDEX_TAIL_POS,
        )
        return replace(
            spec, role_layouts={**spec.role_layouts, **{role: Replicated() for role in roles}}
        )

    @override
    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        """PLE state and request-wide QSA positions/tails are replicated across TP."""
        return {
            **super().get_disagg_role_mapper_kinds(),
            PLE_CONV_STATE: MapperKind.REPLICATED,
            PLE_NGRAM_CONTEXT: MapperKind.REPLICATED,
            QSA_INDEX_POSITION: MapperKind.REPLICATED,
            QSA_SIDE_PLANES: MapperKind.REPLICATED,
            QSA_INDEX_TAIL_K: MapperKind.REPLICATED,
            QSA_INDEX_TAIL_POS: MapperKind.REPLICATED,
        }

    @override
    def __init__(
        self,
        *,
        sparse_attention_config=None,
        pretrained_config=None,
        layer_mask=None,
        use_replay_state_update: bool | None = None,
        qwen4_exp_ple_cache_params: Qwen4ExpPLECacheParams | None = None,
        gdn_fused_verify: bool | None = None,
        gdn_mtp_replay: bool | None = None,
        inforward_snapshot_min_main: int | None = None,
        inforward_snapshot_max_tail: int | None = None,
        model_config: ModelConfig | None = None,
        model: torch.nn.Module | None = None,
        **pool_args,
    ) -> None:
        pool_args.pop("mamba_ssm_stochastic_rounding", False)
        if gdn_fused_verify is None:
            gdn_fused_verify = uses_gdn_fused_verify(model) if model is not None else False
        if gdn_mtp_replay is None:
            gdn_mtp_replay = uses_gdn_mtp_replay(model) if model is not None else False
        if model_config is not None:
            if pretrained_config is None:
                pretrained_config = model_config.pretrained_config
            # QSA selects this manager for other GDN models too; they have no PLE
            # state and no in-forward snapshot split of it.
            if not is_qwen4_exp(model_config.pretrained_config):
                sparse_attention_config = None
            elif model is not None:
                if inforward_snapshot_min_main is None:
                    inforward_snapshot_min_main = int(
                        getattr(model, "inforward_snapshot_min_main", 0) or 0
                    )
                if inforward_snapshot_max_tail is None:
                    inforward_snapshot_max_tail = int(
                        getattr(model, "inforward_snapshot_max_tail", 0) or 0
                    )
        if inforward_snapshot_min_main is None:
            inforward_snapshot_min_main = 0
        if inforward_snapshot_max_tail is None:
            inforward_snapshot_max_tail = 0
        self._requested_replay = use_replay_state_update
        self.gdn_fused_verify = gdn_fused_verify
        self.gdn_mtp_replay = gdn_mtp_replay
        # A disaggregated context server never decodes and keeps no replay history.
        self._context_only = _is_disagg_context_server(pool_args.get("is_disagg", False))
        self._replay_region = None
        # The model implements the in-forward snapshot split (GDN and PLE state at P) and opts in
        # by naming its fewest chunk tokens before P; 0 leaves the path off.
        self._supports_inforward_snapshot = inforward_snapshot_min_main > 0
        self._inforward_min_main_request = inforward_snapshot_min_main
        # The longest tail the model's split runs (0: no limit). Snapshots with a longer tail keep
        # the two-iteration path: the chunk ends at P and the tail runs as a step of its own.
        self._inforward_max_tail_request = inforward_snapshot_max_tail
        self._inforward_snapshots = InforwardSnapshots()
        self._inforward_stage_ple: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._inforward_stage_qsa_tail_k: Optional[torch.Tensor] = None
        self._inforward_stage_qsa_tail_pos: Optional[torch.Tensor] = None
        self._qsa_tail_k: Optional[torch.Tensor] = None
        self._qsa_tail_pos: Optional[torch.Tensor] = None
        self._qsa_tail_host_layer_id: Optional[int] = None
        self._qsa_tail_num_layers: int = 0
        self._ple_params = qwen4_exp_ple_cache_params
        self._pretrained_config = pretrained_config
        self.qsa_index_dim = self.qsa_index_kv_heads = 0
        self.qsa_sparse_layer_ids = []
        self.qsa_position_layer_id = None
        self.qsa_side_planes_size: int | None = None
        self._qsa_speculative_records: dict[int, QSASpeculativeRecord] = {}
        self._qsa_enabled = (
            sparse_attention_config is not None and sparse_attention_config.algorithm == "qsa"
        )
        self._hot_compact_index = self._qsa_enabled and qsa_hot_compact_index_enabled()
        if self._hot_compact_index:
            if not _env_on(_INDEX_KEY_FP8_ENV):
                raise ValueError(f"{HOT_COMPACT_INDEX_ENV}=1 requires {_INDEX_KEY_FP8_ENV}=1")
            if _env_on(_CTX_COLDIDX_ENV):
                raise ValueError(
                    f"{HOT_COMPACT_INDEX_ENV}=1 is mutually exclusive with {_CTX_COLDIDX_ENV}=1 "
                    "(C1 compacts the hot and cold pages identically to 439,296 B)"
                )
        if self._qsa_enabled:
            if layer_mask is None:
                raise ValueError("QSA cache allocation requires the full-attention layer mask")
            params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
            if not isinstance(params, QSASparseParams):
                raise ValueError("Qwen4 QSA requires QSA sparse parameters")
            self.qsa_index_dim, self.qsa_index_kv_heads = (
                params.index_head_dim,
                params.index_kv_heads,
            )
            self.qsa_compress_ratio = int(getattr(params, "compress_ratio", _C1_COMPRESS_RATIO))
            if self._hot_compact_index:
                if self.qsa_index_kv_heads != 1 or self.qsa_index_dim != 128:
                    raise ValueError(
                        f"{HOT_COMPACT_INDEX_ENV}=1 requires index_kv_heads=1 and index_head_dim=128, "
                        f"got ({self.qsa_index_kv_heads}, {self.qsa_index_dim})"
                    )
                if self.qsa_compress_ratio != _C1_COMPRESS_RATIO:
                    raise ValueError(
                        f"{HOT_COMPACT_INDEX_ENV}=1 requires compress_ratio={_C1_COMPRESS_RATIO}, "
                        f"got {self.qsa_compress_ratio}"
                    )
            self.qsa_sparse_layer_ids = [i for i, active in enumerate(layer_mask) if active]
        self._is_ple_draft = pool_args.get("is_draft", False)
        if self._hot_compact_index and self._is_ple_draft:
            raise NotImplementedError(
                f"{HOT_COMPACT_INDEX_ENV}=1 requires unified trunk+draft KV cache (standard in "
                "disagg and DEP; standalone separate draft KV cache manager is not supported)"
            )
        self._use_separate_draft_kv_cache = bool(
            pool_args.get("use_separate_draft_kv_cache", False)
        )
        pool_args.setdefault("conv_state_layout", "q_k_v")
        super().__init__(layer_mask=layer_mask, **pool_args)

    @cached_property
    def qsa_local_sparse_layer_ids(self) -> list[int]:
        """Sparse layers this rank owns, in model order."""
        return [
            layer_id for layer_id in self.qsa_sparse_layer_ids if layer_id in self.layer_offsets
        ]

    @cached_property
    def qsa_shared_topk_slots(self) -> dict[int, int]:
        """Row each sparse layer captures into in the shared MTP Top-K buffers.

        Every sparse layer runs its own indexer projection over its own index
        cache, so a captured selection is only valid for the layer that
        produced it.
        """
        return {layer_id: slot for slot, layer_id in enumerate(self.qsa_local_sparse_layer_ids)}

    @override
    def _extra_buffers_per_layer(
        self,
        *,
        tokens_per_block: int,
    ) -> dict[int, list[BufferConfig]]:
        """Register per-layer index K and lifecycle-aligned position pages.

        Both are registered as their own roles unless either page could have
        the size of a K/V or block-scale page at some split of the KV heads over
        ranks (`_main_cache_page_sizes`), which V2 would coalesce into that pool.
        They are then packed, in local sparse-layer order with the position page
        last, into one `QSA_SIDE_PLANES` buffer on the first local sparse layer,
        grown until its size is none of those page sizes. Neither the choice nor
        the size depends on the KV heads this rank holds, so peers of different
        TP or attention-DP layouts register the same transfer roles.
        """
        if not self._qsa_enabled:
            return {}
        local_sparse_layers = self.qsa_local_sparse_layer_ids
        self.qsa_position_layer_id = next(iter(local_sparse_layers), None)
        self.qsa_side_planes_size = None
        if self.qsa_position_layer_id is None:
            return {}
        position_local_idx = self.layer_offsets[self.qsa_position_layer_id]
        main_page_sizes = self._main_cache_page_sizes(tokens_per_block)
        if self._hot_compact_index:
            if tokens_per_block % _C1_COMPRESS_RATIO != 0:
                raise ValueError(
                    f"{HOT_COMPACT_INDEX_ENV}=1 requires tokens_per_block divisible by "
                    f"{_C1_COMPRESS_RATIO}, got {tokens_per_block}"
                )
            groups_per_page = tokens_per_block // _C1_COMPRESS_RATIO
            compact_index_size = self.qsa_index_kv_heads * self.qsa_index_dim * groups_per_page
            packed_size = len(local_sparse_layers) * compact_index_size
            while packed_size in main_page_sizes:
                packed_size += _SIDE_PLANES_SIZE_STEP
            self.qsa_side_planes_size = packed_size
            return {position_local_idx: [BufferConfig(role=QSA_SIDE_PLANES, size=packed_size)]}
        index_size = (
            self.qsa_index_kv_heads * self.qsa_index_dim * _INDEX_K_ELEMENT_BYTES * tokens_per_block
        )
        position_size = QSA_POSITION_COORDINATE_AXES * _POSITION_ELEMENT_BYTES * tokens_per_block
        if index_size in main_page_sizes or position_size in main_page_sizes:
            packed_size = len(local_sparse_layers) * index_size + position_size
            while packed_size in main_page_sizes:
                packed_size += _SIDE_PLANES_SIZE_STEP
            self.qsa_side_planes_size = packed_size
            return {position_local_idx: [BufferConfig(role=QSA_SIDE_PLANES, size=packed_size)]}
        result = {
            self.layer_offsets[layer_id]: [BufferConfig(role=Role.INDEX_KEY, size=index_size)]
            for layer_id in local_sparse_layers
        }
        result[position_local_idx].append(BufferConfig(role=QSA_INDEX_POSITION, size=position_size))
        return result

    @property
    def hot_compact_index(self) -> bool:
        return self._hot_compact_index

    def qsa_layer_ordinal(self, layer_idx: int) -> int:
        """Ordinal (0..N_tail-1) of sparse layer `layer_idx` in QSA_INDEX_TAIL_*."""
        if layer_idx in self.qsa_local_sparse_layer_ids:
            return self.qsa_local_sparse_layer_ids.index(layer_idx)
        # Standalone separate draft manager's single layer maps to the trailing ordinal on trunk.
        if self._use_separate_draft_kv_cache and not self._is_ple_draft:
            return len(self.qsa_local_sparse_layer_ids)
        raise KeyError(f"Layer {layer_idx} is not a local QSA sparse layer")

    @override
    def get_index_k_buffer(
        self,
        layer_idx: int,
        kv_layout: str = "NHD",
    ) -> Optional[torch.Tensor]:
        """Return the index-K view using the indexer's resolved geometry.

        Stock: ``[slots, tokens_per_block, heads, dim]`` bf16.
        Compact (C1): ``[slots, tokens_per_block // 4, heads, dim]`` float8_e4m3fn.
        """
        if self.qsa_side_planes_size is not None:
            if kv_layout not in ("NHD", "HND"):
                raise ValueError(f"Unsupported kv_layout: {kv_layout}")
            if layer_idx not in self.qsa_local_sparse_layer_ids:
                return None
            ordinal = self.qsa_local_sparse_layer_ids.index(layer_idx)
            planes = self._side_planes()
            if self._hot_compact_index:
                groups = self.tokens_per_block // _C1_COMPRESS_RATIO
                index_size = self.qsa_index_kv_heads * self.qsa_index_dim * groups
                plane = planes[:, ordinal * index_size : (ordinal + 1) * index_size]
                if kv_layout == "NHD":
                    page_shape = [groups, self.qsa_index_kv_heads, self.qsa_index_dim]
                else:
                    page_shape = [self.qsa_index_kv_heads, groups, self.qsa_index_dim]
                return plane.view(torch.float8_e4m3fn).view(planes.shape[0], *page_shape)
            index_size = (
                self.qsa_index_kv_heads
                * self.qsa_index_dim
                * _INDEX_K_ELEMENT_BYTES
                * self.tokens_per_block
            )
            plane = planes[:, ordinal * index_size : (ordinal + 1) * index_size]
            if kv_layout == "NHD":
                page_shape = [self.tokens_per_block, self.qsa_index_kv_heads, self.qsa_index_dim]
            else:
                page_shape = [self.qsa_index_kv_heads, self.tokens_per_block, self.qsa_index_dim]
            return plane.view(QSA_INDEX_K_CACHE_DTYPE).view(planes.shape[0], *page_shape)
        return super().get_index_k_buffer(
            layer_idx,
            num_heads=self.qsa_index_kv_heads,
            head_dim=self.qsa_index_dim,
            dtype=QSA_INDEX_K_CACHE_DTYPE,
            kv_layout=kv_layout,
        )

    def _get_view_by_role_and_layer(
        self,
        layer_idx: int,
        roles: tuple[DataRole, ...],
        *,
        dtype: torch.dtype,
        page_shape: list[int],
    ) -> torch.Tensor:
        """Return a zero-copy strided view of one layer's selected roles across the pool.

        The view has shape [slots, roles, *page_shape] and preserves the physical
        slot stride when layers or roles share a pool, e.g. Qwen DSA. Selected
        roles must be adjacent and equal-sized; expanded page mappings are unsupported.
        """
        if not roles:
            raise ValueError("A slot view requires at least one role")
        layer_offset = self.layer_offsets[layer_idx]
        first_role = roles[0]
        address = self.impl.get_mem_pool_base_address(
            layer_offset, first_role, PageIndexMode.SHARED
        )
        page_stride = self.impl.get_page_stride(layer_offset, first_role)
        expected_stride = math.prod(page_shape) * dtype.itemsize
        if page_stride != expected_stride:
            raise RuntimeError(
                f"Slot-view page stride mismatch: expected {expected_stride}, got {page_stride}"
            )
        for offset, role in enumerate(roles[1:], start=1):
            role_address = self.impl.get_mem_pool_base_address(
                layer_offset, role, PageIndexMode.SHARED
            )
            if (
                role_address != address + offset * page_stride
                or self.impl.get_page_stride(layer_offset, role) != page_stride
            ):
                raise RuntimeError(f"Slot-view roles are not adjacent equal-sized pages: {roles}")

        converter = self.impl.get_page_index_converter(layer_offset, first_role)
        scale = int(converter.scale)
        if scale < len(roles):
            raise RuntimeError(
                f"Invalid slot-view page-index scale: {scale} for {len(roles)} roles"
            )
        if int(converter.expansion) != 1:
            raise RuntimeError("Slot views do not support expanded page indices")
        page_upper = self.impl.get_page_index_upper_bound(layer_offset, first_role)
        num_pages_with_offset = page_upper + int(converter.layer_offset)
        if num_pages_with_offset % scale != 0:
            raise RuntimeError("Slot-view page mapping is inconsistent")
        view = convert_to_torch_tensor(
            TensorWrapper(address, dtype, [num_pages_with_offset // scale, scale, *page_shape])
        )
        return view[:, : len(roles)]

    @override
    def get_buffers(
        self,
        layer_idx: int,
        kv_layout: str = "NHD",
    ) -> Optional[torch.Tensor]:
        """Return this layer's adjacent K/V roles with the physical slot stride.

        QSA tables store lifecycle slot IDs. Preserving V2's coalesced stride is
        therefore required even when several layers share one physical pool.
        """
        if not self._qsa_enabled or (
            self.dtype not in QSA_SPARSE_KV_CACHE_DTYPES and self.dtype != DataType.NVFP4
        ):
            return super().get_buffers(layer_idx, kv_layout)
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if layer_idx not in self.layer_offsets:
            return None
        if self.kv_cache_type == CacheTypeCpp.SELFKONLY:
            raise NotImplementedError("QSA sparse attention requires both K and V cache buffers")

        layer_offset = self.layer_offsets[layer_idx]
        packed = self.dtype == DataType.NVFP4
        torch_dtype = torch.uint8 if packed else binding_to_torch_dtype(self.dtype)
        head_dim = self.head_dim_per_layer[layer_offset] // (
            _NVFP4_VALUES_PER_BYTE if packed else 1
        )
        num_heads = self.num_kv_heads_per_layer[layer_offset]
        if kv_layout == "NHD":
            page_shape = [self.tokens_per_block, num_heads, head_dim]
        else:
            page_shape = [num_heads, self.tokens_per_block, head_dim]
        return self._get_view_by_role_and_layer(
            layer_idx, (Role.KEY, Role.VALUE), dtype=torch_dtype, page_shape=page_shape
        )

    def get_block_scale_buffers(
        self, layer_idx: int, kv_layout: str = "NHD"
    ) -> Optional[torch.Tensor]:
        """Return NVFP4 K/V block-scale bytes with the same slot indexing as the data.

        The view is [slots, 2, heads, tokens, head_dim // 16] for HND, or
        [slots, 2, tokens, heads, head_dim // 16] for NHD. K scales are
        token-major within each head page; V scales retain the kernel's
        four-token grouping.
        """
        if self.dtype != DataType.NVFP4:
            raise ValueError(f"block scales exist only for an NVFP4 pool, not {self.dtype}")
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if layer_idx not in self.layer_offsets:
            return None
        if self.kv_cache_type == CacheTypeCpp.SELFKONLY:
            raise NotImplementedError("QSA sparse attention requires both K and V cache buffers")
        local_idx = self.layer_offsets[layer_idx]
        width = self.head_dim_per_layer[local_idx] // _NVFP4_BLOCK_SIZE
        heads = self.num_kv_heads_per_layer[local_idx]
        page_shape = (
            [self.tokens_per_block, heads, width]
            if kv_layout == "NHD"
            else [heads, self.tokens_per_block, width]
        )
        return self._get_view_by_role_and_layer(
            layer_idx,
            (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE),
            dtype=torch.uint8,
            page_shape=page_shape,
        )

    def commits_qsa_speculative_record(self, layer_idx: int) -> bool:
        """Whether acceptance restores the side-cache entries of the layer's rejected tokens.

        Only the steps of a worker that has this state committed do, and only in the target's
        layers; no other layer needs a record.

        Args:
            layer_idx: The layer's index among all layers of the engine. The target's layers
                come first, so an index from ``num_hidden_layers`` on is a draft layer's.
        """
        return (
            self._commits_speculative_records
            and layer_idx < self._pretrained_config.num_hidden_layers
        )

    def hold_qsa_speculative_record(self, layer_idx: int, record: QSASpeculativeRecord) -> None:
        """Keep the side-cache entries a layer's verification forward overwrote.

        Every record held is committed at the next acceptance, so only a layer for which
        :meth:`commits_qsa_speculative_record` is true holds one.

        Args:
            layer_idx: The layer's index among all layers of the engine.
            record: The entries as they were before the forward.
        """
        self._qsa_speculative_records[layer_idx] = record

    def drop_qsa_speculative_record(self, layer_idx: int) -> None:
        """Forget what an earlier forward of the layer overwrote.

        Args:
            layer_idx: The layer's index among all layers of the engine.
        """
        self._qsa_speculative_records.pop(layer_idx, None)

    @torch.compiler.disable
    def get_qsa_position_buffer(self) -> Optional[torch.Tensor]:
        """Return per-token three-axis RoPE/mRoPE position coordinates (None under C1)."""
        if self._hot_compact_index or self.qsa_position_layer_id is None:
            return None
        if self.qsa_side_planes_size is not None:
            position_size = (
                QSA_POSITION_COORDINATE_AXES * _POSITION_ELEMENT_BYTES * self.tokens_per_block
            )
            planes = self._side_planes()
            start = len(self.qsa_local_sparse_layer_ids) * (
                self.qsa_index_kv_heads
                * self.qsa_index_dim
                * _INDEX_K_ELEMENT_BYTES
                * self.tokens_per_block
            )
            plane = planes[:, start : start + position_size]
            return plane.view(QSA_POSITION_CACHE_DTYPE).view(
                planes.shape[0], self.tokens_per_block, QSA_POSITION_COORDINATE_AXES
            )
        return self._get_view_by_role_and_layer(
            self.qsa_position_layer_id,
            (QSA_INDEX_POSITION,),
            dtype=QSA_POSITION_CACHE_DTYPE,
            page_shape=[self.tokens_per_block, QSA_POSITION_COORDINATE_AXES],
        )[:, 0]

    def get_qsa_attention_pool_layout(self) -> tuple[int, int]:
        """Require one block-table mapping for all local sparse layers."""
        if self.qsa_position_layer_id is None:
            raise RuntimeError("QSA cache manager has no local sparse layer")
        local_idx = self.layer_offsets[self.qsa_position_layer_id]
        pool_id = self.layer_to_pool_mapping_dict[local_idx]
        converter = self.impl.get_page_index_converter(local_idx, Role.KEY)
        mapping = (pool_id, int(converter.scale))
        for layer_id in self.qsa_sparse_layer_ids:
            if layer_id not in self.layer_offsets:
                continue
            local_idx = self.layer_offsets[layer_id]
            pool_id = self.layer_to_pool_mapping_dict[local_idx]
            if pool_id >= self.num_attention_op_pools:
                raise RuntimeError(
                    f"KV pool {pool_id} is not represented in the attention block table"
                )
            converter = self.impl.get_page_index_converter(local_idx, Role.KEY)
            scale = int(converter.scale)
            if scale <= 0:
                raise RuntimeError(f"Invalid attention page-index scale: {scale}")
            if int(converter.expansion) != 1:
                raise RuntimeError("Attention slot mapping does not support expanded page indices")
            candidate = (pool_id, scale)
            if candidate != mapping:
                raise RuntimeError(
                    "QSA local layers do not share one attention page mapping: "
                    f"layer {layer_id} uses pool/scale {candidate}, expected {mapping}"
                )
        return mapping

    def _main_cache_page_sizes(self, tokens_per_block: int) -> set[int]:
        """Every size, in bytes, a local layer's K/V or block-scale page can have
        at any split of that layer's KV heads over ranks: one head per rank up to
        all of them. The set is the same on every TP and attention-DP layout."""
        global_layer = {local: layer for layer, local in self.layer_offsets.items()}
        sizes = set()
        for local_idx in range(self.num_local_layers):
            heads = self.num_kv_heads_per_layer[local_idx]
            total = (
                self.num_kv_heads
                if isinstance(self.num_kv_heads, int)
                else self.num_kv_heads[global_layer[local_idx]]
            )
            for role in self._get_buffer_roles_for_layer(local_idx):
                page = self.get_layer_bytes_per_token(local_idx, role) * tokens_per_block
                if page:
                    sizes.update(page // heads * h for h in range(1, total + 1))
        return sizes

    def _side_planes(self) -> torch.Tensor:
        """uint8 ``[slots, qsa_side_planes_size]`` over the packed side-plane pool."""
        local_idx = self.layer_offsets[self.qsa_position_layer_id]
        page_stride = self.impl.get_page_stride(local_idx, QSA_SIDE_PLANES)
        if page_stride != self.qsa_side_planes_size:
            raise RuntimeError(
                "QSA side-plane page stride mismatch: "
                f"expected {self.qsa_side_planes_size}, got {page_stride}"
            )
        converter = self.impl.get_page_index_converter(local_idx, QSA_SIDE_PLANES)
        if (
            int(converter.scale) != 1
            or int(converter.layer_offset) != 0
            or int(converter.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION
        ):
            raise RuntimeError(
                "QSA side planes share their V2 pool with another buffer: "
                f"scale={int(converter.scale)}, layer_offset={int(converter.layer_offset)}, "
                f"expansion={int(converter.expansion)}"
            )
        addr = self.impl.get_mem_pool_base_address(local_idx, QSA_SIDE_PLANES, PageIndexMode.SHARED)
        num_slots = self.impl.get_page_index_upper_bound(local_idx, QSA_SIDE_PLANES)
        return convert_to_torch_tensor(
            TensorWrapper(addr, torch.uint8, [num_slots, self.qsa_side_planes_size])
        )

    @override
    def _build_pool_mapping_tensors(self) -> None:
        """Refuse an NVFP4 layout whose K/V and block-scale slots differ.

        The attention op reads a layer's K/V pages and their block scales
        through one block-offset table: a page index scaled for the K/V pool
        addresses the scale pool too. A layer whose two page-index scales
        differ would read and write other slots' scales without any error.
        """
        if self._qsa_enabled and self.dtype == DataType.NVFP4:
            for layer_id in self.pp_layers:
                local_idx = self.layer_offsets[layer_id]
                if self.is_local_recurrent_layer(local_idx):
                    continue
                data_scale = self.impl.get_page_index_scale(local_idx, Role.KEY)
                scale_scale = self.impl.get_page_index_scale(local_idx, Role.KEY_BLOCK_SCALE)
                if data_scale != scale_scale:
                    raise RuntimeError(
                        "NVFP4 K/V and block-scale pools hold a different number of pages "
                        f"per lifecycle slot (layer {layer_id}: {data_scale} vs {scale_scale}); "
                        "another buffer was coalesced into one of them, and the attention op "
                        "would address the block scales of other slots"
                    )
        return super()._build_pool_mapping_tensors()

    def _init_qwen4_exp_ple_geometry(
        self,
        params: Optional["Qwen4ExpPLECacheParams"],
        total_layers: int,
        default_state_dtype: torch.dtype,
    ) -> None:
        """Validate and record the Qwen4-Exp PLE pool geometry.

        Disabled PLE contributes no recurrent buffers.
        """
        self._ple_layer_ids: list[int] = []
        self._ple_conv_state_shape: list[int] = []
        self._ple_ngram_context_shape: list[int] = []
        self._ple_conv_state_dtype = default_state_dtype
        self._ple_conv_states: dict[int, torch.Tensor] = {}
        self._ple_ngram_contexts: dict[int, torch.Tensor] = {}
        self._ple_speculative_records: dict[int, PLESpeculativeRecord] = {}
        if params is None:
            return
        if len(params.ple_layer_mask) != total_layers:
            raise ValueError(
                "PLE layer mask length must match the hybrid layer mask: "
                f"got {len(params.ple_layer_mask)}, expected {total_layers}"
            )
        self._ple_layer_ids = [
            layer_id for layer_id, active in enumerate(params.ple_layer_mask) if active
        ]
        if len(self._ple_layer_ids) != params.num_ple_layers:
            raise ValueError(
                "PLE layer mask count does not match num_ple_layers: "
                f"got {len(self._ple_layer_ids)}, expected "
                f"{params.num_ple_layers}"
            )
        if any(not self._mamba_layer_mask[layer_id] for layer_id in self._ple_layer_ids):
            raise ValueError("PLE lifecycle state must belong to Mamba layers")
        if (
            params.short_conv_channels <= 0
            or params.short_conv_state_len <= 0
            or params.ngram_context_len <= 0
        ):
            raise ValueError("PLE recurrent-state dimensions must be positive")
        self._ple_conv_state_shape = [
            params.short_conv_channels,
            params.short_conv_state_len,
        ]
        self._ple_ngram_context_shape = [params.ngram_context_len]
        self._ple_conv_state_dtype = params.conv_state_dtype

    def _setup_ple_states(self, num_state_slots: int) -> None:
        """Bind each local PLE layer to V2-managed recurrent-state views."""
        if not self._ple_layer_ids:
            return
        for layer_id in self._ple_layer_ids:
            local_layer_idx = self.layer_offsets.get(layer_id)
            if local_layer_idx is None:
                continue
            conv_state = self._get_state_buffer(
                local_layer_idx,
                PLE_CONV_STATE,
                self._ple_conv_state_dtype,
                self._ple_conv_state_shape,
            )
            ngram_context = self._get_state_buffer(
                local_layer_idx,
                PLE_NGRAM_CONTEXT,
                dtype=torch.long,
                state_shape=self._ple_ngram_context_shape,
            )
            if conv_state.shape[0] != num_state_slots or ngram_context.shape[0] != num_state_slots:
                raise RuntimeError(
                    "PLE and GDN lifecycle buffers must have the same number "
                    f"of slots: layer={layer_id}, GDN={num_state_slots}, "
                    f"conv={conv_state.shape[0]}, ngram={ngram_context.shape[0]}"
                )
            self._ple_conv_states[layer_id] = conv_state
            self._ple_ngram_contexts[layer_id] = ngram_context
            self._ple_speculative_records[layer_id] = PLESpeculativeRecord()
        logger.info(
            "PLE state views bound to V2 lifecycle buffers for local layers "
            f"{sorted(self._ple_conv_states)}: conv "
            f"[{num_state_slots}, {', '.join(map(str, self._ple_conv_state_shape))}] "
            f"({self._ple_conv_state_dtype}), n-gram context "
            f"[{num_state_slots}, {self._ple_ngram_context_shape[0]}] (int64)"
        )

    @override
    def _setup_inforward_snapshots(self) -> None:
        """Add staging rows for each local PLE layer's conv state and n-gram history.

        They share the GDN slot, so the snapshot at P stages them too, and their windows at P must
        lie inside the chunk, which raises the floor on chunk tokens before P.
        """
        super()._setup_inforward_snapshots()
        snapshots = self._inforward_snapshots
        rows = snapshots.rows
        if rows == 0:
            return
        cap = self._inforward_max_tail_request
        if 0 < cap < snapshots.max_tail:
            logger.info(
                f"In-forward Mamba snapshots: tails of up to {cap} tokens run in the forward; "
                f"a longer one (up to {snapshots.max_tail}) runs as a context step of its own"
            )
            snapshots.max_tail = cap
        min_main = max(snapshots.min_main, self._inforward_min_main_request)
        device = self.all_ssm_states[0].device
        for layer_id in self._ple_layer_ids:
            if layer_id not in self.layer_offsets:
                continue
            self._inforward_stage_ple[layer_id] = (
                torch.empty(
                    [rows] + self._ple_conv_state_shape,
                    dtype=self._ple_conv_state_dtype,
                    device=device,
                ),
                torch.empty(
                    [rows] + self._ple_ngram_context_shape, dtype=torch.long, device=device
                ),
            )
            min_main = max(
                min_main, self._ple_conv_state_shape[-1], self._ple_ngram_context_shape[0]
            )
        hot_compact = getattr(self, "_hot_compact_index", False)
        if hot_compact and getattr(self, "_qsa_tail_num_layers", 0) > 0:
            self._inforward_stage_qsa_tail_k = torch.zeros(
                [rows, self._qsa_tail_num_layers, _C1_TAIL_TOKENS, self.qsa_index_dim],
                dtype=QSA_INDEX_K_CACHE_DTYPE,
                device=device,
            )
            self._inforward_stage_qsa_tail_pos = torch.zeros(
                [rows, self._qsa_tail_num_layers, _C1_POS_INTS],
                dtype=QSA_POSITION_CACHE_DTYPE,
                device=device,
            )
            min_main = max(min_main, _C1_COMPRESS_RATIO)
        snapshots.min_main = min_main
        logger.info(
            f"In-forward Mamba snapshots: PLE staging for layers {sorted(self._inforward_stage_ple)}, "
            f"QSA C1 tail staging={getattr(self, '_qsa_tail_num_layers', 0) if hot_compact else 0} layers, "
            f"at least {min_main} chunk tokens before the snapshot point"
        )

    def inforward_ple_stage_views(
        self, layer_idx: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """A PLE layer's staging rows: conv state ``[rows, channels, state_len]`` and n-gram
        history ``[rows, ngram_size - 1]``; None without in-forward snapshots."""
        return self._inforward_stage_ple.get(layer_idx)

    def inforward_qsa_tail_stage_views(
        self,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Compact QSA C1 tail staging rows: ``(tail_k [rows, N_tail, 3, 128], tail_pos [rows, N_tail, 4])``."""
        if self._inforward_stage_qsa_tail_k is None or self._inforward_stage_qsa_tail_pos is None:
            return None
        return self._inforward_stage_qsa_tail_k, self._inforward_stage_qsa_tail_pos

    def qsa_tail_cache(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Persistent PG1 compact QSA tail pools: ``(tail_k [slots, N_tail, 3, 128], tail_pos [slots, N_tail, 4])``."""
        if self._qsa_tail_k is None or self._qsa_tail_pos is None:
            return None
        return self._qsa_tail_k, self._qsa_tail_pos

    @override
    def _inforward_extra_restore_buffers(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        buffers = []
        for layer_id, (stage_conv, stage_ngram) in self._inforward_stage_ple.items():
            buffers.append((self._ple_conv_states[layer_id], stage_conv))
            buffers.append((self._ple_ngram_contexts[layer_id], stage_ngram))
        if (
            self._hot_compact_index
            and self._qsa_tail_k is not None
            and self._inforward_stage_qsa_tail_k is not None
        ):
            buffers.append((self._qsa_tail_k, self._inforward_stage_qsa_tail_k))
            buffers.append((self._qsa_tail_pos, self._inforward_stage_qsa_tail_pos))
        return buffers

    def _qsa_tail_buffer_configs(self) -> list[BufferConfig]:
        if not self._hot_compact_index or self._is_ple_draft:
            return []
        n_tail = len(self.qsa_local_sparse_layer_ids) + int(self._use_separate_draft_kv_cache)
        if n_tail <= 0:
            return []
        self._qsa_tail_num_layers = n_tail
        return [
            BufferConfig(
                role=QSA_INDEX_TAIL_K,
                size=n_tail * _C1_TAIL_TOKENS * self.qsa_index_dim * _INDEX_K_ELEMENT_BYTES,
            ),
            BufferConfig(
                role=QSA_INDEX_TAIL_POS,
                size=n_tail * _C1_POS_INTS * _POSITION_ELEMENT_BYTES,
            ),
        ]

    def _setup_qsa_tail_states(self, num_state_slots: int) -> None:
        if (
            not self._hot_compact_index
            or self._is_ple_draft
            or self._qsa_tail_host_layer_id is None
        ):
            return
        local_idx = self.layer_offsets[self._qsa_tail_host_layer_id]
        n_tail = self._qsa_tail_num_layers
        tail_k = self._get_state_buffer(
            local_idx,
            QSA_INDEX_TAIL_K,
            QSA_INDEX_K_CACHE_DTYPE,
            [n_tail, _C1_TAIL_TOKENS, self.qsa_index_dim],
        )
        tail_pos = self._get_state_buffer(
            local_idx,
            QSA_INDEX_TAIL_POS,
            QSA_POSITION_CACHE_DTYPE,
            [n_tail, _C1_POS_INTS],
        )
        if tail_k.shape[0] != num_state_slots or tail_pos.shape[0] != num_state_slots:
            raise RuntimeError(
                f"QSA C1 tail slots mismatch: GDN={num_state_slots}, "
                f"tail_k={tail_k.shape[0]}, tail_pos={tail_pos.shape[0]}"
            )
        # Zero-initialize PG1 tail pools once at setup so CUDA-graph padding/warmup
        # dummies (which start at is_gen=True, pos_0=3, r_0=3) never read garbage coords.
        tail_k.zero_()
        tail_pos.zero_()
        self._qsa_tail_k = tail_k
        self._qsa_tail_pos = tail_pos
        logger.info(
            f"QSA C1 compact index: side_planes={self.qsa_side_planes_size} B/page "
            f"({len(self.qsa_local_sparse_layer_ids)} layers x 8 e4m3 anchors), "
            f"PG1 tail bound on layer {self._qsa_tail_host_layer_id}: "
            f"tail_k={list(tail_k.shape)} ({tail_k.dtype}), tail_pos={list(tail_pos.shape)} ({tail_pos.dtype})"
        )

    def ple_layer_cache(self, layer_idx: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Return persistent ``(conv_state, ngram_context)`` pools for a layer."""
        conv = self._ple_conv_states.get(layer_idx)
        ngram = self._ple_ngram_contexts.get(layer_idx)
        if conv is None or ngram is None:
            return None
        return conv, ngram

    def ple_speculative_record(self, layer_idx: int) -> Optional[PLESpeculativeRecord]:
        """Return the record a layer's verification forward leaves its state candidates on.

        None when acceptance commits no PLE state, so that the layer stages none.

        Args:
            layer_idx: The PLE layer, by the index :meth:`ple_layer_cache` takes.
        """
        if not self._commits_speculative_records:
            return None
        return self._ple_speculative_records[layer_idx]

    @cached_property
    def _commits_speculative_records(self) -> bool:
        """Whether the worker of this configuration has the PLE and QSA state committed.

        The one-model MTP workers do, except the MTP-Eagle dynamic tree, which raises no
        auxiliary phase.
        """
        spec_config = self.spec_config
        if spec_config is None:
            return False
        mode = spec_config.spec_dec_mode
        return mode.is_mtp_vanilla() or (
            mode.is_mtp_eagle_one_model() and not spec_config.use_dynamic_tree
        )

    @override
    def _commit_auxiliary_speculative_state(self, acceptance: SpeculativeAcceptance) -> None:
        """Keep the PLE state and the QSA side-cache entries of the accepted tokens.

        Only the steps of a worker that has them committed do. The QSA records leave the manager
        before any commit, so a commit that raises leaves none behind.
        """
        if not self._commits_speculative_records:
            return
        qsa_records, self._qsa_speculative_records = self._qsa_speculative_records, {}
        for record in self._ple_speculative_records.values():
            record.commit(acceptance.num_accepted_tokens, acceptance.num_contexts)
        for record in qsa_records.values():
            record.commit(acceptance.num_accepted_tokens)

    def _ple_buffer_configs(self) -> list[BufferConfig]:
        if not self._ple_layer_ids:
            return []
        return [
            BufferConfig(
                role=PLE_NGRAM_CONTEXT,
                size=(math.prod(self._ple_ngram_context_shape) * torch.int64.itemsize),
            ),
            BufferConfig(
                role=PLE_CONV_STATE,
                size=(math.prod(self._ple_conv_state_shape) * self._ple_conv_state_dtype.itemsize),
            ),
        ]

    @override
    def _initialize_spec_state(self) -> GDNIntermediateState | GDNReplayState:
        state = create_gdn_state(self, self._requested_replay, allow_flashinfer_ring=True)

        validate_gdn_layout(self, state)
        params = self._ple_params
        if self._is_ple_draft:
            params = None
        elif params is None and getattr(self._pretrained_config, "ple_layer_ids", None):
            params = get_qwen4_exp_ple_cache_params(
                self._pretrained_config,
                total_layers=len(self._mamba_layer_mask),
                is_draft=False,
            )
        self._init_qwen4_exp_ple_geometry(
            params, len(self._mamba_layer_mask), self.conv_state_dtype
        )
        return state

    def get_replay_dummy_request_mask(self) -> torch.Tensor | None:
        """The batch-ordered dummy-request mask of the last state-index setup.

        The GDN MTP replay skips dummy rows; the buffer address stays fixed.
        """
        return self._dummy_request_mask

    def gdn_replay_partitioned(self, num_decodes: int) -> bool:
        """Whether a GDN decode batch of num_decodes requests takes the
        partitioned cached replay and one all-layer checkpoint commit; other
        batches commit inside each layer, as the fused target verify of the
        model's GDN layers (gdn_fused_verify) does at every batch size."""
        return not self.gdn_fused_verify and num_decodes >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE

    @override
    def _region_providers(self) -> Sequence[RegionProvider]:
        providers = super()._region_providers()
        if (
            not isinstance(self._speculative_state, GDNReplayState)
            or self._context_only
            or not self.mamba_pp_layers
        ):
            return providers
        self._replay_region = GDNReplayRegion(
            self._speculative_state,
            self._state_layout,
            self.layer_offsets,
            self._index_mapper_capacity,
            self.kv_cache_config.max_util_for_resume,
        )
        return (*providers, self._replay_region)

    @override
    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        buffers = super()._get_recurrent_buffer_configs(global_layer_id)
        if self._replay_region is not None:
            buffers += self._replay_region.shared_buffers(global_layer_id)
        if global_layer_id in self._ple_layer_ids:
            buffers.extend(self._ple_buffer_configs())
        if self._hot_compact_index and not self._is_ple_draft:
            host_layer = self._qsa_tail_host_layer_id
            if host_layer is None:
                # Attach QSA_INDEX_TAIL_* to the first local Mamba layer (PG1).
                host_layer = global_layer_id
                self._qsa_tail_host_layer_id = host_layer
            if global_layer_id == host_layer:
                buffers.extend(self._qsa_tail_buffer_configs())
        return buffers

    @override
    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """The generation worker starts the replay history afresh."""
        roles = super().get_disagg_ignored_roles()
        if self._replay_region is not None:
            roles |= self._replay_region.roles
        return roles

    @classmethod
    @override
    def _estimate_fixed_region_bytes(
        cls,
        model_config,
        mapping,
        *,
        max_batch_size: int,
        kv_cache_config,
        **kwargs,
    ) -> int:
        if _is_disagg_context_server(kwargs.get("is_disagg", False)):
            return 0
        return GDNReplayRegion.estimate_fixed_bytes(
            estimate_gdn_replay_bytes_per_slot(
                model_config, mapping, flashinfer_ring=False, **kwargs
            ),
            mapping,
            max_batch_size,
            kv_cache_config.max_util_for_resume,
            **kwargs,
        )

    @override
    def _setup_model_state(self) -> None:
        region = self._replay_region
        if region is not None:
            region.bind(
                self._get_state_buffer,
                self.layer_offsets,
                self.get_region_group_ids(REPLAY_STATE_REGION),
                self._host_state_indices.shape[0],
                self.cuda_state_indices.device,
            )
        super()._setup_model_state()
        if self.local_num_mamba_layers:
            self._setup_ple_states(self._state_layout.slot_capacity)
            self._setup_qsa_tail_states(self._state_layout.slot_capacity)
        self._setup_inforward_snapshots()

    @override
    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        super().prepare_resources(scheduled_batch)
        self._plan_inforward_snapshots(scheduled_batch)

    @property
    def replay_layer_group_id(self) -> int | None:
        """Layer group of the replay history's own slots; None when it shares the state slots."""
        region = self._replay_region
        return region.group_id if region is not None else None

    @property
    def cuda_replay_state_indices(self) -> torch.Tensor:
        region = self._replay_region
        return (
            region.cuda_indices(self.cuda_state_indices)
            if region is not None
            else self.cuda_state_indices
        )

    def get_replay_state_indices(
        self, request_ids: list[int] | None = None
    ) -> torch.Tensor | list[int]:
        """Replay slots like get_state_indices(), without touching the dummy mask."""
        if request_ids is None:
            return self.cuda_replay_state_indices
        region = self._replay_region
        if region is None or region.group_id is None:
            return [self._request_id_to_state_index[rid] for rid in request_ids]
        return region.request_indices(request_ids)

    @override
    def _restore_memory_bindings(self) -> None:
        super()._restore_memory_bindings()
        if self._replay_region is not None and self.local_num_mamba_layers:
            self._replay_region.restore_indices(self.kv_cache_map)

    @override
    def _setup_state_indices(self, requests, num_contexts: int = 0) -> None:
        super()._setup_state_indices(requests, num_contexts)
        if self._replay_region is not None and self.local_num_mamba_layers:
            self._replay_region.prepare(
                requests,
                self.kv_cache_map,
                self.cuda_state_indices,
                self._host_state_indices,
                num_contexts,
                self._skips_steady_state_index_upload,
            )

    @override
    def _reset_context_mamba_slots(self, num_contexts: int) -> None:
        if self._replay_region is None:
            super()._reset_context_mamba_slots(num_contexts)
        else:
            self._replay_region.reset_context(
                num_contexts, self.cuda_state_indices, self._host_state_indices
            )

    @override
    def _update_model_state(self, batch: MambaAcceptanceBatch) -> None:
        if self._replay_region is None:
            super()._update_model_state(batch)
        else:
            self._replay_region.update(batch, self.cuda_state_indices)

    @override
    def free_resources(self, request, pin_on_release: bool = False) -> None:
        if self._replay_region is not None:
            self._replay_region.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    @classmethod
    @override
    def _estimate_attention_cache_cost(
        cls, model_config, mapping, *, max_batch_size: int, tokens_per_block: int, **kwargs
    ) -> tuple[int | None, int, int]:
        """Include QSA side pages in the pre-allocation attention cost estimate."""
        base_cost = super()._estimate_attention_cache_cost(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            tokens_per_block=tokens_per_block,
            **kwargs,
        )
        sparse = getattr(model_config, "sparse_attention_config", None)
        if getattr(sparse, "algorithm", None) != "qsa" or not is_qwen4_exp(
            model_config.pretrained_config
        ):
            return base_cost
        _, _, local_attention_layers = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if not local_attention_layers:
            return base_cost
        slope, intercept, page_bytes = base_cost
        if slope is None:
            slope = KVCacheManager.get_cache_size_per_token(
                model_config, mapping, num_layers=local_attention_layers, **kwargs
            )
        params = sparse.to_sparse_params(pretrained_config=model_config.pretrained_config)
        if qsa_hot_compact_index_enabled() and not kwargs.get("is_draft", False):
            # C1 packs 4:1 compressed FP8 (1 B/elem) index keys per sparse layer with no
            # position plane. Reserve one packing step per block for pool-collision padding.
            side_bytes = ceil_div(
                local_attention_layers * params.index_kv_heads * params.index_head_dim,
                _C1_COMPRESS_RATIO,
            ) + ceil_div(_SIDE_PLANES_SIZE_STEP, tokens_per_block)
        else:
            index_bytes = params.index_kv_heads * params.index_head_dim * _INDEX_K_ELEMENT_BYTES
            # Index keys are per layer; positions are shared. Reserve one packing step per block.
            side_bytes = (
                local_attention_layers * index_bytes
                + QSA_POSITION_COORDINATE_AXES * _POSITION_ELEMENT_BYTES
                + ceil_div(_SIDE_PLANES_SIZE_STEP, tokens_per_block)
            )
        return slope + side_bytes, intercept, page_bytes

    @classmethod
    @override
    def _extra_state_bytes_per_rank(cls, model_config, mapping, **kwargs) -> int:
        # FlashInfer rings share every recurrent-state slot.
        ring_bytes = estimate_gdn_replay_bytes_per_slot(
            model_config, mapping, flashinfer_ring=True, **kwargs
        )
        if kwargs.get("is_draft", False):
            return ring_bytes
        params, _, _ = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=False,
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        ple_bytes = _qwen4_exp_ple_state_bytes_per_rank(
            model_config,
            params,
            mapping,
            spec_config=kwargs.get("spec_config"),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        c1_tail_bytes = 0
        if qsa_hot_compact_index_enabled():
            from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
                resolve_mamba_layer_masks,
            )
            from tensorrt_llm._torch.recurrent_state_spec import RecurrentStateSpec

            pretrained_config = getattr(model_config, "pretrained_config", None)
            if isinstance(params, RecurrentStateSpec):
                _, full_attn_mask = resolve_mamba_layer_masks(
                    params,
                    spec_config=kwargs.get("spec_config"),
                    is_draft=False,
                    use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
                )
            else:
                _, full_attn_mask = params.get_layer_masks(
                    is_draft=False,
                    use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
                )
            n_tail = sum(full_attn_mask) + int(kwargs.get("use_separate_draft_kv_cache", False))
            idx_dim = int(getattr(pretrained_config, "indexer_head_dim", 128) or 128)
            c1_tail_bytes = _qsa_c1_tail_bytes_per_slot(n_tail, idx_dim)
        return ring_bytes + ple_bytes + c1_tail_bytes

    @override
    def shutdown(self) -> None:
        if self._replay_region is not None:
            self._replay_region.shutdown()
        self._ple_conv_states.clear()
        self._ple_ngram_contexts.clear()
        self._ple_speculative_records.clear()
        self._qsa_speculative_records.clear()
        self._qsa_tail_k = None
        self._qsa_tail_pos = None
        self._inforward_snapshots.shutdown()
        self._inforward_stage_ple = {}
        self._inforward_stage_qsa_tail_k = None
        self._inforward_stage_qsa_tail_pos = None
        super().shutdown()

    def get_replay_state_update_metadata(self) -> ReplayStateUpdateMetadata | None:
        state = self._speculative_state
        return state.get_replay_metadata() if isinstance(state, GDNReplayState) else None

    @property
    def use_gdn_flashinfer_ring_replay(self) -> bool:
        state = self._speculative_state
        return isinstance(state, GDNReplayState) and state.use_flashinfer_ring

    @property
    def use_gdn_cached_replay_all_layer_commit(self) -> bool:
        state = self._speculative_state
        return (
            isinstance(state, GDNReplayState)
            and not isinstance(state, GDNMtpReplayState)
            and state.has_bound_states
        )

    @property
    def use_gdn_mtp_replay(self) -> bool:
        return isinstance(self._speculative_state, GDNMtpReplayState)


def get_qwen4_exp_ple_cache_params(config, *, total_layers: int, is_draft: bool):
    """Align target-only PLE state with a target/draft cache layout."""
    if is_draft:
        return None

    params = extract_qwen4_exp_ple_cache_params(config)
    num_target_layers = len(params.ple_layer_mask)
    if num_target_layers > total_layers:
        raise ValueError(
            "PLE layer mask cannot exceed the hybrid cache layout: "
            f"got {num_target_layers}, expected at most {total_layers}"
        )
    if num_target_layers == total_layers:
        return params

    # Unified one-model caches append attention-only MTP layers.
    return replace(
        params,
        ple_layer_mask=params.ple_layer_mask + [False] * (total_layers - num_target_layers),
    )


__all__ = [
    "Qwen4ExpHybridCacheManager",
    "Qwen4ExpPLECacheParams",
    "extract_qwen4_exp_ple_cache_params",
    "get_qwen4_exp_ple_layer_mask",
    "get_qwen4_exp_ple_cache_params",
    "PLE_CONV_STATE",
    "PLE_NGRAM_CONTEXT",
    "QSA_INDEX_TAIL_K",
    "QSA_INDEX_TAIL_POS",
    "HOT_COMPACT_INDEX_ENV",
    "qsa_hot_compact_index_enabled",
    "QSA_INDEX_POSITION",
    "QSA_SIDE_PLANES",
]
