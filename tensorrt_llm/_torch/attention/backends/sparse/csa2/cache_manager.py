# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 owner-aware packed caches on the shared V2 request lifecycle."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import torch
from cuda.bindings import runtime as cudart

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.host_staging import HostUploader, copy_host_to_device
from tensorrt_llm._torch.modules.multi_stream_utils import private_stream
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _RESERVED_REQUEST_IDS,
    GPU_LEVEL,
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
    _estimate_cache_size_components,
    _fill_kv_pages,
    _get_generation_kv_capacity,
    get_scratch_entry,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import (
    PageTableSpec,
    Replicated,
    virtual_layers,
)
from tensorrt_llm._utils import (
    CUASSERT,
    TensorWrapper,
    convert_to_torch_tensor,
    current_cuda_stream,
    get_sm_version,
    is_blackwell_datacenter,
    maybe_pin_memory,
    nvtx_range,
    prefer_pinned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    LayerId,
    PageIndexMode,
    ReusePolicy,
)

from .....configs.deepseek_v41 import (
    bounded_replay_tokens,
    decoder_bounded_replay_enabled,
    encoder_replay_enabled,
)
from ..params import get_indexer_mqa_logits_elem_budget
from . import host_prep, sm103_support
from .page_table_bounds import PageTableBounds
from .params import CSA2Layout, SwaCacheFormat, resolve_swa_cache_format, swa_fp8_scale_exponent
from .quantization import (
    INDEX_DATA_BYTES,
    INDEX_PAGE_ROWS,
    INDEX_SCALE_BYTES,
    row_bytes,
    store_index_rows,
    store_layer_rows,
    store_rows,
)

# Channels of CSA2's one latent KV head. An SWA row stores them as 528-byte UE8M0-scaled
# records (``"swa"``) or 512-byte E4M3 rows (``"swa_fp8"``); see ``row_bytes``.
_HEAD_DIM = 512
# 256K int32 words (1 MiB): the most a one-row replay slot holds, and uploads on every replay.
_ROW_REPLAY_MAX_WORDS = 256 * 1024
# Serials must be unique across managers that can write to the same metadata bank.
_table_write_serials = itertools.count(1)


class _PageCopySite(device_copy.CopySiteEnum):
    CHANGED_ROWS = ("csa2.changed_rows", device_copy.Direction.H2D)


def _same_conversion_inputs(current, previous) -> bool:
    """Whether two ``(rows, caches, page-storage versions, scratch, SWA destination)``
    conversion inputs match.

    Holding the previous caches and destination keeps their identities from being reused.
    """
    if previous is None:
        return False
    rows, caches, versions, scratch, destination = current
    previous_rows, previous_caches, previous_versions, previous_scratch, previous_destination = (
        previous
    )
    if (
        versions != previous_versions
        or (destination is None) != (previous_destination is None)
        or (
            destination is not None
            and (destination.data_ptr(), destination.shape, destination.stride())
            != (
                previous_destination.data_ptr(),
                previous_destination.shape,
                previous_destination.stride(),
            )
        )
        or len(caches) != len(previous_caches)
        or any(cache is not other for cache, other in zip(caches, previous_caches))
        or not np.array_equal(rows, previous_rows)
    ):
        return False
    if scratch is None or previous_scratch is None:
        return scratch is previous_scratch
    return all(np.array_equal(a, b) for a, b in zip(scratch, previous_scratch))


def _changed_rows(
    current: tuple | None,
    previous: tuple | None,
    *,
    allow_length_change: bool = False,
    replaced: list[int] | None = None,
) -> np.ndarray | None:
    """Return changed generation rows, or None for scratch or incompatible destinations.
    With allow_length_change, include appended rows. Reuse replacements from index lookup.
    """
    if current is None or previous is None:
        return None
    rows, caches, versions, scratch, destination = current
    old_rows, old_caches, old_versions, old_scratch, old_destination = previous
    count, old_count = len(caches), len(old_caches)
    if (
        scratch is not None
        or old_scratch is not None
        or (count != old_count and not allow_length_change)
        or (destination is None) != (old_destination is None)
    ):
        return None
    if destination is not None and (
        destination.data_ptr() != old_destination.data_ptr()
        or destination.stride() != old_destination.stride()
        or destination.shape != (old_destination.shape[0], count, old_destination.shape[2])
        or old_destination.shape[1] != old_count
    ):
        return None
    # Growth must rewrite even rows that a previous shrink cleared as padding.
    common = min(count, old_count)
    changed = np.ones(count, dtype=bool)
    changed[:common] = rows[:common] != old_rows[:common]
    changed[:common] |= (
        np.asarray(versions, dtype=np.uint64)[:common]
        != np.asarray(old_versions, dtype=np.uint64)[:common]
    )
    if replaced is None:
        replaced = [i for i, (a, b) in enumerate(zip(caches, old_caches)) if a is not b]
    changed[replaced] = True
    return np.flatnonzero(changed)


def _validate_context_swa_layer_limit(limit: int | None, num_layers: int) -> None:
    if limit is not None and (type(limit) is not int or not 0 < limit < num_layers):
        raise ValueError("CSA2 context SWA layer limit must be an integer inside the model")


if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig, SpeculativeConfig
    from tensorrt_llm.mapping import Mapping

    from .....pyexecutor.llm_request import LlmRequest
    from ..dsa.throwaway_topk import ThrowawayPrefillTopK
    from .single_row_replay import JoinTail, SingleRowReplay


def _get_replay_capture_window(
    layout: CSA2Layout,
    num_layers: int,
    mapping: Mapping,
    kv_cache_config: KvCacheConfig | None,
    pretrained_config: PretrainedConfig | None,
    spec_config: SpeculativeConfig | None,
) -> int:
    """Required SWA coverage, including embedded DSpark captures."""
    owners = [layer for layer in layout.kv_source_layer_ids if layer < num_layers]
    if not decoder_bounded_replay_enabled() or not owners:
        return 0
    last_owner = max(owners)
    if layout.compress_ratios[last_owner] != 1 or any(
        layer >= last_owner
        for layer in (getattr(pretrained_config, "engram_layer_ids", None) or ())
    ):
        return 0
    if spec_config is None:
        return layout.window_size
    if not spec_config.spec_dec_mode.is_dspark():
        return 0
    dspark_config: DSparkDecodingConfig = spec_config
    if not dspark_config.draft_is_embedded_in_target:
        return 0
    return max(layout.window_size, pretrained_config.sliding_window)


def _validate_encoder_replay_window(
    enabled: bool, replay_window: int, tokens_per_block: int
) -> None:
    """Keep cold Encoder recovery within the configured replay window."""
    if enabled and replay_window < tokens_per_block:
        raise ValueError(
            "DeepSeek-V4.1 Encoder replay requires replay_window >= tokens_per_block: "
            f"replay_window={replay_window}, tokens_per_block={tokens_per_block}; "
            "increase TRTLLM_V41_BOUNDED_REPLAY_TOKENS or reduce tokens_per_block"
        )


def _swa_cache_window(
    swa_window: int,
    replay_window: int,
    *,
    is_decoder: bool,
    encoder_replay: bool,
    remote_tail: bool = False,
) -> int:
    """Retain writable replay rows and any remote handoff lookback."""
    if remote_tail and not is_decoder and replay_window > 0:
        # Preserve the handoff lookback reserve and next-query boundary protection.
        return swa_window + replay_window + 1
    if replay_window > 0 and (encoder_replay or is_decoder):
        # The extra row protects the replay start at partial-block endpoints.
        return max(swa_window, replay_window + 1)
    return swa_window


def _draft_retention_window(
    window: int | None, swa_window: int, replay_window: int, reserve: int
) -> int | None:
    """Retain draft rewind headroom and share the bounded decoder lifecycle when possible."""
    if window is None:
        return None
    if not replay_window:
        return window + reserve
    # Physical retention may exceed the drafter's attention window. Matching
    # the decoder avoids a separate pool and independent page retirements.
    return max(window, max(swa_window, replay_window + 1) + reserve)


def _cache_size_layer_components(
    layout: CSA2Layout,
    layers: Sequence[int],
    replay_window: int,
    encoder_replay: bool,
    reserve: int,
    swa_layer_limit: int | None,
    *,
    remote_tail: bool = False,
    swa_cache_format: SwaCacheFormat = "swa",
) -> tuple[list[int], list[int | None], list[int]]:
    """Match packed layer geometry and reuse-policy scratch groups for sizing."""
    owners = [layer for layer in layout.kv_source_layer_ids if layer in layers]
    encoder_policy = (
        ReusePolicy.OPTIONAL if replay_window and encoder_replay else ReusePolicy.REQUIRED
    )
    sizes, windows, scratch_groups = [], [], []
    for layer in layers:
        decoder = bool(owners) and layer >= max(owners)
        if swa_layer_limit is None or layer < swa_layer_limit:
            sizes.append(row_bytes(_HEAD_DIM, swa_cache_format))
            windows.append(
                _swa_cache_window(
                    layout.window_size,
                    replay_window,
                    is_decoder=decoder,
                    encoder_replay=encoder_replay,
                    remote_tail=remote_tail,
                )
                + reserve
            )
            scratch_groups.append(
                (ReusePolicy.PRIVATE if replay_window and decoder else encoder_policy).value
            )
        if layer in owners:
            ratio = layout.compress_ratios[layer]
            sizes.append((MAIN_ROW_BYTES + INDEX_ROW_BYTES) // ratio)
            windows.append(None)
            scratch_groups.append(ReusePolicy.REQUIRED.value)
            if ratio == 2:
                sizes.append(4096)
                windows.append(2 + reserve)
                scratch_groups.append(encoder_policy.value)
    return sizes, windows, scratch_groups


def _sm100_family_tables() -> bool:
    """Whether this device takes the page-table forms validated on SM100 / SM103 / SM107: rows converted up to their
    column bound (past it both sides hold BAD_PAGE_INDEX) and, under attention TP, reuse for unchanged page storage."""
    return is_blackwell_datacenter() or get_sm_version() == 107


def _delta_tables(device: torch.device) -> bool:
    """Whether ``device`` takes the incremental page-table forms (SM103, SM107; off with the SM103 CSA2 switch)."""
    if sm103_support.is_sm103_device(device):
        return True
    return (
        torch.cuda.get_device_capability(device) == (10, 7)
        and not sm103_support.sm103_indexer_disabled()
    )


class CSA2CacheRole(Enum):
    SWA = "swa"
    GLOBAL = "global"
    INDEX = "index"
    COMPRESSOR_KV = "compressor_kv"
    COMPRESSOR_SCORE = "compressor_score"

    @property
    def role(self) -> DataRole:
        return DataRole(f"csa2_{self.value}")

    @property
    def index_mode(self) -> PageIndexMode:
        return (
            PageIndexMode.SHARED if self in (self.GLOBAL, self.INDEX) else PageIndexMode.PER_LAYER
        )


# Native paged index kernels (DeepGEMM/CuTe FP4 paged MQA logits) read 64-row pages of
# 68-byte records: 64 packed E2M1 bytes followed by four UE8M0 scale bytes.
INDEX_ROW_BYTES = INDEX_DATA_BYTES + INDEX_SCALE_BYTES
MAIN_ROW_BYTES = 288


class _CSA2LayerKind(Enum):
    """Stable virtual-layer identities, separate from the per-buffer roles."""

    SWA = 0
    GLOBAL = 1
    COMPRESSOR_STATE = 2


class CSA2CacheManager(KVCacheManagerV2):
    """Windowed SWA, owner-only GLOBAL main/index buffers, and ratio-two compressor state.

    The GLOBAL layer group carries two buffers with identical page indices: a
    288-byte main record and a 68-byte index record per compressed position.
    Sharing one page lifecycle keeps copy-on-write, eviction and transfer
    atomic at the allocator page level, while the separate index buffer is
    exactly the ``[pages, 64, 1, 68]`` layout the native paged index kernels
    read in place (as the DeepSeek-V4 indexer cache does), so decode never
    repacks index rows.

    Logical buffer identities include model layer, compression ratio and role.
    SWA belongs to the uncompressed family regardless of the layer's GLOBAL ratio.
    """

    # Full layers on the model stream share one prewarmed workspace per cache.
    throwaway_topk: ThrowawayPrefillTopK | None = None
    # The slower DEP2 rank may ship the tail of a fused prefill group to its peer (set by attach_fused_prefill).
    indexer_peer_offload = False
    _changed_uploader: HostUploader | None = None
    _single_request_generation = False
    _single_row_page_tables = False
    _row_replay: SingleRowReplay | None = None
    _lean_joins = False
    # The native page-check plan of the last (swa_specs, owners) objects of a lean join.
    _lean_join_plan: tuple | None = None

    # Page-table conversions since take_page_table_stats, and the full builds' host time (s).
    _num_page_table_reuses = 0
    _num_page_table_row_updates = 0
    _num_page_table_full_builds = 0
    _page_table_full_build_s = 0.0

    # A list while a deferring prepare runs: block-offset copies are recorded for it.
    _deferred_block_offsets: list | None = None
    # GPU tier quota of the pools, set while the base configuration is built.
    _gpu_tier_quota: int | None = None

    _draft_layer_specs: tuple[KVCacheLayerSpec, ...] = ()
    requires_embedded_dspark_kv_match = True
    describes_own_target_layers = True
    _supports_defer_decode_resize = True

    @classmethod
    def accepts_appended_draft_layers(cls) -> bool:
        return True

    def __init__(
        self,
        kv_cache_config,
        kv_cache_type,
        *,
        num_layers: int,
        tokens_per_block: int,
        mapping,
        pretrained_config=None,
        sparse_attention_config=None,
        layout: CSA2Layout | None = None,
        context_swa_layer_limit: int | None = None,
        indexer_logits_budget: int | None = None,
        bounded_replay_on_generation: bool = False,
        encoder_replay: bool | None = None,
        single_request_generation: bool = False,
        num_kv_heads: int = 1,
        head_dim: int = _HEAD_DIM,
        **kwargs,
    ):
        _validate_context_swa_layer_limit(context_swa_layer_limit, num_layers)
        # The model's load-time decision: a disaggregated generation server whose steps hold one request.
        self._single_request_generation = single_request_generation
        # Set only after the model has actually removed its decoder weights.
        # Keep logical model-layer IDs; only the physical SWA groups are pruned.
        self.context_swa_layer_limit = context_swa_layer_limit
        if indexer_logits_budget is None:
            indexer_logits_budget = get_indexer_mqa_logits_elem_budget()
        self.indexer_logits_budget = indexer_logits_budget
        self.bounded_replay_on_generation = bounded_replay_on_generation
        spec_config = kwargs.get("spec_config")
        if spec_config is not None:
            from tensorrt_llm._torch.speculative.utils import get_num_spec_layers

            if not spec_config.is_linear_tree or getattr(spec_config, "use_dynamic_tree", False):
                raise NotImplementedError(
                    "CSA2 supports contiguous-prefix chain verification, not token trees"
                )
            if get_num_spec_layers(spec_config):
                raise NotImplementedError(
                    "CSA2 virtual draft layers require an explicit model-layer mapping"
                )
        self.swa_cache_format = resolve_swa_cache_format(kv_cache_config.dtype)
        self.swa_row_bytes = row_bytes(head_dim, self.swa_cache_format)
        self._page_index_converters = {}
        self._swa_publication_token = None
        self._swa_publication = None
        # (request ids, caches, page-storage versions) the last batch conversion read.
        self._batch_caches = None
        self._csa2_linear_speculation = spec_config is not None
        self._csa2_request_epoch_counter = 0
        self._csa2_request_epochs = {}
        layer_mask = kwargs.get("layer_mask")
        if layer_mask is not None and not all(layer_mask):
            raise ValueError("CSA2 cache does not support disabled layers in layer_mask")
        if pretrained_config is None:
            model_config = kwargs.get("model_config")
            pretrained_config = getattr(model_config, "pretrained_config", None)
        if layout is None:
            if pretrained_config is None:
                raise ValueError("CSA2 requires pretrained_config or an explicit layout")
            layout = CSA2Layout.from_hf_config(pretrained_config)
        if len(layout.compress_ratios) < num_layers:
            raise ValueError("CSA2 layout must describe every active attention layer")
        if tokens_per_block not in (128, 256):
            raise ValueError("CSA2 cache requires tokens_per_block 128 or 256")
        if kv_cache_type != CacheType.SELFKONLY or num_kv_heads != 1 or head_dim != _HEAD_DIM:
            raise ValueError("CSA2 cache requires SELFKONLY with one 512-dimensional KV head")
        if mapping.pp_size != 1 or mapping.cp_size != 1:
            raise ValueError("CSA2 shared cache owners currently require PP=CP=1")
        if kv_cache_config.enable_kv_pool_rebalance:
            raise ValueError(
                "CSA2 binds its packed pool views and the fused decode's captured TMA "
                "descriptors to the pool sizes at construction, and a rebalance can grow the "
                "pools past them: set kv_cache_config.enable_kv_pool_rebalance=False."
            )
        self.layout = replace(
            layout,
            compress_ratios=layout.compress_ratios[:num_layers],
            kv_source_layer_ids=tuple(i for i in layout.kv_source_layer_ids if i < num_layers),
            index_source_layer_ids=tuple(
                i for i in layout.index_source_layer_ids if i < num_layers
            ),
            candidate_source_layer_id=(
                layout.candidate_source_layer_id
                if layout.candidate_source_layer_id is not None
                and layout.candidate_source_layer_id < num_layers
                else None
            ),
        )
        capture_window = _get_replay_capture_window(
            self.layout, num_layers, mapping, kv_cache_config, pretrained_config, spec_config
        )
        self._decoder_replay_window = bounded_replay_tokens(capture_window) if capture_window else 0
        # ``encoder_replay`` is the model's decision (``csa2_encoder_replay`` in its extra_attrs).
        self._encoder_replay_enabled = bool(self._decoder_replay_window) and (
            encoder_replay
            if encoder_replay is not None
            else encoder_replay_enabled(
                max_num_tokens=kwargs.get("max_num_tokens", 8192),
                replay_window=max(self.layout.window_size, self._decoder_replay_window),
            )
        )
        _validate_encoder_replay_window(
            self._encoder_replay_enabled and kv_cache_config.enable_block_reuse,
            self._decoder_replay_window,
            tokens_per_block,
        )
        self._encoder_reuse_policy = (
            ReusePolicy.OPTIONAL if self._encoder_replay_enabled else ReusePolicy.REQUIRED
        )
        draft_specs = tuple(kwargs.pop("layer_specs", None) or ())
        if any(
            spec.owner is not KVCacheLayerOwner.DRAFT or spec.global_layer_id < num_layers
            for spec in draft_specs
        ):
            raise ValueError("CSA2 layer_specs must describe appended draft-owned layers")
        self._draft_layer_specs = tuple(
            replace(
                spec,
                reuse_policy=(
                    ReusePolicy.PRIVATE if self._decoder_replay_window else ReusePolicy.REQUIRED
                ),
            )
            for spec in draft_specs
        )
        self._appended_draft_layer_specs = {}
        self._encoder_optional_groups: tuple[int, ...] = ()
        self._global_buffers: dict[tuple[int, int, CSA2CacheRole], torch.Tensor] = {}
        self._pool_views = {}
        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            mapping=mapping,
            **kwargs,
        )
        self.is_vswa = True
        if self.enable_block_reuse and self._decoder_replay_window:
            owner = max(self.layout.kv_source_layer_ids)
            self._encoder_roles = tuple(
                (layer, ratio, role)
                for layer, ratio, role in self._layer_roles
                if role not in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX)
                and (layer < owner or role != CSA2CacheRole.SWA)
            )
            self._encoder_optional_groups = tuple(
                sorted(
                    {
                        self.impl.get_layer_group_id(self._layer_roles[key])
                        for key in self._encoder_roles
                        if self._encoder_replay_enabled
                    }
                )
            )
            self._log_checkpoint_pools()

    def _log_checkpoint_pools(self):
        """Report physical quota once per group, without counting role views twice."""
        policies = {
            self.impl.get_layer_group_id(layer.layer_id): layer.reuse_policy
            for layer in self.impl.init_config.layers
        }
        for level, tier in enumerate(self.impl.cache_tier_list):
            grouping = self.impl.get_life_cycle_pool_group_indices(level)
            for group, stats in enumerate(self.impl.get_storage_statistics(level)):
                members = [lc for lc, pg in enumerate(grouping) if pg == group]
                optional_pages = sum(policies[lc] == ReusePolicy.OPTIONAL for lc in members)
                names = sorted({ReusePolicy(policies[lc]).name for lc in members})
                slot_bytes = sum(
                    stats.slot_sizes
                    if hasattr(stats, "slot_sizes")
                    else getattr(stats, "slot_size")
                )
                logger.info(
                    f"DeepSeek-V4.1 KV pool: tier={tier}, group={group}, policy={names}, "
                    f"slots={stats.total}, slot_bytes={slot_bytes}, bytes={stats.total * slot_bytes}, "
                    f"checkpoint_capacity_upper_bound={stats.total // optional_pages if optional_pages else 0}"
                )

    def _derive_reuse_salt(self, cache_salt: str | None) -> str | None:
        if self._encoder_replay_enabled:
            # Preserve None vs empty-string and compose with the user namespace.
            cache_salt = "deepseek-v41-csa2-encoder:approximate:" + repr(cache_salt)
        return super()._derive_reuse_salt(cache_salt)

    def _context_reuse_tokens(self, req, reuse_limit: int | None = None):
        from .....pyexecutor.ced_replay import requires_full_decoder_prefill

        remote_tail_start = getattr(req, "py_csa2_remote_tail_start", None)
        if remote_tail_start is not None:
            # The destination may reuse the whole transferred prefix. The
            # source must execute its final prefix token to finish context and
            # materialize any Encoder recovery before handing off at S.
            limit = remote_tail_start
            if getattr(req, "py_csa2_remote_tail_mode", None) == "source":
                limit = max(0, limit - 1)
            reuse_limit = limit if reuse_limit is None else min(reuse_limit, limit)
        if req.is_disagg_generation_init_state:
            # The context worker supplies missing working pages, including the
            # private Decoder window. No local prefill/HC replay is needed.
            return super()._context_reuse_tokens(req, reuse_limit)
        if self._decoder_replay_window and requires_full_decoder_prefill(req):
            # Decoder pages are private in this lifecycle. Full-row consumers
            # must run from the beginning instead of resuming only Encoder KV.
            reuse_limit = 0
        if self._decoder_replay_window and not self._encoder_replay_enabled:
            # Required Encoder state resumes without historical recomputation.
            # Leave enough new rows to initialize the private Decoder: there is
            # deliberately no cross-request HC tail snapshot.
            limit = max(0, req.prompt_len - self._decoder_replay_window)
            reuse_limit = limit if reuse_limit is None else min(limit, reuse_limit)
        return super()._context_reuse_tokens(req, reuse_limit)

    def _resume_context_cache(self, req: LlmRequest, cache) -> bool:
        """Select Encoder reuse before the normal context-cache activation."""
        from .....pyexecutor.ced_replay import (
            EncoderCheckpoint,
            EncoderReplay,
            encoder_replay_tokens,
        )

        if self._encoder_replay_enabled and req.is_disagg_generation_init_state:
            groups = [
                group
                for group in self._encoder_optional_groups
                if cache.reuse_status[group].complete
                and cache.reuse_status[group].endpoint == cache.num_committed_tokens
            ]
            resumed = self._resume_and_restore(req.py_request_id, cache, groups)
            if resumed:
                # A received page can contain rows before the sender's cold-replay start.
                # Stop before transfer so even close() cannot publish those rows.
                cache.stop_committing()
            return resumed

        if (
            not self._decoder_replay_window
            or req.is_dummy
            or not req.is_first_context_chunk
            or req.py_ced_replay is not None
            or cache.num_committed_tokens == 0
        ):
            return super()._resume_context_cache(req, cache)

        if req.is_disagg_generation_init_state:
            # Restore each available group independently. The transfer adapter
            # uses the post-resume reuse status to request all missing groups;
            # never issue an EncoderReplay plan on a receive-only request.
            groups = [
                group
                for group in self._encoder_optional_groups
                if cache.reuse_status[group].complete
                and cache.reuse_status[group].endpoint == cache.num_committed_tokens
            ]
            return self._resume_and_restore(req.py_request_id, cache, groups)

        if getattr(req, "py_csa2_remote_tail_mode", None) == "destination":
            # Transfer supplies the Encoder lookback; local reuse status does
            # not describe the working pages received from the context worker.
            return super()._resume_context_cache(req, cache)

        reused = cache.num_committed_tokens
        available = False
        restore = True
        replay_start = None
        endpoints = None
        if self._encoder_replay_enabled:
            status = cache.reuse_status
            available = any(
                first <= reused < end
                for group in self._encoder_optional_groups
                for first, end in status[group].endpoint_ranges
            )
            # Selection is model policy. Native creation bounds candidates by R;
            # all Encoder groups must resume at the same endpoint, with enough
            # recomputed HC rows for the final Decoder window.
            lower = max(1, reused - self._decoder_replay_window)
            upper = min(reused, max(0, req.prompt_len - self._decoder_replay_window))
            if (
                upper == reused
                and reused % 2
                and any(role is CSA2CacheRole.COMPRESSOR_KV for _, _, role in self._encoder_roles)
            ):
                # Restoring at an odd P reads row P - 1's compressor state, which a replaying
                # writer leaves unwritten: replay that row instead.
                upper -= 1
            ranges = [status[group].endpoint_ranges for group in self._encoder_optional_groups]
            cursors = [len(group_ranges) - 1 for group_ranges in ranges]
            candidate = upper
            while ranges and candidate >= lower:
                next_candidate = candidate
                for index, group_ranges in enumerate(ranges):
                    while cursors[index] >= 0 and group_ranges[cursors[index]][0] > candidate:
                        cursors[index] -= 1
                    if cursors[index] < 0:
                        next_candidate = 0
                        break
                    next_candidate = min(next_candidate, group_ranges[cursors[index]][1] - 1)
                if next_candidate == candidate:
                    replay_start = candidate
                    break
                candidate = next_candidate
            restore = replay_start == reused
            endpoints = (
                {group: replay_start for group in self._encoder_optional_groups}
                if replay_start is not None
                else {}
            )
        resumed = self._resume_and_restore(
            req.py_request_id, cache, optional_reuse_endpoints=endpoints
        )
        if not resumed:
            return False

        # Publish only after activation succeeds. Retries and later chunks resume
        # the same working pages without repeating initial OPTIONAL selection.
        if replay_start is not None and replay_start < reused:
            req.py_ced_replay = EncoderReplay(
                req.py_request_id,
                id(cache),
                reused,
                replay_start,
                swa_read_floor=max(0, replay_start + 1 - self.layout.window_size),
            )
        elif restore:
            req.py_ced_replay = EncoderCheckpoint(req.py_request_id, id(cache), reused)
        else:
            # The fresh Encoder page of P's block is published, so write it from its first row.
            start = min(
                reused - self._decoder_replay_window, reused - reused % self.tokens_per_block
            )
            req.py_ced_replay = EncoderReplay(req.py_request_id, id(cache), reused, max(0, start))
        if replay_start is not None and replay_start < reused:
            logger.debug(
                f"DeepSeek-V4.1 encoder checkpoint restored: S={replay_start}, "
                f"P={reused}; encoder replay rows={encoder_replay_tokens(req)}"
            )
        elif restore:
            label = (
                "encoder snapshot"
                if self._encoder_replay_enabled
                else "required Encoder checkpoint"
            )
            logger.debug(
                f"DeepSeek-V4.1 {label} restored: P={reused}, "
                f"suffix={req.prompt_len - reused}; encoder replay rows=0"
            )
        elif available and req.prompt_len - reused < self._decoder_replay_window:
            logger.debug(
                f"DeepSeek-V4.1 encoder snapshot bypassed: P={reused}, "
                f"suffix={req.prompt_len - reused}; encoder replay rows={encoder_replay_tokens(req)}"
            )
        return True

    def context_replay_tokens(self, req: LlmRequest) -> int | None:
        from .....pyexecutor.ced_replay import EncoderCheckpoint, EncoderReplay

        plan = req.py_ced_replay
        if isinstance(plan, EncoderCheckpoint):
            return 0
        return plan.num_tokens if isinstance(plan, EncoderReplay) else None

    def try_commit_blocks(self, request: LlmRequest) -> None:
        if self._encoder_replay_enabled and request.is_generation_only_request:
            return
        super().try_commit_blocks(request)

    def _can_commit_generation_blocks(self, request: LlmRequest) -> bool:
        return not (
            self._encoder_replay_enabled and request.is_generation_only_request
        ) and super()._can_commit_generation_blocks(request)

    def _swa_retention(self, layer: int) -> int:
        window = _swa_cache_window(
            self.layout.window_size,
            self._decoder_replay_window,
            is_decoder=bool(self.layout.kv_source_layer_ids)
            and layer >= max(self.layout.kv_source_layer_ids),
            encoder_replay=self._encoder_replay_enabled,
            remote_tail=getattr(self, "bounded_replay_on_generation", False),
        )
        return self._window(window)

    def _create_kv_cache(self, request_id, lora_task_id, input_tokens, **kwargs):
        kwargs["optional_reuse_max_backtrack"] = (
            self._decoder_replay_window if self._encoder_replay_enabled else 0
        )
        cache = super()._create_kv_cache(request_id, lora_task_id, input_tokens, **kwargs)
        if cache is not None:
            self._csa2_request_epoch_counter += 1
            self._csa2_request_epochs[request_id] = self._csa2_request_epoch_counter
        return cache

    def request_epoch(self, request_id: int) -> int:
        """Distinguish a recycled request ID from its previous cache lifetime."""
        return self._csa2_request_epochs[request_id]

    def request_epochs(self, request_ids) -> tuple[int, ...]:
        """``request_epoch`` of each of ``request_ids``."""
        return tuple(map(self._csa2_request_epochs.__getitem__, request_ids))

    def free_resources(self, request, pin_on_release=False):
        request.py_ced_replay = None
        super().free_resources(request, pin_on_release=pin_on_release)
        self._csa2_request_epochs.pop(request.py_request_id, None)

    def validate_verification(self, lengths: list[int], num_contexts: int, enabled: bool) -> None:
        if not enabled:
            return
        if not self._csa2_linear_speculation:
            raise ValueError("CSA2 verification requires configured chain rewind capacity")
        if max(lengths[num_contexts:], default=0) > self.max_draft_len + 1:
            raise ValueError("CSA2 verification exceeds its reserved rewind window")

    def update_resources(self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None):
        # The generic relocation kernel assumes a uniform uncompressed KV pool.
        # Linear acceptance counts need only V2 resize/history updates, whereas
        # explicit token relocation would also require recomputing compressed pairs.
        for request in scheduled_batch.generation_requests:
            if request.py_num_accepted_draft_tokens_indices:
                raise NotImplementedError(
                    "CSA2 accepted-prefix updates do not support token relocation indices"
                )
        return super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)

    def get_swa_replay_ranges(
        self,
        cached_prefix_lengths: list[int],
        suffix_lengths: list[int] | None = None,
        *,
        decoder: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        """Return required writable query intervals for bounded reconstruction.

        The GLOBAL prefix must already be restored by the caller. Native V2
        matching is unchanged. SWA retention includes the first replay row at
        C-R; the caller prepares every row in the returned range for writes.
        """
        suffix_lengths = (
            [0] * len(cached_prefix_lengths) if suffix_lengths is None else suffix_lengths
        )
        if len(suffix_lengths) != len(cached_prefix_lengths):
            raise ValueError("CSA2 replay prefixes and suffixes must have matching request counts")
        window = self.layout.window_size
        if decoder or self._encoder_replay_enabled:
            window = max(window, self._decoder_replay_window)
        result = []
        for prefix, suffix in zip(cached_prefix_lengths, suffix_lengths):
            if prefix < 0 or suffix < 0 or prefix + suffix > self.max_seq_len:
                raise ValueError("CSA2 replay range exceeds its admitted context")
            if decoder and suffix:
                raise ValueError("Decoder SWA replay requires the complete prompt GLOBAL cache")
            result.append((max(0, prefix - window), prefix + suffix))
        return tuple(result)

    def has_swa_cache(self, layer_idx: int) -> bool:
        """Whether a logical model layer owns a physical SWA allocation."""
        limit = getattr(self, "context_swa_layer_limit", None)
        return limit is None or layer_idx < limit

    def _cache_role_key(
        self, layer_idx: int, role: CSA2CacheRole
    ) -> tuple[int, int, CSA2CacheRole]:
        """Return the model layer, buffer compression family and role."""
        ratio = 1 if role == CSA2CacheRole.SWA else self.layout.compress_ratios[layer_idx]
        return layer_idx, ratio, role

    def _cache_layer_id(self, layer_idx: int, role: CSA2CacheRole) -> LayerId:
        if role == CSA2CacheRole.SWA and not self.has_swa_cache(layer_idx):
            raise ValueError(f"Context decoder layer {layer_idx} has no SWA cache")
        return self._layer_roles[self._cache_role_key(layer_idx, role)]

    def _window(self, base: int) -> int:
        return base + self.max_draft_len + self.reuse_match_backoff

    def _runtime_cache_size_layer_components(self) -> tuple[list[int], list[int | None], list[int]]:
        sizes, windows, groups = _cache_size_layer_components(
            self.layout,
            self.pp_layers,
            self._decoder_replay_window,
            self._encoder_replay_enabled,
            self.max_draft_len + self.reuse_match_backoff,
            getattr(self, "context_swa_layer_limit", None),
            remote_tail=getattr(self, "bounded_replay_on_generation", False),
            swa_cache_format=self.swa_cache_format,
        )
        specs = getattr(self, "_draft_layer_specs", ())
        sizes.extend(spec.bytes_per_token() for spec in specs)
        windows.extend(
            _draft_retention_window(
                spec.sliding_window_size,
                self.layout.window_size,
                self._decoder_replay_window,
                self.max_draft_len + self.reuse_match_backoff,
            )
            for spec in specs
        )
        groups.extend(spec.reuse_policy.value for spec in specs)
        return sizes, windows, groups

    @property
    def draft_layer_ids(self) -> tuple[int, ...]:
        return tuple(spec.global_layer_id for spec in self._draft_layer_specs)

    def get_disagg_global_layer_ids(self, layer_group_id: int) -> list[int]:
        """Stable virtual IDs for target cache roles and appended draft layers."""
        names, kinds = virtual_layers(self._layer_attn_to_layer_id)
        return [
            model_layer * kinds + kind
            for model_layer, kind in (
                names[int(layer)] for layer in self.impl.layer_grouping[layer_group_id]
            )
        ]

    def _get_runtime_cache_size_layer_components(self):
        sizes, windows, _ = self._runtime_cache_size_layer_components()
        return sizes, windows

    def _get_runtime_cache_size_scratch_group_keys(self) -> list[int]:
        return self._runtime_cache_size_layer_components()[2]

    def _build_base_config(self, kv_cache_config, *, tokens_per_block, cache_tiers):
        self._gpu_tier_quota = next(
            (tier.quota for tier in cache_tiers if isinstance(tier, GpuCacheTierConfig)), None
        )
        return super()._build_base_config(
            kv_cache_config, tokens_per_block=tokens_per_block, cache_tiers=cache_tiers
        )

    def _get_typical_seq_len(self, kv_cache_config):
        typical = kv_cache_config.avg_seq_len or self.max_seq_len
        # Split the quota the pools receive (max_tokens-capped and synced across ranks), not the
        # rank-local budget it was derived from.
        quota = kv_cache_config.max_gpu_total_bytes and self._gpu_tier_quota
        if not quota:
            return typical
        layer_sizes, windows, scratch_keys = self._runtime_cache_size_layer_components()
        _, per_token, per_request = _estimate_cache_size_components(
            layer_sizes,
            windows,
            self.tokens_per_block,
            scratch=self.enable_swa_scratch_reuse,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            scratch_group_keys=scratch_keys,
        )
        if not per_token:  # No GLOBAL pool: nothing scales with the length.
            return typical
        # SWA and compressor state cost a fixed amount per request, GLOBAL a length-proportional one. A split
        # for a full batch of `typical`-length requests that the quota cannot hold caps admission at the
        # window-bounded pools while shorter requests leave GLOBAL idle; split for the length at which a full
        # batch fits instead.
        resumable = quota * kv_cache_config.max_util_for_resume
        fitting = (resumable / self._get_generation_request_capacity() - per_request) / per_token
        return int(min(typical, max(fitting, self.tokens_per_block)))

    def get_layer_bytes_per_token(self, local_layer_idx, data_role):
        if local_layer_idx in self._appended_draft_layer_specs:
            return super().get_layer_bytes_per_token(local_layer_idx, data_role)
        # Replaced by the packed declarative layer configuration below.
        return 1

    @classmethod
    def _get_per_request_layer_tokens(
        cls,
        model_config: ModelConfig,
        mapping: Mapping,
        num_layers: int | None = None,
        *,
        tokens_per_block: int,
        kv_cache_config: KvCacheConfig | None = None,
        max_seq_len: int | None = None,
        spec_config: SpeculativeConfig | None = None,
        is_draft: bool = False,
        layer_specs: Sequence[KVCacheLayerSpec] | None = None,
        shared_draft_block_width: int | None = None,
    ) -> tuple[list[tuple[int, int, int]], int] | None:
        """Size one request's retained packed target and appended draft layers."""
        if not max_seq_len or max_seq_len < 0:
            return None
        sizes, windows, _ = cls._cache_sizing_components(
            model_config,
            mapping,
            tokens_per_block=tokens_per_block,
            spec_config=spec_config,
            kv_cache_config=kv_cache_config,
            num_layers=num_layers,
            layer_specs=layer_specs,
        )
        _, headroom = _get_generation_kv_capacity(spec_config, is_draft=is_draft)
        full_tokens = math.ceil((max_seq_len + headroom) / tokens_per_block) * tokens_per_block
        entries = []
        for size, window in zip(sizes, windows):
            if window is None or not 0 < window < max_seq_len:
                entries.append((size, full_tokens, 0))
                continue
            blocks = math.ceil((window + headroom - 2) / tokens_per_block) + 1
            retained = min(full_tokens, blocks * tokens_per_block)
            entries.append((size, retained, retained))
        return entries, full_tokens

    def _build_cache_config(self, config):
        layers = []
        self._layer_roles: dict[tuple[int, int, CSA2CacheRole], LayerId] = {}
        self._physical_roles: dict[tuple[LayerId, DataRole], tuple[int, int, CSA2CacheRole]] = {}
        # Reuse the V2 extractor's virtual-layer contract. Physical layer IDs
        # include GLOBAL and compressor groups and cannot index pp_layers.
        # Only canonical owners enter this map; consumer aliases below must
        # not change the identity peers use for a shared GLOBAL allocation.
        self._layer_attn_to_layer_id = {}

        def add(
            model_layer: int,
            ratio: int,
            roles: list[CSA2CacheRole],
            sizes: list[int],
            window: int | None,
        ) -> None:
            layer_id = LayerId(len(layers))
            if roles[0] == CSA2CacheRole.SWA:
                kind = _CSA2LayerKind.SWA
            elif roles[0] == CSA2CacheRole.GLOBAL:
                kind = _CSA2LayerKind.GLOBAL
            else:
                kind = _CSA2LayerKind.COMPRESSOR_STATE
            self._layer_attn_to_layer_id[model_layer, kind] = layer_id
            for role in roles:
                self._layer_roles[model_layer, ratio, role] = layer_id
                self._physical_roles[layer_id, role.role] = (model_layer, ratio, role)
            private_config = {}
            if self._decoder_replay_window and window is not None:
                decoder_swa = roles[0] == CSA2CacheRole.SWA and model_layer >= max(
                    self.layout.kv_source_layer_ids
                )
                private_config["reuse_policy"] = (
                    ReusePolicy.PRIVATE if decoder_swa else self._encoder_reuse_policy
                )
            layers.append(
                AttentionLayerConfig(
                    layer_id=layer_id,
                    buffers=[
                        BufferConfig(role=role.role, size=size * self.tokens_per_block)
                        for role, size in zip(roles, sizes)
                    ],
                    sliding_window_size=window,
                    num_sink_tokens=None,
                    **private_config,
                )
            )

        for layer in self.pp_layers:
            if self.has_swa_cache(layer):
                add(
                    layer,
                    1,
                    [CSA2CacheRole.SWA],
                    [self.swa_row_bytes],
                    self._swa_retention(layer),
                )
            if layer in self.layout.kv_source_layer_ids:
                ratio = self.layout.compress_ratios[layer]
                # One page group, two buffers: main rows for attention and
                # native-layout index rows for the paged indexer kernels.
                add(
                    layer,
                    ratio,
                    [CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX],
                    [MAIN_ROW_BYTES // ratio, INDEX_ROW_BYTES // ratio],
                    None,
                )
                if ratio == 2:
                    add(
                        layer,
                        ratio,
                        [CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE],
                        [2048, 2048],
                        self._window(2),
                    )
        for layer in self.pp_layers:
            owner = self.layout.layer(layer).kv_source
            if owner is not None:
                ratio = self.layout.compress_ratios[layer]
                for role in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX):
                    self._layer_roles[layer, ratio, role] = self._layer_roles[owner, ratio, role]
        scratch = config.swa_scratch_reuse
        if scratch is not None:
            # Linear verification may reject every draft token. Context
            # lookahead (num_extra_kv_tokens) can be one smaller than this.
            scratch = copy(scratch)
            scratch.max_rewind_len = max(scratch.max_rewind_len, self.max_draft_len)
        config = copy(config)
        config.layers = layers
        # The native optional property's setter rejects None. The copied
        # configuration already preserves its disabled/default state.
        if scratch is not None:
            config.swa_scratch_reuse = scratch
        for spec in self._draft_layer_specs:
            local_id = len(config.layers)
            if spec.global_layer_id in self.layer_offsets:
                raise ValueError(f"Duplicate draft layer {spec.global_layer_id}")
            self._appended_draft_layer_specs[local_id] = spec
            self.layer_offsets[spec.global_layer_id] = local_id
            self._layer_attn_to_layer_id[spec.global_layer_id, _CSA2LayerKind.SWA] = LayerId(
                local_id
            )
            for values, value in (
                (self.num_kv_heads_per_layer, spec.num_kv_heads),
                (self.head_dim_per_layer, spec.head_dim),
                (
                    self.max_attention_window_vec,
                    _draft_retention_window(
                        spec.sliding_window_size,
                        self.layout.window_size,
                        self._decoder_replay_window,
                        self.max_draft_len + self.reuse_match_backoff,
                    ),
                ),
            ):
                values.extend([value] * (local_id + 1 - len(values)))
                values[local_id] = value
            config.layers = [
                *config.layers,
                self._explicit_layer_config(local_id, spec, self.tokens_per_block),
            ]
        return config

    def get_buffers(
        self, layer_idx: int, role: CSA2CacheRole = CSA2CacheRole.SWA, *, kv_layout: str = "HND"
    ):
        if any(
            spec.global_layer_id == layer_idx for spec in getattr(self, "_draft_layer_specs", ())
        ):
            return super().get_buffers(layer_idx, kv_layout)
        layer_id = self._cache_layer_id(layer_idx, role)
        addr = self.impl.get_mem_pool_base_address(layer_id, role.role, role.index_mode)
        upper = self.impl.get_page_index_upper_bound(layer_id, role.role)
        converter = self._get_page_index_converter(layer_id, role.role)
        if role.index_mode == PageIndexMode.PER_LAYER and converter.layer_offset is not None:
            upper += converter.layer_offset * converter.expansion
        if role in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX):
            rows, width, dtype = (
                self.tokens_per_block // self.layout.compress_ratios[layer_idx],
                MAIN_ROW_BYTES if role == CSA2CacheRole.GLOBAL else INDEX_ROW_BYTES,
                DataType.UINT8,
            )
        elif role == CSA2CacheRole.SWA:
            rows, width, dtype = self.tokens_per_block, self.swa_row_bytes, DataType.UINT8
        else:
            rows, width, dtype = self.tokens_per_block, 512, DataType.FLOAT
        # Wrapping a pool costs a tensor construction, so equal views are reused.
        # A view made in inference mode is an inference tensor, which cannot be
        # updated in place outside it.
        key = (addr, dtype, upper, rows, width, torch.is_inference_mode_enabled())
        if key not in self._pool_views:
            self._pool_views[key] = convert_to_torch_tensor(
                TensorWrapper(addr, dtype, (upper, rows, width))
            )
        return self._pool_views[key]

    def has_private_swa_suffix(self, first_layer: int) -> bool:
        """Whether every SWA layer from this boundary uses PRIVATE storage."""
        known = self.__dict__.setdefault("_private_swa_suffix", {})
        if first_layer not in known:
            layers = [
                layer
                for layer in self.pp_layers
                if layer >= first_layer and self.has_swa_cache(layer)
            ]
            # Each init_config access copies the whole configuration.
            config_layers = self.impl.init_config.layers
            known[first_layer] = bool(layers) and all(
                config_layers[self._cache_layer_id(layer, CSA2CacheRole.SWA)].reuse_policy
                == ReusePolicy.PRIVATE
                for layer in layers
            )
        return known[first_layer]

    def get_swa_buffer(self, layer_idx: int) -> torch.Tensor:
        return self.get_buffers(layer_idx, CSA2CacheRole.SWA).view(-1, self.swa_row_bytes)

    def get_main_buffer(self, layer_idx: int) -> torch.Tensor:
        """Contiguous ``[rows, 288]`` main records of the layer's KV source."""
        owner = self.layout.layer(layer_idx).kv_source
        if owner is None:
            raise ValueError("SWA-only layers have no global cache")
        key = self._cache_role_key(owner, CSA2CacheRole.GLOBAL)
        if key not in self._global_buffers:
            self._global_buffers[key] = self.get_buffers(owner, CSA2CacheRole.GLOBAL).view(
                -1, MAIN_ROW_BYTES
            )
        return self._global_buffers[key]

    def get_index_pages(self, layer_idx: int) -> torch.Tensor:
        """Index records as native ``[pages, 64, 1, 68]`` page-footer pages.

        Each 64-row page stores 64x64 packed data bytes followed by 64x4 scale
        bytes, the layout the paged FP4 MQA-logits kernels read in place. A
        GLOBAL page holds ``tokens_per_block // ratio`` consecutive rows, so it
        is ``index_pages_per_global_page`` consecutive native pages.
        """
        owner = self.layout.layer(layer_idx).kv_source
        if owner is None:
            raise ValueError("SWA-only layers have no global cache")
        key = self._cache_role_key(owner, CSA2CacheRole.INDEX)
        if key not in self._global_buffers:
            pool = self.get_buffers(owner, CSA2CacheRole.INDEX)
            self._global_buffers[key] = pool.view(-1, INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES)
        return self._global_buffers[key]

    def index_pages_per_global_page(self, layer_idx: int) -> int:
        owner = self.layout.layer(layer_idx).kv_source
        if owner is None:
            raise ValueError("SWA-only layers have no global cache")
        rows = self.tokens_per_block // self.layout.compress_ratios[owner]
        if rows % INDEX_PAGE_ROWS:
            raise ValueError("CSA2 GLOBAL pages must hold whole native index pages")
        return rows // INDEX_PAGE_ROWS

    def attach_fused_prefill(
        self, runner: ThrowawayPrefillTopK | None, context_server: bool
    ) -> None:
        """Attach the prewarmed fused prefill runner (None: packed Top-K). An SM103 two-rank attention-DP context
        server also arms the prefill indexer peer offload with it."""
        self.throwaway_topk = runner
        self.indexer_peer_offload = (
            runner is not None
            and context_server
            and self.mapping.enable_attention_dp
            and self.mapping.tp_size == 2
            and get_sm_version() == 103
        )
        if self.indexer_peer_offload:
            logger.info("CSA2 DEP2 prefill indexer peer offload on")

    def write_swa(self, layer_idx, slots, values, transform=None) -> None:
        store_rows(self.get_swa_buffer(layer_idx), slots, values, self.swa_cache_format, transform)

    def write_global(
        self, layer_idx, slots, main, index, main_transform=None, index_transform=None
    ) -> None:
        if self.layout.layer(layer_idx).kv_source != layer_idx:
            raise ValueError("Only the configured KV source may publish global rows")
        store_rows(self.get_main_buffer(layer_idx), slots, main, "main", main_transform)
        store_index_rows(self.get_index_pages(layer_idx), slots, index, index_transform)

    def write_layer_rows(
        self,
        layer_idx,
        slots,
        values,
        transform=None,
        *,
        global_rows=None,
        index_q=None,
        release_after_wait=False,
    ):
        """One launch for a layer's SWA rows, its global rows and its packed index queries.

        ``global_rows`` is ``(owner, slots, main, index, main_transform,
        index_transform)`` for a Full layer; ``index_q`` returns ``(data, scales)``.
        ``release_after_wait``: dependents are released after this launch's dependency wait, so
        they may read these rows only after their own.
        """
        main = index = None
        if global_rows is not None:
            owner, global_slots, main_values, index_values, main_transform, index_transform = (
                global_rows
            )
            if self.layout.layer(owner).kv_source != owner:
                raise ValueError("Only the configured KV source may publish global rows")
            main = (self.get_main_buffer(owner), global_slots, main_values, main_transform)
            index = (self.get_index_pages(owner), global_slots, index_values, index_transform)
        return store_layer_rows(
            self.get_swa_buffer(layer_idx),
            slots,
            values,
            transform,
            swa_cache_format=self.swa_cache_format,
            main=main,
            index=index,
            index_q=index_q,
            release_after_wait=release_after_wait,
        )

    def _get_page_index_converter(self, layer_id, role):
        # V2 converters are constant for a manager's initialized storage
        # geometry. Base page indices and scratch descriptors remain per-call.
        key = (layer_id, role)
        if key not in self._page_index_converters:
            self._page_index_converters[key] = self.impl.get_page_index_converter(layer_id, role)
        return self._page_index_converters[key]

    @property
    def swa_publication_token(self):
        """The token of the open publication scope, or None."""
        return self._swa_publication_token

    @property
    def lean_joins(self) -> bool:
        """Whether a request joining this one-request SM103 generation server takes the lean host prepare."""
        return self._lean_joins

    @property
    def single_row_page_tables(self) -> bool:
        """Whether this one-request SM103 generation server converts its one live row over a scalar bound."""
        return self._single_row_page_tables

    @property
    def row_replay(self) -> SingleRowReplay | None:
        """The replay of the one-row conversion from pinned staging, or None."""
        return self._row_replay

    @property
    def batch_page_pool_count(self) -> int:
        """The pools whose base rows a page-table conversion reads."""
        return self._batch_page_pool_count

    @property
    def batch_swa_out(self) -> torch.Tensor | None:
        """The SWA destination of the last conversion whose inputs a later call can reuse, or None."""
        inputs = self._batch_conversion_inputs
        return None if inputs is None else inputs[4]

    def open_swa_publication(self):
        """Open a publication scope in place of the current one and return its token."""
        token = object()
        self._swa_publication = None
        self._swa_publication_token = token
        return token

    @contextmanager
    def _swa_publication_scope(self):
        token = self.open_swa_publication()
        try:
            yield token
        finally:
            # A nested prepare cannot resurrect an older publication either.
            self._swa_publication = None
            self._swa_publication_token = None

    def _get_swa_publication(self, token, destination, request_ids, num_contexts, page_count):
        publication = self._swa_publication
        if token is None or token is not self._swa_publication_token or publication is None:
            return None
        target, ids, contexts, width, device_layout = publication
        if (
            target is not destination
            or ids != tuple(request_ids)
            or contexts != num_contexts
            or page_count > width
            or device_layout != (target.data_ptr(), target.shape, target.stride())
        ):
            return None
        return target[:, : len(ids), 0, :page_count]

    def get_cache_indices(self, request_id: int, layer_idx: int, role: CSA2CacheRole):
        layer_id = self._cache_layer_id(layer_idx, role)
        pool_id = self.layer_to_pool_mapping_dict[layer_id]
        cache = self.kv_cache_map[request_id]
        converter = self._get_page_index_converter(layer_id, role.role)
        scratch_range, scratch_slots = get_scratch_entry(cache, pool_id) or (None, ())
        return converter(
            cache.get_base_page_indices(pool_id).tolist(),
            role.index_mode,
            scratch_range,
            scratch_slots,
        )

    def _fast_copy_index(
        self, request_ids: Sequence[int], caches: list
    ) -> tuple[np.ndarray, list[int]]:
        """A live single-beam cache keeps its mapper row until release."""
        previous = self._batch_conversion_inputs
        lookup = self.index_mapper.get_index
        count = len(caches)
        if previous is None:
            return np.fromiter(map(lookup, request_ids), dtype=np.int32, count=count), []
        old_rows, old_caches = previous[:2]
        rows = np.empty(count, dtype=np.int32)
        common = min(count, len(old_caches))
        rows[:common] = old_rows[:common]
        replaced = [i for i in range(common) if caches[i] is not old_caches[i]]
        for i in itertools.chain(replaced, range(common, count)):
            rows[i] = lookup(request_ids[i])
        return rows, replaced

    def _replaced_single_row(self, request_ids, swa_out, page_versions):
        """``(rows, caches, page versions, changed rows)`` of a one-row generation batch whose cache
        replaced the one of the previous conversion into the same ``swa_out`` view, as the general
        path derives them, or None."""
        previous = self._batch_conversion_inputs
        if (
            swa_out is None
            or previous is None
            or not self._single_row_page_tables
            or previous[3] is not None
            or len(previous[1]) != 1
        ):
            return None
        cache = self.kv_cache_map[request_ids[0]]
        if cache is previous[1][0] or (self.enable_swa_scratch_reuse and cache.has_scratch_slots):
            return None
        destination = previous[4]
        if (
            destination is None
            or destination.shape[1] != 1
            or swa_out.data_ptr() != destination.data_ptr()
            or swa_out.stride() != destination.stride()
            or swa_out.shape != destination.shape
        ):
            return None
        rows = np.empty(1, dtype=np.int32)
        rows[0] = self.index_mapper.get_index(request_ids[0])
        if page_versions is None:
            page_versions = [cache.page_storage_version]
        return rows, [cache], page_versions, np.zeros(1, dtype=np.intp)

    def compute_batch_page_tables(
        self,
        request_ids,
        num_contexts,
        swa_out=None,
        page_versions=None,
        swa_live=None,
        join_tail: JoinTail | None = None,
    ) -> np.ndarray | None:
        """Convert every per-layer page table of the batch with one kernel.

        Like DeepSeek-V4's sliding block tables, one kernel writes int32
        ``[tables, requests, blocks]`` on the device, including the SWA scratch
        mappings, from a device snapshot of the host base rows of every pool.
        ``batch_page_table`` and ``batch_pages_allocated`` read the result. With
        ``swa_out`` (int32 ``[SWA tables, requests, width]``, unit column stride),
        the converter writes the leading SWA tables there. ``batch_page_table``
        can read them only when the destination aliases the manager's SWA prefix.
        A generation-only batch with unchanged conversion inputs and
        ``swa_out`` keeps the previous tables (returns None), and one whose inputs changed
        for a few rows only converts those rows. Each row converts only the columns that
        may hold a page before or after the call, the rest stays BAD_PAGE_INDEX, and the
        call returns int64 ``[requests]``: the columns of each ``swa_out`` row that may hold
        a page. ``swa_live`` (int64 ``[requests]``) is that bound before the call.
        When the bound is unknown, the destination is cleared on device first.
        ``page_versions`` are the requests' page-storage versions when the caller has
        already read them. The row replay of a one-row conversion may also do ``join_tail``.
        """
        count = len(request_ids)
        self._batch_caches = None
        self._batch_page_tables = self._device_batch_page_tables[:, :count]
        self._batch_scratch = None
        stream = self._wait_for_page_table_conversion()
        # Direct callers can supply a view without claiming the destination first.
        if swa_out is not None and self._block_offsets_live.invalidate_overlaps((swa_out,)):
            self._swa_publication = None
            swa_live = None
        reset_swa = swa_out is not None and swa_live is None
        if reset_swa:
            # A new or overlapping view may hold another batch's pages. Clearing
            # it on device keeps the base-row snapshot bounded by the live columns.
            swa_out.fill_(BAD_PAGE_INDEX)
            swa_live = np.zeros(count, dtype=np.int64)
            self._batch_conversion_inputs = None
        replaced_row = (
            self._replaced_single_row(request_ids, swa_out, page_versions)
            if self._lean_joins and count == 1 and not num_contexts and not reset_swa
            else None
        )
        if (
            replaced_row is None
            and self._unchanged_page_exit
            and count
            and not num_contexts
            and swa_out is not None
            and self._unchanged_page_storage(request_ids, swa_out, page_versions)
        ):
            self._num_page_table_reuses += 1
            return None
        self._batch_rows = np.empty(0, dtype=np.int32)
        if not count:
            self._batch_conversion_inputs = None
            if swa_out is not None:
                # copy_batch_block_offsets can still clear a destination with no live rows.
                self._record_page_table_use(stream)
            return np.zeros(0, dtype=np.int64)
        if replaced_row is not None:
            self._batch_rows, caches, page_versions, changed = replaced_row
            scratch = None
            batch_caches = (tuple(request_ids), caches, page_versions)
            inputs = (self._batch_rows, caches, list(page_versions), scratch, swa_out)
        else:
            caches = [self.kv_cache_map[request_id] for request_id in request_ids]
            replaced = None
            if self._use_delta_tables and self.max_beam_width == 1 and not num_contexts:
                self._batch_rows, replaced = self._fast_copy_index(request_ids, caches)
            else:
                rows = self.index_mapper.get_copy_index(list(request_ids), num_contexts, 1)
                self._batch_rows = rows.numpy().copy()
            scratch = self._scratch_descriptors(caches)
            if scratch is not None:
                self._batch_scratch = scratch[0]
            if page_versions is None:
                page_versions = [cache.page_storage_version for cache in caches]
            batch_caches = (tuple(request_ids), caches, page_versions)
            inputs = None
            if not num_contexts:
                inputs = (self._batch_rows, caches, list(page_versions), scratch, swa_out)
                if _same_conversion_inputs(inputs, self._batch_conversion_inputs):
                    self._batch_caches = batch_caches
                    self._num_page_table_reuses += 1
                    return None
            changed = _changed_rows(
                inputs,
                self._batch_conversion_inputs,
                allow_length_change=self._use_delta_tables,
                replaced=replaced,
            )
        limit = max(1, count // (4 if self._use_delta_tables else 8))
        if changed is not None and len(changed) > limit:
            changed = None
        self._batch_conversion_inputs = None
        live = self._live_columns(caches, scratch)
        bound = np.maximum(live, self._table_live[:count])
        if swa_out is None:
            # Revoke overlapping publications before a direct conversion can write.
            if self._block_offsets_live.invalidate_overlaps((self._batch_page_tables,)):
                self._swa_publication = None
            np.maximum(bound, self._swa_table_live[:count], out=bound)
        else:
            np.maximum(bound, swa_live, out=bound)
        width = int(bound.max())
        if width:
            written = 0 if swa_out is None else min(width, swa_out.shape[-1])
            if changed is not None and not len(changed):
                self._num_page_table_reuses += 1
            elif changed is not None:
                # The other rows already hold this conversion; only the changed rows are converted.
                self._convert_changed_rows(changed, bound[changed], swa_out, written, join_tail)
                self._num_page_table_row_updates += 1
            else:
                start = time.perf_counter()
                with nvtx_range("csa2_convert_all_rows"):
                    self._convert_all_rows(count, width, bound, scratch, swa_out, written)
                self._page_table_full_build_s += time.perf_counter() - start
                self._num_page_table_full_builds += 1
        # A shrink can clear padding on this stream even if no conversion kernel ran.
        self._record_page_table_use(stream)
        if self._use_delta_tables:
            rows_written = slice(0, count) if changed is None else changed
            self._table_writes[rows_written] = next(_table_write_serials)
        self._table_live[:count] = live
        if swa_out is None:
            self._swa_table_live[:count] = live
        elif swa_out.untyped_storage().data_ptr() == self._device_batch_page_tables.data_ptr():
            if swa_out.is_set_to(self._batch_page_tables[: self._batch_swa_layers]):
                self._swa_table_live[:count] = live
            else:
                # A shifted view writes different rows. A narrow view leaves the old suffix.
                self._swa_table_live.fill(self.max_blocks_per_seq)
        self._batch_caches = batch_caches
        self._batch_conversion_inputs = inputs
        return live

    def _wait_for_page_table_conversion(self) -> torch.cuda.Stream:
        """Return the current stream, ordered after any prior conversion on another stream."""
        stream = current_cuda_stream()
        if stream is not self._page_tables_stream:
            stream.wait_event(self._base_rows_read[self._base_rows_slot])
        return stream

    @contextmanager
    def _write_swa_page_tables(self, targets: tuple[torch.Tensor, ...]):
        """Serialize metadata writes that may alias previously published block offsets."""
        if not targets:
            with self.page_table_read():
                yield
            return
        writes_internal = any(
            t.untyped_storage().data_ptr() == self._device_batch_page_tables.data_ptr()
            for t in targets
        )
        if writes_internal:
            # A metadata copy may extend a row beyond its last converted bound.
            self._swa_table_live.fill(self.max_blocks_per_seq)
        if self._block_offsets_live.invalidate_overlaps(targets) or writes_internal:
            self._batch_conversion_inputs = None
            self._swa_publication = None
        with self.page_table_read():
            yield

    def _record_page_table_use(self, stream: torch.cuda.Stream) -> None:
        self._base_rows_read[self._base_rows_slot].record(stream)
        self._page_tables_stream = stream

    @contextmanager
    def page_table_read(self) -> Iterator[None]:
        """Order a metadata read after the previous conversion and before the next write."""
        stream = self._wait_for_page_table_conversion()
        try:
            yield
        finally:
            self._record_page_table_use(stream)

    def take_page_table_stats(self) -> tuple[int, int, int, float]:
        stats = (
            self._num_page_table_reuses,
            self._num_page_table_row_updates,
            self._num_page_table_full_builds,
            self._page_table_full_build_s * 1e3,
        )
        self._num_page_table_reuses = 0
        self._num_page_table_row_updates = 0
        self._num_page_table_full_builds = 0
        self._page_table_full_build_s = 0.0
        return stats

    def _unchanged_page_storage(self, request_ids, swa_out, page_versions) -> bool:
        """Whether the last conversion read these caches (no SWA scratch) at these page-storage
        versions (bumped on every page change) into ``swa_out``; then restores its batch state."""
        previous = self._batch_conversion_inputs
        if previous is None or previous[3] is not None or len(previous[1]) != len(request_ids):
            return False
        caches = [self.kv_cache_map[request_id] for request_id in request_ids]
        if self.enable_swa_scratch_reuse and any(cache.has_scratch_slots for cache in caches):
            return False
        if page_versions is None:
            page_versions = [cache.page_storage_version for cache in caches]
        destination = previous[4]
        if (
            destination is None
            or list(page_versions) != previous[2]
            or any(cache is not other for cache, other in zip(caches, previous[1]))
            or (swa_out.data_ptr(), swa_out.shape, swa_out.stride())
            != (destination.data_ptr(), destination.shape, destination.stride())
        ):
            return False
        # A live cache keeps its index-mapper row: the previous conversion's rows are this batch's.
        self._batch_rows = previous[0]
        self._batch_caches = (tuple(request_ids), caches, page_versions)
        return True

    def _upload_changed_rows(self, host: torch.Tensor) -> torch.Tensor:
        """Upload the int32 base rows and bounds before the eager conversion reads them."""
        return self.upload_for_next_launch(host, _PageCopySite.CHANGED_ROWS)

    def upload_for_next_launch(
        self, host: torch.Tensor, site: device_copy.CopySiteEnum
    ) -> torch.Tensor:
        """Device copy of ``host`` for the next launch on this stream: merged by an active copier, else issued
        off-stream (``HostUploader``); uploads of one ``site`` reuse two staging slots."""
        device = self._device_batch_rows.device
        if device_copy.current() is not None:
            staged = torch.empty_like(host, device=device)
            device_copy.copy(site, staged, host, snapshot=maybe_pin_memory)
            if device_copy.CHECK_MODE:
                device_copy.expect_landed(site, staged)
            return staged
        if self._changed_uploader is None:
            with torch.cuda.device(device):
                self._changed_uploader = HostUploader()
        return self._changed_uploader.upload(site.key, host)

    def _release_row_replay(self) -> None:
        if self._row_replay is not None:
            self._row_replay.close()
            self._row_replay = None

    def shutdown(self) -> None:
        self._release_row_replay()
        if self._changed_uploader is not None:
            self._changed_uploader.synchronize()
            self._changed_rows_read.synchronize()
            self._changed_uploader = None
        super().shutdown()

    def _stage_changed_rows(
        self, changed: np.ndarray, bound: np.ndarray, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(changed)
        host = self.host_kv_cache_block_offsets.numpy()
        base = host[: self._batch_page_pool_count, self._batch_rows[changed], 0, :width]
        if self._use_delta_tables:
            # Pack a private snapshot before the host can rewrite base rows.
            snapshot = np.empty(base.size + 2 * count, dtype=np.int32)
            snapshot[: base.size].reshape(base.shape)[:] = base
            snapshot[base.size : base.size + count] = changed
            snapshot[base.size + count :] = bound
            staged = self._upload_changed_rows(torch.from_numpy(snapshot))
            return staged[: base.size].view(base.shape), staged[base.size :]
        # Keep the original staging for other devices and for the SM103 fallback.
        snapshot = np.ascontiguousarray(base)
        buffer = self._device_changed_base
        if buffer is None or buffer.numel() < snapshot.size:
            buffer = self._device_changed_base = torch.empty(
                max(snapshot.size, 2 * (buffer.numel() if buffer is not None else 0)),
                dtype=torch.int32,
                device=self._device_batch_rows.device,
            )
        device_base = buffer[: snapshot.size].view(snapshot.shape)
        copy_host_to_device(
            self._host_staging, "changed_base_rows", device_base, torch.from_numpy(snapshot)
        )
        rows_and_bounds = self._device_changed_rows[: 2 * count]
        copy_host_to_device(
            self._host_staging,
            "changed_rows",
            rows_and_bounds,
            torch.from_numpy(np.concatenate((changed, bound)).astype(np.int32)),
        )
        return device_base, rows_and_bounds

    def _convert_changed_rows(self, changed, bound, swa_out, written, join_tail=None) -> None:
        """Convert rows ``changed`` over their ``bound`` columns from a pinned base-row snapshot."""
        from . import kernel

        count = len(changed)
        width = int(bound.max())
        if not width:
            return
        stream = current_cuda_stream()
        # The previous partial conversion may still read its buffers on another stream.
        stream.wait_event(self._changed_rows_read)
        if (
            self._single_row_page_tables
            and count == self._batch_rows.size == 1
            and changed[0] == 0
            and swa_out is not None
            and self._batch_scratch is None
            and self._batch_page_tables.shape[1] == swa_out.shape[1] == 1
            and (host := self._host_block_offsets_np()) is not None
        ):
            # The output has one row. Its width already gives the exact conversion bound.
            # Keep a private snapshot because the allocator can reuse the host row after staging.
            row = int(self._batch_rows[0])
            replay = self._row_replay
            if replay is not None and replay.replay(
                self, swa_out, host, row, width, written, stream, join_tail
            ):
                self._changed_rows_read.record(stream)
                return
            snapshot = host[: self._batch_page_pool_count, row : row + 1, 0, :width].copy()
            device_base = self._upload_changed_rows(torch.from_numpy(snapshot))
            dst_rows = row_columns = None
        else:
            device_base, rows_and_bounds = self._stage_changed_rows(changed, bound, width)
            dst_rows = rows_and_bounds[:count]
            row_columns = rows_and_bounds[count:] if _sm100_family_tables() else None
        kernel.convert_page_tables(
            device_base,
            self._device_row_iota[:count],
            self._device_batch_page_params,
            self._batch_page_tables[..., :width],
            BAD_PAGE_INDEX,
            low_out=None if swa_out is None else swa_out[..., : min(written, width)],
            dst_rows=dst_rows,
            row_columns=row_columns,
        )
        self._changed_rows_read.record(stream)
        if self._row_replay is not None and dst_rows is None and swa_out is not None:
            self._row_replay.mark_warmed()

    def _convert_all_rows(self, count, width, bound, scratch, swa_out, written) -> None:
        """Convert every batch row over its ``bound`` columns from a device base-row snapshot."""
        from . import kernel

        # Snapshot the base rows now: the host rewrites (and releases) them for
        # later batches before this step's device work runs. The copy engine
        # takes the snapshot while the host waits.
        slot = self._base_rows_slot = 1 - self._base_rows_slot
        device_base = self._device_base_rows[slot]
        self._base_rows_stream.wait_event(self._base_rows_read[slot])
        host = self.host_kv_cache_block_offsets
        row_bytes = host.shape[-1] * host.element_size()
        # One copy of the first ``width`` columns of rows 0..max(row) of every pool.
        copy = cudart.cudaMemcpy3DParms()
        copy.srcPtr = cudart.make_cudaPitchedPtr(
            host.data_ptr(), host.stride(1) * host.element_size(), row_bytes, host.shape[1]
        )
        copy.dstPtr = cudart.make_cudaPitchedPtr(
            device_base.data_ptr(), row_bytes, row_bytes, device_base.shape[1]
        )
        copy.extent = cudart.make_cudaExtent(
            width * host.element_size(), int(self._batch_rows.max()) + 1, device_base.shape[0]
        )
        copy.kind = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        CUASSERT(cudart.cudaMemcpy3DAsync(copy, self._base_rows_stream.cuda_stream))
        self._base_rows_stream.synchronize()
        stream = current_cuda_stream()
        rows_and_bounds = np.concatenate((self._batch_rows, bound)).astype(np.int32)
        device_rows = self._device_batch_rows[: 2 * count]
        uploaded = self._uploaded_batch_rows
        if (
            uploaded is None
            or uploaded[0] is not stream
            or not np.array_equal(uploaded[1], rows_and_bounds)
        ):
            copy_host_to_device(
                self._host_staging,
                "batch_rows",
                device_rows,
                torch.from_numpy(rows_and_bounds),
            )
            # The device rows stay valid for later batches of these rows on this stream.
            self._uploaded_batch_rows = (stream, rows_and_bounds)
        if scratch is not None:
            staged = []
            for key, value in zip(("scratch_ranges", "scratch_slots"), scratch):
                buffer = self._device_scratch.get(key)
                if buffer is None or buffer.numel() < value.size:
                    buffer = self._device_scratch[key] = torch.empty(
                        value.size, dtype=torch.int32, device=device_base.device
                    )
                staged.append(buffer[: value.size].view(value.shape))
                copy_host_to_device(self._host_staging, key, staged[-1], torch.from_numpy(value))
            scratch = staged
        scratch_ranges, scratch_slots = scratch or (None, None)
        kernel.convert_page_tables(
            device_base,
            device_rows[:count],
            self._device_batch_page_params,
            self._batch_page_tables[..., :width],
            BAD_PAGE_INDEX,
            scratch_ranges,
            scratch_slots,
            low_out=None if swa_out is None else swa_out[..., :written],
            row_columns=device_rows[count:] if _sm100_family_tables() else None,
        )

    def _live_columns(self, caches, scratch) -> np.ndarray:
        """Per batch row, the page-table columns that can map a page (blocks and scratch)."""
        width = self.host_kv_cache_block_offsets.shape[-1]
        live = np.minimum([cache.num_blocks for cache in caches], width)
        if scratch is not None:
            live = np.maximum(live, np.minimum(scratch[0][..., 1].max(axis=0), width))
        return live

    def _scratch_descriptors(self, caches) -> tuple[np.ndarray, np.ndarray] | None:
        """Host int32 ``[pools, requests, 2]`` scratch ranges and ``[pools, requests, n]``
        slot ids of the batch's ``caches``, or None when none holds SWA scratch slots."""
        if not self.enable_swa_scratch_reuse:
            return None
        holders = [(row, cache) for row, cache in enumerate(caches) if cache.has_scratch_slots]
        if not holders:
            return None
        pools = self._scratch_pools.tolist()
        descs = [
            (index, row, entry)
            for row, cache in holders
            for index, pool in enumerate(pools)
            if (entry := get_scratch_entry(cache, pool))
        ]
        ranges = np.zeros((len(pools), len(caches), 2), dtype=np.int32)
        width = max((len(slot_ids) for _, _, (_, slot_ids) in descs), default=1)
        slots = np.zeros((len(pools), len(caches), width), dtype=np.int32)
        for index, row, (scratch_range, slot_ids) in descs:
            ranges[index, row] = (scratch_range.beg, scratch_range.end)
            slots[index, row, : len(slot_ids)] = slot_ids
        return ranges, slots

    def published_batch_caches(self, token, request_ids) -> tuple[list, list[int]] | None:
        """``(caches, page-storage versions)`` of ``request_ids`` as publication scope ``token``'s
        block-offset copy read them, or None when that copy converted another batch or none."""
        if token is None or token is not self._swa_publication_token:
            return None
        publication = self._swa_publication
        batch = getattr(self, "_batch_caches", None)
        if (
            publication is None
            or batch is None
            or batch[0] != publication[1]
            or batch[0] != tuple(request_ids)
        ):
            return None
        return batch[1], batch[2]

    def draft_page_table(self) -> torch.Tensor | None:
        """Graph-stable draft table, converted with the target's tables."""
        return self._draft_page_table

    def draft_page_table_prepared(self, request_ids) -> bool:
        """Whether the last batch conversion describes this execution order."""
        batch = self._batch_caches
        return batch is not None and batch[0] == tuple(request_ids)

    @contextmanager
    def overwrite_draft_page_table(self, rows: int) -> Iterator[None]:
        """Allow a fallback write at the address captured by generation graphs.

        Args:
            rows: Number of leading batch rows the caller may replace.
        """
        # The next conversion must clear all columns the fallback could have written.
        self._table_live[:rows] = self._draft_page_table.shape[1]
        self._batch_conversion_inputs = None
        self._batch_caches = None
        self._swa_publication = None
        stream = self._wait_for_page_table_conversion()
        try:
            yield
        finally:
            self._record_page_table_use(stream)

    def page_table_conversion_state(self) -> object | None:
        """Opaque generation snapshot, retained while all conversion inputs match.

        A new snapshot invalidates consumers' row metadata after page changes,
        cache replacement or request reordering. Context batches return None.
        """
        return self._batch_conversion_inputs

    def batch_page_table(self, spec, width: int) -> torch.Tensor:
        """Converted int32 ``[requests, width]`` table of ``spec`` for the last computed batch."""
        return self._batch_page_tables[self._batch_page_index[spec], :, :width]

    def batch_table_writes(self) -> np.ndarray | None:
        """Last conversion serial per row, for independent, shape-keyed owner table copies."""
        inputs = self._batch_conversion_inputs
        if not self._use_delta_tables or inputs is None or inputs[3] is not None:
            return None
        return self._table_writes[: len(inputs[0])].copy()

    def batch_table_live(self) -> np.ndarray:
        """Per row of the last batch, the columns past which every converted GLOBAL and
        compressor table holds BAD_PAGE_INDEX."""
        return self._table_live[: self._batch_page_tables.shape[1]].copy()

    def batch_live_columns(self) -> int:
        """Columns past which every converted table of the last batch holds BAD_PAGE_INDEX."""
        count = self._batch_page_tables.shape[1]
        if not count:
            return 0
        if count == 1:
            return max(int(self._table_live[0]), int(self._swa_table_live[0]))
        return int(max(self._table_live[:count].max(), self._swa_table_live[:count].max()))

    def batch_page_table_key(self, spec) -> tuple:
        """Conversion of ``spec``'s batch page table: specs with equal keys read the same base
        rows of the same pool with the same scale, offset and scratch geometry, so their converted
        tables are equal for every batch."""
        return tuple(int(v) for v in self._batch_page_params[self._batch_page_index[spec]])

    def _host_block_offsets_np(self) -> np.ndarray | None:
        """Cached CPU NumPy view of ``self.host_kv_cache_block_offsets``, or ``None``."""
        host_offsets = self.host_kv_cache_block_offsets
        cached = self.__dict__.get("_host_block_offsets_view")
        if cached is not None and cached[0] is host_offsets:
            return cached[1]
        if not isinstance(host_offsets, torch.Tensor) or host_offsets.device.type != "cpu":
            return None
        base = host_offsets.numpy()
        self._host_block_offsets_view = (host_offsets, base)
        return base

    def _native_pool_pair(self, specs) -> tuple[np.ndarray, np.ndarray]:
        """Cached ``(host_pools, compact_pools)`` int64 arrays for ``specs``."""
        cache = self.__dict__.get("_batch_native_pools")
        if cache is None:
            cache = self._batch_native_pools = {}
        key = tuple(specs)
        cached = cache.get(key)
        if cached is None:
            compact_pools, _ = self._batch_pools(specs)
            host_pools = np.ascontiguousarray(self._scratch_pools[compact_pools], dtype=np.int64)
            compact_arr = np.ascontiguousarray(compact_pools, dtype=np.int64)
            cached = cache[key] = (host_pools, compact_arr)
        return cached

    def batch_intervals_mapped(
        self,
        specs,
        begin: np.ndarray,
        counts: np.ndarray,
        width: int,
        rows: np.ndarray | None = None,
    ) -> bool:
        """Whether every page in ``[begin[i], begin[i] + counts[i])`` is mapped for ``specs``.

        Uses ``host_prep.intervals_mapped`` against this manager's host table and SWA
        scratch ranges, falling back to ``batch_pages_allocated`` when native declines.
        """
        if host_prep.available():
            base = self._host_block_offsets_np()
            if base is not None:
                host_pools, compact_pools = self._native_pool_pair(specs)
                row_ids = np.arange(counts.size, dtype=np.int64) if rows is None else rows
                if host_prep.intervals_mapped(
                    host=base,
                    host_pools=host_pools,
                    scratch_pools=compact_pools,
                    batch_rows=self._batch_rows,
                    row_ids=row_ids,
                    begin=begin,
                    counts=counts,
                    limit=min(width, base.shape[-1]),
                    bad=BAD_PAGE_INDEX,
                    scratch=self._batch_scratch,
                ):
                    return True
        flat_rows = np.repeat(np.arange(counts.size), counts)
        flat_cols = np.arange(flat_rows.size) - np.repeat(
            np.cumsum(counts) - counts - begin, counts
        )
        if rows is not None:
            flat_rows = rows[flat_rows]
        return bool(np.all(self.batch_pages_allocated(specs, flat_rows, flat_cols, width)))

    def batch_step_pages_mapped(
        self,
        swa_specs,
        owners,
        starts: np.ndarray,
        lengths: np.ndarray,
        floors: np.ndarray,
        allocated_until: np.ndarray,
        owner_starts: np.ndarray,
        owner_ends: np.ndarray,
        page_count: int,
        rows: np.ndarray | None = None,
    ) -> bool:
        """Check SWA write pages and owner pages together in one native call when no scratch applies."""
        if not host_prep.available() or self._batch_scratch is not None:
            return False
        base = self._host_block_offsets_np()
        if base is None:
            return False
        last = self._lean_join_plan
        if last is not None and last[0] is swa_specs and last[1] is owners:
            # The spec and owner sequences of the previous call (held here) keep its plan.
            plan = last[2]
        else:
            plan = self._step_page_plan(swa_specs, owners)
            if self._lean_joins:
                self._lean_join_plan = (swa_specs, owners, plan)
        ratios, group_pools, group_of = plan
        selected_rows = (
            self._batch_rows
            if rows is None
            else np.ascontiguousarray(self._batch_rows[rows], dtype=np.int64)
        )
        return (
            host_prep.page_check(
                starts,
                lengths,
                floors,
                allocated_until,
                owner_starts,
                owner_ends,
                ratios,
                group_pools,
                group_of,
                selected_rows,
                base,
                page_count,
                self.tokens_per_block,
                BAD_PAGE_INDEX,
            )
            == 1
        )

    def _step_page_plan(self, swa_specs, owners) -> tuple:
        """``(ratios, group pools, group of each pool)`` of the native page check of these specs."""
        plans = self.__dict__.get("_batch_step_page_plans")
        if plans is None:
            plans = self._batch_step_page_plans = {}
        swa_key = tuple(swa_specs)
        owners_key = tuple(owners)
        plan_key = (swa_key, owners_key)
        plan = plans.get(plan_key)
        if plan is None:
            by_ratio: dict[int, list[int]] = {}
            for owner in owners_key:
                by_ratio.setdefault(self.layout.compress_ratios[owner], []).append(owner)
            ratios = np.array(list(by_ratio.keys()), dtype=np.int64)
            swa_host_pools, _ = self._native_pool_pair(swa_key)
            pool_parts = [swa_host_pools]
            group_parts = [np.zeros(swa_host_pools.size, dtype=np.int64)]
            for g, ratio_owners in enumerate(by_ratio.values()):
                g_specs = [(owner, CSA2CacheRole.GLOBAL) for owner in ratio_owners]
                g_host_pools, _ = self._native_pool_pair(g_specs)
                pool_parts.append(g_host_pools)
                group_parts.append(np.full(g_host_pools.size, 1 + g, dtype=np.int64))
            if 2 in by_ratio:
                s_specs = [
                    (owner, role)
                    for owner in by_ratio[2]
                    for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE)
                ]
                s_host_pools, _ = self._native_pool_pair(s_specs)
                pool_parts.append(s_host_pools)
                group_parts.append(np.full(s_host_pools.size, 1 + ratios.size, dtype=np.int64))
            plan = plans[plan_key] = (
                ratios,
                np.ascontiguousarray(np.concatenate(pool_parts), dtype=np.int64),
                np.ascontiguousarray(np.concatenate(group_parts), dtype=np.int64),
            )
        return plan

    def batch_pages_allocated(self, specs, rows, columns, width: int) -> np.ndarray:
        """Whether each batch ``(rows, columns)`` page of ``specs`` is mapped, as bool ``[specs, n]``.

        Read on the host from the base page table (a unit converter maps
        exactly the allocated base pages) and the batch's SWA scratch ranges;
        columns beyond ``width`` are unmapped. Only the pool decides, so each
        distinct pool of ``specs`` is read once.
        """
        rows = np.asarray(rows, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        base = self.host_kv_cache_block_offsets.numpy()
        limit = min(width, base.shape[-1])
        if not rows.size or limit == 0:
            return np.zeros((len(specs), rows.size), dtype=bool)
        pools, inverse = self._batch_pools(specs)
        pages = base[
            self._scratch_pools[pools, None],
            self._batch_rows[rows][None],
            0,
            np.clip(columns, 0, limit - 1)[None],
        ]
        allocated = (pages != BAD_PAGE_INDEX) & (columns[None] < limit)
        if self._batch_scratch is not None:
            ranges = self._batch_scratch[pools[:, None], rows[None]]
            allocated |= (columns[None] >= ranges[..., 0]) & (columns[None] < ranges[..., 1])
        allocated &= columns >= 0
        return allocated[inverse.reshape(-1)]

    def batch_last_pages(self, specs, count: int, width: int) -> np.ndarray:
        """One past the last mapped page of each of the first ``count`` batch rows, as int64
        ``[specs, count]``: ``batch_pages_allocated`` over columns ``[0, width)``, reduced per row.

        Each call returns a fresh, writable array that the caller may modify in place.
        """
        base = self._host_block_offsets_np()
        if base is None:
            base = self.host_kv_cache_block_offsets.numpy()
        limit = min(width, base.shape[-1])
        if not count or limit == 0:
            return np.zeros((len(specs), count), dtype=np.int64)
        pools, inverse = self._batch_pools(specs)
        rows = self._batch_rows[:count]
        inverse = inverse.reshape(-1)
        # The executor serializes updates to these host rows with metadata preparation.
        # The native scan reads the page table and batch indices while the GIL is released.
        last = host_prep.batch_last_pages(
            base,
            self._scratch_pools,
            pools,
            rows,
            inverse,
            width,
            BAD_PAGE_INDEX,
            self._batch_scratch,
        )
        if last is not None:
            return last
        mapped = base[self._scratch_pools[pools][:, None], rows[None], 0, :limit] != BAD_PAGE_INDEX
        last = np.where(mapped.any(axis=-1), limit - np.argmax(mapped[..., ::-1], axis=-1), 0)
        if self._batch_scratch is not None:
            begin, end = np.moveaxis(self._batch_scratch[pools, :count], -1, 0)
            scratch = np.where((begin < end) & (begin < width), np.minimum(end, width), 0)
            last = np.maximum(last, scratch)
        return last[inverse]

    def _batch_pools(self, specs) -> tuple:
        """The distinct pools of ``specs`` and the index of each spec's pool among them."""
        key = tuple(specs)
        groups = self._batch_page_pools.get(key)
        if groups is None:
            groups = self._batch_page_pools[key] = np.unique(
                self._batch_page_params[[self._batch_page_index[spec] for spec in specs], 3],
                return_inverse=True,
            )
        return groups

    def get_layer_page_index_scale(self, layer_idx: int) -> int:
        if self.layer_offsets.get(layer_idx) in self._appended_draft_layer_specs:
            return super().get_layer_page_index_scale(layer_idx)
        return int(
            self.impl.get_page_index_scale(
                self._cache_layer_id(layer_idx, CSA2CacheRole.SWA), CSA2CacheRole.SWA.role
            )
        )

    def get_batch_cache_indices(self, request_ids, layer_idx=None, num_blocks_per_seq=None):
        if self.layer_offsets.get(layer_idx) in self._appended_draft_layer_specs:
            return super().get_batch_cache_indices(request_ids, layer_idx, num_blocks_per_seq)
        layer_idx = self.pp_layers[0] if layer_idx is None else layer_idx
        result = []
        for i, request_id in enumerate(request_ids):
            pages = self.get_cache_indices(request_id, layer_idx, CSA2CacheRole.SWA)
            if num_blocks_per_seq is not None:
                pages = pages[: num_blocks_per_seq[i]]
            result.append(pages)
        return result

    def _prepare_page_table_tensor(self, index_mapper_capacity):
        self.num_attention_op_pools = self.num_local_layers
        self.kv_cache_pool_pointers = torch.tensor(
            [
                [
                    self.impl.get_mem_pool_base_address(
                        self._cache_layer_id(layer, CSA2CacheRole.SWA),
                        CSA2CacheRole.SWA.role,
                        PageIndexMode.PER_LAYER,
                    )
                    if self.has_swa_cache(layer)
                    else 0,
                    0,
                ]
                for layer in self.pp_layers
            ],
            dtype=torch.int64,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self.kv_cache_pool_mapping = torch.tensor(
            [[i, 0] for i in range(self.num_local_layers)],
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self.host_kv_cache_block_offsets = torch.full(
            (
                self.num_pools,
                index_mapper_capacity * self.max_beam_width,
                2,
                self.max_blocks_per_seq,
            ),
            BAD_PAGE_INDEX,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self._host_staging = {}
        self._init_batch_page_plan()

    def _init_batch_page_plan(self) -> None:
        """Every per-layer table a batch reads, converted together like DeepSeek-V4's
        sliding block tables: local SWA layers first (``pp_layers`` order), then each KV
        owner's GLOBAL and compressor tables. Each params row is (pool, scale, layer
        offset, scratch pool, scratch pages per block)."""
        self._release_row_replay()
        specs = [
            (layer, CSA2CacheRole.SWA) for layer in self.pp_layers if self.has_swa_cache(layer)
        ]
        self._batch_swa_layers = len(specs)
        self._shared_kv_block_offsets: torch.Tensor | None = None
        for role in (
            CSA2CacheRole.GLOBAL,
            CSA2CacheRole.COMPRESSOR_KV,
            CSA2CacheRole.COMPRESSOR_SCORE,
        ):
            specs += [
                (owner, role)
                for owner in self.layout.kv_source_layer_ids
                if self._cache_role_key(owner, role) in self._layer_roles
            ]
        params = []
        for layer_idx, role in specs:
            layer_id = self._cache_layer_id(layer_idx, role)
            converter = self._get_page_index_converter(layer_id, role.role)
            if converter.expansion != 1:
                raise ValueError("CSA2 page tables require unit page expansion")
            offset = converter.layer_offset if role.index_mode == PageIndexMode.PER_LAYER else 0
            params.append(
                [
                    self.layer_to_pool_mapping_dict[layer_id],
                    converter.scale,
                    offset,
                    0,
                    converter.scratch_pages_per_block,
                ]
            )
        self._draft_page_table_index = None
        layers = self.draft_layer_ids
        if layers:
            geometry = []
            for layer in layers:
                pool = self.layer_to_pool_mapping_dict[self.layer_offsets[layer]]
                scale = self.get_layer_page_index_scale(layer)
                stride = self._get_cache_view_page_stride(scale, 1)
                geometry.append((pool, scale // stride))
            if any(item != geometry[0] for item in geometry[1:]):
                raise ValueError("DSpark stages require identical page-table geometry")
            self._draft_page_table_index = len(params)
            # get_buffers() already points at the stage's layer offset. Draft
            # windows use ordinary base pages, without SWA scratch mappings.
            params.append([*geometry[0], 0, 0, 0])
        params = np.asarray(params, dtype=np.int32).reshape(-1, 5)
        self._scratch_pools, params[:, 3] = np.unique(params[:, 0], return_inverse=True)
        # Keep native pool indices, including the draft when it is present.
        self._batch_page_pool_count = int(params[:, 0].max(initial=-1)) + 1
        if -(-self.max_seq_len // self.tokens_per_block) > self.max_blocks_per_seq:
            raise ValueError("CSA2 page tables must cover max_seq_len")
        device = torch.device("cuda", torch.cuda.current_device())
        self._use_delta_tables = _delta_tables(device)
        # A one-request SM103 generation server: lean host work for the first step of a request that joins its one row.
        self._lean_joins = self._single_request_generation and sm103_support.is_sm103_device(device)
        self._lean_join_plan = None
        # A one-request generation server on SM103 converts its one live row over a scalar bound.
        self._single_row_page_tables = (
            self._single_request_generation
            and sm103_support.is_sm103_device(device)
            and self.max_beam_width == 1
            and not self.mapping.enable_attention_dp
        )
        # A disaggregated TP-only server with draft layers also replays that row's conversion from pinned staging.
        if (
            self._single_row_page_tables
            and self.is_disagg
            and self._draft_page_table_index is not None
            and self.mapping.cp_size == self.mapping.pp_size == 1
            and self.mapping.world_size == self.mapping.tp_size
            and self._batch_page_pool_count * self.max_blocks_per_seq <= _ROW_REPLAY_MAX_WORDS
            and not device_copy.CHECK_MODE
            and prefer_pinned()
        ):
            from .single_row_replay import SingleRowReplay

            self._row_replay = SingleRowReplay(_PageCopySite.CHANGED_ROWS)
        if self._single_row_page_tables:
            logger.info_once(
                "CSA2 single-row page conversion enabled for batches without scratch",
                key="csa2_scalar_enabled",
            )
        capacity = self.host_kv_cache_block_offsets.shape[1]
        self._batch_page_index = {spec: i for i, spec in enumerate(specs)}
        self._batch_page_params = params
        self._batch_page_pools = {}
        self._batch_native_pools = {}
        self._batch_step_page_plans = {}
        self._host_block_offsets_view = (
            self.host_kv_cache_block_offsets,
            self.host_kv_cache_block_offsets.numpy(),
        )
        # Initialize on the stream every consumer runs on: the manager is
        # built on the default stream while forwards run on the non-blocking
        # execution stream, which would not wait for this work.
        with torch.cuda.stream(self._stream):
            self._device_batch_page_params = torch.from_numpy(params).to(device)
            self._device_batch_page_tables = torch.full(
                (len(params), capacity, self.max_blocks_per_seq),
                BAD_PAGE_INDEX,
                dtype=torch.int32,
                device=device,
            )
            # Two device copies of the host base rows, so a batch's copy never
            # overwrites the rows the previous batch's conversion may still read.
            self._device_base_rows = [
                torch.empty(
                    (self._batch_page_pool_count, capacity, self.max_blocks_per_seq),
                    dtype=torch.int32,
                    device=device,
                )
                for _ in range(2)
            ]
            # Batch (or changed) rows, then each row's column bound.
            self._device_batch_rows = torch.empty(2 * capacity, dtype=torch.int32, device=device)
            if not self._use_delta_tables:
                self._device_changed_rows = torch.empty_like(self._device_batch_rows)
            self._draft_page_table = (
                None
                if self._draft_page_table_index is None
                else self._device_batch_page_tables[self._draft_page_table_index]
            )
            self._device_row_iota = torch.arange(capacity, dtype=torch.int32, device=device)
        self._device_changed_base = None
        # (stream, rows and bounds) of the last upload into _device_batch_rows.
        self._uploaded_batch_rows = None
        self._changed_rows_read = torch.cuda.Event()
        self._base_rows_slot = 0
        self._base_rows_read = [torch.cuda.Event(), torch.cuda.Event()]
        self._base_rows_read[self._base_rows_slot].record(self._stream)
        self._page_tables_stream = self._stream
        self._base_rows_stream = private_stream(device.index, "csa2_copy")
        self._device_scratch = {}
        self._batch_conversion_inputs = None
        self._table_writes = np.zeros(capacity, dtype=np.int64)
        # SM103 and SM107 also check attention-DP generation batches for unchanged page storage.
        self._unchanged_page_exit = self._use_delta_tables or (
            not self.mapping.enable_attention_dp and _sm100_family_tables()
        )
        # Per table row, the columns that may differ from BAD_PAGE_INDEX: of the
        # tables every conversion writes, and of the SWA tables when they stay here.
        self._table_live = np.zeros(capacity, dtype=np.int64)
        self._swa_table_live = np.zeros(capacity, dtype=np.int64)
        # SWA slot 0 holds BAD_PAGE_INDEX past each recorded row's live columns.
        # Rows beyond the recorded array are entirely BAD_PAGE_INDEX.
        self._block_offsets_live = PageTableBounds(
            track_overlaps=True, allow_same_view=self._use_delta_tables
        )

    def _csa2_block_offsets_view(self, sequences: int) -> torch.Tensor | None:
        """Return the manager's SWA prefix for eager and graph prepares.

        Args:
            sequences: Number of sequence rows required in every local layer.

        Returns:
            A one-plane view with the manager's layer stride, or None if the
            manager cannot supply all layers and rows without block reuse.
        """
        tables = self._device_batch_page_tables
        layers = self._batch_swa_layers
        if not (
            not self.enable_block_reuse
            and 0 < layers == self.num_attention_op_pools
            and 0 < sequences <= tables.shape[1]
            and tables.shape[2] == self.max_blocks_per_seq
        ):
            return None
        offsets = self._shared_kv_block_offsets
        if offsets is None or offsets.shape[1] != sequences:
            # Owner and draft tables follow the SWA prefix. Exclude them from padding.
            offsets = self._shared_kv_block_offsets = tables[:layers, :sequences].unsqueeze(2)
        return offsets

    def batch_block_table_key(self, request_ids) -> None:
        """None: every steady decode step converts the tables again (copy_batch_block_offsets)."""
        return None

    def copy_batch_block_offsets(
        self,
        dst_tensor,
        request_ids,
        beam_width,
        num_contexts,
        num_seqs,
        max_blocks=None,
        *,
        join_tail: JoinTail | None = None,
    ):
        if self._deferred_block_offsets is not None:
            self._deferred_block_offsets.append(
                (dst_tensor, request_ids, beam_width, num_contexts, num_seqs, max_blocks)
            )
            return
        # Invalidate before any validation/fill/copy can fail.
        self._swa_publication = None
        if beam_width != 1:
            raise ValueError("CSA2 supports beam width one")
        # Every per-layer table of the batch is converted at once, the SWA
        # tables straight into dst_tensor; prepare_csa2 reuses the rest. The
        # rest of dst_tensor, padding rows up to num_seqs included, is
        # BAD_PAGE_INDEX.
        # Context-only caches keep SWA for a prefix of the layers only.
        limit = getattr(self, "context_swa_layer_limit", None)
        swa_layer_count = getattr(self, "_swa_layer_count", None)
        if swa_layer_count is None or swa_layer_count[0] != limit:
            swa_layer_count = self._swa_layer_count = (
                limit,
                sum(self.has_swa_cache(layer) for layer in self.pp_layers),
            )
        swa_layers = swa_layer_count[1]
        count = len(request_ids)
        width = min(dst_tensor.shape[-1], self.max_blocks_per_seq)
        live = self._block_offsets_live.claim(dst_tensor)
        if live is None:
            self._wait_for_page_table_conversion()
            dst_tensor[:, count:].fill_(BAD_PAGE_INDEX)
            dst_tensor[swa_layers:, :count].fill_(BAD_PAGE_INDEX)
            dst_tensor[:swa_layers, :count, 1:].fill_(BAD_PAGE_INDEX)
            dst_tensor[:swa_layers, :count, 0, width:].fill_(BAD_PAGE_INDEX)
        elif len(live) > count:
            # Only rows a larger earlier batch wrote hold pages past this batch.
            columns = int(live[count:].max())
            if columns:
                self._wait_for_page_table_conversion()
                dst_tensor[:swa_layers, count : len(live), 0, :columns].fill_(BAD_PAGE_INDEX)
            live = live[:count]
        elif len(live) < count:
            live = np.concatenate((live, np.zeros(count - len(live), dtype=np.int64)))
        written = self.compute_batch_page_tables(
            request_ids,
            num_contexts,
            swa_out=dst_tensor[:swa_layers, :count, 0, :width],
            swa_live=live,
            join_tail=join_tail,
        )
        self._block_offsets_live.record(
            dst_tensor, live if written is None else np.minimum(written, width)
        )
        if self._swa_publication_token is not None:
            self._swa_publication = (
                dst_tensor,
                tuple(request_ids),
                num_contexts,
                width,
                (dst_tensor.data_ptr(), dst_tensor.shape, dst_tensor.stride()),
            )

    @property
    def swa_fp8_scale_exponent(self) -> int | None:
        """Storage-scale exponent ``e`` of this cache's swa_fp8 SWA rows, which hold
        E4M3(x / 2**e) and carry no scale (``TRTLLM_CSA2_SWA_FP8_AMAX``), so every process that
        reads them, such as a disaggregated peer, needs the same one; None for scaled records."""
        return swa_fp8_scale_exponent() if self.swa_cache_format == "swa_fp8" else None

    @property
    def blocks_in_primary_pool(self):
        return self.impl.get_page_index_upper_bound(
            self._cache_layer_id(self.pp_layers[0], CSA2CacheRole.SWA), CSA2CacheRole.SWA.role
        )

    def get_num_free_blocks(self):
        reserved = set(self.kv_cache_map) & _RESERVED_REQUEST_IDS
        assert not set(self.kv_cache_map) - reserved, (
            "Capacity query requires an empty cache manager"
        )
        reserved_pages = sum(int(self.kv_cache_map[key].num_blocks) for key in reserved)
        return (
            max(
                self.impl.get_page_index_upper_bound(
                    self._cache_layer_id(layer, CSA2CacheRole.SWA), CSA2CacheRole.SWA.role
                )
                for layer in self.pp_layers
                if self.has_swa_cache(layer)
            )
            - reserved_pages
        )

    def get_cache_bytes_per_token(self):
        return sum(
            (MAIN_ROW_BYTES + INDEX_ROW_BYTES) // self.layout.compress_ratios[owner]
            for owner in self.layout.kv_source_layer_ids
        )

    def get_max_resource_count(self):
        return int(self.impl.get_quota(GPU_LEVEL))

    def get_needed_resource_to_completion(self, request):
        context = request.is_context_init_state
        tokens = request.prompt_len + self.num_extra_kv_tokens
        if not context:
            tokens += request.max_new_tokens
        pages = (max(0, tokens) + self.tokens_per_block - 1) // self.tokens_per_block
        sizes, windows = self._get_runtime_cache_size_layer_components()
        return sum(
            size
            * self.tokens_per_block
            * (
                pages
                if context or window is None
                else min(pages, (window + self.tokens_per_block - 1) // self.tokens_per_block + 1)
            )
            for size, window in zip(sizes, windows)
        )

    def page_table_spec(self) -> PageTableSpec:
        """Every CSA2 cache holds the same bytes on every rank. Under bounded replay on generation
        the generation worker rebuilds the sliding-window caches past a request's split, which a
        context-only worker keeps none of (``remote_tail_excluded_pool_views``). The persistent
        caches hold fixed packed FP8/FP4 records whatever the staging type
        (``kv_cache_config.dtype``) is, so the spec quantizes them as ``"csa2_packed"``. The
        sliding windows it keeps hold draft tokens, reuse backoff and replay captures beyond the
        window attention reads (``retention_margins``)."""
        spec = super().page_table_spec()
        replay = getattr(self, "bounded_replay_on_generation", False)
        rebuilt = {CSA2CacheRole.SWA.role} if replay else set()
        return replace(
            spec,
            role_layouts={},
            default_layout=Replicated(),
            untransferred_roles=spec.untransferred_roles | self.get_disagg_ignored_roles(),
            request_rebuilt_roles=spec.request_rebuilt_roles | rebuilt,
            quant_mode="csa2_packed",
            retention_margins=True,
        )

    def get_disagg_role_mapper_kinds(self):
        return {
            Role.ALL: MapperKind.REPLICATED,
            **{role.role: MapperKind.REPLICATED for role in CSA2CacheRole},
        }

    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """Exclude draft KV that remote-tail generation rebuilds locally."""
        return frozenset((Role.KEY,)) if self.bounded_replay_on_generation else frozenset()

    def get_disagg_pool_view_partition(self, layer_id: LayerId, role: DataRole):
        """Keep remote-tail SWA independently selectable in the transfer layout."""
        if not self.bounded_replay_on_generation or role != CSA2CacheRole.SWA.role:
            return None
        return int(layer_id)

    def remote_tail_excluded_pool_views(self, page_table, split_layer: int):
        """Return decoder/draft SWA views that generation rebuilds locally."""
        excluded = set()
        for group_idx, group in enumerate(page_table.layer_groups):
            for pool_idx, view in enumerate(group.pool_views):
                identities = {
                    identity
                    for entry in view.buffer_entries
                    for (layer_id, role), identity in self._physical_roles.items()
                    if layer_id == LayerId(int(entry["local_layer_id"]))
                    and str(role) in view.pool_role
                }
                if not identities:
                    continue
                transfer = {
                    cache_role != CSA2CacheRole.SWA or model_layer < split_layer
                    for model_layer, _ratio, cache_role in identities
                }
                if len(transfer) != 1:
                    raise ValueError(
                        f"CSA2 pool view ({group_idx}, {pool_idx}) mixes encoder and decoder state"
                    )
                if not transfer.pop():
                    excluded.add((group_idx, pool_idx))
        return excluded

    def _fill_fresh_kv_pages(self, request_id: int) -> None:
        """Fill actual CSA2 buffers without treating model IDs as physical IDs.

        The converted tables include each role's layer offset and scratch
        pages. Track presence by logical page ordinal, so relocating an
        existing page never overwrites its restored contents.
        """
        if self._fresh_page_fill is None:
            return
        cache = self.kv_cache_map.get(request_id)
        if cache is None:
            return
        committed = int(cache.num_committed_tokens or 0)
        protected_blocks = (committed + self.tokens_per_block - 1) // self.tokens_per_block
        state = self._fresh_pages_filled.setdefault(request_id, {})

        def fresh_indices(key, indices, expansion):
            pages = np.asarray(indices, dtype=np.int64)
            previous = state.get(key)
            state[key] = pages.copy()
            fresh = pages != BAD_PAGE_INDEX
            fresh[: protected_blocks * expansion] = False
            if previous is not None:
                common = min(previous.size, pages.size)
                fresh[:common] &= previous[:common] == BAD_PAGE_INDEX
            return np.unique(pages[fresh]).tolist() if fresh.any() else []

        def fill(buffer, indices):
            if not _fill_kv_pages(buffer, indices, self._fresh_page_fill):
                raise ValueError(f"CSA2 fresh-page fill does not support {buffer.dtype}")
            return len(indices)

        filled = 0
        for (physical_layer, data_role), (layer, _ratio, role) in self._physical_roles.items():
            converter = self._get_page_index_converter(physical_layer, data_role)
            indices = fresh_indices(
                (physical_layer, data_role),
                self.get_cache_indices(request_id, layer, role),
                converter.expansion,
            )
            if indices:
                filled += fill(self.get_buffers(layer, role), indices)
        for layer in self.draft_layer_ids:
            indices = fresh_indices(
                (self.layer_offsets[layer], Role.KEY),
                self.get_batch_cache_indices([request_id], layer)[0],
                1,
            )
            if indices:
                filled += fill(self.get_buffers(layer), indices)
        if filled:
            torch.cuda.synchronize()
            if not self._fresh_fill_announced:
                self._fresh_fill_announced = True
                logger.warning(
                    f"CSA2: TRTLLM_KV_FRESH_PAGE_FILL={self._fresh_page_fill} "
                    f"first fill covered {filled} pages for request {request_id}"
                )

    def _iter_guard_candidate_buffers(self) -> Iterator[tuple[int, torch.Tensor]]:
        for layer in self.pp_layers:
            if self.has_swa_cache(layer):
                yield layer, self.get_buffers(layer)

    def _iter_cache_buffers_for_invalid_check(self) -> Iterator[tuple[int, torch.Tensor]]:
        for model_layer, _ratio, role in self._physical_roles.values():
            guard_key = model_layer if role == CSA2CacheRole.SWA else -1
            yield guard_key, self.get_buffers(model_layer, role)
        for layer in self.draft_layer_ids:
            scale = self.get_layer_page_index_scale(layer)
            stride = self._get_cache_view_page_stride(scale, self.get_layer_kv_factor(layer))
            yield -1, self.get_buffers(layer)[:: scale // stride]

    def check_invalid_values_in_kv_cache(self, fill_with_zero: bool = False) -> bool:
        has_invalid_values = super().check_invalid_values_in_kv_cache(fill_with_zero)
        if fill_with_zero and self._guard_page_by_layer and self._guard_page_value is not None:
            # SWA views overlap, so restore all guards after every pool has been cleared.
            for model_layer, page in self._guard_page_by_layer.items():
                _fill_kv_pages(self.get_buffers(model_layer), [page], self._guard_page_value)
            torch.cuda.synchronize()
        return has_invalid_values

    @classmethod
    def _cache_sizing_components(
        cls,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        tokens_per_block: int,
        max_num_tokens: int = 0,
        spec_config: SpeculativeConfig | None = None,
        kv_cache_config: KvCacheConfig | None = None,
        num_layers: int | None = None,
        layer_specs: Sequence[KVCacheLayerSpec] | None = None,
    ) -> tuple[list[int], list[int | None], list[int]]:
        """Return physical bytes per token, retention windows, and reuse policies."""
        layout = CSA2Layout.from_hf_config(model_config.pretrained_config)
        if mapping.pp_size != 1 or mapping.cp_size != 1:
            raise ValueError("CSA2 cache sizing requires PP=CP=1")
        from tensorrt_llm._torch.speculative import draft_prompt_lookahead

        reserve = getattr(spec_config, "max_draft_len", 0)
        if kv_cache_config is not None and kv_cache_config.enable_block_reuse:
            reserve += draft_prompt_lookahead(spec_config) or 0
        num_layers = num_layers or model_config.get_num_attention_layers()
        limit = getattr(model_config, "extra_attrs", {}).get("csa2_context_swa_layer_limit")
        _validate_context_swa_layer_limit(limit, num_layers)
        capture_window = _get_replay_capture_window(
            layout,
            num_layers,
            mapping,
            kv_cache_config,
            model_config.pretrained_config,
            spec_config,
        )
        replay_window = bounded_replay_tokens(capture_window) if capture_window else 0
        # The model publishes its Encoder replay decision; the cache manager follows the same one.
        decision = getattr(model_config, "extra_attrs", {}).get("csa2_encoder_replay")
        encoder_replay = bool(replay_window) and (
            decision
            if decision is not None
            else encoder_replay_enabled(
                max_num_tokens=max_num_tokens or getattr(model_config, "max_num_tokens", None),
                replay_window=max(layout.window_size, replay_window),
            )
        )
        _validate_encoder_replay_window(
            encoder_replay and kv_cache_config is not None and kv_cache_config.enable_block_reuse,
            replay_window,
            tokens_per_block,
        )
        raw_dtype = (
            kv_cache_config.dtype
            if kv_cache_config is not None
            else getattr(model_config, "extra_attrs", {}).get("kv_cache_dtype", "auto")
        )
        sizes, windows, scratch_groups = _cache_size_layer_components(
            layout,
            range(num_layers),
            replay_window,
            encoder_replay,
            reserve,
            limit,
            remote_tail=bool(
                getattr(model_config, "extra_attrs", {}).get("bounded_replay_on_generation", False)
            ),
            swa_cache_format=resolve_swa_cache_format(raw_dtype),
        )
        draft_specs = layer_specs or ()
        sizes.extend(spec.bytes_per_token() for spec in draft_specs)
        windows.extend(
            _draft_retention_window(
                spec.sliding_window_size, layout.window_size, replay_window, reserve
            )
            for spec in draft_specs
        )
        scratch_groups.extend(
            (ReusePolicy.PRIVATE if replay_window else ReusePolicy.REQUIRED).value
            for _ in draft_specs
        )
        return sizes, windows, scratch_groups

    @classmethod
    def draft_layers_share_pool_group(
        cls,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        tokens_per_block: int,
        spec_config: SpeculativeConfig | None,
        kv_cache_config: KvCacheConfig,
        layer_specs: Sequence[KVCacheLayerSpec],
    ) -> bool:
        """Whether appended layers join existing target lifecycles in the profiling cache."""
        _, windows, policies = cls._cache_sizing_components(
            model_config,
            mapping,
            tokens_per_block=tokens_per_block,
            spec_config=spec_config,
            kv_cache_config=kv_cache_config,
            layer_specs=layer_specs,
        )
        first_draft = len(windows) - len(layer_specs)
        target_lifecycles = set(zip(windows[:first_draft], policies[:first_draft]))
        # CSA2 target layers have no sink tokens. All buffers in one
        # lifecycle share its pool group even when their slot sizes differ.
        return all(
            not spec.num_sink_tokens and (window, policy) in target_lifecycles
            for spec, window, policy in zip(
                layer_specs, windows[first_draft:], policies[first_draft:]
            )
        )

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config,
        mapping,
        *,
        tokens_per_block,
        max_batch_size=0,
        max_num_tokens=0,
        spec_config=None,
        kv_cache_config=None,
        **kwargs,
    ):
        sizes, windows, scratch_groups = cls._cache_sizing_components(
            model_config,
            mapping,
            tokens_per_block=tokens_per_block,
            max_num_tokens=max_num_tokens,
            spec_config=spec_config,
            kv_cache_config=kv_cache_config,
            num_layers=kwargs.get("num_layers"),
            layer_specs=kwargs.get("layer_specs"),
        )
        _, headroom = _get_generation_kv_capacity(
            spec_config, is_draft=kwargs.get("is_draft", False)
        )
        context_size, generation_size, generation_fixed = _estimate_cache_size_components(
            sizes,
            windows,
            tokens_per_block,
            scratch=bool(
                kv_cache_config is not None
                and kv_cache_config.enable_swa_scratch_reuse
                and not kwargs.get("is_draft", False)
            ),
            generation_capacity_headroom=headroom,
            scratch_group_keys=scratch_groups,
        )
        return generation_size, (
            generation_fixed * max_batch_size + (context_size - generation_size) * max_num_tokens
        )
