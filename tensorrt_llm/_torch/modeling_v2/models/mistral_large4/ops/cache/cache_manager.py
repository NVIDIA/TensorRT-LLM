# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache manager for Mistral-Large-4 checkpoints: an fp8_ds_mla latent pool with
cross-layer KV sharing.

The checkpoint names, per layer, the layer whose latent it attends over
(``kv_source_layers``); a layer is a KV *owner* when that is itself. Only owners get
a latent page, so a sharing layer allocates no latent at all and its readers address
its source's page. Every latent row is the fp8_ds_mla token the reference
implementation writes::

    [ 512 x e4m3 NoPE | 4 x fp32 power-of-two tile scale | 64 x bf16 RoPE ]  = 656 B

The indexer K cache is the DSA one (``index_head_dim`` e4m3 + one fp32 scale per key)
on every ``index_sharing == 'full'`` layer, owners and sharers alike. Indexer
pages belong to their logical layers independently of latent ownership.

Bytes per token = owners x 656 + full-indexer layers x 132.
The targets declare this manager (``RuntimeHooks.kv_cache_manager_cls``) in place of the
``DSACacheManagerV2`` the engine resolves for their DSA config, so it requires KV cache
manager V2.
"""

from __future__ import annotations

import inspect
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, List, Optional, Union

import torch

from tensorrt_llm._torch.attention.backends.sparse import offload_kernels
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
    DSACacheManagerV2,
    _get_indexer_k_cache_bytes_per_token,
    derive_indexer_k_cache_layer_mask,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAParams
from tensorrt_llm._torch.attention.backends.sparse.offload import SparseOffloadLayerDescriptor
from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_config
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    DataRole,
    KVCacheManagerConfig,
    LayerId,
    PageIndexMode,
    sparse_resolve_max_cache_entries,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager as NativeKVCacheManagerV2

from .sparse_layout import (
    INDEX_TOPK,
    LOGICAL_MAX_SEQ_LEN,
    MAX_INPUT_TOKENS,
    SELECTION_WIDTH,
    SPARSE_PAGE_TOKENS,
    SUPPORTED_SPARSE_HANDOFF_DEPTHS,
    VERIFY_TOKENS,
    Ml4SparseLayout,
    expected_dspark_manager_max_seq_len,
    plan_sparse_layout,
    resolved_disagg_role,
    scratch_elements,
)

if TYPE_CHECKING:
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, SparseAttentionConfig

    ModelConfig = tensorrt_llm.bindings.ModelConfig

#: The latent row each owner layer stores per token, in bytes.
DIM_NOPE = 512
DIM_ROPE = 64
QUANT_TILE = 128
SCALE_BYTES = DIM_NOPE // QUANT_TILE * 4
ROPE_OFFSET = DIM_NOPE + SCALE_BYTES
TOKEN_BYTES = ROPE_OFFSET + DIM_ROPE * 2  # 656
#: The layout name targets check before they address the pool.
LATENT_LAYOUT = "fp8_ds_mla"
_INDEXER_QUANT_BLOCK = 128


def kv_source_layers(pretrained_config) -> Optional[List[int]]:
    """The checkpoint's per-layer KV source, or None when it shares nothing."""
    sources = getattr(pretrained_config, "kv_source_layers", None)
    if sources is None:
        return None
    return [int(s) for s in sources]


def latent_cache_bytes_per_token(
    sources: List[int], indexer_mask: List[bool], indexer_bytes: int
) -> int:
    """Owners x 656 + full-indexer layers x the indexer bytes."""
    owners = sum(1 for i, s in enumerate(sources) if s == i)
    return owners * TOKEN_BYTES + sum(indexer_mask) * indexer_bytes


def _indexer_bytes(sparse_params: DSAParams) -> int:
    return _get_indexer_k_cache_bytes_per_token(
        sparse_params.index_head_dim,
        _INDEXER_QUANT_BLOCK,
        sparse_params.indexer_k_dtype == "fp4",
    )


def _sparse_cache_config_accepts_multi_query() -> bool:
    try:
        params = inspect.signature(sparse_cache_config).parameters
    except (TypeError, ValueError):
        return False
    return {"max_seq_len", "max_in_flight_tokens", "queries_per_request"} <= set(params)


def _kvcm2_check_accepts_allow_dspark() -> bool:
    try:
        return (
            "allow_dspark"
            in inspect.signature(KVCacheManagerV2._check_sparse_kv_offload_config).parameters
        )
    except (TypeError, ValueError):
        return False


def _transfer_registers_sparse_readiness(transfer_worker_cls: type | None = None) -> bool:
    """True when TransferWorker exposes the KV DRAM sparse registration readiness fence."""
    if transfer_worker_cls is None:
        from tensorrt_llm._torch.disaggregation.native.transfer import TransferWorker

        transfer_worker_cls = TransferWorker
    return callable(getattr(transfer_worker_cls, "_wait_for_kv_dram_registration_readiness", None))


def _ml4_sparse_runtime_prerequisites_missing(*, require_gen_apis: bool) -> list[str]:
    """Return missing cross-component prerequisites for ML4 sparse handoff or GEN offload."""
    from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar

    missing: list[str] = []
    if not callable(getattr(PeerRegistrar, "get_pool_pairs", None)):
        missing.append("PeerRegistrar.get_pool_pairs")
    if not require_gen_apis:
        return missing
    if not (
        hasattr(KVCacheManagerConfig, "sparse_max_in_flight_tokens")
        and hasattr(KVCacheManagerConfig, "sparse_queries_per_request")
    ):
        missing.append(
            "KVCacheManagerConfig.sparse_max_in_flight_tokens / sparse_queries_per_request"
        )
    if not _sparse_cache_config_accepts_multi_query():
        missing.append(
            "sparse_cache_config(..., max_seq_len=..., max_in_flight_tokens=..., "
            "queries_per_request=...)"
        )
    if not callable(getattr(NativeKVCacheManagerV2, "wait_for_sparse_registration", None)):
        missing.append("KVCacheManager.wait_for_sparse_registration")
    if not _transfer_registers_sparse_readiness():
        missing.append("TransferWorker._wait_for_kv_dram_registration_readiness")
    if (
        not hasattr(KVCacheManagerV2, "_supports_dspark_sparse_offload")
        or not _kvcm2_check_accepts_allow_dspark()
    ):
        missing.append("KVCacheManagerV2._supports_dspark_sparse_offload / allow_dspark")
    for name in (
        "merge_verify_selections",
        "merge_and_select_verify_history",
        "gather_sparse_write_slots",
        "remap_verify_slots",
    ):
        if not callable(getattr(offload_kernels, name, None)):
            missing.append(f"offload_kernels.{name}")
    return missing


class MistralLarge4CacheManager(DSACacheManagerV2):
    """DSA cache manager with an owner-only fp8_ds_mla latent pool (see module doc)."""

    latent_layout = LATENT_LAYOUT
    latent_token_bytes = TOKEN_BYTES
    _supports_joint_draft_kv_reuse = False

    # Only a matched pair of CTX/GEN managers may opt into the split transfer
    # layout. Production hooks use the ordinary dense manager on both sides.
    _sparse_handoff_depth: ClassVar[int | None] = None
    _prefetch_sparse_followers: ClassVar[bool] = False
    _supports_dspark_sparse_offload: bool = False

    @classmethod
    def _sparse_layout(
        cls,
        sources: list[int],
        indexers: list[bool],
        sparse: Optional["SparseAttentionConfig"],
    ) -> Ml4SparseLayout | None:
        if sparse is None or sparse.get_kv_cache_offload_config() is None:
            return None
        depth = cls._sparse_handoff_depth
        if depth is None or depth <= 0:
            raise NotImplementedError(
                "ML4 sparse offload requires an integrated SM103 GEN cache and CTX handoff"
            )
        return plan_sparse_layout(sources, indexers, depth=depth)

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: Union[int, List[Optional[int]]],
        head_dim: int,
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config: Optional["DecodingBaseConfig"] = None,
        layer_mask: Optional[List[bool]] = None,
        max_num_tokens: int = 8192,
        model_config: Optional["ModelConfig"] = None,
        max_beam_width: int = 1,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config=None,
        **kwargs,
    ) -> None:
        sources = kv_source_layers(pretrained_config)
        if sparse_attention_config is None and model_config is not None:
            sparse_attention_config = model_config.sparse_attention_config
        indexer_mask = derive_indexer_k_cache_layer_mask(
            sparse_attention_config, pretrained_config, num_layers
        )
        # The routed targets fix this structure (mistral_large4/routing.py): one SELFKONLY
        # 512+64 MLA latent per layer at pp_size 1, sources that own their latent, and an
        # indexer K-cache on every latent-sharing layer.
        assert (
            sources is not None
            and len(sources) == num_layers
            and all(sources[source] == source <= layer for layer, source in enumerate(sources))
            and all(indexer_mask[layer] for layer, source in enumerate(sources) if source != layer)
            and mapping.pp_size == 1
            and kv_cache_type == CacheTypeCpp.SELFKONLY
            and num_kv_heads
            in (1, [1] * num_layers, [1 if s == i else None for i, s in enumerate(sources)])
            and head_dim == DIM_NOPE + DIM_ROPE
        ), "the Mistral-Large-4 latent cache needs the routed targets' layer structure"
        # Separate-draft allocation passes an all-target-layer mask. Physical
        # latent ownership still comes exclusively from kv_source_layers.
        if layer_mask is not None and layer_mask != [True] * len(sources):
            raise NotImplementedError(
                f"{type(self).__name__} derives its layer mask from kv_source_layers"
            )
        if spec_config is not None and (
            not spec_config.spec_dec_mode.is_dspark()
            or spec_config.draft_is_embedded_in_target
            or spec_config._use_shared_kv_cache
        ):
            raise NotImplementedError(
                f"{type(self).__name__} supports DSpark with a separate draft KV pool only"
            )
        owner_heads = [1 if source == layer else None for layer, source in enumerate(sources)]
        requested = getattr(kv_cache_config, "dtype", "auto")
        if dtype != DataType.FP8 or requested not in ("auto", "fp8", "fp8_ds_mla"):
            raise ValueError(
                "the Mistral-Large-4 latent cache is fp8_ds_mla (656 B/token): set "
                "kv_cache_config.dtype to auto (the checkpoint's fp8_kv_cache), fp8 or "
                f"fp8_ds_mla; got dtype={requested!r} ({dtype})"
            )
        if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
            raise ValueError(
                "the fp8_ds_mla latent cache does not support enable_kv_pool_rebalance"
            )
        if requested == "fp8_ds_mla":
            # The generic DSA check for this dtype string describes the SM120 FlashInfer
            # inline-scale pages (576-element head, 64-token pages). This manager owns the
            # 656-byte layout itself and takes any page size, so hand the base the plain
            # FP8 element type.
            kv_cache_config = kv_cache_config.model_copy(update={"dtype": "fp8"})

        self.kv_source_layers = sources
        self.kv_owner_layers = [i for i, s in enumerate(sources) if s == i]
        self.kv_sharer_layers = [i for i, s in enumerate(sources) if s != i]
        self.sparse_layout = self._sparse_layout(sources, indexer_mask, sparse_attention_config)
        self._ml4_verify_tokens = 1
        self._ml4_max_input_tokens = 1
        self._supports_dspark_sparse_offload = False
        self._selection_owners: dict[int, int | None] = {}
        handoff_depth = type(self)._sparse_handoff_depth
        prefetch_followers = bool(type(self)._prefetch_sparse_followers)
        if prefetch_followers and (
            type(handoff_depth) is not int
            or handoff_depth not in SUPPORTED_SPARSE_HANDOFF_DEPTHS
            or self.sparse_layout is None
        ):
            raise NotImplementedError(
                "ML4 sparse follower prefetch requires SM103 DEP GEN sparse offload with "
                f"depth in {SUPPORTED_SPARSE_HANDOFF_DEPTHS} (dense/CTX managers must keep "
                "_prefetch_sparse_followers=False)"
            )
        if handoff_depth is not None:
            role = resolved_disagg_role()
            is_disagg = bool(kwargs.get("is_disagg", False))
            is_draft = bool(kwargs.get("is_draft", False))
            disable_overlap = bool(kwargs.get("disable_overlap_scheduler", False))
            if (
                type(handoff_depth) is not int
                or handoff_depth not in SUPPORTED_SPARSE_HANDOFF_DEPTHS
                or get_sm_version() != 103
                or not mapping.enable_attention_dp
                or mapping.pp_size != 1
                or mapping.has_cp_helix()
                or not is_disagg
                or is_draft
                or tokens_per_block != SPARSE_PAGE_TOKENS
                or max_beam_width != 1
            ):
                raise NotImplementedError(
                    "ML4 sparse handoff needs SM103 DEP disagg, PP1 without Helix, "
                    f"depth in {SUPPORTED_SPARSE_HANDOFF_DEPTHS}, "
                    "32-token pages, single-beam, and non-draft target cache"
                )
            if self.sparse_layout is None:
                # Matched CTX side stays dense: reject non-context or GEN roles and
                # require the split-pool handoff transfer contract on this build.
                ctx_expected_max_seq_len = (
                    expected_dspark_manager_max_seq_len(disable_overlap_scheduler=disable_overlap)
                    if spec_config is not None and spec_config.max_draft_len == VERIFY_TOKENS - 1
                    else LOGICAL_MAX_SEQ_LEN
                )
                if role != "context" or max_seq_len not in (
                    LOGICAL_MAX_SEQ_LEN,
                    ctx_expected_max_seq_len,
                ):
                    raise NotImplementedError(
                        "ML4 sparse handoff dense peer requires TRTLLM_DISAGG_ROLE=context "
                        "and unmodified 1048576 logical context"
                    )
                missing = _ml4_sparse_runtime_prerequisites_missing(require_gen_apis=False)
                if missing:
                    raise NotImplementedError(
                        "ML4 sparse CTX handoff is missing required components: "
                        + ", ".join(missing)
                    )
            else:
                if kwargs.get("is_estimating_kv_cache", False):
                    raise NotImplementedError(
                        "ML4 sparse offload is decode-only and must not run context estimation"
                    )
                if (
                    kwargs.get("kv_connector_manager") is not None
                    or kwargs.get("joint_kv_cache_reuse", False)
                    or getattr(kv_cache_config, "enable_block_reuse", False)
                ):
                    raise NotImplementedError(
                        "ML4 sparse GEN offload does not support KV connectors, block reuse, or "
                        "joint draft reuse"
                    )
                expected_expanded = expected_dspark_manager_max_seq_len(
                    disable_overlap_scheduler=disable_overlap
                )
                if (
                    role != "generation"
                    or max_seq_len not in (LOGICAL_MAX_SEQ_LEN, expected_expanded)
                    or spec_config is None
                    or spec_config.max_draft_len != VERIFY_TOKENS - 1
                    or spec_config.max_total_draft_tokens != VERIFY_TOKENS - 1
                    or not spec_config._allow_separate_draft_kv_cache
                ):
                    raise NotImplementedError(
                        "ML4 sparse offload needs SM103 DEP GEN (TRTLLM_DISAGG_ROLE=generation), "
                        "PP1 without Helix, 32-token pages, 1048576 context (or expanded DSpark "
                        "manager length), single-beam DSpark K=3 and separate dense draft KV"
                    )
                missing = _ml4_sparse_runtime_prerequisites_missing(require_gen_apis=True)
                if missing:
                    raise NotImplementedError(
                        "ML4 sparse GEN decode is missing required components: "
                        + ", ".join(missing)
                    )
                self._ml4_verify_tokens = VERIFY_TOKENS
                self._ml4_max_input_tokens = MAX_INPUT_TOKENS
                self._supports_dspark_sparse_offload = True
                self._selection_owners = self.sparse_layout.selection_owners()

        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=owner_heads,
            head_dim=TOKEN_BYTES,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec_config,
            layer_mask=None,
            max_num_tokens=max_num_tokens,
            model_config=model_config,
            max_beam_width=max_beam_width,
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            **kwargs,
        )
        try:
            actual_owners = [
                layer
                for local, layer in enumerate(self.pp_layers)
                if self.has_buffer(local, Role.KEY)
            ]
            if actual_owners != self.kv_owner_layers:
                raise RuntimeError(f"Physical KEY owners {actual_owners} do not match KV sources")

            if self.sparse_layout is not None:
                if self.is_estimating_kv_cache:
                    raise NotImplementedError(
                        "ML4 sparse offload is decode-only and must not run context estimation"
                    )
                effective_max_seq_len = int(self.max_seq_len)
                if mapping.world_size > 1:
                    effective_max_seq_len = Distributed.get(mapping).allreduce(
                        effective_max_seq_len, op=ReduceOp.MIN
                    )
                if effective_max_seq_len < max_seq_len:
                    raise ValueError(
                        "ML4 sparse pools cannot hold the requested context and DSpark margin"
                    )
                logger.info(
                    f"[{type(self).__name__}] resident={self.sparse_layout.resident} "
                    f"sparse groups={self.sparse_layout.groups} "
                    f"protected={self.sparse_layout.protected} "
                    f"indexers={sum(indexer_mask)} device={self.get_cache_bytes_per_token()} B/token "
                    f"verify={self._ml4_verify_tokens} capacity={self._ml4_max_input_tokens} "
                    f"prefetch_followers={prefetch_followers} "
                    f"manager_max_seq_len={self.max_seq_len}"
                )
                return
            if handoff_depth is not None and not self.is_estimating_kv_cache:
                effective_max_seq_len = int(self.max_seq_len)
                if mapping.world_size > 1:
                    effective_max_seq_len = Distributed.get(mapping).allreduce(
                        effective_max_seq_len, op=ReduceOp.MIN
                    )
                if effective_max_seq_len < max_seq_len:
                    raise ValueError(
                        "ML4 sparse handoff CTX pools cannot hold the requested 1048576 logical "
                        "context"
                    )
        except BaseException:
            self.shutdown()
            raise

        logger.info(
            f"[{type(self).__name__}] {len(self.kv_owner_layers)} latent owners x "
            f"{TOKEN_BYTES} B + {sum(indexer_mask)} indexer layers x "
            f"{self.get_layer_bytes_per_token(0, Role.INDEX_KEY)} B = "
            f"{self.get_cache_bytes_per_token()} B/token; "
            f"sharers {self.kv_sharer_layers} read their source's latent"
        )

    def get_disagg_pool_view_partition(
        self, layer_id: LayerId, role: DataRole
    ) -> tuple[str, int] | None:
        """Keep replicated index keys together even on layers with zero latent heads."""
        partition = super().get_disagg_pool_view_partition(layer_id, role)
        if role == Role.INDEX_KEY and partition is not None:
            return partition[0], 0
        return partition

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        """Count only the resident latent and index keys in the device estimate."""
        if data_role == Role.ALL and self.sparse_layout is not None:
            layer = self.pp_layers[local_layer_idx]
            latent = TOKEN_BYTES if layer in self.sparse_layout.resident else 0
            if self._indexer_k_cache_layer_mask[layer]:
                return latent + self.get_layer_bytes_per_token(local_layer_idx, Role.INDEX_KEY)
            return latent
        return super().get_layer_bytes_per_token(local_layer_idx, data_role)

    def _build_cache_config(self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        if self.sparse_layout is None:
            return super()._build_cache_config(config)
        if (
            self._sparse_kv_offload is None
            or self._sparse_offload_topk != INDEX_TOPK
            or self.use_fp4
        ):
            raise ValueError("ML4 sparse decode requires FP8 index keys and top-2048 selection")
        max_in_flight_tokens = max(
            int(getattr(config, "sparse_max_in_flight_tokens", 1)),
            self._ml4_max_input_tokens,
        )
        queries_per_request = max(
            int(getattr(config, "sparse_queries_per_request", 1)),
            self._ml4_verify_tokens,
        )
        layers = []
        for layer in config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                layers.append(layer)
                continue
            model_layer = self.pp_layers[int(layer.layer_id)]
            if model_layer not in self._selection_owners:
                layers.append(layer)
                continue
            # Negative IDs are disjoint from native, compacted layer IDs.
            owner = self._selection_owners[model_layer]
            sparse_layer = copy(layer)
            sparse_layer.sparse_cache = sparse_cache_config(
                num_selected_units=self._sparse_offload_topk,
                unit_tokens=1,
                tokens_per_block=config.tokens_per_block,
                max_seq_len=self.max_seq_len,
                gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
                max_in_flight_tokens=max_in_flight_tokens,
                selection_id=None if owner is None else -(owner + 1),
                queries_per_request=queries_per_request,
                max_resolvable_entries=sparse_resolve_max_cache_entries,
            )
            buffers = sparse_layer.buffers
            keys = [buffer for buffer in buffers if buffer.role == Role.KEY]
            if len(keys) != 1 or keys[0].size != config.tokens_per_block * TOKEN_BYTES:
                raise ValueError("ML4 sparse KEY must be a packed fp8_ds_mla page")
            keys[0].is_sparse = True
            sparse_layer.buffers = buffers
            layers.append(sparse_layer)
        return replace(
            config,
            layers=layers,
            sparse_max_in_flight_tokens=max_in_flight_tokens,
            sparse_queries_per_request=queries_per_request,
        )

    def get_sparse_offload_scratch_bytes(self, config: KVCacheManagerConfig) -> int:
        """Charge one model workspace in addition to the DSA metadata copies."""
        shared = super().get_sparse_offload_scratch_bytes(config)
        if self.sparse_layout is None:
            return shared
        return shared + sum(scratch_elements(self.max_batch_size)) * torch.int32.itemsize

    def get_sparse_offload_descriptors(self) -> dict[int, SparseOffloadLayerDescriptor]:
        """Describe the host-backed KEYs only, using the same groups as the native config."""
        if self.sparse_layout is None:
            return super().get_sparse_offload_descriptors()
        if self.mixed_precision_high_dtype is not None:
            raise NotImplementedError("ML4 sparse offload requires uniform fp8_ds_mla rows")
        layout = self._sparse_arena_layout()
        return {
            layer: self._build_sparse_offload_descriptor(
                layout,
                self.layer_offsets[layer],
                Role.KEY,
                unit_tokens=1,
                selection_owner=owner,
                name=f"ML4 layer {layer}",
            )
            for layer, owner in self._selection_owners.items()
        }

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        if self.sparse_layout is not None:
            # Both the exported pointer and the shared index scale must be
            # anchored to the first physical GPU row. Pool iteration order
            # can put host memory or an interior row first.
            if self.num_pools != 1:
                raise ValueError("ML4 sparse decode requires a single attention life cycle")
            rows = {}
            for layer in self.sparse_layout.resident:
                local = self.layer_offsets[layer]
                converter = self.impl.get_page_index_converter(local, Role.KEY)
                if (
                    self.impl.is_sparse(local, Role.KEY)
                    or int(converter.expansion) != 1
                    or int(converter.scale) != len(self.sparse_layout.resident)
                ):
                    raise ValueError("Invalid ML4 resident KEY page mapping")
                rows[int(converter.layer_offset)] = local
            if set(rows) != set(range(len(self.sparse_layout.resident))):
                raise ValueError("ML4 resident KEY rows must cover the GPU pool exactly once")
            self._pool_layer_ids_by_role[0, Role.KEY] = rows[0]
        super()._prepare_page_table_tensor(index_mapper_capacity)

    def _kv_pool_mapping_offset(
        self, layer_id: LayerId, layer_group_id: int, key_base_addr: int
    ) -> int:
        source = self.kv_source_layers[self.pp_layers[int(layer_id)]]
        if source in self._selection_owners:
            # This mapping has one entry for every layer. Only dense layers
            # consume it. A sparse writer addresses Batch arena slots instead.
            return 0
        return super()._kv_pool_mapping_offset(
            self.layer_offsets[source], layer_group_id, key_base_addr
        )

    @property
    def blocks_in_primary_pool(self) -> int:
        """Use the resident pool's row zero even when layer zero is offloaded."""
        if self.sparse_layout is None:
            return super().blocks_in_primary_pool
        anchor = self._pool_layer_ids_by_role[0, Role.KEY]
        upper = self.impl.get_page_index_upper_bound(anchor, Role.KEY)
        blocks, remainder = divmod(upper, len(self.sparse_layout.resident))
        if remainder:
            raise ValueError("Incomplete GPU slot in the ML4 resident pool")
        return blocks

    def get_unique_primary_pool(self) -> torch.Tensor:
        """Return the contiguous resident latent pool in physical owner order."""
        if self._unique_primary_pool is not None:
            return self._unique_primary_pool
        owners = self.kv_owner_layers if self.sparse_layout is None else self.sparse_layout.resident
        key_buffers = [buffer for buffer in self.impl.all_buffer_ids if buffer.role == Role.KEY]
        if self.sparse_layout is not None:
            resident = {self.layer_offsets[layer] for layer in owners}
            key_buffers = [buf for buf in key_buffers if buf.layer_id in resident]
        pages = self.impl.get_aggregated_pages(key_buffers)
        if len(pages) != 1:
            raise ValueError("ML4 latent kernels require a single contiguous KEY pool")
        page = pages[0]
        if self.sparse_layout is not None:
            anchor = self._pool_layer_ids_by_role[0, Role.KEY]
            base = self.impl.get_mem_pool_base_address(anchor, Role.KEY, PageIndexMode.SHARED)
            if page.base != base:
                raise ValueError("ML4 dense page and page table have different origins")
        bytes_per_slot = len(owners) * self.tokens_per_block * TOKEN_BYTES
        if (
            int(page.size) != bytes_per_slot
            or int(page.stride) != bytes_per_slot
            or any(int(buffer.expansion) != 1 for buffer in page.buffers)
        ):
            raise ValueError("ML4 latent kernels require packed, unexpanded KEY pages")
        # The descriptor supplies the pool's physical origin. Logical layers
        # address their source's row through the page-index converter.
        self._unique_primary_pool = convert_to_torch_tensor(
            TensorWrapper(
                page.base,
                self.dtype,
                [self.blocks_in_primary_pool, len(owners), 1, self.tokens_per_block * TOKEN_BYTES],
            )
        )
        return self._unique_primary_pool

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config: "ModelConfig",
        mapping: Mapping,
        num_layers: Optional[int] = None,
        **kwargs,
    ) -> int:
        """Device bytes per token, including index keys on host-backed layers."""
        config = model_config.pretrained_config
        sources = kv_source_layers(config)
        if sources is None or num_layers is not None:
            raise ValueError("the Mistral-Large-4 cache is sized from its own kv_source_layers")
        sparse = model_config.sparse_attention_config
        indexer_mask = derive_indexer_k_cache_layer_mask(sparse, config, len(sources))
        layout = cls._sparse_layout(sources, indexer_mask, sparse)
        if layout is not None:
            params = sparse.to_sparse_params(pretrained_config=config)
            return len(layout.resident) * TOKEN_BYTES + sum(indexer_mask) * _indexer_bytes(params)
        return latent_cache_bytes_per_token(
            sources, indexer_mask, _indexer_bytes(sparse.to_sparse_params(pretrained_config=config))
        )

    # ---- accessors the targets read ----

    def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
        """Return a non-owning byte view and the KEY row origin within each lease.

        Batch numbers sparse buffers in config order within each physical
        pool. Host-page offsets and model layer numbers do not index cells.
        """
        descriptors = self._sparse_offload_descriptors
        if not descriptors or descriptors.keys() != self._selection_owners.keys():
            raise ValueError("Incomplete ML4 sparse arena descriptors")
        layout = self._sparse_arena_layout()
        first = next(iter(descriptors.values()))
        base = first.arena_base_addresses[first.data_buffer_index]
        rows = first.arena_row_counts[first.data_buffer_index]
        count = len(descriptors)
        stride, remainder = divmod(rows, layout.max_leases * count)
        if remainder or stride < self._ml4_max_input_tokens + SELECTION_WIDTH:
            raise ValueError("Invalid ML4 arena extent")
        origins = {}
        for layer, desc in descriptors.items():
            if (
                desc.unit_tokens != 1
                or len(desc.buffer_ids) != 1
                or desc.group_id != first.group_id
                or desc.arena_base_addresses != (base,)
                or desc.arena_row_counts != (rows,)
                or desc.selection_owner != self._selection_owners[layer]
            ):
                raise ValueError("ML4 needs one shared arena with one KEY buffer per owner")
            pool_size, position = layout.positions[desc.buffer_ids[desc.data_buffer_index]]
            if pool_size != count:
                raise ValueError("Inconsistent ML4 sparse pool size")
            origins[layer] = position * stride
        if set(origins.values()) != set(range(0, count * stride, stride)):
            raise ValueError("Overlapping or missing ML4 sparse arena rows")
        logger.info(
            f"[ML4 GEN] KEY arena origins={origins} slots_per_layer={stride} "
            f"leases={layout.max_leases} selected={SELECTION_WIDTH} "
            f"model_scratch_bytes={sum(scratch_elements(layout.max_leases)) * torch.int32.itemsize}"
        )
        arena = convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [rows, 1, 1, TOKEN_BYTES]))
        return arena, origins

    def latent_pool_row(self, layer_idx: int) -> int:
        """The latent page row (0..owners-1) layer `layer_idx` reads: its source's."""
        if self.kv_source_layers[layer_idx] in self._selection_owners:
            raise ValueError(f"Layer {layer_idx} has no resident latent row")
        source = self.layer_offsets[self.kv_source_layers[layer_idx]]
        return self.get_primary_pool_page_index_params(source)[1]

    def get_latent_pool(self) -> torch.Tensor:
        """The whole latent pool as uint8 `[blocks, owners, tokens_per_block, 656]`;
        the token at position p of a request whose block-table entry is b lives, for
        layer L, at `[b, latent_pool_row(L), p % tokens_per_block]`."""
        pool = self.get_unique_primary_pool()
        return pool.view(torch.uint8).view(
            pool.shape[0], pool.shape[1], self.tokens_per_block, TOKEN_BYTES
        )
