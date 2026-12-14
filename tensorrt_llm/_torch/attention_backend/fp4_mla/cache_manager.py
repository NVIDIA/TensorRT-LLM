# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV Cache Manager V2 specialization for NVFP4 MLA cache state."""

import math
import os
from dataclasses import dataclass, replace
from types import MethodType
from typing import Iterable, List, Optional

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.kimi_k3_cache_policy import get_kimi_k3_fp8_kv_layer_ids
from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType, KVCacheManager
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    DataRole,
    KVCacheDesc,
    LayerId,
    PageIndexMode,
)

from . import (
    _FP4_MLA_CUTEDSL_BACKEND,
    _FP4_MLA_K_RESIDUAL_BACKENDS,
    FP4_BLOCK_SIZE,
    FP4_MLA_DATA_FREE_SCALES,
    FP4_MLA_K_RESIDUAL_DIM,
    FP4_MLA_TOKENS_PER_BLOCK,
    HP_BLOCK_SIZE,
    Fp4MlaVLayout,
    _fp4_mla_attention_backend,
    fp4_mla_scale_mode_name,
    get_fp4_mla_v_scale_pool_size,
    resolve_fp4_mla_v_layout,
    validate_fp4_mla_data_free_scales,
)


@dataclass(frozen=True)
class Fp4MlaPageTableSpec:
    """Stable page-table conversion contract consumed by FP4 MLA kernels."""

    cache_pool_id: int
    cache_page_index_scale: int
    hp_pool_id: int
    hp_page_index_scale: int
    hp_is_paged: bool = True


class Fp4MlaV2CacheLayoutPolicy:
    """FP4 MLA storage policy for a KV cache manager V2 lifecycle.

    K, K block scales, V scales, and optional packed V share one full-history
    lifecycle. Each model layer also has a virtual sliding layer whose page is
    a compact ``16 + max_rewind`` BF16 ring. The HP role therefore follows V2
    allocation, rewind, prefix, and disaggregated-transfer lifecycles without
    storing BF16 values for the full sequence.

    ``Fp4MlaKVCacheManagerV2`` applies this policy directly for pure MLA
    models. Hybrid linear-attention managers compose the same policy with
    their SSM lifecycle and forward only attention-layout operations here.
    """

    def __init__(self, *args, **kwargs) -> None:
        kv_cache_config = args[0] if args else kwargs.get("kv_cache_config")
        dtype = kwargs.get("dtype", DataType.HALF)
        kv_cache_type = args[1] if len(args) > 1 else kwargs.get("kv_cache_type")
        kv_cache_config = self.configure_manager(
            self,
            kv_cache_config,
            kv_cache_type,
            dtype=dtype,
            tokens_per_block=kwargs.get("tokens_per_block"),
            head_dim=kwargs.get("head_dim"),
            pretrained_config=kwargs.get("pretrained_config"),
            spec_config=kwargs.get("spec_config"),
            is_disagg=kwargs.get("is_disagg", False),
        )
        if args:
            args = (kv_cache_config, *args[1:])
        else:
            kwargs["kv_cache_config"] = kv_cache_config

        super().__init__(*args, **kwargs)
        self.finalize_manager(self)

    @staticmethod
    def configure_manager(
        manager,
        kv_cache_config,
        kv_cache_type,
        *,
        dtype: DataType,
        tokens_per_block: Optional[int],
        head_dim: Optional[int],
        pretrained_config=None,
        spec_config=None,
        is_disagg: bool = False,
        reuse_ends_at_snapshots: bool = False,
    ):
        """Validate and install FP4 MLA layout state before V2 construction.

        ``reuse_ends_at_snapshots``: the caller prunes every reuse match to a
        committed snapshot endpoint (hybrid recurrent-state managers do), so
        partial-block reuse can stay enabled.

        TODO: the V2 radix tree matches HP ring pages by prefix coverage, but a
        ring is exact only at the endpoint that wrote it. A snapshot whose
        endpoint a longer sibling block already covers keeps that sibling's ring
        page, so a later resume there reads another endpoint's tile tokens. Ring
        pages need exact-endpoint matching, like recurrent-state snapshots.
        """
        if dtype != DataType.NVFP4 or kv_cache_type != CacheTypeCpp.SELFKONLY:
            raise ValueError("Fp4MlaKVCacheManagerV2 requires NVFP4 SELFKONLY cache storage.")
        if kv_cache_config is None or kv_cache_config.dtype not in ("auto", "nvfp4"):
            raise ValueError("Fp4MlaKVCacheManagerV2 requires KvCacheConfig.dtype='nvfp4'.")
        if kv_cache_config.enable_swa_scratch_reuse:
            raise ValueError("FP4 MLA V2 native HP pages do not support enable_swa_scratch_reuse.")

        config_updates = {}
        if kv_cache_config.dtype == "auto":
            config_updates["dtype"] = "nvfp4"
        if kv_cache_config.enable_partial_reuse and not reuse_ends_at_snapshots:
            # A context that resumes inside a 16-token quantization tile
            # requantizes it from the HP ring. A committed endpoint (a prompt
            # end or a snapshot point) keeps its block's ring page, but a
            # partial match can end anywhere inside a full block, whose ring
            # holds other tokens. Keep full-block reuse and disable only
            # partial-block matches.
            config_updates["enable_partial_reuse"] = False
        if config_updates:
            kv_cache_config = kv_cache_config.model_copy(update=config_updates)
        if "enable_partial_reuse" in config_updates:
            logger.info(
                "FP4 MLA KV cache manager V2 disables partial block reuse: only "
                "committed endpoints keep the HP ring of their open 16-token tile."
            )
        if tokens_per_block != FP4_MLA_TOKENS_PER_BLOCK:
            raise ValueError(
                "FP4 MLA V2 requires tokens_per_block="
                f"{FP4_MLA_TOKENS_PER_BLOCK}, got {tokens_per_block}."
            )
        if not isinstance(head_dim, int) or head_dim <= FP4_MLA_K_RESIDUAL_DIM:
            raise ValueError(f"FP4 MLA V2 requires a positive scalar MLA head_dim, got {head_dim}.")

        manager.mla_v_scale_head_dim = int(
            getattr(pretrained_config, "kv_lora_rank", head_dim - FP4_MLA_K_RESIDUAL_DIM)
        )
        if not 0 < manager.mla_v_scale_head_dim < head_dim:
            raise ValueError(
                "FP4 MLA V2 requires kv_lora_rank in (0, head_dim), got "
                f"{manager.mla_v_scale_head_dim} and {head_dim}."
            )

        manager._fp8_mla_global_layer_ids = get_kimi_k3_fp8_kv_layer_ids(
            pretrained_config, nvfp4_enabled=True
        )
        if manager._fp8_mla_global_layer_ids:
            logger.info(
                "Kimi K3 MLA layers using FP8 KV-cache fallback: "
                f"{sorted(manager._fp8_mla_global_layer_ids)}."
            )
        manager._fp4_mla_storage_backend = _fp4_mla_attention_backend()
        if manager._fp4_mla_storage_backend not in _FP4_MLA_K_RESIDUAL_BACKENDS:
            raise ValueError(
                "Fp4MlaKVCacheManagerV2 supports only the triton and cutedsl "
                f"backends, got {manager._fp4_mla_storage_backend!r}."
            )
        manager.fp4_mla_k_residual_dim = (
            FP4_MLA_K_RESIDUAL_DIM
            if manager._fp4_mla_storage_backend in _FP4_MLA_K_RESIDUAL_BACKENDS
            else 0
        )
        # The launcher propagates the worker role to every MPI rank. Only
        # dedicated CTX workers can omit the generation-only V cache.
        manager.fp4_mla_context_only_cache = (
            is_disagg and os.getenv("TRTLLM_DISAGG_ROLE") == "context"
        )
        # Resolved once: the cache update and the decode read it from here.
        manager.fp4_mla_v_layout = resolve_fp4_mla_v_layout(
            manager._fp4_mla_storage_backend, context_only=manager.fp4_mla_context_only_cache
        )
        if FP4_MLA_DATA_FREE_SCALES:
            validate_fp4_mla_data_free_scales(
                manager._fp4_mla_storage_backend,
                context_only=manager.fp4_mla_context_only_cache,
            )
            # Sent to the disaggregated peers, which must store their pages the same way.
            manager.fp4_mla_scale_mode = fp4_mla_scale_mode_name()
        # Only a dual-copy CuTe DSL cache stores the V^T sidecar (MLA_V_PACKED).
        manager.mla_v_head_dim = (
            manager.mla_v_scale_head_dim
            if manager._fp4_mla_storage_backend == _FP4_MLA_CUTEDSL_BACKEND
            and manager.fp4_mla_v_layout is Fp4MlaVLayout.DUAL_COPY
            and not manager.fp4_mla_context_only_cache
            else None
        )
        logger.info(
            f"FP4 MLA KV cache V layout: {manager.fp4_mla_v_layout.value} "
            f"(backend {manager._fp4_mla_storage_backend}, context-only "
            f"{manager.fp4_mla_context_only_cache}, V^T sidecar "
            f"{manager.mla_v_head_dim is not None})."
        )
        max_rewind_len = int(spec_config.tokens_per_gen_step - 1) if spec_config else 0
        manager._fp4_mla_hp_pool_size = HP_BLOCK_SIZE + max_rewind_len
        manager._fp4_mla_view_cache = {}
        manager._attention_cache_layout_policy = Fp4MlaV2CacheLayoutPolicy
        Fp4MlaV2CacheLayoutPolicy.install_manager_capabilities(manager)
        return kv_cache_config

    @staticmethod
    def install_manager_capabilities(manager) -> None:
        """Attach attention-layout hooks to a non-policy lifecycle manager."""
        if isinstance(manager, Fp4MlaV2CacheLayoutPolicy):
            return
        method_names = (
            "_fp8_mla_local_layer_indices",
            "_fp4_mla_local_layer_indices",
            "_fp4_mla_compact_layer_idx",
            "_fp8_mla_bytes_per_token",
            "_get_buffer_roles_for_layer",
            "_storage_head_dim",
            "get_buffers",
            "get_kv_cache_dtype",
            "get_kv_cache_num_blocks",
            "_v_scale_bytes_per_page",
            "_v_packed_bytes_per_page",
            "_hp_bytes_per_page",
            "get_layer_bytes_per_token",
            "_extra_buffers_per_layer",
            "_hp_window_straddle_constraint",
            "_prepare_page_table_tensor",
            "_validate_fp4_mla_layer_groups",
            "get_fp4_mla_page_table_spec",
            "_role_encoded_page_capacity",
            "_role_view",
            "get_fp4_mla_cache_buffers",
            "_iter_fp4_mla_physical_pool_views",
            "_all_layer_role_view",
            "_role_pool_base_view",
            "get_mla_v_scale_pool",
            "get_mla_v_scale_pool_base",
            "get_mla_v_scale_page_offset",
            "get_mla_v_packed_pool",
            "get_mla_v_packed_pool_base",
            "get_mla_v_packed_page_offset",
            "get_fp4_mla_hp_pool",
            "get_disagg_role_mapper_kinds",
            "get_disagg_transfer_roles",
            "get_disagg_global_layer_ids",
            "_get_runtime_cache_size_layer_components",
            "_get_generation_request_capacity",
        )
        for method_name in method_names:
            method = getattr(Fp4MlaV2CacheLayoutPolicy, method_name)
            setattr(manager, method_name, MethodType(method, manager))

    @staticmethod
    def finalize_manager(manager) -> None:
        """Validate allocated pools and initialize derived FP4 state."""
        Fp4MlaV2CacheLayoutPolicy._validate_fp4_mla_layer_groups(manager)
        # Partial pages leave unused V-scale tiles untouched while the
        # fixed-width PV path can load the complete scale page. Match V1's
        # deterministic initialization before any warmup or graph capture.
        with torch.cuda.stream(manager._stream):
            v_scale = Fp4MlaV2CacheLayoutPolicy.get_mla_v_scale_pool_base(manager)
            if v_scale is not None:
                v_scale.zero_()
        manager._stream.synchronize()

    def _fp8_mla_local_layer_indices(self) -> list[int]:
        fallback_layers = getattr(self, "_fp8_mla_global_layer_ids", frozenset())
        is_linear_layer = getattr(self, "_is_local_mamba_layer", None)
        return [
            local_layer
            for local_layer in range(self.num_local_layers)
            if self.pp_layers[local_layer] in fallback_layers
            and (not callable(is_linear_layer) or not is_linear_layer(local_layer))
        ]

    def _fp4_mla_local_layer_indices(self) -> list[int]:
        fallback_layers = set(self._fp8_mla_local_layer_indices())
        is_linear_layer = getattr(self, "_is_local_mamba_layer", None)
        return [
            local_layer
            for local_layer in range(self.num_local_layers)
            if local_layer not in fallback_layers
            and (not callable(is_linear_layer) or not is_linear_layer(local_layer))
        ]

    def _fp4_mla_compact_layer_idx(self, local_layer: int) -> int:
        try:
            return self._fp4_mla_local_to_compact[local_layer]
        except KeyError as error:
            raise ValueError(
                f"Local layer {local_layer} is not an FP4 MLA attention layer."
            ) from error

    def _fp8_mla_bytes_per_token(self, local_layer_idx: int) -> int:
        return (
            self.num_kv_heads_per_layer[local_layer_idx]
            * self.head_dim_per_layer[local_layer_idx]
            * torch.empty((), dtype=torch.float8_e4m3fn).element_size()
        )

    def _get_buffer_roles_for_layer(self, local_layer_idx: int) -> List[DataRole]:
        if local_layer_idx in self._fp8_mla_local_layer_indices():
            return [Role.KEY]
        return KVCacheManagerV2._get_buffer_roles_for_layer(self, local_layer_idx)

    def get_buffers(self, layer_idx: int, kv_layout: str = "NHD") -> Optional[torch.Tensor]:
        """Return the layer's primary paged-cache view.

        FP8 fallback layers use a buffer role and physical page geometry that
        differ from the manager-wide NVFP4 layout. Construct their view from
        the role descriptor directly so FMHA dispatch observes the same FP8
        dtype and logical shape as an all-FP8 cache manager.
        """
        local_layer = self.layer_offsets[layer_idx]
        if self._is_standalone_draft_layer(local_layer):
            return self.get_draft_buffers(self.draft_layer_ids.index(layer_idx), kv_layout)
        is_linear_layer = getattr(self, "_is_local_mamba_layer", None)
        if callable(is_linear_layer) and is_linear_layer(local_layer):
            return None
        if local_layer not in self._fp8_mla_local_layer_indices():
            return KVCacheManagerV2.get_buffers(self, layer_idx, kv_layout)
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")

        page_shape = (
            (
                self.kv_factor,
                self.tokens_per_block,
                self.num_kv_heads_per_layer[local_layer],
                self.head_dim_per_layer[local_layer],
            )
            if kv_layout == "NHD"
            else (
                self.kv_factor,
                self.num_kv_heads_per_layer[local_layer],
                self.tokens_per_block,
                self.head_dim_per_layer[local_layer],
            )
        )
        return self._role_view(
            LayerId(local_layer),
            Role.KEY,
            torch.float8_e4m3fn,
            page_shape,
        )

    def get_kv_cache_dtype(self, layer_idx: Optional[int] = None) -> DataType:
        if layer_idx is None:
            return self.dtype
        local_layer = self.layer_offsets[layer_idx]
        if self._is_standalone_draft_layer(local_layer):
            return self.dtype_per_layer[local_layer]
        if local_layer in self._fp8_mla_local_layer_indices():
            return DataType.FP8
        return self.dtype

    def get_kv_cache_num_blocks(self, layer_idx: int) -> int:
        local_layer = self.layer_offsets[layer_idx]
        if local_layer in self._fp8_mla_local_layer_indices():
            manager_layer = LayerId(local_layer)
        else:
            manager_layer = self._cache_manager_layer_ids[
                self._fp4_mla_compact_layer_idx(local_layer)
            ]
        return self._role_encoded_page_capacity(manager_layer, Role.KEY)

    @property
    def blocks_in_primary_pool(self) -> int:
        return self._role_encoded_page_capacity(self._cache_manager_layer_ids[0], Role.KEY)

    def _storage_head_dim(self, local_layer_idx: int) -> int:
        return self.head_dim_per_layer[local_layer_idx] + self.fp4_mla_k_residual_dim

    def _v_scale_bytes_per_page(self) -> int:
        if self.fp4_mla_context_only_cache:
            return 0
        return get_fp4_mla_v_scale_pool_size(self.mla_v_scale_head_dim, self.tokens_per_block)

    def _v_packed_bytes_per_page(self) -> int:
        if self.mla_v_head_dim is None:
            return 0
        return self.mla_v_head_dim * (self.tokens_per_block // 2)

    def _hp_bytes_per_page(self, local_layer_idx: int) -> int:
        return (
            self._fp4_mla_hp_pool_size
            * self.head_dim_per_layer[local_layer_idx]
            * torch.empty((), dtype=torch.bfloat16).element_size()
        )

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole):
        if local_layer_idx in self._fp8_mla_local_layer_indices():
            if data_role in (Role.KEY, Role.ALL):
                return self._fp8_mla_bytes_per_token(local_layer_idx)
            raise ValueError(f"Invalid FP8 MLA V2 data role: {data_role}")
        if local_layer_idx not in self._fp4_mla_local_layer_indices():
            return KVCacheManagerV2.get_layer_bytes_per_token(self, local_layer_idx, data_role)
        storage_head_dim = self._storage_head_dim(local_layer_idx)
        role_sizes = {
            Role.KEY: math.ceil(storage_head_dim / 2),
            Role.KEY_BLOCK_SCALE: math.ceil(storage_head_dim / FP4_BLOCK_SIZE),
            Role.MLA_V_SCALE: math.ceil(self._v_scale_bytes_per_page() / self.tokens_per_block),
            Role.MLA_V_PACKED: math.ceil(self._v_packed_bytes_per_page() / self.tokens_per_block),
            Role.MLA_HP_TAIL: math.ceil(
                self._hp_bytes_per_page(local_layer_idx) / self.tokens_per_block
            ),
        }
        if data_role == Role.ALL:
            roles = [Role.KEY, Role.KEY_BLOCK_SCALE, Role.MLA_V_SCALE]
            if self.mla_v_head_dim is not None:
                roles.append(Role.MLA_V_PACKED)
            return sum(role_sizes[role] for role in roles)
        if data_role not in role_sizes or role_sizes[data_role] <= 0:
            raise ValueError(f"Invalid FP4 MLA V2 data role: {data_role}")
        return role_sizes[data_role]

    def _extra_buffers_per_layer(
        self, *, tokens_per_block: int
    ) -> Optional[dict[int, List[BufferConfig]]]:
        result = {}
        for local_layer in self._fp4_mla_local_layer_indices():
            buffers = []
            if not self.fp4_mla_context_only_cache:
                buffers.append(
                    BufferConfig(
                        role=Role.MLA_V_SCALE,
                        size=self._v_scale_bytes_per_page(),
                    )
                )
            if self.mla_v_head_dim is not None:
                buffers.append(
                    BufferConfig(
                        role=Role.MLA_V_PACKED,
                        size=self._v_packed_bytes_per_page(),
                    )
                )
            result[local_layer] = buffers
        return result

    def _build_cache_config(self, config):
        cache_layers = list(config.layers)
        fp8_local_layers = self._fp8_mla_local_layer_indices()
        fp4_local_layers = self._fp4_mla_local_layer_indices()
        if not fp4_local_layers:
            raise ValueError("FP4 MLA V2 layout requires at least one local attention layer.")
        self._fp8_mla_manager_layer_ids = [LayerId(local_layer) for local_layer in fp8_local_layers]
        if fp8_local_layers:
            fp8_lifecycle_window = (
                self.max_seq_len + self.num_extra_kv_tokens + self._kv_reserve_draft_tokens + 1
            )
            for local_layer in fp8_local_layers:
                cache_layers[local_layer] = AttentionLayerConfig(
                    layer_id=LayerId(local_layer),
                    buffers=[
                        BufferConfig(
                            role=Role.KEY,
                            size=self._fp8_mla_bytes_per_token(local_layer) * self.tokens_per_block,
                        )
                    ],
                    # A distinct, non-evicting lifecycle gives FP8 pages their
                    # own attention-op pool without changing the model window.
                    sliding_window_size=fp8_lifecycle_window,
                    num_sink_tokens=None,
                )
        self._fp4_mla_local_to_compact = {
            local_layer: compact_layer for compact_layer, local_layer in enumerate(fp4_local_layers)
        }
        self._fp4_mla_compact_to_local = fp4_local_layers
        self._cache_manager_layer_ids = [LayerId(i) for i in fp4_local_layers]
        self._hp_manager_layer_ids = []
        for local_layer in fp4_local_layers:
            layer_id = LayerId(len(cache_layers))
            self._hp_manager_layer_ids.append(layer_id)
            cache_layers.append(
                AttentionLayerConfig(
                    layer_id=layer_id,
                    buffers=[
                        BufferConfig(
                            role=Role.MLA_HP_TAIL,
                            size=self._hp_bytes_per_page(local_layer),
                        )
                    ],
                    sliding_window_size=self._fp4_mla_hp_pool_size,
                    num_sink_tokens=None,
                )
            )
        return replace(
            config,
            layers=cache_layers,
            constraints=[
                *config.constraints,
                self._hp_window_straddle_constraint(config.tokens_per_block),
            ],
        )

    def _hp_window_straddle_constraint(self, tokens_per_block: int) -> BatchDesc:
        """Floor the HP ring pool at two slots per resident generation request.

        The HP lifecycle is a sliding window of ``16 + max_rewind`` tokens over
        ``tokens_per_block``-token blocks. A request holds one HP slot while that window
        (plus the verification round the allocation runs ahead) lies inside one block and
        two while it straddles a block boundary, which is about one decode step in five
        for 128-token blocks. Sizing the pool from the typical step alone weighs the ring
        at a few thousandths of the pool bytes, so its share rounded up to a single 32 MiB
        allocation granule: 69 slots for 64 requests. With every request at a long context
        part of the batch could not be scheduled (admission fell further when the requests
        crossed a block boundary together) while the page pools sat partly empty.
        One slot is ``local layers x (16 + max_rewind) x head_dim x 2`` B (0.48 MB for the 22
        FP4 layers of Kimi K3), so the second slot per request costs a few tens of MB.
        """
        return BatchDesc(
            [
                KVCacheDesc(
                    capacity=tokens_per_block + self._fp4_mla_hp_pool_size,
                    history_length=tokens_per_block,
                )
            ]
            * self._get_generation_request_capacity()
        )

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        cache_layer = self._cache_manager_layer_ids[0]
        hp_layer = self._hp_manager_layer_ids[0]
        cache_pool_id = int(self.impl.get_layer_group_id(cache_layer))
        hp_pool_id = int(self.impl.get_layer_group_id(hp_layer))
        if cache_pool_id == hp_pool_id:
            raise RuntimeError("FP4 MLA full-history and HP state must use distinct lifecycles.")
        fp8_pool_id = None
        if self._fp8_mla_manager_layer_ids:
            fp8_layer = self._fp8_mla_manager_layer_ids[0]
            fp8_pool_id = int(self.impl.get_layer_group_id(fp8_layer))
            if fp8_pool_id in (cache_pool_id, hp_pool_id):
                raise RuntimeError("FP4 MLA, FP8 MLA, and HP state must use distinct lifecycles.")

        num_pools = len(self.impl.layer_grouping)
        pool_pointers = [[[0, 0], [0, 0]] for _ in range(num_pools)]
        pool_pointers[cache_pool_id] = [
            [
                int(self.impl.get_mem_pool_base_address(cache_layer, Role.KEY)),
                int(self.impl.get_mem_pool_base_address(cache_layer, Role.KEY_BLOCK_SCALE)),
            ],
            [0, 0],
        ]
        pool_pointers[hp_pool_id] = [
            [int(self.impl.get_mem_pool_base_address(hp_layer, Role.MLA_HP_TAIL)), 0],
            [0, 0],
        ]
        if fp8_pool_id is not None:
            pool_pointers[fp8_pool_id] = [
                [
                    int(
                        self.impl.get_mem_pool_base_address(
                            self._fp8_mla_manager_layer_ids[0], Role.KEY
                        )
                    ),
                    0,
                ],
                [0, 0],
            ]
        self.kv_cache_pool_pointers = torch.tensor(
            pool_pointers,
            dtype=torch.int64,
            device="cpu",
            pin_memory=prefer_pinned(),
        )

        mapping = [[0, 0] for _ in range(self.num_local_layers)]
        for compact_layer, layer_id in enumerate(self._cache_manager_layer_ids):
            converter = self.impl.get_page_index_converter(layer_id, Role.KEY)
            local_layer = self._fp4_mla_compact_to_local[compact_layer]
            mapping[local_layer] = [cache_pool_id, int(converter.layer_offset)]
        if fp8_pool_id is not None:
            for layer_id in self._fp8_mla_manager_layer_ids:
                converter = self.impl.get_page_index_converter(layer_id, Role.KEY)
                mapping[int(layer_id)] = [
                    fp8_pool_id,
                    int(converter.layer_offset),
                ]
        self.kv_cache_pool_mapping = torch.tensor(
            mapping,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )

        self.index_scales = torch.ones(
            num_pools, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        self.index_scales[cache_pool_id] = int(
            self.impl.get_page_index_converter(cache_layer, Role.KEY).scale
        )
        self.index_scales[hp_pool_id] = int(
            self.impl.get_page_index_converter(hp_layer, Role.MLA_HP_TAIL).scale
        )
        if fp8_pool_id is not None:
            self.index_scales[fp8_pool_id] = int(
                self.impl.get_page_index_converter(
                    self._fp8_mla_manager_layer_ids[0], Role.KEY
                ).scale
            )
        self.kv_offset = torch.zeros_like(self.index_scales)
        self._index_scale_ints = self.index_scales.tolist()
        self.num_attention_op_pools = num_pools
        self.host_kv_cache_block_offsets = torch.zeros(
            num_pools,
            index_mapper_capacity * self.max_beam_width,
            2,
            self.max_blocks_per_seq,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )

    def _validate_fp4_mla_layer_groups(self) -> None:
        cache_groups = {
            int(self.impl.get_layer_group_id(layer_id))
            for layer_id in self._cache_manager_layer_ids
        }
        hp_groups = {
            int(self.impl.get_layer_group_id(layer_id)) for layer_id in self._hp_manager_layer_ids
        }
        if len(cache_groups) != 1 or len(hp_groups) != 1 or cache_groups == hp_groups:
            raise RuntimeError(
                "FP4 MLA V2 requires one full-history and one HP sliding layer group; "
                f"got cache={sorted(cache_groups)}, hp={sorted(hp_groups)}."
            )
        fp8_groups = {
            int(self.impl.get_layer_group_id(layer_id))
            for layer_id in self._fp8_mla_manager_layer_ids
        }
        if self._fp8_mla_manager_layer_ids and (
            len(fp8_groups) != 1 or fp8_groups == cache_groups or fp8_groups == hp_groups
        ):
            raise RuntimeError(
                "FP8 MLA fallback layers require one lifecycle distinct from "
                f"FP4 and HP; got fp8={sorted(fp8_groups)}."
            )
        cache_roles = [Role.KEY, Role.KEY_BLOCK_SCALE]
        if not self.fp4_mla_context_only_cache:
            cache_roles.append(Role.MLA_V_SCALE)
        if self.mla_v_head_dim is not None:
            cache_roles.append(Role.MLA_V_PACKED)
        for compact_layer, layer_id in enumerate(self._cache_manager_layer_ids):
            local_layer = self._fp4_mla_compact_to_local[compact_layer]
            converters = [
                self.impl.get_page_index_converter(layer_id, role) for role in cache_roles
            ]
            geometries = {
                (
                    int(converter.scale),
                    int(converter.expansion),
                    int(converter.layer_offset),
                )
                for converter in converters
            }
            if len(geometries) != 1:
                raise RuntimeError(
                    "FP4 MLA V2 canonical and derived cache roles must share "
                    f"one encoded page geometry for local layer {local_layer}; "
                    f"got {sorted(geometries)}."
                )
        num_fp4_layers = len(self._hp_manager_layer_ids)
        for compact_layer, layer_id in enumerate(self._hp_manager_layer_ids):
            local_layer = self._fp4_mla_compact_to_local[compact_layer]
            converter = self.impl.get_page_index_converter(layer_id, Role.MLA_HP_TAIL)
            if (
                int(converter.scale) != num_fp4_layers
                or int(converter.expansion) != 1
                or int(converter.layer_offset) != compact_layer
            ):
                raise RuntimeError(
                    "FP4 MLA V2 HP roles require one coalesced page per local "
                    f"layer; layer {local_layer} has converter={converter}."
                )

    def get_fp4_mla_page_table_spec(self, layer_idx: Optional[int] = None) -> Fp4MlaPageTableSpec:
        local_layer = (
            self._fp4_mla_compact_to_local[0]
            if layer_idx is None
            else self.layer_offsets[layer_idx]
        )
        compact_layer = self._fp4_mla_compact_layer_idx(local_layer)
        cache_layer = self._cache_manager_layer_ids[compact_layer]
        hp_layer = self._hp_manager_layer_ids[compact_layer]
        return Fp4MlaPageTableSpec(
            cache_pool_id=int(self.impl.get_layer_group_id(cache_layer)),
            # copy_batch_block_offsets already applies the V2 converter scale.
            cache_page_index_scale=1,
            hp_pool_id=int(self.impl.get_layer_group_id(hp_layer)),
            hp_page_index_scale=1,
        )

    def _role_encoded_page_capacity(self, layer_id: LayerId, role: DataRole) -> int:
        """Return the tensor extent needed by shared-base encoded page IDs."""
        converter = self.impl.get_page_index_converter(layer_id, role)
        if converter.expansion != 1:
            raise NotImplementedError("FP4 MLA V2 roles require unexpanded page indices.")
        upper = int(self.impl.get_page_index_upper_bound(layer_id, role))
        scale = int(converter.scale)
        offset = int(converter.layer_offset)
        num_slots, remainder = divmod(upper + offset, scale)
        if remainder or num_slots <= 0:
            raise RuntimeError(
                f"FP4 MLA V2 {role} has invalid page-index geometry: "
                f"upper={upper}, scale={scale}, offset={offset}."
            )
        return (num_slots - 1) * scale + 1

    def _role_view(
        self,
        layer_id: LayerId,
        role: DataRole,
        dtype: torch.dtype,
        page_shape: tuple[int, ...],
    ) -> torch.Tensor:
        cache_key = (int(layer_id), role, dtype, page_shape)
        cached = self._fp4_mla_view_cache.get(cache_key)
        if cached is not None:
            return cached
        addr = int(self.impl.get_mem_pool_base_address(layer_id, role, PageIndexMode.SHARED))
        page_capacity = self._role_encoded_page_capacity(layer_id, role)
        page_elems = math.prod(page_shape)
        expected_stride = page_elems * torch.empty((), dtype=dtype).element_size()
        actual_stride = int(self.impl.get_page_stride(layer_id, role))
        if expected_stride != actual_stride:
            raise RuntimeError(
                f"FP4 MLA V2 {role} page stride mismatch: {actual_stride} != {expected_stride}."
            )
        inner_strides = []
        stride = 1
        for dim in reversed(page_shape):
            inner_strides.append(stride)
            stride *= dim
        view = convert_to_torch_tensor(
            TensorWrapper(
                addr,
                dtype,
                (page_capacity, *page_shape),
                (page_elems, *reversed(inner_strides)),
            )
        )
        self._fp4_mla_view_cache[cache_key] = view
        return view

    def get_fp4_mla_cache_buffers(
        self, layer_idx: int, kv_layout: str = "NHD"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kv_layout != "NHD":
            raise ValueError("FP4 MLA V2 cache buffers support only NHD layout.")
        local_layer = self.layer_offsets[layer_idx]
        compact_layer = self._fp4_mla_compact_layer_idx(local_layer)
        manager_layer = self._cache_manager_layer_ids[compact_layer]
        storage_head_dim = self._storage_head_dim(local_layer)
        kv_cache = self._role_view(
            manager_layer,
            Role.KEY,
            torch.int8,
            (self.kv_factor, self.tokens_per_block, 1, storage_head_dim // 2),
        ).view(torch.uint8)
        sf_cache = self._role_view(
            manager_layer,
            Role.KEY_BLOCK_SCALE,
            torch.uint8,
            (self.tokens_per_block, storage_head_dim // FP4_BLOCK_SIZE),
        )
        return kv_cache, sf_cache

    def _iter_fp4_mla_physical_pool_views(self) -> Iterable[torch.Tensor]:
        """Yield page-major views spanning each physical MLA pool once."""
        local_layer = self._fp4_mla_compact_to_local[0]
        cache_layer = self._cache_manager_layer_ids[0]
        storage_head_dim = self._storage_head_dim(local_layer)
        yield self._role_pool_base_view(
            cache_layer,
            Role.KEY,
            torch.uint8,
            (self.kv_factor, self.tokens_per_block, 1, storage_head_dim // 2),
        )
        yield self._role_pool_base_view(
            cache_layer,
            Role.KEY_BLOCK_SCALE,
            torch.uint8,
            (self.tokens_per_block, storage_head_dim // FP4_BLOCK_SIZE),
        ).view(torch.float8_e4m3fn)
        if self._fp8_mla_manager_layer_ids:
            fp8_layer = self._fp8_mla_manager_layer_ids[0]
            fp8_local_layer = int(fp8_layer)
            yield self._role_pool_base_view(
                fp8_layer,
                Role.KEY,
                torch.float8_e4m3fn,
                (
                    self.kv_factor,
                    self.tokens_per_block,
                    self.num_kv_heads_per_layer[fp8_local_layer],
                    self.head_dim_per_layer[fp8_local_layer],
                ),
            )
        if not self.fp4_mla_context_only_cache:
            yield self.get_mla_v_scale_pool_base().view(torch.float8_e4m3fn)
        if self.mla_v_head_dim is not None:
            yield self._role_pool_base_view(
                cache_layer,
                Role.MLA_V_PACKED,
                torch.uint8,
                (self.mla_v_head_dim, self.tokens_per_block // 2),
            )
        yield self._role_pool_base_view(
            self._hp_manager_layer_ids[0],
            Role.MLA_HP_TAIL,
            torch.bfloat16,
            (
                1,
                self._fp4_mla_hp_pool_size * self.head_dim_per_layer[local_layer],
            ),
        )

    def _all_layer_role_view(
        self,
        layer_ids: list[LayerId],
        role: DataRole,
        dtype: torch.dtype,
        page_shape: tuple[int, ...],
    ) -> torch.Tensor:
        cache_key = ("all_layers", tuple(map(int, layer_ids)), role, dtype, page_shape)
        cached = self._fp4_mla_view_cache.get(cache_key)
        if cached is not None:
            return cached
        first_layer = layer_ids[0]
        converter = self.impl.get_page_index_converter(first_layer, role)
        if int(converter.scale) != len(layer_ids):
            raise RuntimeError(
                f"FP4 MLA V2 {role} requires one coalesced buffer per local layer, "
                f"got scale={converter.scale}, layers={len(layer_ids)}."
            )
        page_upper = int(self.impl.get_page_index_upper_bound(first_layer, role))
        physical_page_capacity = page_upper - (len(layer_ids) - 1)
        if physical_page_capacity <= 0:
            raise RuntimeError(f"FP4 MLA V2 {role} pool has no physical pages.")
        page_elems = math.prod(page_shape)
        inner_strides = []
        stride = 1
        for dim in reversed(page_shape):
            inner_strides.append(stride)
            stride *= dim
        addr = int(self.impl.get_mem_pool_base_address(first_layer, role, PageIndexMode.SHARED))
        view = convert_to_torch_tensor(
            TensorWrapper(
                addr,
                dtype,
                (len(layer_ids), physical_page_capacity, *page_shape),
                (
                    page_elems,
                    page_elems,
                    *reversed(inner_strides),
                ),
            )
        )
        self._fp4_mla_view_cache[cache_key] = view
        return view

    def _role_pool_base_view(
        self,
        layer_id: LayerId,
        role: DataRole,
        dtype: torch.dtype,
        page_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Return a contiguous view spanning a role's complete coalesced pool."""
        cache_key = ("pool_base", int(layer_id), role, dtype, page_shape)
        cached = self._fp4_mla_view_cache.get(cache_key)
        if cached is not None:
            return cached
        converter = self.impl.get_page_index_converter(layer_id, role)
        if int(converter.layer_offset) != 0 or int(converter.expansion) != 1:
            raise RuntimeError(f"FP4 MLA V2 {role} pool base must use the first unexpanded buffer.")
        addr = int(self.impl.get_mem_pool_base_address(layer_id, role, PageIndexMode.SHARED))
        page_upper = int(self.impl.get_page_index_upper_bound(layer_id, role))
        page_elems = math.prod(page_shape)
        expected_stride = page_elems * torch.empty((), dtype=dtype).element_size()
        actual_stride = int(self.impl.get_page_stride(layer_id, role))
        if expected_stride != actual_stride:
            raise RuntimeError(
                f"FP4 MLA V2 {role} page stride mismatch: {actual_stride} != {expected_stride}."
            )
        pool = convert_to_torch_tensor(TensorWrapper(addr, dtype, (page_upper, *page_shape)))
        self._fp4_mla_view_cache[cache_key] = pool
        return pool

    def get_mla_v_scale_pool(self) -> Optional[torch.Tensor]:
        if self.fp4_mla_context_only_cache:
            return None
        return self._all_layer_role_view(
            self._cache_manager_layer_ids,
            Role.MLA_V_SCALE,
            torch.uint8,
            (self._v_scale_bytes_per_page(),),
        ).view(torch.float8_e4m3fn)

    def get_mla_v_scale_pool_base(self) -> Optional[torch.Tensor]:
        if self.fp4_mla_context_only_cache:
            return None
        return self._role_pool_base_view(
            self._cache_manager_layer_ids[0],
            Role.MLA_V_SCALE,
            torch.uint8,
            (self._v_scale_bytes_per_page(),),
        )

    def get_mla_v_scale_page_offset(self, local_layer: int) -> int:
        if not 0 <= local_layer < len(self._cache_manager_layer_ids):
            raise IndexError(f"Invalid compact FP4 MLA layer {local_layer}.")
        layer_id = self._cache_manager_layer_ids[local_layer]
        return int(self.impl.get_page_index_converter(layer_id, Role.MLA_V_SCALE).layer_offset)

    def get_mla_v_packed_pool(self, local_layer: int) -> Optional[torch.Tensor]:
        if self.mla_v_head_dim is None:
            return None
        if not 0 <= local_layer < len(self._cache_manager_layer_ids):
            raise IndexError(f"Invalid compact FP4 MLA layer {local_layer}.")
        pool = self._role_view(
            self._cache_manager_layer_ids[local_layer],
            Role.MLA_V_PACKED,
            torch.uint8,
            (self.mla_v_head_dim, self.tokens_per_block // 2),
        )
        return pool.reshape(pool.shape[0] * pool.shape[1], pool.shape[2])

    def get_mla_v_packed_pool_base(self) -> Optional[torch.Tensor]:
        if self.mla_v_head_dim is None:
            return None
        pool = self._role_pool_base_view(
            self._cache_manager_layer_ids[0],
            Role.MLA_V_PACKED,
            torch.uint8,
            (self.mla_v_head_dim, self.tokens_per_block // 2),
        )
        return pool.reshape(pool.shape[0] * pool.shape[1], pool.shape[2])

    def get_mla_v_packed_page_offset(self, local_layer: int) -> int:
        if not 0 <= local_layer < len(self._cache_manager_layer_ids):
            raise IndexError(f"Invalid compact FP4 MLA layer {local_layer}.")
        layer_id = self._cache_manager_layer_ids[local_layer]
        return int(self.impl.get_page_index_converter(layer_id, Role.MLA_V_PACKED).layer_offset)

    def get_fp4_mla_hp_pool(self) -> torch.Tensor:
        return self._all_layer_role_view(
            self._hp_manager_layer_ids,
            Role.MLA_HP_TAIL,
            torch.bfloat16,
            (
                1,
                self._fp4_mla_hp_pool_size
                * self.head_dim_per_layer[self._fp4_mla_compact_to_local[0]],
            ),
        ).permute(1, 0, 2, 3)

    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        return {
            Role.ALL: MapperKind.NHD,
            Role.MLA_HP_TAIL: MapperKind.REPLICATED,
        }

    def get_disagg_transfer_roles(self) -> Optional[frozenset[DataRole]]:
        return frozenset((Role.KEY, Role.KEY_BLOCK_SCALE, Role.MLA_HP_TAIL))

    def get_disagg_global_layer_ids(self, layer_group_id: int) -> list[int]:
        local_layer_ids = list(self.impl.layer_grouping[layer_group_id])
        cache_local = {
            int(layer_id): self._fp4_mla_compact_to_local[compact_layer]
            for compact_layer, layer_id in enumerate(self._cache_manager_layer_ids)
        }
        cache_local.update(
            {int(layer_id): int(layer_id) for layer_id in self._fp8_mla_manager_layer_ids}
        )
        hp_local = {
            int(layer_id): self._fp4_mla_compact_to_local[compact_layer]
            for compact_layer, layer_id in enumerate(self._hp_manager_layer_ids)
        }
        draft_global = {
            self.layer_offsets[layer_id]: 2 * layer_id for layer_id in self.draft_layer_ids
        }
        result = []
        for layer_id in local_layer_ids:
            internal_layer = int(layer_id)
            if internal_layer in draft_global:
                result.append(draft_global[internal_layer])
            elif internal_layer in cache_local:
                result.append(2 * int(self.pp_layers[cache_local[internal_layer]]))
            elif internal_layer in hp_local:
                result.append(2 * int(self.pp_layers[hp_local[internal_layer]]) + 1)
            else:
                raise ValueError(f"Unknown FP4 MLA V2 internal layer {internal_layer}.")
        return result

    def _get_runtime_cache_size_layer_components(self):
        fp4_local_layers = self._fp4_mla_local_layer_indices()
        fp8_local_layers = self._fp8_mla_local_layer_indices()
        sizes = [
            self.get_layer_bytes_per_token(local_layer, Role.ALL)
            for local_layer in fp4_local_layers
        ]
        windows: list[Optional[int]] = [None] * len(fp4_local_layers)
        sizes.extend(
            self.get_layer_bytes_per_token(local_layer, Role.ALL)
            for local_layer in fp8_local_layers
        )
        windows.extend([None] * len(fp8_local_layers))
        sizes.extend(
            self.get_layer_bytes_per_token(local_layer, Role.MLA_HP_TAIL)
            for local_layer in fp4_local_layers
        )
        windows.extend([self._fp4_mla_hp_pool_size] * len(fp4_local_layers))
        sizes.extend(self._draft_layer_sizes)
        windows.extend([self.draft_retention_window_size] * len(self._draft_layer_sizes))
        return sizes, windows

    def _get_generation_request_capacity(self) -> int:
        # Pipeline stages retain different in-flight microbatches, and every
        # resident sequence needs one native HP ring page per local layer.
        return self.max_batch_size * self.mapping.pp_size

    def get_cache_bytes_per_token(self) -> int:
        sizes, _ = self._get_runtime_cache_size_layer_components()
        return sum(sizes) + (self._helix_cp_size - 1) * sum(self._draft_layer_sizes)

    @staticmethod
    def get_cache_size_per_token(model_config, mapping, num_layers=None, **kwargs):
        config = model_config.pretrained_config
        logical_head_dim = int(config.kv_lora_rank + config.qk_rope_head_dim)
        backend = _fp4_mla_attention_backend()
        if backend not in _FP4_MLA_K_RESIDUAL_BACKENDS:
            raise ValueError(
                "Fp4MlaKVCacheManagerV2 supports only the triton and cutedsl "
                f"backends, got {backend!r}."
            )
        residual = FP4_MLA_K_RESIDUAL_DIM if backend in _FP4_MLA_K_RESIDUAL_BACKENDS else 0
        storage_head_dim = logical_head_dim + residual
        tokens_per_block = int(kwargs["tokens_per_block"])
        v_scale_page = get_fp4_mla_v_scale_pool_size(config.kv_lora_rank, tokens_per_block)
        context_only = (
            kwargs.get("is_disagg", False) and os.getenv("TRTLLM_DISAGG_ROLE") == "context"
        )
        if context_only:
            v_scale_page = 0
        per_layer = (
            math.ceil(storage_head_dim / 2)
            + math.ceil(storage_head_dim / FP4_BLOCK_SIZE)
            + math.ceil(v_scale_page / tokens_per_block)
        )
        if (
            not context_only
            and backend == _FP4_MLA_CUTEDSL_BACKEND
            and resolve_fp4_mla_v_layout(backend) is Fp4MlaVLayout.DUAL_COPY
        ):
            per_layer += config.kv_lora_rank // 2
        local_layers = KVCacheManager._resolve_num_attention_layers(
            model_config, mapping, num_layers
        )
        fp8_layer_ids = get_kimi_k3_fp8_kv_layer_ids(config, nvfp4_enabled=True)
        if fp8_layer_ids:
            local_global_layers = set(mapping.pp_layers(int(config.num_hidden_layers)))
            num_fp8_layers = len(fp8_layer_ids & local_global_layers)
            if num_fp8_layers > local_layers:
                raise ValueError(
                    "Kimi K3 FP8 KV-cache fallback layer count exceeds the local MLA layer count."
                )
        else:
            num_fp8_layers = 0
        num_fp4_layers = local_layers - num_fp8_layers
        spec_config = kwargs.get("spec_config")
        rewind = int(spec_config.tokens_per_gen_step - 1) if spec_config else 0
        hp_bytes = (HP_BLOCK_SIZE + rewind) * logical_head_dim * 2 * num_fp4_layers
        max_batch_size = int(kwargs.get("max_batch_size") or 0)
        cache_bytes = (
            per_layer * num_fp4_layers
            + logical_head_dim
            * torch.empty((), dtype=torch.float8_e4m3fn).element_size()
            * num_fp8_layers
        )
        fixed_bytes = hp_bytes * max_batch_size * mapping.pp_size
        from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import (
            _estimate_draft_cache_size_components,
            _get_draft_layer_sizes,
            _get_generation_kv_capacity,
        )

        draft_sizes = _get_draft_layer_sizes(**kwargs)
        if draft_sizes:
            scratch = kwargs.get("draft_scratch_tokens", 0)
            _, headroom = _get_generation_kv_capacity(spec_config, is_draft=False)
            draft_context, draft_generation, draft_fixed = _estimate_draft_cache_size_components(
                draft_sizes,
                tokens_per_block,
                scratch_tokens=scratch,
                window_size=kwargs.get("draft_window_size"),
                generation_capacity_headroom=headroom + scratch,
                helix_cp_size=mapping.cp_size if mapping.has_cp_helix() else 1,
            )
            # The shared allocation envelope reserves space in target pools too.
            draft_fixed += scratch * (cache_bytes + hp_bytes / (HP_BLOCK_SIZE + rewind))
            fixed_bytes += int(draft_fixed * max_batch_size * mapping.pp_size)
            fixed_bytes += (draft_context - draft_generation) * int(
                kwargs.get("max_num_tokens") or 0
            )
            cache_bytes += draft_generation
        return cache_bytes, fixed_bytes


class Fp4MlaKVCacheManagerV2(Fp4MlaV2CacheLayoutPolicy, KVCacheManagerV2):
    """Compatibility manager applying the FP4 MLA V2 layout policy."""


__all__ = [
    "Fp4MlaKVCacheManagerV2",
    "Fp4MlaPageTableSpec",
    "Fp4MlaV2CacheLayoutPolicy",
]
