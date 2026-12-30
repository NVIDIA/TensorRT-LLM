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
"""CPU-only disaggregated page-table and resharding tests for Mistral 5 Flash.

Constructs ``Mistral5FlashCacheManager`` page tables via ``build_page_table_from_manager``
and validates ``AttentionPolicy``, ``MambaPolicy``, ``PeerRegistrar``, mapper selection,
1-sender fan-in election, and bit-for-bit byte/head/7-section transfer reconstruction
across BF16 and 528-B FP8 KV (with and without MTP layer 56) over all symmetric and
asymmetric multi-node P/D topologies.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    Mistral5FlashVisionConfig,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import (
    AttentionPolicy,
    IntactMapper,
    ReplicatedMapper,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import (
    ConvStateMismatchMapper,
    MambaHeadMatchMapper,
    MambaHeadMismatchMapper,
    MambaPolicy,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
    KVRegionExtractorV1,
    build_page_table_from_manager,
)
from tensorrt_llm._torch.disaggregation.resource.page import (
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    MambaLayerGroup,
    MapperKind,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.utils import (
    get_layer_byte_ranges,
    get_pool_view_global_layer_ids,
)
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import routing
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager import (
    SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN,
    SPARSE_MQA_FP8_KV_ROLE,
    Mistral5FlashCacheManager,
    indexer_bytes_per_token,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.modeling import (
    Mistral5FlashMxfp4ForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.multimodal import (
    Mistral5FlashMxfp4ForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling import (
    Mistral5FlashMxfp4Sm103TepForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal import (
    Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
)
from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import (
    QUANT_MODES,
    ByHead,
    Own,
    Replicated,
    Sectioned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CacheTier,
    DataRole,
    LayerId,
    SsmLayerConfig,
)

pytestmark = pytest.mark.cpu_only

_NUM_MAIN_ATTN_LAYERS = 12
_NUM_GDP_LAYERS = 40
_MTP_GLOBAL_LAYER_ID = 56
_BF16_KV_PER_ROLE_BYTES = 512  # 1 KV head * 256 head_dim * 2 B (BF16)
_INDEX_BYTES_PER_TOKEN = 132  # 128 B FP8 key + 4 B FP32 scale
_GDP_GLOBAL_NUM_HEADS = 40
_GDP_SSM_BYTES_PER_HEAD = 64 * 128 * 4  # 32,768 B (FP32)
_GDP_CONV_SECTION_WIDTHS = (2560, 2560, 2560, 5120, 5120, 5120, 5120)
_GDP_GLOBAL_CONV_SECTION_BYTES = tuple(w * 3 * 2 for w in _GDP_CONV_SECTION_WIDTHS)
_GDP_GLOBAL_CONV_BYTES = sum(_GDP_GLOBAL_CONV_SECTION_BYTES)  # 168,960 B
_GDP_GLOBAL_SSM_BYTES = _GDP_GLOBAL_NUM_HEADS * _GDP_SSM_BYTES_PER_HEAD  # 1,310,720 B


@dataclass
class _BackedRank:
    """One simulated rank's cache manager, page table, RankInfo, and host backing arrays."""

    manager: Mistral5FlashCacheManager
    page_table: KVCachePageTable
    rank_info: RankInfo
    extractor: KVRegionExtractorV1
    # Maps (layer_group_idx, physical_pool_idx) -> raw uint8 backing buffer [num_slots * slot_bytes]
    buffers: dict[tuple[int, int], np.ndarray]
    base_addrs: dict[tuple[int, int], int]


def _make_mistral_5_flash_manager(
    *,
    use_fp8: bool,
    with_mtp: bool,
    tokens_per_block: int = 32,
    mamba_tp_size: int = 4,
    num_attn_slots: int = 2,
    num_state_slots: int = 2,
    replay_roles: frozenset[DataRole] | None = None,
    allocate_backing: bool = False,
) -> tuple[Mistral5FlashCacheManager, dict[tuple[int, int], np.ndarray]]:
    """Construct a CPU ``Mistral5FlashCacheManager`` wired for ``build_page_table_from_manager``."""
    cfg = Mistral5FlashConfig(vision_config=None, mxfp4_routed_experts=True)
    attn_globals = [
        idx for idx, btype in enumerate(cfg.block_types) if btype == "shortcut_moe_attn"
    ]
    gdp_globals = [
        idx
        for idx, btype in enumerate(cfg.block_types)
        if btype in ("linear_attention", "shortcut_moe_gdp")
    ]
    assert len(attn_globals) == _NUM_MAIN_ATTN_LAYERS
    assert len(gdp_globals) == _NUM_GDP_LAYERS

    pp_layers = sorted(gdp_globals + attn_globals)
    if with_mtp:
        pp_layers.append(cfg.num_hidden_layers)

    gdp_set = set(gdp_globals)
    mgr = object.__new__(Mistral5FlashCacheManager)
    mgr.use_fp8_sparse_mqa = use_fp8
    mgr._num_target_layers = cfg.num_hidden_layers
    mgr.index_key_dim = cfg.index_head_dim
    mgr.index_bytes_per_token = indexer_bytes_per_token(cfg.index_head_dim)
    mgr.dtype = DataType.FP8 if use_fp8 else DataType.BF16
    mgr.kv_factor = 2
    mgr.tokens_per_block = tokens_per_block
    mgr.head_dim = cfg.head_dim
    mgr.pp_layers = pp_layers
    mgr.num_local_layers = len(pp_layers)
    mgr.layer_offsets = {g: local for local, g in enumerate(pp_layers)}
    mgr.layer_specs = None
    mgr._appended_draft_layer_specs = {}
    mgr.dkv = None
    mgr.independent_draft_layer_ids = frozenset()
    mgr.mixed_precision_low_dtype = None
    mgr.mixed_precision_high_layers = {}
    mgr.layer_to_pool_mapping_dict = {}
    mgr._recurrent_buffers = {}
    mgr._state_anchor_role = MambaRole.SSM_STATE
    mgr._ssm_page_index_scale = 1
    mgr.num_kv_heads_per_layer = [0 if g in gdp_set else 1 for g in pp_layers]
    mgr.head_dim_per_layer = [0 if g in gdp_set else cfg.head_dim for g in pp_layers]
    mgr._mamba_local_layer_set = {local for local, g in enumerate(pp_layers) if g in gdp_set}
    mgr.local_num_mamba_layers = len(gdp_globals)
    mgr.is_local_recurrent_layer = lambda idx: int(idx) in mgr._mamba_local_layer_set
    mgr._attention_cache_layout_policy = None
    mgr.conv_state_shape = [cfg.gdp_conv_dim // mamba_tp_size, cfg.gdp_conv_kernel - 1]
    mgr.conv_section_dims = [w // mamba_tp_size for w in cfg.gdp_conv_section_widths]
    mgr.ssm_state_shape = [
        cfg.gdp_num_heads // mamba_tp_size,
        cfg.gdp_head_dim,
        cfg.gdp_key_head_dim,
    ]
    mgr.conv_state_dtype = torch.bfloat16
    mgr.ssm_state_dtype = torch.float32
    mgr.spec_config = MTPDecodingConfig(num_nextn_predict_layers=3) if with_mtp else None
    mgr._replay_region = SimpleNamespace(roles=replay_roles) if replay_roles is not None else None

    gdp_locals = [i for i in range(mgr.num_local_layers) if mgr.is_local_recurrent_layer(i)]
    main_attn_locals = [
        i
        for i in range(mgr.num_local_layers)
        if not mgr.is_local_recurrent_layer(i) and mgr.pp_layers[i] < cfg.num_hidden_layers
    ]
    mtp_locals = [mgr.layer_offsets[cfg.num_hidden_layers]] if with_mtp else []
    all_attn_locals = main_attn_locals + mtp_locals

    conv_section_bytes, ssm_bytes_per_head = mgr._recurrent_role_geometry()
    conv_bytes = sum(conv_section_bytes)
    ssm_bytes = mgr.ssm_state_shape[0] * ssm_bytes_per_head
    kv_bf16_bytes = _BF16_KV_PER_ROLE_BYTES * tokens_per_block
    fp8_kv_bytes = SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN * tokens_per_block
    idx_bytes = _INDEX_BYTES_PER_TOKEN * tokens_per_block

    config_layers = []
    for local in range(mgr.num_local_layers):
        if mgr.is_local_recurrent_layer(local):
            bufs = [
                BufferConfig(role=MambaRole.CONV_STATE, size=conv_bytes),
                BufferConfig(role=MambaRole.SSM_STATE, size=ssm_bytes),
            ]
            if replay_roles:
                for role in sorted(replay_roles, key=str):
                    bufs.append(BufferConfig(role=role, size=64))
            config_layers.append(SsmLayerConfig(layer_id=LayerId(local), buffers=bufs))
        elif use_fp8 and local in main_attn_locals:
            config_layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(local),
                    buffers=[
                        BufferConfig(
                            role=SPARSE_MQA_FP8_KV_ROLE,
                            size=fp8_kv_bytes,
                            coalescing_group=1,
                        ),
                        BufferConfig(role=Role.INDEX_KEY, size=idx_bytes, coalescing_group=3),
                    ],
                )
            )
        else:
            config_layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(local),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=kv_bf16_bytes, coalescing_group=0),
                        BufferConfig(role=Role.VALUE, size=kv_bf16_bytes, coalescing_group=0),
                        BufferConfig(role=Role.INDEX_KEY, size=idx_bytes, coalescing_group=3),
                    ],
                )
            )

    buffers: dict[tuple[int, int], np.ndarray] = {}

    def _pool_desc(lg_idx: int, pool_idx: int, num_slots: int, slot_bytes: int, synth_addr: int):
        if allocate_backing:
            arr = np.zeros(num_slots * slot_bytes, dtype=np.uint8)
            buffers[(lg_idx, pool_idx)] = arr
            addr = int(arr.ctypes.data)
        else:
            addr = synth_addr
        return SimpleNamespace(
            base_address=addr,
            slot_bytes=slot_bytes,
            storage_medium=CacheTier.GPU_MEM,
        )

    # Layer group 0: paged attention pools (BF16 K/V, 528-B FP8 KV, 132-B INDEX_KEY).
    attn_pools = []
    attn_coalesced = []
    if use_fp8:
        if with_mtp:
            # Pool 0: MTP layer 56 BF16 K+V (coalescing_group=0)
            attn_pools.append(
                _pool_desc(0, len(attn_pools), num_attn_slots, 2 * kv_bf16_bytes, 0x1000000)
            )
            attn_coalesced.append(
                SimpleNamespace(
                    pool_index=len(attn_pools) - 1,
                    offset=0,
                    single_buffer_size=kv_bf16_bytes,
                    buffer_ids=[
                        SimpleNamespace(layer_id=LayerId(mtp_locals[0]), role=Role.KEY),
                        SimpleNamespace(layer_id=LayerId(mtp_locals[0]), role=Role.VALUE),
                    ],
                )
            )
        # Main 12 layers 528-B FP8 KV (coalescing_group=1)
        attn_pools.append(
            _pool_desc(
                0,
                len(attn_pools),
                num_attn_slots,
                len(main_attn_locals) * fp8_kv_bytes,
                0x2000000,
            )
        )
        attn_coalesced.append(
            SimpleNamespace(
                pool_index=len(attn_pools) - 1,
                offset=0,
                single_buffer_size=fp8_kv_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=SPARSE_MQA_FP8_KV_ROLE)
                    for i in main_attn_locals
                ],
            )
        )
        # All attention layers 132-B INDEX_KEY (coalescing_group=3)
        attn_pools.append(
            _pool_desc(
                0,
                len(attn_pools),
                num_attn_slots,
                len(all_attn_locals) * idx_bytes,
                0x3000000,
            )
        )
        attn_coalesced.append(
            SimpleNamespace(
                pool_index=len(attn_pools) - 1,
                offset=0,
                single_buffer_size=idx_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=Role.INDEX_KEY)
                    for i in all_attn_locals
                ],
            )
        )
    else:
        # BF16 KV: all attention layers share K+V pool (coalescing_group=0) + INDEX_KEY pool.
        attn_pools.append(
            _pool_desc(
                0,
                0,
                num_attn_slots,
                2 * len(all_attn_locals) * kv_bf16_bytes,
                0x1000000,
            )
        )
        attn_coalesced.append(
            SimpleNamespace(
                pool_index=0,
                offset=0,
                single_buffer_size=kv_bf16_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=r)
                    for i in all_attn_locals
                    for r in (Role.KEY, Role.VALUE)
                ],
            )
        )
        attn_pools.append(
            _pool_desc(
                0,
                1,
                num_attn_slots,
                len(all_attn_locals) * idx_bytes,
                0x3000000,
            )
        )
        attn_coalesced.append(
            SimpleNamespace(
                pool_index=1,
                offset=0,
                single_buffer_size=idx_bytes,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=Role.INDEX_KEY)
                    for i in all_attn_locals
                ],
            )
        )

    # Layer group 1: GDP recurrent state pools (7-section CONV_STATE, 40-head SSM_STATE).
    ssm_pools = [
        _pool_desc(1, 0, num_state_slots, len(gdp_locals) * conv_bytes, 0x4000000),
        _pool_desc(1, 1, num_state_slots, len(gdp_locals) * ssm_bytes, 0x5000000),
    ]
    ssm_coalesced = [
        SimpleNamespace(
            pool_index=0,
            offset=0,
            single_buffer_size=conv_bytes,
            buffer_ids=[
                SimpleNamespace(layer_id=LayerId(i), role=MambaRole.CONV_STATE) for i in gdp_locals
            ],
        ),
        SimpleNamespace(
            pool_index=1,
            offset=0,
            single_buffer_size=ssm_bytes,
            buffer_ids=[
                SimpleNamespace(layer_id=LayerId(i), role=MambaRole.SSM_STATE) for i in gdp_locals
            ],
        ),
    ]
    if replay_roles:
        sorted_roles = sorted(replay_roles, key=str)
        ssm_pools.append(
            _pool_desc(
                1,
                2,
                num_state_slots,
                len(gdp_locals) * len(sorted_roles) * 64,
                0x6000000,
            )
        )
        ssm_coalesced.append(
            SimpleNamespace(
                pool_index=2,
                offset=0,
                single_buffer_size=64,
                buffer_ids=[
                    SimpleNamespace(layer_id=LayerId(i), role=role)
                    for i in gdp_locals
                    for role in sorted_roles
                ],
            )
        )

    pg_attn = SimpleNamespace(
        pool_group_index=0,
        num_slots=num_attn_slots,
        pools=attn_pools,
        slot_desc=SimpleNamespace(
            variants=[SimpleNamespace(layer_group_id=0, coalesced_buffers=attn_coalesced)]
        ),
    )
    pg_ssm = SimpleNamespace(
        pool_group_index=1,
        num_slots=num_state_slots,
        pools=ssm_pools,
        slot_desc=SimpleNamespace(
            variants=[SimpleNamespace(layer_group_id=1, coalesced_buffers=ssm_coalesced)]
        ),
    )
    init_cfg = SimpleNamespace(layers=config_layers, tokens_per_block=tokens_per_block)
    mgr.kv_cache_manager_py_config = init_cfg
    mgr.impl = SimpleNamespace(
        init_config=init_cfg,
        pool_group_descs=[pg_attn, pg_ssm],
        buffer_grouping=[
            [buf for cb in attn_coalesced for buf in cb.buffer_ids],
            [buf for cb in ssm_coalesced for buf in cb.buffer_ids],
        ],
    )
    return mgr, buffers


def _make_rank(
    *,
    instance_name: str,
    rank: int,
    tp_size: int,
    enable_attention_dp: bool,
    use_fp8: bool,
    with_mtp: bool,
    tokens_per_block: int = 32,
    num_attn_slots: int = 1,
    num_state_slots: int = 1,
    allocate_backing: bool = False,
    report_explicit_draft_layers: bool = False,
) -> _BackedRank:
    """Create a ``_BackedRank`` with real page table and ``RankInfo`` for ``rank``."""
    mamba_tp = 1 if enable_attention_dp else tp_size
    mgr, buffers = _make_mistral_5_flash_manager(
        use_fp8=use_fp8,
        with_mtp=with_mtp,
        tokens_per_block=tokens_per_block,
        mamba_tp_size=mamba_tp,
        num_attn_slots=num_attn_slots,
        num_state_slots=num_state_slots,
        allocate_backing=allocate_backing,
    )
    page_table = build_page_table_from_manager(mgr)
    extractor = KVRegionExtractorV1(page_table)
    rank_info = RankInfo(
        instance_name=instance_name,
        instance_rank=rank,
        tp_size=tp_size,
        tp_rank=rank,
        pp_size=1,
        pp_rank=0,
        dp_size=tp_size if enable_attention_dp else 1,
        dp_rank=rank if enable_attention_dp else 0,
        layer_num_per_pp=[len(mgr.pp_layers)],
        sender_endpoints=[f"tcp://127.0.0.1:{5000 + rank}"],
        self_endpoint=f"tcp://127.0.0.1:{5000 + rank}",
        transfer_engine_info=b"",
        attention=AttentionInfo(
            kv_heads_per_rank=1,
            tokens_per_block=tokens_per_block,
            dims_per_head=256,
            element_bytes=1 if use_fp8 else 2,
            enable_attention_dp=enable_attention_dp,
            is_mla=False,
        ),
        page_table=page_table,
        num_draft_layers=1 if (report_explicit_draft_layers and with_mtp) else 0,
        draft_kv_dtype="BF16" if (report_explicit_draft_layers and with_mtp) else None,
        draft_layers_reshard_across_tp=bool(report_explicit_draft_layers and with_mtp),
    )
    base_addrs = {
        (lg_idx, p_idx): pool.base_address
        for lg_idx, pg in enumerate(page_table.pool_groups)
        for p_idx, pool in enumerate(pg.pools)
    }
    return _BackedRank(
        manager=mgr,
        page_table=page_table,
        rank_info=rank_info,
        extractor=extractor,
        buffers=buffers,
        base_addrs=base_addrs,
    )


def _views_by_role(layer_group) -> dict[frozenset[str], PoolView]:
    return {frozenset(pv.pool_role): pv for pv in layer_group.pool_views}


def _slice_global_conv_for_rank(
    global_conv: np.ndarray, *, mamba_tp: int, mamba_rank: int
) -> np.ndarray:
    """Slice global ``[num_layers, 168960]`` 7-section conv state onto one TP shard."""
    parts = []
    offset = 0
    for sec_bytes in _GDP_GLOBAL_CONV_SECTION_BYTES:
        shard = sec_bytes // mamba_tp
        start = offset + mamba_rank * shard
        parts.append(global_conv[:, start : start + shard])
        offset += sec_bytes
    return np.ascontiguousarray(np.concatenate(parts, axis=1))


def _slice_global_ssm_for_rank(
    global_ssm: np.ndarray, *, mamba_tp: int, mamba_rank: int
) -> np.ndarray:
    """Slice global ``[num_layers, 40, 32768]`` SSM state onto one TP shard."""
    heads_per_rank = _GDP_GLOBAL_NUM_HEADS // mamba_tp
    start = mamba_rank * heads_per_rank
    return np.ascontiguousarray(
        global_ssm[:, start : start + heads_per_rank, :].reshape(global_ssm.shape[0], -1)
    )


def _populate_rank_buffers(
    rank_obj: _BackedRank,
    *,
    mamba_tp: int,
    mamba_rank: int,
    golden_attn: dict[frozenset[str], np.ndarray],
    golden_conv: np.ndarray,
    golden_ssm: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    """Return expected per-pool flat uint8 buffers for ``rank_obj`` (slot 0)."""
    expected: dict[tuple[int, int], np.ndarray] = {}
    pt = rank_obj.page_table
    # Attention layer group 0: each view sits in its own physical pool.
    attn_lg = pt.layer_groups[0]
    for pv in attn_lg.pool_views:
        role_key = frozenset(pv.pool_role)
        pool = pt.pool_groups[attn_lg.pool_group_idx].pools[pv.pool_idx]
        arr = np.zeros(pool.slot_bytes, dtype=np.uint8)
        layer_offsets, bytes_per_layer = get_layer_byte_ranges(pv)
        golden_view = golden_attn[role_key]
        assert golden_view.shape == (len(layer_offsets), bytes_per_layer)
        for layer_pos, byte_off in enumerate(sorted(layer_offsets.values())):
            arr[byte_off : byte_off + bytes_per_layer] = golden_view[layer_pos]
        expected[(0, pv.pool_idx)] = arr

    # Recurrent layer group 1: CONV_STATE (pool 0) and SSM_STATE (pool 1).
    mamba_lg = pt.layer_groups[1]
    conv_shard = _slice_global_conv_for_rank(golden_conv, mamba_tp=mamba_tp, mamba_rank=mamba_rank)
    ssm_shard = _slice_global_ssm_for_rank(golden_ssm, mamba_tp=mamba_tp, mamba_rank=mamba_rank)
    for pv in mamba_lg.pool_views:
        role_key = frozenset(pv.pool_role)
        pool = pt.pool_groups[mamba_lg.pool_group_idx].pools[pv.pool_idx]
        arr = np.zeros(pool.slot_bytes, dtype=np.uint8)
        layer_offsets, bytes_per_layer = get_layer_byte_ranges(pv)
        shard = conv_shard if role_key == frozenset({str(MambaRole.CONV_STATE)}) else ssm_shard
        assert shard.shape == (len(layer_offsets), bytes_per_layer)
        for layer_pos, byte_off in enumerate(sorted(layer_offsets.values())):
            arr[byte_off : byte_off + bytes_per_layer] = shard[layer_pos]
        expected[(1, pv.pool_idx)] = arr
    return expected


def _apply_region_pairs(
    pairs,
    *,
    src_buf: np.ndarray,
    src_base: int,
    dst_buf: np.ndarray,
    dst_base: int,
    write_counts: np.ndarray,
) -> int:
    """Copy every mapped ``SpecRegionPair`` slice and tally destination byte write counts."""
    pair_list = pairs if isinstance(pairs, list) else [pairs]
    copied_bytes = 0
    for pair in pair_list:
        src_ptrs = pair.src.memory.ptrs
        dst_ptrs = pair.dst.memory.ptrs
        nbytes = int(pair.src.memory.bytes_per_region)
        assert nbytes == int(pair.dst.memory.bytes_per_region)
        assert src_ptrs.size == dst_ptrs.size > 0
        for sp, dp in zip(src_ptrs.tolist(), dst_ptrs.tolist()):
            s_off = sp - src_base
            d_off = dp - dst_base
            assert 0 <= s_off and s_off + nbytes <= src_buf.size
            assert 0 <= d_off and d_off + nbytes <= dst_buf.size
            dst_buf[d_off : d_off + nbytes] = src_buf[s_off : s_off + nbytes]
            write_counts[d_off : d_off + nbytes] += 1
            copied_bytes += nbytes
    return copied_bytes


# ---------------------------------------------------------------------------
# 1. Role mapper kinds, PageTableSpec, ignored roles, and target transceiver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16", "fp8_528b"])
@pytest.mark.parametrize("with_mtp", [False, True], ids=["no_mtp", "with_mtp"])
@pytest.mark.parametrize("mamba_tp", [1, 4, 8], ids=["mamba_tp1", "mamba_tp4", "mamba_tp8"])
def test_disagg_contracts_roles_specs_and_preferred_transceiver_runtime(
    use_fp8: bool,
    with_mtp: bool,
    mamba_tp: int,
) -> None:
    """Verify role mappers, PageTableSpec layouts, ignored scratch roles, and PYTHON transceiver."""
    mgr, _ = _make_mistral_5_flash_manager(
        use_fp8=use_fp8,
        with_mtp=with_mtp,
        tokens_per_block=64,
        mamba_tp_size=mamba_tp,
    )

    # Role mapper kinds: 528-B FP8 KV & 132-B INDEX_KEY -> REPLICATED; BF16/MTP -> INDEXED;
    # GDP conv -> SECTIONED.
    mapper_kinds = mgr.get_disagg_role_mapper_kinds()
    assert mapper_kinds[SPARSE_MQA_FP8_KV_ROLE] == MapperKind.REPLICATED
    assert mapper_kinds[Role.INDEX_KEY] == MapperKind.REPLICATED
    assert mapper_kinds[Role.ALL] == MapperKind.INDEXED
    assert mapper_kinds[MambaRole.CONV_STATE] == MapperKind.SECTIONED

    # PageTableSpec role layouts and quant_mode.
    spec = mgr.page_table_spec()
    if use_fp8:
        assert spec.quant_mode == "fp8_ds_mla"
        assert spec.quant_mode in QUANT_MODES
    else:
        assert spec.quant_mode is None

    assert spec.layout_of(str(SPARSE_MQA_FP8_KV_ROLE)) == Replicated()
    assert spec.layout_of(str(Role.INDEX_KEY)) == Replicated()
    assert spec.layout_of(str(Role.KEY)) == ByHead()
    assert spec.layout_of(str(Role.VALUE)) == ByHead()

    conv_layout = spec.layout_of(str(MambaRole.CONV_STATE))
    assert isinstance(conv_layout, Sectioned)
    expected_sections = tuple(b // mamba_tp for b in _GDP_GLOBAL_CONV_SECTION_BYTES)
    assert len(conv_layout.section_bytes) == 7
    assert tuple(conv_layout.section_bytes) == expected_sections
    assert conv_layout.dtype == "bfloat16"
    assert conv_layout.split == ("tp",)

    ssm_layout = spec.layout_of(str(MambaRole.SSM_STATE))
    assert isinstance(ssm_layout, ByHead)
    assert ssm_layout.head_bytes == _GDP_SSM_BYTES_PER_HEAD
    assert ssm_layout.dtype == "float32"
    assert ssm_layout.split == ("tp",)

    # Prefix-reuse overwrite semantics enabled for hybrid GDP cache manager.
    assert mgr._disagg_transfer_overwrites_whole_cached_prefix() is True

    # Default Mamba2State keeps speculative candidate snapshots outside KVCM2 pools.
    spec_state = mgr._initialize_spec_state()
    if with_mtp:
        assert isinstance(spec_state, Mamba2State)
        assert spec_state.uses_replay is False
    else:
        assert spec_state is None
    assert mgr.get_disagg_ignored_roles() == frozenset()
    assert spec.untransferred_roles == frozenset()

    # Attached pool-owned scratch roles are excluded from both ignored_roles and built page tables.
    scratch_roles = frozenset({DataRole("mamba2_old_x"), DataRole("mamba2_replay_meta")})
    mgr_scratch, _ = _make_mistral_5_flash_manager(
        use_fp8=use_fp8,
        with_mtp=with_mtp,
        tokens_per_block=64,
        mamba_tp_size=mamba_tp,
        replay_roles=scratch_roles,
    )
    assert mgr_scratch.get_disagg_ignored_roles() == scratch_roles
    spec_scratch = mgr_scratch.page_table_spec()
    assert spec_scratch.untransferred_roles == frozenset(str(r) for r in scratch_roles)
    for role in scratch_roles:
        assert spec_scratch.layout_of(str(role)) == Own()
    pt_scratch = build_page_table_from_manager(mgr_scratch)
    transferred_roles = {
        role for lg in pt_scratch.layer_groups for pv in lg.pool_views for role in pv.pool_role
    }
    assert transferred_roles.isdisjoint({str(r) for r in scratch_roles})

    # Both Modeling V2 targets declare Python NIXL transceiver preference.
    cfg = Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig(), mxfp4_routed_experts=True)
    assert Mistral5FlashMxfp4ForCausalLM.get_preferred_transceiver_runtime() == "PYTHON"
    assert Mistral5FlashMxfp4ForCausalLM.get_preferred_transceiver_runtime(cfg) == "PYTHON"
    assert (
        Mistral5FlashMxfp4ForConditionalGenerationV2.get_preferred_transceiver_runtime() == "PYTHON"
    )
    assert (
        Mistral5FlashMxfp4ForConditionalGenerationV2.get_preferred_transceiver_runtime(cfg)
        == "PYTHON"
    )


# ---------------------------------------------------------------------------
# 2. Page-table geometry across BF16/FP8, MTP off/on, and tokens_per_block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16", "fp8_528b"])
@pytest.mark.parametrize("with_mtp", [False, True], ids=["no_mtp", "with_mtp"])
@pytest.mark.parametrize("tokens_per_block", [32, 64], ids=["tpb32", "tpb64"])
@pytest.mark.parametrize("mamba_tp", [1, 4, 8], ids=["mamba_tp1", "mamba_tp4", "mamba_tp8"])
def test_page_table_geometry_bf16_and_fp8_with_and_without_mtp(
    use_fp8: bool,
    with_mtp: bool,
    tokens_per_block: int,
    mamba_tp: int,
) -> None:
    """Verify exact AttentionLayerGroup & MambaLayerGroup view geometry from build_page_table."""
    mgr, _ = _make_mistral_5_flash_manager(
        use_fp8=use_fp8,
        with_mtp=with_mtp,
        tokens_per_block=tokens_per_block,
        mamba_tp_size=mamba_tp,
    )
    pt = build_page_table_from_manager(mgr)
    assert pt.tokens_per_block == tokens_per_block
    assert len(pt.layer_groups) == 2

    attn_lg = pt.layer_groups[0]
    mamba_lg = pt.layer_groups[1]
    assert isinstance(attn_lg, AttentionLayerGroup)
    assert isinstance(mamba_lg, MambaLayerGroup)
    assert attn_lg.kind == CacheKind.PAGED
    assert mamba_lg.kind == CacheKind.STATE

    expected_attn_layers = _NUM_MAIN_ATTN_LAYERS + (1 if with_mtp else 0)
    assert len(attn_lg.local_layers) == expected_attn_layers
    assert len(mamba_lg.local_layers) == _NUM_GDP_LAYERS

    attn_views = _views_by_role(attn_lg)
    idx_view = attn_views[frozenset({str(Role.INDEX_KEY)})]
    assert idx_view.mapper_kind == MapperKind.REPLICATED
    assert idx_view.num_kv_heads is None
    assert len(get_pool_view_global_layer_ids(idx_view, attn_lg)) == expected_attn_layers
    assert get_layer_byte_ranges(idx_view)[1] == _INDEX_BYTES_PER_TOKEN * tokens_per_block

    if use_fp8:
        fp8_view = attn_views[frozenset({str(SPARSE_MQA_FP8_KV_ROLE)})]
        assert fp8_view.mapper_kind == MapperKind.REPLICATED
        assert fp8_view.num_kv_heads is None
        fp8_gids = get_pool_view_global_layer_ids(fp8_view, attn_lg)
        assert len(fp8_gids) == _NUM_MAIN_ATTN_LAYERS
        assert _MTP_GLOBAL_LAYER_ID not in fp8_gids
        assert (
            get_layer_byte_ranges(fp8_view)[1]
            == SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN * tokens_per_block
        )
        if with_mtp:
            assert len(attn_lg.pool_views) == 3
            mtp_view = attn_views[frozenset({str(Role.KEY), str(Role.VALUE)})]
            assert mtp_view.mapper_kind == MapperKind.INDEXED
            assert mtp_view.num_kv_heads == 1
            assert get_pool_view_global_layer_ids(mtp_view, attn_lg) == [_MTP_GLOBAL_LAYER_ID]
            assert (
                get_layer_byte_ranges(mtp_view)[1] == 2 * _BF16_KV_PER_ROLE_BYTES * tokens_per_block
            )
        else:
            assert len(attn_lg.pool_views) == 2
            assert frozenset({str(Role.KEY), str(Role.VALUE)}) not in attn_views
    else:
        assert len(attn_lg.pool_views) == 2
        bf16_view = attn_views[frozenset({str(Role.KEY), str(Role.VALUE)})]
        assert bf16_view.mapper_kind == MapperKind.INDEXED
        assert bf16_view.num_kv_heads == 1
        assert len(get_pool_view_global_layer_ids(bf16_view, attn_lg)) == expected_attn_layers
        assert get_layer_byte_ranges(bf16_view)[1] == 2 * _BF16_KV_PER_ROLE_BYTES * tokens_per_block

    # Recurrent GDP state views: 7-section CONV_STATE + 40-head SSM_STATE.
    mamba_views = _views_by_role(mamba_lg)
    assert len(mamba_lg.pool_views) == 2
    conv_view = mamba_views[frozenset({str(MambaRole.CONV_STATE)})]
    ssm_view = mamba_views[frozenset({str(MambaRole.SSM_STATE)})]
    assert conv_view.mapper_kind == MapperKind.SECTIONED
    assert conv_view.section_bytes == [b // mamba_tp for b in _GDP_GLOBAL_CONV_SECTION_BYTES]
    assert len(conv_view.section_bytes) == 7
    assert conv_view.bytes_per_layer == _GDP_GLOBAL_CONV_BYTES // mamba_tp
    assert ssm_view.mapper_kind == MapperKind.INDEXED
    assert ssm_view.bytes_per_head == _GDP_SSM_BYTES_PER_HEAD
    assert ssm_view.bytes_per_layer == _GDP_GLOBAL_SSM_BYTES // mamba_tp


# ---------------------------------------------------------------------------
# 3. Full symmetric & asymmetric P/D topology matrix: validation, mappers,
#    1-sender fan-in, and bit-for-bit byte/head/7-section transfer simulation
# ---------------------------------------------------------------------------

_TOPOLOGIES = [
    pytest.param(4, False, 4, False, id="tep4_to_tep4"),
    pytest.param(4, True, 4, True, id="dep4_to_dep4"),
    pytest.param(4, False, 4, True, id="tep4_to_dep4"),
    pytest.param(4, False, 8, False, id="tep4_to_tep8"),
    pytest.param(4, True, 8, False, id="dep4_to_tep8"),
    pytest.param(4, True, 8, True, id="dep4_to_dep8"),
]


@pytest.mark.parametrize("ctx_tp,ctx_adp,gen_tp,gen_adp", _TOPOLOGIES)
@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16", "fp8_528b"])
@pytest.mark.parametrize("with_mtp", [False, True], ids=["no_mtp", "with_mtp"])
def test_disagg_all_topologies_policies_mappers_and_bit_exact_transfer(
    ctx_tp: int,
    ctx_adp: bool,
    gen_tp: int,
    gen_adp: bool,
    use_fp8: bool,
    with_mtp: bool,
) -> None:
    """Validate AttentionPolicy, MambaPolicy, PeerRegistrar, and bit-exact multi-rank transfer."""
    tpb = 8
    ctx_mamba_tp = 1 if ctx_adp else ctx_tp
    gen_mamba_tp = 1 if gen_adp else gen_tp

    # Active request serves one CTX DP group -> one GEN DP group.
    ctx_dp_rank = 1 if ctx_adp else 0
    gen_dp_rank = 2 if gen_adp else 0
    active_ctx_ranks = [ctx_dp_rank] if ctx_adp else list(range(ctx_tp))
    active_gen_ranks = [gen_dp_rank] if gen_adp else list(range(gen_tp))

    ctx_ranks = {
        r: _make_rank(
            instance_name="ctx",
            rank=r,
            tp_size=ctx_tp,
            enable_attention_dp=ctx_adp,
            use_fp8=use_fp8,
            with_mtp=with_mtp,
            tokens_per_block=tpb,
            num_attn_slots=1,
            num_state_slots=1,
            allocate_backing=True,
        )
        for r in active_ctx_ranks
    }
    gen_ranks = {
        r: _make_rank(
            instance_name="gen",
            rank=r,
            tp_size=gen_tp,
            enable_attention_dp=gen_adp,
            use_fp8=use_fp8,
            with_mtp=with_mtp,
            tokens_per_block=tpb,
            num_attn_slots=1,
            num_state_slots=1,
            allocate_backing=True,
        )
        for r in active_gen_ranks
    }

    # Build deterministic golden global payloads for all 4 transfer planes.
    rng = np.random.default_rng(
        seed=1000
        + 100 * ctx_tp
        + 10 * gen_tp
        + (4 if ctx_adp else 0)
        + (2 if gen_adp else 0)
        + (1 if use_fp8 else 0)
        + (16 if with_mtp else 0)
    )
    n_attn = _NUM_MAIN_ATTN_LAYERS + (1 if with_mtp else 0)
    golden_attn: dict[frozenset[str], np.ndarray] = {
        frozenset({str(Role.INDEX_KEY)}): rng.integers(
            1, 255, size=(n_attn, _INDEX_BYTES_PER_TOKEN * tpb), dtype=np.uint8
        ),
    }
    if use_fp8:
        golden_attn[frozenset({str(SPARSE_MQA_FP8_KV_ROLE)})] = rng.integers(
            1,
            255,
            size=(_NUM_MAIN_ATTN_LAYERS, SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN * tpb),
            dtype=np.uint8,
        )
        if with_mtp:
            golden_attn[frozenset({str(Role.KEY), str(Role.VALUE)})] = rng.integers(
                1, 255, size=(1, 2 * _BF16_KV_PER_ROLE_BYTES * tpb), dtype=np.uint8
            )
    else:
        golden_attn[frozenset({str(Role.KEY), str(Role.VALUE)})] = rng.integers(
            1, 255, size=(n_attn, 2 * _BF16_KV_PER_ROLE_BYTES * tpb), dtype=np.uint8
        )

    golden_conv = rng.integers(
        1, 255, size=(_NUM_GDP_LAYERS, _GDP_GLOBAL_CONV_BYTES), dtype=np.uint8
    )
    golden_ssm = rng.integers(
        1,
        255,
        size=(_NUM_GDP_LAYERS, _GDP_GLOBAL_NUM_HEADS, _GDP_SSM_BYTES_PER_HEAD),
        dtype=np.uint8,
    )

    # Populate CTX backing buffers with each rank's exact shard and compute GEN expected buffers.
    for r, ctx in ctx_ranks.items():
        m_rank = 0 if ctx_adp else r
        ctx_expected = _populate_rank_buffers(
            ctx,
            mamba_tp=ctx_mamba_tp,
            mamba_rank=m_rank,
            golden_attn=golden_attn,
            golden_conv=golden_conv,
            golden_ssm=golden_ssm,
        )
        for key, arr in ctx_expected.items():
            ctx.buffers[key][:] = arr

    gen_expected: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    gen_write_counts: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    for g, gen in gen_ranks.items():
        m_rank = 0 if gen_adp else g
        gen_expected[g] = _populate_rank_buffers(
            gen,
            mamba_tp=gen_mamba_tp,
            mamba_rank=m_rank,
            golden_attn=golden_attn,
            golden_conv=golden_conv,
            golden_ssm=golden_ssm,
        )
        gen_write_counts[g] = {key: np.zeros_like(buf) for key, buf in gen.buffers.items()}

    # Register every active GEN rank on every active CTX rank, assert policy/mapper contracts,
    # and simulate the full transfer across all views.
    attn_senders_per_gen_view: dict[tuple[int, frozenset[str]], list[int]] = {}
    for r, ctx in ctx_ranks.items():
        registrar = PeerRegistrar(ctx.rank_info, ctx.extractor)
        attn_policy = AttentionPolicy(ctx.rank_info)
        for g, gen in gen_ranks.items():
            # Direct policy checks.
            assert attn_policy.check_peer_compatible(gen.rank_info) is True
            AttentionPolicy.validate_peer_compatible(ctx.page_table, gen.page_table)
            MambaPolicy.validate_peer_compatible(
                ctx.rank_info, gen.rank_info, ctx.page_table, gen.page_table
            )

            # Full PeerRegistrar registration & pool mapping.
            registrar.register("gen", g, gen.rank_info)
            pool_map = registrar.get_pool_mapping(gen.rank_info)
            expected_views = sum(len(lg.pool_views) for lg in ctx.page_table.layer_groups)
            assert len(pool_map) == expected_views

            overlap = registrar.get_peer_overlap(gen.rank_info, peer_dp_rank=gen_dp_rank)
            if g not in overlap.ranks:
                continue

            for (self_lg_idx, self_pi), (peer_lg_idx, peer_pi) in pool_map.items():
                self_lg = ctx.page_table.layer_groups[self_lg_idx]
                peer_lg = gen.page_table.layer_groups[peer_lg_idx]
                self_pv = self_lg.pool_views[self_pi]
                peer_pv = peer_lg.pool_views[peer_pi]
                role_key = frozenset(self_pv.pool_role)

                mapper = registrar.get_kv_map(
                    gen.rank_info, (self_lg_idx, self_pi), (peer_lg_idx, peer_pi)
                )

                # Assert exact mapper class for every role and topology.
                if self_lg.kind == CacheKind.PAGED:
                    if self_pv.mapper_kind == MapperKind.REPLICATED:
                        assert isinstance(mapper, ReplicatedMapper)
                    else:
                        assert isinstance(mapper, IntactMapper)
                else:
                    if ctx_mamba_tp == gen_mamba_tp:
                        assert isinstance(mapper, MambaHeadMatchMapper)
                    elif self_pv.mapper_kind == MapperKind.SECTIONED:
                        assert isinstance(mapper, ConvStateMismatchMapper)
                        assert len(mapper._section_plans) == 7
                    else:
                        assert isinstance(mapper, MambaHeadMismatchMapper)
                        assert mapper._cont_heads == min(
                            _GDP_GLOBAL_NUM_HEADS // ctx_mamba_tp,
                            _GDP_GLOBAL_NUM_HEADS // gen_mamba_tp,
                        )

                should_send = registrar.should_send_pool(
                    overlap, gen.rank_info, self_lg_idx, self_pi
                )
                if self_lg.kind == CacheKind.STATE and not MambaPolicy.is_paired(
                    ctx.rank_info, gen.rank_info
                ):
                    should_send = False
                if not should_send:
                    continue

                if self_lg.kind == CacheKind.PAGED:
                    attn_senders_per_gen_view.setdefault((g, role_key), []).append(r)
                    src_reg = ctx.extractor.extract(
                        np.array([0], dtype=np.int64),
                        layer_group_id=self_lg_idx,
                        pool_idx=self_pi,
                    )
                    dst_reg = gen.extractor.extract(
                        np.array([0], dtype=np.int64),
                        layer_group_id=peer_lg_idx,
                        pool_idx=peer_pi,
                    )
                else:
                    src_reg = ctx.extractor.extract_slot(
                        0, layer_group_id=self_lg_idx, pool_idx=self_pi
                    )
                    dst_reg = gen.extractor.extract_slot(
                        0, layer_group_id=peer_lg_idx, pool_idx=peer_pi
                    )

                pairs = mapper.map(src_reg, dst_reg)
                src_key = (self_lg_idx, self_pv.pool_idx)
                dst_key = (peer_lg_idx, peer_pv.pool_idx)
                copied = _apply_region_pairs(
                    pairs,
                    src_buf=ctx.buffers[src_key],
                    src_base=ctx.base_addrs[src_key],
                    dst_buf=gen.buffers[dst_key],
                    dst_base=gen.base_addrs[dst_key],
                    write_counts=gen_write_counts[g][dst_key],
                )
                assert copied > 0

    # Assert exact 1-sender fan-in per GEN rank for every attention view (FP8 KV, INDEX_KEY, BF16/MTP).
    for g in active_gen_ranks:
        for pv in gen_ranks[g].page_table.layer_groups[0].pool_views:
            senders = attn_senders_per_gen_view[(g, frozenset(pv.pool_role))]
            assert len(senders) == 1, (
                f"Expected exactly 1 sender for GEN rank {g} role {sorted(pv.pool_role)}, "
                f"got {senders}"
            )

    # Assert every single destination byte across every GEN rank and every pool was written
    # EXACTLY ONCE with BIT-FOR-BIT identical content to the golden resharded state.
    for g, gen in gen_ranks.items():
        for pool_key, expected_arr in gen_expected[g].items():
            counts = gen_write_counts[g][pool_key]
            assert np.all(counts == 1), (
                f"GEN rank {g} pool {pool_key}: write counts min={counts.min()}, max={counts.max()}"
            )
            assert np.array_equal(gen.buffers[pool_key], expected_arr), (
                f"GEN rank {g} pool {pool_key}: transferred bytes mismatch golden state"
            )


def test_tep4_to_dep4_replicated_fan_in_rotates_single_sender_across_dp_ranks() -> None:
    """Verify TEP4->DEP4 elects exactly one rotating sender per DP rank for replicated/MQA views."""
    ctx_ranks = [
        _make_rank(
            instance_name="ctx_tep4",
            rank=r,
            tp_size=4,
            enable_attention_dp=False,
            use_fp8=True,
            with_mtp=True,
            tokens_per_block=64,
        )
        for r in range(4)
    ]
    gen_ranks = [
        _make_rank(
            instance_name="gen_dep4",
            rank=g,
            tp_size=4,
            enable_attention_dp=True,
            use_fp8=True,
            with_mtp=True,
            tokens_per_block=64,
        )
        for g in range(4)
    ]
    registrars = [PeerRegistrar(c.rank_info, c.extractor) for c in ctx_ranks]
    for reg in registrars:
        for gen in gen_ranks:
            reg.register("gen_dep4", gen.rank_info.instance_rank, gen.rank_info)

    for g_dp, gen in enumerate(gen_ranks):
        for lg_idx, lg in enumerate(ctx_ranks[0].page_table.layer_groups):
            for pi, pv in enumerate(lg.pool_views):
                elected = [
                    r
                    for r, reg in enumerate(registrars)
                    if reg.should_send_pool(
                        reg.get_peer_overlap(gen.rank_info, peer_dp_rank=g_dp),
                        gen.rank_info,
                        lg_idx,
                        pi,
                    )
                ]
                if lg.kind == CacheKind.PAGED:
                    assert elected == [g_dp], (
                        f"Role {sorted(pv.pool_role)} for DEP4 dp_rank={g_dp} elected {elected}"
                    )
                else:
                    # All 4 CTX ranks own unique 1/4 shards of 7-section CONV and 40-head SSM.
                    assert elected == [0, 1, 2, 3], (
                        f"GDP role {sorted(pv.pool_role)} must gather from all 4 CTX ranks; got {elected}"
                    )


# ---------------------------------------------------------------------------
# 4. Negative cases: mismatched MTP, mismatched KV quant, mismatched TPB,
#    mismatched GDP recurrent geometry, and non-Python/non-NIXL routing rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16", "fp8_528b"])
@pytest.mark.parametrize(
    "ctx_mtp,gen_mtp",
    [(True, False), (False, True)],
    ids=["ctx_mtp_gen_nomtp", "ctx_nomtp_gen_mtp"],
)
def test_negative_mismatched_mtp_layer_counts_rejected(
    use_fp8: bool,
    ctx_mtp: bool,
    gen_mtp: bool,
) -> None:
    """Mismatched MTP layer counts CTX vs GEN must fail draft-layer validation and pool coverage."""
    ctx = _make_rank(
        instance_name="ctx",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=use_fp8,
        with_mtp=ctx_mtp,
        report_explicit_draft_layers=True,
    )
    gen = _make_rank(
        instance_name="gen",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=use_fp8,
        with_mtp=gen_mtp,
        report_explicit_draft_layers=True,
    )
    registrar = PeerRegistrar(ctx.rank_info, ctx.extractor)
    with pytest.raises(ValueError, match="unified draft KV layer count differs"):
        registrar.register("gen", 0, gen.rank_info)

    # Even without explicit draft_layer_ids, page-table layer counts and FP8 view counts disagree.
    ctx_attn_layers = len(ctx.page_table.layer_groups[0].local_layers)
    gen_attn_layers = len(gen.page_table.layer_groups[0].local_layers)
    assert ctx_attn_layers != gen_attn_layers
    assert {ctx_attn_layers, gen_attn_layers} == {_NUM_MAIN_ATTN_LAYERS, _NUM_MAIN_ATTN_LAYERS + 1}
    if use_fp8:
        ctx_views = len(ctx.page_table.layer_groups[0].pool_views)
        gen_views = len(gen.page_table.layer_groups[0].pool_views)
        assert {ctx_views, gen_views} == {2, 3}
        pool_map = registrar.get_pool_mapping(gen.rank_info)
        mapped_attn_views = sum(1 for (lg_id, _) in pool_map if lg_id == 0)
        assert mapped_attn_views == 2 < max(ctx_views, gen_views)


@pytest.mark.parametrize("with_mtp", [False, True], ids=["no_mtp", "with_mtp"])
@pytest.mark.parametrize(
    "ctx_fp8,gen_fp8",
    [(True, False), (False, True)],
    ids=["ctx_fp8_gen_bf16", "ctx_bf16_gen_fp8"],
)
def test_negative_mismatched_kv_quant_mode_bf16_vs_fp8_rejected(
    with_mtp: bool,
    ctx_fp8: bool,
    gen_fp8: bool,
) -> None:
    """Mismatched KV quant mode (BF16 vs 528-B FP8) must be rejected by both policy and registrar."""
    ctx = _make_rank(
        instance_name="ctx",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=ctx_fp8,
        with_mtp=with_mtp,
    )
    gen = _make_rank(
        instance_name="gen",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=gen_fp8,
        with_mtp=with_mtp,
    )
    with pytest.raises(ValueError, match="replicated roles differ"):
        AttentionPolicy.validate_peer_compatible(ctx.page_table, gen.page_table)

    assert AttentionPolicy(ctx.rank_info).check_peer_compatible(gen.rank_info) is False

    registrar = PeerRegistrar(ctx.rank_info, ctx.extractor)
    with pytest.raises(ValueError, match="incompatible"):
        registrar.register("gen", 0, gen.rank_info)


@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16", "fp8_528b"])
def test_negative_mismatched_tokens_per_block_rejected(use_fp8: bool) -> None:
    """Replicated INDEX_KEY and FP8 KV pools require identical tokens_per_block across peers."""
    ctx = _make_rank(
        instance_name="ctx",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=use_fp8,
        with_mtp=False,
        tokens_per_block=32,
    )
    gen = _make_rank(
        instance_name="gen",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=use_fp8,
        with_mtp=False,
        tokens_per_block=64,
    )
    assert AttentionPolicy(ctx.rank_info).check_peer_compatible(gen.rank_info) is False
    registrar = PeerRegistrar(ctx.rank_info, ctx.extractor)
    with pytest.raises(ValueError, match="incompatible"):
        registrar.register("gen", 0, gen.rank_info)


def test_negative_mamba_policy_rejects_mismatched_sections_ssm_dtype_and_global_size() -> None:
    """MambaPolicy must reject corrupted section counts, SSM dtype changes, and unsharded TP."""
    ctx = _make_rank(
        instance_name="ctx_tep4",
        rank=0,
        tp_size=4,
        enable_attention_dp=False,
        use_fp8=True,
        with_mtp=False,
    )
    gen = _make_rank(
        instance_name="gen_dep4",
        rank=0,
        tp_size=4,
        enable_attention_dp=True,
        use_fp8=True,
        with_mtp=False,
    )

    # 1. Wrong conv section count (e.g., 3 Mamba2 sections instead of 7 GDP sections).
    gen_bad_sections = _make_rank(
        instance_name="gen_bad_sec",
        rank=0,
        tp_size=4,
        enable_attention_dp=True,
        use_fp8=True,
        with_mtp=False,
    )
    conv_pv = _views_by_role(gen_bad_sections.page_table.layer_groups[1])[
        frozenset({str(MambaRole.CONV_STATE)})
    ]
    conv_pv.section_bytes = [56320, 56320, 56320]
    with pytest.raises(ValueError, match="section count"):
        MambaPolicy.validate_peer_compatible(
            ctx.rank_info, gen_bad_sections.rank_info, ctx.page_table, gen_bad_sections.page_table
        )

    # 2. Wrong SSM bytes_per_head (e.g., BF16 16,384 B instead of FP32 32,768 B).
    gen_bad_ssm = _make_rank(
        instance_name="gen_bad_ssm",
        rank=0,
        tp_size=4,
        enable_attention_dp=True,
        use_fp8=True,
        with_mtp=False,
    )
    ssm_pv = _views_by_role(gen_bad_ssm.page_table.layer_groups[1])[
        frozenset({str(MambaRole.SSM_STATE)})
    ]
    ssm_pv.bytes_per_head = _GDP_SSM_BYTES_PER_HEAD // 2
    with pytest.raises(ValueError, match="bytes_per_head"):
        MambaPolicy.validate_peer_compatible(
            ctx.rank_info, gen_bad_ssm.rank_info, ctx.page_table, gen_bad_ssm.page_table
        )

    # 3. Unsharded (mamba_tp=1) page table paired with a rank claiming mamba_tp=4 fails global check.
    with pytest.raises(ValueError, match="global \\(TP-aggregated\\)"):
        MambaPolicy.validate_peer_compatible(
            ctx.rank_info, gen.rank_info, gen.page_table, gen.page_table
        )


@pytest.mark.parametrize(
    "transceiver,expected_error",
    [
        (
            CacheTransceiverConfig(backend="NIXL", transceiver_runtime="CPP"),
            "Python cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="DEFAULT", transceiver_runtime="CPP"),
            "Python cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="UCX", transceiver_runtime="PYTHON"),
            "NIXL cache transceiver",
        ),
        (
            CacheTransceiverConfig(backend="MPI", transceiver_runtime="PYTHON"),
            "NIXL cache transceiver",
        ),
    ],
)
def test_negative_routing_rejects_non_python_or_non_nixl_transceiver(
    transceiver: CacheTransceiverConfig,
    expected_error: str,
) -> None:
    """Routing must reject CPP transceiver and non-NIXL backends while admitting Python NIXL."""
    cfg = Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig(), mxfp4_routed_experts=True)
    mapping = Mapping(
        world_size=4,
        rank=0,
        gpus_per_node=4,
        tp_size=4,
        pp_size=1,
        moe_ep_size=4,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    model_cfg = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.W4A16_MXFP4, group_size=32),
        spec_config=None,
        disable_mm_encoder=False,
        allreduce_strategy=None,
    )
    kv_cfg = SimpleNamespace(
        dtype="fp8",
        max_attention_window=None,
        enable_kv_pool_rebalance=False,
        mamba_ssm_cache_dtype="auto",
        mamba_ssm_stochastic_rounding=False,
    )

    bad_args = SimpleNamespace(
        attn_backend="TRTLLM",
        torch_compile_config=None,
        kv_cache_config=kv_cfg,
        cache_transceiver_config=transceiver,
        enable_locality_domains=False,
        disable_mm_encoder=False,
        allreduce_strategy=None,
    )
    with pytest.raises(NoTarget, match=expected_error):
        routing.route_conditional_generation(model_cfg, bad_args, (10, 3))

    good_args = SimpleNamespace(
        attn_backend="TRTLLM",
        torch_compile_config=None,
        kv_cache_config=kv_cfg,
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON"
        ),
        enable_locality_domains=False,
        disable_mm_encoder=False,
        allreduce_strategy=None,
    )
    assert (
        routing.route_conditional_generation(model_cfg, good_args, (10, 3))
        is Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2
    )
    assert (
        routing.route_conditional_generation(model_cfg, good_args, (10, 0))
        is Mistral5FlashMxfp4ForConditionalGenerationV2
    )

    text_model_cfg = SimpleNamespace(
        **{
            **model_cfg.__dict__,
            "pretrained_config": Mistral5FlashConfig(vision_config=None, mxfp4_routed_experts=True),
        }
    )
    with pytest.raises(NoTarget, match=expected_error):
        routing.route_causal_lm(text_model_cfg, bad_args, (10, 3))
    assert (
        routing.route_causal_lm(text_model_cfg, good_args, (10, 3))
        is Mistral5FlashMxfp4Sm103TepForCausalLM
    )
    assert (
        routing.route_causal_lm(text_model_cfg, good_args, (10, 0)) is Mistral5FlashMxfp4ForCausalLM
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("use_paged_context_fmha", "is_pure_decode", "expect_sparse"),
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ],
)
def test_bf16_paged_context_routes_through_sparse_attention(
    monkeypatch: pytest.MonkeyPatch,
    use_paged_context_fmha: bool,
    is_pure_decode: bool,
    expect_sparse: bool,
) -> None:
    """BF16 context calls with use_paged_context_fmha=True must use StaticTokenSparse."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
        fp8_dsa_indexer as idx_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
        index_pool_rows as pool_mod,
    )

    hidden, heads_q, heads_kv, head_dim, topk = 16, 2, 1, 8, 2048
    tokens = 4
    dec = object.__new__(dec_mod.Mistral5FlashDecoder)
    dec.index_topk = topk
    dec.index_n_heads = 2
    dec.index_head_dim = 8
    dec.indexer_norm_eps = 1e-6
    dec._indexer_decode_workspace = None
    dec.heads_q = heads_q
    dec.heads_kv = heads_kv
    dec.head_dim = head_dim
    dec.w = {
        "l0_idx_wq_b": torch.zeros((16, hidden), dtype=torch.bfloat16),
        "l0_qkv": torch.zeros(((heads_q + 2 * heads_kv) * head_dim, hidden), dtype=torch.bfloat16),
        "l0_o": torch.zeros((hidden, heads_q * head_dim), dtype=torch.bfloat16),
    }
    dec._build_indexer_weights = lambda _prefix: None
    dec.tp_reduce = lambda x: x

    seen_skip_select: list[bool] = []
    seen_thop_calls: list[dict[str, object]] = []

    def _fake_indexer(*_args, skip_select: bool = False, **_kwargs):
        seen_skip_select.append(skip_select)
        if skip_select:
            return None
        return torch.zeros((tokens, topk), dtype=torch.int32)

    def _fake_index_pool_rows(topk_indices, *_args, **_kwargs):
        return torch.zeros((1, topk_indices.shape[0], topk_indices.shape[1]), dtype=torch.int32)

    def _fake_thop_attention(*, q, output, **kwargs):
        seen_thop_calls.append(dict(kwargs, q_rows=q.shape[0]))
        output.zero_()

    monkeypatch.setattr(idx_mod, "run_fp8_dsa_indexer", _fake_indexer)
    monkeypatch.setattr(pool_mod, "index_pool_rows", _fake_index_pool_rows)
    monkeypatch.setattr(dec_mod, "thop_attention", _fake_thop_attention)

    kv_mgr = SimpleNamespace(
        use_fp8_sparse_mqa=False,
        layer_offsets={0: 0},
        get_index_k_buffers=lambda _lid: (None, None),
    )
    attn_md = SimpleNamespace(
        kv_cache_manager=kv_mgr,
        max_seq_len=512,
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 1, 2, 4), dtype=torch.int32),
    )
    step_args = {
        "predicted_tokens_per_seq": 1,
        "num_ctx_tokens": 0 if is_pure_decode else tokens,
        "use_paged_context_fmha": use_paged_context_fmha,
        "tokens_per_block": 64,
    }
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    requests = torch.zeros((tokens,), dtype=torch.int32)

    dec._run_attention(
        0,
        "l0_",
        x,
        x,
        step_args,
        attn_md,
        requests=requests,
        max_kv_len=tokens,
    )

    assert seen_skip_select == [not expect_sparse]
    assert len(seen_thop_calls) == 1
    if expect_sparse:
        assert seen_thop_calls[0]["attention_input_type"] == 1
        assert seen_thop_calls[0]["sparse_attn_indices"] is not None
        assert seen_thop_calls[0]["num_sparse_topk"] == topk
    else:
        assert seen_thop_calls[0].get("sparse_attn_indices") is None
        assert seen_thop_calls[0]["attention_input_type"] == 0
