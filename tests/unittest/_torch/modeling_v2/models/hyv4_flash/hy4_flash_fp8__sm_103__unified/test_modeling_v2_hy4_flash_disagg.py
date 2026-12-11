# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hy4-Flash heterogeneous disaggregated serving (``tep2 -> tep4`` NIXL).

Verifies:
1. Routing, ``get_preferred_transceiver_runtime() == "PYTHON"``, and ``disagg/ctx_config.yaml``
   (``tep2``, ``free_gpu_memory_fraction=0.45``) / ``disagg/gen_config.yaml`` (``tep4``, ``0.65``)
   compatibility.
2. ``Hy4FlashKVCacheManager`` hybrid 12 sparse IndexPool MLA + 30 SWA MLA layer groups
   (``sliding_window=512``, ``max_seq_len=5120``, uniform 576-dim ``SELFKONLY``):
   ``build_page_table_from_manager``, ``RankInfo`` wire round-trip, ``AttentionPolicy`` peer
   compatibility, ``IntactMapper`` (``Role.KEY``) + ``ReplicatedMapper`` (``Role.INDEX_KEY``).
3. Real ``KvCacheTransceiverV2`` NIXL transfer between ``tep2`` context and ``tep4`` generation
   across BF16 and FP8 KV caches for prompts both shorter and longer than the 512-token SWA
   window (verifying every byte of all 12 sparse KV + ``Role.INDEX_KEY`` buffers and all 30 SWA
   active-window KV buffers).
4. Generation-only server ``EngramHistorySlots`` prompt-tail seeding via
   ``prepare_disagg_generation_request`` / ``prepare_request_inputs`` (including dummy-id collision
   safety and non-poisoning of ``_fwd_stream`` during CUDA graph capture), plus full 4-layer
   (sparse + Engram + SWA) disaggregated prefill -> NIXL transfer -> gen-only CUDA-graph decode
   parity against an aggregated prefill+decode baseline across the >512-token SWA boundary.
"""

from __future__ import annotations

import os
import threading
import uuid
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
import tensorrt_llm.tensorrt_llm_transfer_agent_binding  # noqa: F401
from tensorrt_llm import DisaggregatedParams, Mapping, SamplingParams
from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
from tensorrt_llm._torch.configs.hy_v4_flash import HYV4FlashConfig, HYV4FlashTextConfig
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import (
    AttentionPolicy,
    IntactMapper,
    ReplicatedMapper,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
    KVRegionExtractorV1,
    build_page_table_from_manager,
)
from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.disaggregation.resource.utils import get_pool_bytes
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.modeling import (
    EngramHistorySlots,
    ModelingV2Hy4FlashFp8Sm103Unified,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
    engram_hash_lookback as _ehlb,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.pool import (
    INDEX_PAGE_BYTES,
    MLA_LATENT_DIM,
    TOKENS_PER_BLOCK,
    Hy4FlashKVCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.weights import (
    FP8_BLOCK,
    load_state_dict_into_model,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.routing import (
    hy4_flash_deployment_refused,
    route,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import ByHead, Replicated
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    CudaGraphConfig,
    KvCacheConfig,
    TorchLlmArgs,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

LOOKUP_TABLE_SIZE = _ehlb.LOOKUP_TABLE_SIZE
PAD_ID = _ehlb.PAD_ID

# Single-process threaded NIXL harness settings (matching tests/unittest/disaggregated/kv_transfer_harness.py).
os.environ.setdefault("TRTLLM_NIXL_NUM_THREADS", "1")
os.environ.setdefault("UCX_TLS", "^ib,gdr_copy,cuda_ipc")


def _make_full_hy4_config() -> HYV4FlashConfig:
    text = HYV4FlashTextConfig(
        num_hidden_layers=42,
        engram_layer_ids=[2, 12, 22, 32],
        quantization_config={
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    return HYV4FlashConfig(
        text_config=text,
        architectures=["HYV4FlashForConditionalGeneration"],
        dfly_num_hidden_layers=5,
    )


def _make_model_config(cfg: HYV4FlashConfig, mapping: Mapping) -> ModelConfig:
    return ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
    )


class _ThreadSafeDistributed:
    """Barrier-based Distributed mock for single-process multi-rank KvCacheTransceiverV2 tests."""

    def __init__(
        self,
        local_rank: int,
        world_size: int,
        tp_size: int,
        pp_size: int,
        tp_rank: int,
        pp_rank: int,
        shared: dict,
    ) -> None:
        self.rank = local_rank
        self._world_size = world_size
        self._tp_size = tp_size
        self._pp_size = pp_size
        self._tp_rank = tp_rank
        self._pp_rank = pp_rank
        self._s = shared
        self._bcast_idx = 0
        self._ag_idx = 0
        self._pp_ag_idx = 0
        self._tp_ag_idx = 0

    @property
    def tp_size(self) -> int:
        return self._tp_size

    @property
    def pp_size(self) -> int:
        return self._pp_size

    @property
    def world_size(self) -> int:
        return self._world_size

    def broadcast(self, obj, root: int = 0):
        idx = self._bcast_idx
        self._bcast_idx += 1
        key = f"bcast_{idx}"
        if self.rank == root:
            self._s[key] = obj
        self._s["barrier"].wait()
        result = self._s[key]
        self._s["barrier"].wait()
        return result

    def allgather(self, obj):
        idx = self._ag_idx
        self._ag_idx += 1
        key = f"ag_{idx}"
        with self._s["lock"]:
            if key not in self._s:
                self._s[key] = [None] * self._world_size
            self._s[key][self.rank] = obj
        self._s["barrier"].wait()
        result = list(self._s[key])
        self._s["barrier"].wait()
        return result

    def pp_allgather(self, obj):
        idx = self._pp_ag_idx
        self._pp_ag_idx += 1
        key = f"pp_ag_{idx}_tp{self._tp_rank}"
        with self._s["lock"]:
            if key not in self._s:
                self._s[key] = [None] * self._pp_size
            self._s[key][self._pp_rank] = obj
        self._s["barrier"].wait()
        result = list(self._s[key])
        self._s["barrier"].wait()
        return result

    def tp_allgather(self, obj):
        idx = self._tp_ag_idx
        self._tp_ag_idx += 1
        key = f"tp_ag_{idx}_pp{self._pp_rank}"
        with self._s["lock"]:
            if key not in self._s:
                self._s[key] = [None] * self._tp_size
            self._s[key][self._tp_rank] = obj
        self._s["barrier"].wait()
        result = list(self._s[key])
        self._s["barrier"].wait()
        return result


def _run_concurrent(items, fn):
    errors = [None] * len(items)
    results = [None] * len(items)

    def _worker(idx, item):
        try:
            results[idx] = fn(item)
        except Exception as exc:
            errors[idx] = exc

    threads = [threading.Thread(target=_worker, args=(i, item)) for i, item in enumerate(items)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for err in errors:
        if err is not None:
            raise err
    return results


def _create_hy4_managers(
    tp: int,
    cfg: HYV4FlashConfig,
    dtype: DataType = DataType.BF16,
    *,
    max_tokens: int = 8192,
    max_seq_len: int = 5120,
    max_batch_size: int = 16,
    enable_dp: bool = False,
) -> List[Hy4FlashKVCacheManager]:
    kv_dtype_str = "fp8" if dtype == DataType.FP8 else "auto"
    num_layers = int(cfg.text_config.num_hidden_layers)
    managers: List[Hy4FlashKVCacheManager] = []
    for rank in range(tp):
        mapping = Mapping(
            world_size=tp,
            rank=rank,
            tp_size=tp,
            pp_size=1,
            moe_tp_size=1,
            moe_ep_size=tp,
            enable_attention_dp=enable_dp,
        )
        kv_cfg = KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=max_tokens,
            tokens_per_block=TOKENS_PER_BLOCK,
            dtype=kv_dtype_str,
        )
        managers.append(
            Hy4FlashKVCacheManager(
                kv_cfg,
                CacheType.SELFKONLY,
                num_layers=num_layers,
                num_kv_heads=1,
                head_dim=MLA_LATENT_DIM,
                tokens_per_block=TOKENS_PER_BLOCK,
                max_seq_len=max_seq_len,
                max_batch_size=max_batch_size,
                mapping=mapping,
                dtype=dtype,
                pretrained_config=cfg,
                is_disagg=True,
            )
        )
    return managers


def _create_instance_transceivers(
    tp: int,
    managers: Sequence[Hy4FlashKVCacheManager],
    config: CacheTransceiverConfig,
    enable_dp: bool = False,
) -> List[KvCacheTransceiverV2]:
    shared = {"barrier": threading.Barrier(tp), "lock": threading.Lock()}
    results: List[Optional[KvCacheTransceiverV2]] = [None] * tp
    errors: List[Optional[BaseException]] = [None] * tp

    def _init(rank: int):
        try:
            mapping = Mapping(
                world_size=tp,
                rank=rank,
                tp_size=tp,
                pp_size=1,
                moe_tp_size=1,
                moe_ep_size=tp,
                enable_attention_dp=enable_dp,
            )
            dist_mock = _ThreadSafeDistributed(rank, tp, tp, 1, rank, 0, shared)
            results[rank] = KvCacheTransceiverV2(
                mapping=mapping,
                dist=dist_mock,
                kv_cache_manager=managers[rank],
                cache_transceiver_config=config,
            )
        except BaseException as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=_init, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for err in errors:
        if err is not None:
            raise err
    return [tc for tc in results if tc is not None]


def _zero_physical_pools(manager: Hy4FlashKVCacheManager) -> None:
    page_table = KVRegionExtractorV1(manager).page_table
    unique_pools: Dict[int, int] = {}
    for pool_group in page_table.pool_groups:
        for pool in pool_group.pools:
            unique_pools[pool.base_address] = max(
                unique_pools.get(pool.base_address, 0), get_pool_bytes(pool)
            )
    for base_address, size in unique_pools.items():
        tensor = convert_to_torch_tensor(TensorWrapper(base_address, DataType.INT8, [size]))
        tensor.zero_()


def _fill_hy4_ctx_pools(managers: Sequence[Hy4FlashKVCacheManager]) -> None:
    """Fill every CTX rank with identical layer- and block-dependent KV and IndexPool patterns."""
    for manager in managers:
        _zero_physical_pools(manager)
        for layer_idx in manager.pp_layers:
            kv = manager.get_kv_cache_4d(layer_idx)  # [P, 1, 64, 576]
            p_dim = kv.shape[0]
            pages = torch.arange(p_dim, device=kv.device, dtype=torch.int32)[:, None, None]
            toks = torch.arange(TOKENS_PER_BLOCK, device=kv.device, dtype=torch.int32)[
                None, :, None
            ]
            dims = torch.arange(MLA_LATENT_DIM, device=kv.device, dtype=torch.int32)[None, None, :]
            vals = ((layer_idx * 31 + pages * 17 + toks * 7 + dims * 3) % 97) - 48
            kv[:, 0, :, :].copy_(vals.to(kv.dtype))

            if layer_idx in manager._sparse_layer_set:
                raw_k, grp_k, grp_s, grp_pos, div = manager.get_indexpool_views(layer_idx)
                assert div == 1
                n_idx = raw_k.shape[0]
                ip = torch.arange(n_idx, device=raw_k.device, dtype=torch.int32)
                t_rng = torch.arange(TOKENS_PER_BLOCK, device=raw_k.device, dtype=torch.int32)
                g_rng = torch.arange(16, device=raw_k.device, dtype=torch.int32)
                d_rng = torch.arange(128, device=raw_k.device, dtype=torch.int32)
                raw_vals = (
                    (
                        layer_idx * 19
                        + ip[:, None, None] * 13
                        + t_rng[None, :, None] * 5
                        + d_rng[None, None, :]
                    )
                    % 89
                ) - 44
                raw_k.copy_(raw_vals.to(torch.bfloat16))
                grp_vals = (
                    (
                        layer_idx * 23
                        + ip[:, None, None] * 11
                        + g_rng[None, :, None] * 7
                        + d_rng[None, None, :]
                    )
                    % 61
                ) - 30
                grp_k.copy_(grp_vals.to(torch.float8_e4m3fn))
                grp_s.copy_(
                    (1.0 + ((layer_idx * 7 + ip[:, None] * 3 + g_rng[None, :]) % 37).float() * 0.01)
                )
                for axis in range(3):
                    grp_pos[:, :, axis].copy_(
                        layer_idx * 10000 + ip[:, None] * 64 + g_rng[None, :] * 4 + axis
                    )


def _valid_block_positions(
    manager: Hy4FlashKVCacheManager, request_id: int, layer_idx: int
) -> List[tuple[int, int]]:
    """Return ``(logical_block_pos, physical_page_id)`` pairs for all allocated blocks."""
    indices = manager.get_batch_cache_indices([request_id], layer_idx)[0]
    return [(pos, page) for pos, page in enumerate(indices) if page >= 0]


# ---------------------------------------------------------------------------
# 1. CPU checks: routing, preferred transceiver runtime, disagg configs
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_disagg_routing_and_preferred_transceiver_runtime() -> None:
    assert ModelingV2Hy4FlashFp8Sm103Unified.get_preferred_transceiver_runtime() == "PYTHON"
    assert ModelingV2Hy4FlashFp8Sm103Unified.get_model_defaults(None) == {
        "kv_cache_config": {"tokens_per_block": TOKENS_PER_BLOCK}
    }

    cfg = _make_full_hy4_config()

    # Context server config (disagg/ctx_config.yaml: tep2, no CUDA graphs, overlap off, 0.45 KV frac)
    ctx_mapping = Mapping(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, rank=0)
    ctx_args = TorchLlmArgs(
        model="dummy",
        tensor_parallel_size=2,
        moe_expert_parallel_size=2,
        pipeline_parallel_size=1,
        disable_overlap_scheduler=True,
        enable_chunked_prefill=False,
        cuda_graph_config=None,
        max_batch_size=16,
        max_num_tokens=5120,
        max_seq_len=5120,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.45,
            tokens_per_block=TOKENS_PER_BLOCK,
        ),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
    )
    assert (
        hy4_flash_deployment_refused(_make_model_config(cfg, ctx_mapping), ctx_args, (10, 3)) == []
    )
    assert (
        route(_make_model_config(cfg, ctx_mapping), ctx_args, (10, 3))
        is ModelingV2Hy4FlashFp8Sm103Unified
    )
    assert ctx_args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    # Generation server config (disagg/gen_config.yaml: tep4, CUDA graphs [1..64] padded, 0.65 KV frac)
    gen_mapping = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=0)
    gen_args = TorchLlmArgs(
        model="dummy",
        tensor_parallel_size=4,
        moe_expert_parallel_size=4,
        pipeline_parallel_size=1,
        disable_overlap_scheduler=False,
        enable_chunked_prefill=False,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
        max_batch_size=64,
        max_num_tokens=5120,
        max_seq_len=5120,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.65,
            tokens_per_block=TOKENS_PER_BLOCK,
        ),
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
    )
    assert (
        hy4_flash_deployment_refused(_make_model_config(cfg, gen_mapping), gen_args, (10, 3)) == []
    )
    assert (
        route(_make_model_config(cfg, gen_mapping), gen_args, (10, 3))
        is ModelingV2Hy4FlashFp8Sm103Unified
    )
    assert gen_args.cache_transceiver_config.transceiver_runtime == "PYTHON"


# ---------------------------------------------------------------------------
# 2. Page table serialization, peer compatibility, and IntactMapper selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8], ids=["bf16", "fp8"])
def test_hy4_flash_page_table_and_mapper_tep2_to_tep4(kv_dtype: DataType) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = _make_full_hy4_config()
    ctx_mgrs = _create_hy4_managers(2, cfg, kv_dtype, max_tokens=2048)
    gen_mgrs = _create_hy4_managers(4, cfg, kv_dtype, max_tokens=2048)
    try:
        ctx_pt = build_page_table_from_manager(ctx_mgrs[0])
        gen_pt = build_page_table_from_manager(gen_mgrs[0])

        assert ctx_pt.tokens_per_block == TOKENS_PER_BLOCK
        assert gen_pt.tokens_per_block == TOKENS_PER_BLOCK
        assert len(ctx_pt.layer_groups) == 2
        assert len(gen_pt.layer_groups) == 2

        # Verify page table spec on both sides
        for mgr in (ctx_mgrs[0], gen_mgrs[0]):
            spec = mgr.page_table_spec()
            assert spec.role_layouts[Role.KEY] == ByHead(total=1)
            assert spec.role_layouts[Role.INDEX_KEY] == Replicated()
            assert mgr.get_disagg_role_mapper_kinds() == {
                Role.ALL: MapperKind.INDEXED,
                Role.INDEX_KEY: MapperKind.REPLICATED,
            }

        # Identify sparse (12 layers, window 5120) and SWA (30 layers, window 512) groups
        elem_bytes = 1 if kv_dtype == DataType.FP8 else 2
        expected_kv_bytes = TOKENS_PER_BLOCK * MLA_LATENT_DIM * elem_bytes

        sparse_lg = next(lg for lg in ctx_pt.layer_groups if len(lg.local_layers) == 12)
        swa_lg = next(lg for lg in ctx_pt.layer_groups if len(lg.local_layers) == 30)
        assert {layer.global_layer_id for layer in sparse_lg.local_layers} == set(
            ctx_mgrs[0].sparse_layer_ids
        )
        assert {layer.global_layer_id for layer in swa_lg.local_layers} == set(
            ctx_mgrs[0]._swa_layer_ids
        )
        assert swa_lg.sliding_window_size == 512
        assert sparse_lg.sliding_window_size in (None, 5120)

        # Sparse group exposes KEY (INDEXED, 1 head) + INDEX_KEY (REPLICATED, 18,688 B/page)
        assert len(sparse_lg.pool_views) == 2
        sparse_kv_pv = next(
            pv for pv in sparse_lg.pool_views if pv.mapper_kind == MapperKind.INDEXED
        )
        sparse_idx_pv = next(
            pv for pv in sparse_lg.pool_views if pv.mapper_kind == MapperKind.REPLICATED
        )
        assert sparse_kv_pv.pool_role == frozenset({str(Role.KEY)})
        assert sparse_kv_pv.num_kv_heads == 1
        assert sparse_kv_pv.bytes_per_layer == expected_kv_bytes
        assert sparse_idx_pv.pool_role == frozenset({str(Role.INDEX_KEY)})
        assert sparse_idx_pv.bytes_per_layer == INDEX_PAGE_BYTES

        # SWA group exposes KEY (INDEXED, 1 head) only
        assert len(swa_lg.pool_views) == 1
        swa_kv_pv = swa_lg.pool_views[0]
        assert swa_kv_pv.mapper_kind == MapperKind.INDEXED
        assert swa_kv_pv.pool_role == frozenset({str(Role.KEY)})
        assert swa_kv_pv.num_kv_heads == 1
        assert swa_kv_pv.bytes_per_layer == expected_kv_bytes

        # Wire-serialize RankInfo for tep2 ctx and tep4 gen and verify AttentionPolicy compatibility
        ctx_ri = RankInfo(
            instance_name="ctx_tep2",
            instance_rank=0,
            tp_size=2,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            layer_num_per_pp=[42],
            sender_endpoints=["tcp://127.0.0.1:10001"],
            self_endpoint="tcp://127.0.0.1:10002",
            transfer_engine_info=b"ctx",
            device_id=0,
            attention=AttentionInfo(
                kv_heads_per_rank=1,
                tokens_per_block=TOKENS_PER_BLOCK,
                dims_per_head=MLA_LATENT_DIM,
                element_bytes=elem_bytes,
                enable_attention_dp=False,
                is_mla=True,
            ),
            page_table=ctx_pt,
        )
        gen_ri_raw = RankInfo(
            instance_name="gen_tep4",
            instance_rank=0,
            tp_size=4,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            layer_num_per_pp=[42],
            sender_endpoints=["tcp://127.0.0.1:20001"],
            self_endpoint="tcp://127.0.0.1:20002",
            transfer_engine_info=b"gen",
            device_id=0,
            attention=AttentionInfo(
                kv_heads_per_rank=1,
                tokens_per_block=TOKENS_PER_BLOCK,
                dims_per_head=MLA_LATENT_DIM,
                element_bytes=elem_bytes,
                enable_attention_dp=False,
                is_mla=True,
            ),
            page_table=gen_pt,
        )
        gen_ri = RankInfo.from_bytes(gen_ri_raw.to_bytes())

        policy = AttentionPolicy(ctx_ri)
        assert policy.check_peer_compatible(gen_ri)
        policy.validate_peer_compatible(ctx_pt, gen_ri.page_table)

        gen_sparse_lg = next(
            lg for lg in gen_ri.page_table.layer_groups if len(lg.local_layers) == 12
        )
        gen_sparse_kv_pv = next(
            pv for pv in gen_sparse_lg.pool_views if pv.mapper_kind == MapperKind.INDEXED
        )
        gen_sparse_idx_pv = next(
            pv for pv in gen_sparse_lg.pool_views if pv.mapper_kind == MapperKind.REPLICATED
        )

        head_match, is_dup_head = policy.head_match(gen_ri, sparse_kv_pv, gen_sparse_kv_pv)
        assert head_match is True
        assert is_dup_head is True
        assert policy.duplicate_head_factors(gen_ri, sparse_kv_pv, gen_sparse_kv_pv) == (1, 2)

        kv_mapper = policy.build_mapper(
            peer_ri=gen_ri,
            mapper_kind=MapperKind.INDEXED,
            self_layer_offsets=[0],
            peer_layer_offsets=[0],
            self_bytes_per_layer=expected_kv_bytes,
            peer_bytes_per_layer=expected_kv_bytes,
            self_pv=sparse_kv_pv,
            peer_pv=gen_sparse_kv_pv,
        )
        idx_mapper = policy.build_mapper(
            peer_ri=gen_ri,
            mapper_kind=MapperKind.REPLICATED,
            self_layer_offsets=[0],
            peer_layer_offsets=[0],
            self_bytes_per_layer=INDEX_PAGE_BYTES,
            peer_bytes_per_layer=INDEX_PAGE_BYTES,
            self_pv=sparse_idx_pv,
            peer_pv=gen_sparse_idx_pv,
        )
        assert type(kv_mapper) is IntactMapper
        assert type(idx_mapper) is ReplicatedMapper
    finally:
        for mgr in ctx_mgrs + gen_mgrs:
            mgr.shutdown()


# ---------------------------------------------------------------------------
# 3. Real KvCacheTransceiverV2 NIXL transfer: tep2 -> tep4 (42 layers, SWA+Sparse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8], ids=["bf16", "fp8"])
@pytest.mark.parametrize(
    "update_before_transfer", [True, False], ids=["update_before", "update_after"]
)
def test_hy4_flash_nixl_kv_transfer_tep2_to_tep4(
    kv_dtype: DataType, update_before_transfer: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    cfg = _make_full_hy4_config()
    ctx_tp, gen_tp = 2, 4
    # Mix of sub-window (65, 256), exact SWA window (512), and post-window (>512: 640, 777) prompts
    request_lengths = [65, 256, 512, 640, 777]

    ctx_mgrs = _create_hy4_managers(ctx_tp, cfg, kv_dtype, max_tokens=8192, max_batch_size=16)
    gen_mgrs = _create_hy4_managers(gen_tp, cfg, kv_dtype, max_tokens=8192, max_batch_size=16)
    _fill_hy4_ctx_pools(ctx_mgrs)
    for mgr in gen_mgrs:
        _zero_physical_pools(mgr)

    tc_cfg = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        max_tokens_in_buffer=1024,
    )
    ctx_tcs = _create_instance_transceivers(ctx_tp, ctx_mgrs, tc_cfg)
    gen_tcs = _create_instance_transceivers(gen_tp, gen_mgrs, tc_cfg)

    try:
        endpoints = ctx_tcs[0].get_disaggregated_params().get("ctx_info_endpoint") or []
        ctx_info_endpoint = endpoints[0]
        sampling_params = SamplingParams()

        ctx_reqs: List[LlmRequest] = []
        gen_reqs: List[LlmRequest] = []
        for req_idx, req_len in enumerate(request_lengths):
            unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
            ctx_rid = req_idx * 2
            gen_rid = req_idx * 2 + 1
            tokens = [(req_idx * 1009 + i * 17 + 5) % 100000 for i in range(req_len)]

            ctx_req = LlmRequest(
                request_id=ctx_rid,
                max_new_tokens=1,
                input_tokens=tokens,
                sampling_config=tensorrt_llm.bindings.SamplingConfig(
                    sampling_params._get_sampling_config()
                ),
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
            )
            ctx_req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=unique_rid)
            ctx_reqs.append(ctx_req)

            gen_req = LlmRequest(
                request_id=gen_rid,
                max_new_tokens=1,
                input_tokens=tokens,
                sampling_config=tensorrt_llm.bindings.SamplingConfig(
                    sampling_params._get_sampling_config()
                ),
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
            )
            gen_req.py_disaggregated_params = DisaggregatedParams(
                ctx_request_id=ctx_rid,
                ctx_dp_rank=0,
                ctx_info_endpoint=ctx_info_endpoint,
                disagg_request_id=unique_rid,
            )
            gen_reqs.append(gen_req)

        # Allocate KV blocks on all ranks before mutating shared request state
        gen_batches = []
        for mgr in gen_mgrs:
            batch = ScheduledRequests()
            batch.context_requests_last_chunk = list(gen_reqs)
            for req in gen_reqs:
                mgr.prepare_disagg_gen_init(req)
            gen_batches.append(batch)

        ctx_batches = []
        for mgr in ctx_mgrs:
            batch = ScheduledRequests()
            batch.context_requests_last_chunk = list(ctx_reqs)
            for req in ctx_reqs:
                mgr.prepare_context(req)
                mgr.resize_context(req, req.context_chunk_size)
            ctx_batches.append(batch)

        for req in ctx_reqs:
            req.context_current_position = req.prompt_len
            req.add_new_token(req.prompt_len, 0)
        for req in gen_reqs:
            req.context_current_position = req.prompt_len
            req.add_new_token(req.prompt_len, 0)

        if update_before_transfer:
            for mgr, batch in zip(ctx_mgrs, ctx_batches):
                mgr.update_resources(batch)
            for mgr, batch in zip(gen_mgrs, gen_batches):
                mgr.update_resources(batch)

        for tc in gen_tcs:
            for req in gen_reqs:
                tc.request_and_receive_async(req)
        for tc in ctx_tcs:
            for req in ctx_reqs:
                tc.respond_and_send_async(req)

        _run_concurrent(
            ctx_tcs, lambda tc: tc.check_context_transfer_status(None, mark_complete=True)
        )
        _run_concurrent(gen_tcs, lambda tc: tc.check_gen_transfer_status(None))

        if not update_before_transfer:
            for mgr, batch in zip(ctx_mgrs, ctx_batches):
                mgr.update_resources(batch)
            for mgr, batch in zip(gen_mgrs, gen_batches):
                mgr.update_resources(batch)

        # Verify bit-identical transfer on ALL 4 gen ranks across ALL 42 layers!
        ctx_ref = ctx_mgrs[0]
        for req_idx, req_len in enumerate(request_lengths):
            ctx_rid = ctx_reqs[req_idx].py_request_id
            gen_rid = gen_reqs[req_idx].py_request_id
            expected_total_blocks = (req_len + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK

            for gen_rank, gen_mgr in enumerate(gen_mgrs):
                # 1. All 12 sparse layers: full KV latents AND all 4 IndexPool sub-buffers
                for layer_idx in gen_mgr.sparse_layer_ids:
                    ctx_pairs = _valid_block_positions(ctx_ref, ctx_rid, layer_idx)
                    gen_pairs = _valid_block_positions(gen_mgr, gen_rid, layer_idx)
                    assert len(gen_pairs) == expected_total_blocks, (
                        f"rank={gen_rank} sparse layer={layer_idx} req_len={req_len}"
                    )
                    assert [p for p, _ in gen_pairs] == [p for p, _ in ctx_pairs]
                    ctx_pages = [pg for _, pg in ctx_pairs]
                    gen_pages = [pg for _, pg in gen_pairs]

                    torch.testing.assert_close(
                        gen_mgr.get_kv_cache_4d(layer_idx)[gen_pages],
                        ctx_ref.get_kv_cache_4d(layer_idx)[ctx_pages],
                        rtol=0,
                        atol=0,
                    )
                    c_raw, c_grp, c_s, c_pos, _ = ctx_ref.get_indexpool_views(layer_idx)
                    g_raw, g_grp, g_s, g_pos, _ = gen_mgr.get_indexpool_views(layer_idx)
                    torch.testing.assert_close(g_raw[gen_pages], c_raw[ctx_pages], rtol=0, atol=0)
                    torch.testing.assert_close(
                        g_grp[gen_pages].view(torch.uint8),
                        c_grp[ctx_pages].view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(g_s[gen_pages], c_s[ctx_pages], rtol=0, atol=0)
                    torch.testing.assert_close(g_pos[gen_pages], c_pos[ctx_pages], rtol=0, atol=0)

                # 2. All 30 SWA layers: every active-window logical block arrives bit-exact
                win_start_pos = max(0, req_len - 511)
                win_start_blk = win_start_pos // TOKENS_PER_BLOCK
                for layer_idx in gen_mgr._swa_layer_ids:
                    ctx_map = dict(_valid_block_positions(ctx_ref, ctx_rid, layer_idx))
                    gen_map = dict(_valid_block_positions(gen_mgr, gen_rid, layer_idx))
                    # Every logical block needed to attend [max(0, req_len - 511) .. req_len - 1]
                    # must be present on GEN and match CTX bit-for-bit.
                    for blk_pos in range(win_start_blk, expected_total_blocks):
                        assert blk_pos in gen_map, (
                            f"rank={gen_rank} swa layer={layer_idx} req_len={req_len} "
                            f"missing active block {blk_pos} (gen_map={sorted(gen_map)})"
                        )
                        assert blk_pos in ctx_map
                        torch.testing.assert_close(
                            gen_mgr.get_kv_cache_4d(layer_idx)[gen_map[blk_pos]],
                            ctx_ref.get_kv_cache_4d(layer_idx)[ctx_map[blk_pos]],
                            rtol=0,
                            atol=0,
                        )
    finally:
        for tc in ctx_tcs + gen_tcs:
            try:
                tc.shutdown()
            except Exception:
                pass
        for mgr in ctx_mgrs + gen_mgrs:
            try:
                mgr.shutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 4. EngramHistorySlots step-hook seeding + 4-layer Disagg vs Aggregated Parity
# ---------------------------------------------------------------------------


def _quantize_weight_128x128(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = w_f32.shape
    *lead, n, k = orig_shape
    nb, kb = n // FP8_BLOCK, k // FP8_BLOCK
    blocks = w_f32.reshape(*lead, nb, FP8_BLOCK, kb, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(-3, -1)).clamp(min=1e-12)
    scale_bf16 = (amax / 448.0).to(torch.bfloat16)
    scale_f32 = scale_bf16.float()
    q = (
        (blocks / scale_f32.unsqueeze(-2).unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    return q.reshape(orig_shape), scale_bf16


def _build_4layer_disagg_config_and_weights(seed: int = 2026) -> tuple[HYV4FlashConfig, dict]:
    """4-layer Hy4-Flash config (L0 sparse+dense, L1 sparse+MoE+Engram, L2/L3 SWA+MoE)."""
    import math

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def bf(shape, std=0.02):
        return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)

    def fp(shape, std=0.02):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * std

    def ones_bf(shape):
        return (torch.ones(shape) + 0.05 * torch.randn(shape, generator=gen)).to(torch.bfloat16)

    def ones_fp(shape):
        return torch.ones(shape, dtype=torch.float32) + 0.05 * torch.randn(shape, generator=gen)

    engram_primes = [
        [97, 101, 103, 107, 109, 113, 127, 131],
        [137, 139, 149, 151, 157, 163, 167, 173],
    ]
    engram_rows = sum(engram_primes[0]) + sum(engram_primes[1])
    text = HYV4FlashTextConfig(
        num_hidden_layers=4,
        hidden_size=3072,
        vocab_size=120832,
        intermediate_size=13824,
        moe_intermediate_size=1536,
        routed_expert_hidden_size=1536,
        n_routed_experts=512,
        num_experts_per_tok=16,
        n_shared_experts=1,
        q_lora_rank=1024,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        num_attention_heads=32,
        swa_num_attention_heads=64,
        sliding_window=512,
        index_topk=2048,
        compressed_indexer_compress_ratio=4,
        compressed_indexer_group_topk=512,
        enable_ihc=True,
        hc_mult=4,
        layer_types=[
            "deepseek_sparse_attention",
            "deepseek_sparse_attention",
            "sliding_attention",
            "sliding_attention",
        ],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        engram_layer_ids=[2],  # 1-based -> 0-based layer 1
        engram_layer_head_vocab_sizes={"2": engram_primes},
        quantization_config={
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    cfg = HYV4FlashConfig(text_config=text, architectures=["HYV4FlashForConditionalGeneration"])

    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": bf((120832, 3072), 0.05),
        "lm_head.weight": bf((120832, 3072), 0.02),
        "model.norm.weight": ones_bf((3072,)),
        "model.hc_head.hc_head_fn": fp((4, 12288), 0.02),
        "model.hc_head.hc_head_scale": torch.tensor([0.1], dtype=torch.float32),
        "model.hc_head.hc_head_base": torch.full((4,), -math.log(3.0), dtype=torch.float32),
    }

    # Share fast-quantized expert templates across layers 1..3 so weight synthesis takes <1s
    gu_q16, gu_s16 = _quantize_weight_128x128(fp((16, 3072, 1536), 0.02))
    dn_q16, dn_s16 = _quantize_weight_128x128(fp((16, 1536, 1536), 0.02))
    gu_q = gu_q16.repeat(32, 1, 1).contiguous()
    gu_s = gu_s16.repeat(32, 1, 1).contiguous()
    dn_q = dn_q16.repeat(32, 1, 1).contiguous()
    dn_s = dn_s16.repeat(32, 1, 1).contiguous()

    for l_idx in range(4):
        p = f"model.layers.{l_idx}"
        is_sparse = l_idx in (0, 1)
        h_cnt = 32 if is_sparse else 64
        for sub in ("hc_attn_layer", "hc_mlp_layer"):
            sd[f"{p}.{sub}.hc_pre.hc_fn"] = fp((8, 12288), 0.02)
            sd[f"{p}.{sub}.hc_pre.hc_scale"] = torch.tensor([0.1, 0.1], dtype=torch.float32)
            sd[f"{p}.{sub}.hc_pre.hc_base"] = fp((8,), 0.2)

        sd[f"{p}.input_layernorm.weight"] = ones_bf((3072,))
        sd[f"{p}.post_attention_layernorm.weight"] = ones_bf((3072,))
        sd[f"{p}.self_attn.q_a_proj.weight"] = bf((1024, 3072), 0.02)
        sd[f"{p}.self_attn.q_a_layernorm.weight"] = ones_bf((1024,))
        sd[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = bf((576, 3072), 0.02)
        sd[f"{p}.self_attn.kv_a_layernorm.weight"] = ones_bf((512,))
        sd[f"{p}.self_attn.kv_b_proj.weight"] = bf((h_cnt * 448, 512), 0.02)
        sd[f"{p}.self_attn.post_proj_norm.weight"] = ones_bf((3072,))
        sd[f"{p}.self_attn.learnable_sink_param"] = fp((h_cnt,), 0.5)

        if l_idx == 0:
            sd[f"{p}.self_attn.q_b_proj.weight"] = bf((h_cnt * 256, 1024), 0.02)
            sd[f"{p}.self_attn.linear_gate.weight"] = bf((h_cnt * 256, 3072), 0.02)
            sd[f"{p}.self_attn.o_proj.weight"] = bf((3072, h_cnt * 256), 0.02)
            sd[f"{p}.mlp.gate_proj.weight"] = bf((13824, 3072), 0.02)
            sd[f"{p}.mlp.up_proj.weight"] = bf((13824, 3072), 0.02)
            sd[f"{p}.mlp.down_proj.weight"] = bf((3072, 13824), 0.02)
            sd[f"{p}.mlp.post_fc2_norm.weight"] = ones_bf((3072,))
        else:
            q, s = _quantize_weight_128x128(fp((h_cnt * 256, 1024), 0.02))
            sd[f"{p}.self_attn.q_b_proj.weight"] = q
            sd[f"{p}.self_attn.q_b_proj.weight_scale_inv"] = s
            q, s = _quantize_weight_128x128(fp((h_cnt * 256, 3072), 0.02))
            sd[f"{p}.self_attn.linear_gate.weight"] = q
            sd[f"{p}.self_attn.linear_gate.weight_scale_inv"] = s
            q, s = _quantize_weight_128x128(fp((3072, h_cnt * 256), 0.02))
            sd[f"{p}.self_attn.o_proj.weight"] = q
            sd[f"{p}.self_attn.o_proj.weight_scale_inv"] = s

            sd[f"{p}.mlp.combine_output_norm.weight"] = ones_bf((3072,))
            sd[f"{p}.mlp.gate.weight"] = bf((512, 3072), 0.05)
            sd[f"{p}.mlp.gate.e_score_correction_bias"] = fp((512,), 0.2)
            sd[f"{p}.mlp.routed_expert_down_proj.weight"] = bf((1536, 3072), 0.02)
            sd[f"{p}.mlp.routed_expert_up_proj.weight"] = bf((3072, 1536), 0.02)
            sd[f"{p}.mlp.shared_experts.gate_proj.weight"] = bf((1536, 3072), 0.02)
            sd[f"{p}.mlp.shared_experts.up_proj.weight"] = bf((1536, 3072), 0.02)
            sd[f"{p}.mlp.shared_experts.down_proj.weight"] = bf((3072, 1536), 0.02)
            sd[f"{p}.mlp.experts.gate_up_proj"] = gu_q
            sd[f"{p}.mlp.experts.gate_up_proj_scale_inv"] = gu_s
            sd[f"{p}.mlp.experts.down_proj"] = dn_q
            sd[f"{p}.mlp.experts.down_proj_scale_inv"] = dn_s

        if is_sparse:
            ip = f"{p}.self_attn.compressed_indexer"
            sd[f"{ip}.query_projection.weight"] = bf((2048, 1024), 0.02)
            sd[f"{ip}.token_key_projection.weight"] = bf((128, 3072), 0.02)
            sd[f"{ip}.token_key_norm.weight"] = ones_bf((128,))
            sd[f"{ip}.head_weight_projection.weight"] = bf((16, 3072), 0.02)
            sd[f"{ip}.key_value_projection.weight"] = fp((128, 128), 0.05)
            sd[f"{ip}.key_gate_projection.weight"] = fp((128, 128), 0.05)
            sd[f"{ip}.key_norm.weight"] = ones_fp((128,))
            sd[f"{ip}.intra_group_ape"] = fp((4, 128), 0.05)

        if l_idx == 1:
            ep = f"{p}.engram_layer"
            sd[f"{ep}.lookup_table"] = torch.arange(LOOKUP_TABLE_SIZE, dtype=torch.int32)
            sd[f"{ep}.multi_head_embedding.embedding.weight"] = bf((engram_rows, 96), 0.1)
            for h_i in range(16):
                sd[f"{ep}.lookup_per_head_norms.{h_i}.weight"] = ones_bf((96,))
            for branch in range(4):
                sd[f"{ep}.key_projs.{branch}.weight"] = bf((3072, 1536), 0.02)
                sd[f"{ep}.key_projs.{branch}.bias"] = bf((3072,), 0.01)
                sd[f"{ep}.norm_key.{branch}.weight"] = ones_bf((3072,))
                sd[f"{ep}.norm_query.{branch}.weight"] = ones_bf((3072,))
                sd[f"{ep}.unified_per_hc_scales.{branch}"] = bf((3072,), 0.05)
            sd[f"{ep}.value_proj.weight"] = bf((3072, 1536), 0.02)
            sd[f"{ep}.value_proj.bias"] = bf((3072,), 0.01)
            sd[f"{ep}.unified_pre_gamma"] = ones_bf((3072,))

    return cfg, sd


def _build_single_req_metadata(
    kvm: Hy4FlashKVCacheManager,
    req_id: int,
    *,
    is_decode: bool,
    seq_len: int,
    cached_len: int,
    max_blocks: int,
    device: torch.device,
):
    """Build minimal AttentionMetadata matching PyExecutor's layout for one request."""
    block_offsets = torch.full(
        (kvm.num_pools, 1, 1, max_blocks), -1, dtype=torch.int32, device=device
    )
    for layer_idx in range(len(kvm.pp_layers)):
        pool_idx = kvm.pool_index_for_layer(layer_idx)
        indices = kvm.get_batch_cache_indices([req_id], layer_idx)[0]
        for blk_pos, page in enumerate(indices):
            if blk_pos < max_blocks:
                block_offsets[pool_idx, 0, 0, blk_pos] = int(page)
    kv_len = cached_len + seq_len
    return SimpleNamespace(
        num_seqs=1,
        num_contexts=0 if is_decode else 1,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([kv_len], dtype=torch.int32, device=device),
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[cached_len],
        ),
        kv_cache_manager=kvm,
        kv_cache_block_offsets=block_offsets,
        all_rank_num_tokens=None,
    )


def test_engram_history_slots_disagg_seeding_and_dummy_isolation() -> None:
    """Verify prompt-tail seeding on transferred gen requests and dummy/real ID isolation."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda", torch.cuda.current_device())
    lookup = torch.arange(LOOKUP_TABLE_SIZE, dtype=torch.int32, device=dev) * 2 + 1
    slots = EngramHistorySlots(device=dev, max_slots=64)

    class _FakeReq:
        def __init__(
            self, rid: int, tokens: list[int], *, is_dummy: bool = False, is_ctx: bool = False
        ):
            self.py_request_id = rid
            self._tokens = list(tokens)
            self.is_dummy = is_dummy
            self.is_context_init_state = is_ctx
            self.context_current_position = 0

        def get_num_tokens(self, beam: int) -> int:
            assert beam == 0
            return len(self._tokens)

        def get_tokens_range(self, beam: int, start: int, end: int) -> list[int]:
            assert beam == 0
            return self._tokens[start:end]

    # Step 1: warmup dummy request with id=0 must map to dummy slot
    dummy_req = _FakeReq(0, [10, 20, 30], is_dummy=True)
    slots.on_step(
        SimpleNamespace(context_requests=[], generation_requests=[dummy_req]),
        None,
        lookup,
        PAD_ID,
    )
    assert int(slots.req_slot[0].item()) == slots.dummy

    # Step 2: real transferred generation request with SAME id=0 must NOT hit _prev_ids early return;
    # prompt length=600 + 1 imported first_gen_token -> p0=600 -> seeds positions 598 and 599!
    prompt = [100 + i for i in range(600)]
    first_gen = 999
    gen_req = _FakeReq(0, prompt + [first_gen], is_dummy=False, is_ctx=False)
    slots.on_step(
        SimpleNamespace(context_requests=[], generation_requests=[gen_req]),
        None,
        lookup,
        PAD_ID,
    )
    assigned_slot = int(slots.req_slot[0].item())
    assert assigned_slot != slots.dummy
    assert int(slots.hist[assigned_slot, 598 % slots.ring].item()) == int(
        lookup[prompt[598]].item()
    )
    assert int(slots.hist[assigned_slot, 599 % slots.ring].item()) == int(
        lookup[prompt[599]].item()
    )

    # Step 3: short 1-token prompt transferred -> p0=1 -> seeds position 0 cleanly
    short_req = _FakeReq(7, [42, 77], is_dummy=False, is_ctx=False)
    slots.on_step(
        SimpleNamespace(context_requests=[], generation_requests=[short_req]),
        None,
        lookup,
        PAD_ID,
    )
    short_slot = int(slots.req_slot[0].item())
    assert short_slot != slots.dummy
    assert int(slots.hist[short_slot, 0].item()) == int(lookup[42].item())


def test_disagg_end_to_end_prefill_nixl_transfer_gen_cudagraph_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4-layer Hy4-Flash (sparse + Engram + SWA) CTX -> NIXL -> GEN CUDA-graph decode parity.

    Uses a 600-token prompt (> 512 SWA window) so SWA window eviction, sparse IndexPool transfer,
    Engram prompt-tail seeding via ``prepare_disagg_generation_request`` + ``prepare_request_inputs``,
    and CUDA-graph capture/replay stream safety are all exercised end-to-end against an aggregated
    baseline.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # Use private rank-mode pinned host tables in this single-process test so no broker daemon
    # threads remain alive across pytest's threadleak check.
    monkeypatch.setenv("TRTLLM_HY4F_ENGRAM_HOST_TABLE", "rank")
    dev = torch.device("cuda", torch.cuda.current_device())
    cfg, sd = _build_4layer_disagg_config_and_weights(seed=2026)

    # Use dep4-like single-rank attention (attn_tp=1) so one GPU runs all 32/64 heads & 16 Engram heads.
    mapping_1 = Mapping(
        world_size=1,
        rank=0,
        tp_size=1,
        pp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
    )
    mc = _make_model_config(cfg, mapping_1)

    # Construct 1 aggregated model (shared weights) and 1 generation-only model (independent Engram state)
    # Bypass sm_103/42-layer routing guard by patching pin_num_layers via direct core+shell construction
    # (hy4_flash_model_refused with pin_num_layers=False admits world=1 only if we use dep4/tep4 or patch).
    # Actually construct via ModelingV2Hy4FlashFp8Sm103Unified with world=4 dep4 mapping? No: world=1
    # would be declined by hy4_flash_model_refused; use dep4 mapping (world=4, attn_dp=True) would
    # run allgather. So instantiate Core + _Fp32OutLMHead via ModelingV2Hy4FlashFp8Sm103Unified
    # monkeypatching hy4_flash_model_refused for world=1 unit parity (same pattern as core test).
    import tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.modeling as mod_m

    orig_refused = mod_m.hy4_flash_model_refused
    mod_m.hy4_flash_model_refused = lambda *args, **kwargs: []
    try:
        agg_model = ModelingV2Hy4FlashFp8Sm103Unified(mc)
        load_state_dict_into_model(agg_model, sd)
        agg_model.post_load_weights()

        gen_model = ModelingV2Hy4FlashFp8Sm103Unified(mc)
        load_state_dict_into_model(gen_model, sd)
        gen_model.post_load_weights()
    finally:
        mod_m.hy4_flash_model_refused = orig_refused

    prompt_len = 600  # > 512 SWA window, spans 10 blocks (64 tokens/block)
    prompt_tokens = [(137 + i * 29) % 50000 for i in range(prompt_len)]
    num_decode_steps = 4
    max_blocks = 16

    agg_mgr = _create_hy4_managers(1, cfg, DataType.BF16, max_tokens=4096, max_batch_size=8)[0]
    ctx_mgr = _create_hy4_managers(1, cfg, DataType.BF16, max_tokens=4096, max_batch_size=8)[0]
    gen_mgr = _create_hy4_managers(1, cfg, DataType.BF16, max_tokens=4096, max_batch_size=8)[0]

    tc_cfg = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        max_tokens_in_buffer=1024,
    )
    ctx_tcs = _create_instance_transceivers(1, [ctx_mgr], tc_cfg)
    gen_tcs = _create_instance_transceivers(1, [gen_mgr], tc_cfg)

    try:
        sp = SamplingParams()
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        ctx_endpoint = (ctx_tcs[0].get_disaggregated_params().get("ctx_info_endpoint") or [])[0]

        # ---- A. Aggregated baseline: prefill + 4 decode steps ----
        agg_req = LlmRequest(
            request_id=101,
            max_new_tokens=num_decode_steps + 1,
            input_tokens=list(prompt_tokens),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(sp._get_sampling_config()),
            is_streaming=False,
        )
        agg_mgr.prepare_context(agg_req)
        agg_mgr.resize_context(agg_req, agg_req.context_chunk_size)

        agg_meta_ctx = _build_single_req_metadata(
            agg_mgr,
            agg_req.py_request_id,
            is_decode=False,
            seq_len=prompt_len,
            cached_len=0,
            max_blocks=max_blocks,
            device=dev,
        )
        agg_model.prepare_request_inputs(
            SimpleNamespace(context_requests=[agg_req], generation_requests=[]),
            agg_meta_ctx,
            frozenset(),
        )
        ctx_ids = torch.tensor(prompt_tokens, dtype=torch.int32, device=dev)
        with torch.no_grad():
            agg_hidden = agg_model.model.forward(agg_meta_ctx, input_ids=ctx_ids)
            agg_first_logits = agg_model.lm_head(agg_hidden[-1:])
            first_tok = int(agg_first_logits.argmax(dim=-1).item())

        agg_req.context_current_position = prompt_len
        agg_req.add_new_token(first_tok, 0)
        b_ctx = ScheduledRequests()
        b_ctx.context_requests_last_chunk = [agg_req]
        agg_mgr.update_resources(b_ctx)

        agg_decode_logits: List[torch.Tensor] = []
        agg_tokens: List[int] = [first_tok]
        cur_tok = first_tok
        for step_i in range(num_decode_steps):
            assert agg_mgr.try_allocate_generation(agg_req)
            agg_meta_dec = _build_single_req_metadata(
                agg_mgr,
                agg_req.py_request_id,
                is_decode=True,
                seq_len=1,
                cached_len=prompt_len + step_i,
                max_blocks=max_blocks,
                device=dev,
            )
            agg_model.prepare_request_inputs(
                SimpleNamespace(context_requests=[], generation_requests=[agg_req]),
                agg_meta_dec,
                frozenset(),
            )
            with torch.no_grad():
                h = agg_model.model.forward(
                    agg_meta_dec, input_ids=torch.tensor([cur_tok], dtype=torch.int32, device=dev)
                )
                logits = agg_model.lm_head(h)
            agg_decode_logits.append(logits.clone())
            cur_tok = int(logits.argmax(dim=-1).item())
            agg_tokens.append(cur_tok)
            agg_req.add_new_token(cur_tok, 0)
            b_dec = ScheduledRequests()
            b_dec.generation_requests = [agg_req]
            agg_mgr.update_resources(b_dec)

        # ---- B. Disaggregated CTX prefill -> NIXL transfer -> GEN-ONLY CUDA-graph decode ----
        ctx_req = LlmRequest(
            request_id=201,
            max_new_tokens=1,
            input_tokens=list(prompt_tokens),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(sp._get_sampling_config()),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        )
        ctx_req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=unique_rid)

        gen_req = LlmRequest(
            request_id=202,
            max_new_tokens=num_decode_steps + 1,
            input_tokens=list(prompt_tokens),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(sp._get_sampling_config()),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        )
        gen_req.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=ctx_req.py_request_id,
            ctx_dp_rank=0,
            ctx_info_endpoint=ctx_endpoint,
            disagg_request_id=unique_rid,
        )

        # 1. Allocate GEN KV blocks first (disagg gen init) & CTX KV blocks (prefill)
        gen_mgr.prepare_disagg_gen_init(gen_req)
        ctx_mgr.prepare_context(ctx_req)
        ctx_mgr.resize_context(ctx_req, ctx_req.context_chunk_size)

        # 2. Run CTX prefill into ctx_mgr (reusing agg_model weights, fresh request_id=201)
        ctx_meta = _build_single_req_metadata(
            ctx_mgr,
            ctx_req.py_request_id,
            is_decode=False,
            seq_len=prompt_len,
            cached_len=0,
            max_blocks=max_blocks,
            device=dev,
        )
        agg_model.prepare_request_inputs(
            SimpleNamespace(context_requests=[ctx_req], generation_requests=[]),
            ctx_meta,
            frozenset(),
        )
        with torch.no_grad():
            ctx_h = agg_model.model.forward(ctx_meta, input_ids=ctx_ids)
            ctx_first_logits = agg_model.lm_head(ctx_h[-1:])
        torch.testing.assert_close(ctx_first_logits, agg_first_logits, rtol=0, atol=0)
        ctx_first_tok = int(ctx_first_logits.argmax(dim=-1).item())
        assert ctx_first_tok == first_tok

        ctx_req.context_current_position = prompt_len
        ctx_req.add_new_token(ctx_first_tok, 0)
        gen_req.context_current_position = prompt_len
        gen_req.add_new_token(ctx_first_tok, 0)

        b_ctx_d = ScheduledRequests()
        b_ctx_d.context_requests_last_chunk = [ctx_req]
        ctx_mgr.update_resources(b_ctx_d)
        b_gen_d = ScheduledRequests()
        b_gen_d.context_requests_last_chunk = [gen_req]
        gen_mgr.update_resources(b_gen_d)

        # 3. Real NIXL transfer CTX -> GEN
        gen_tcs[0].request_and_receive_async(gen_req)
        ctx_tcs[0].respond_and_send_async(ctx_req)
        _run_concurrent(
            ctx_tcs, lambda tc: tc.check_context_transfer_status(None, mark_complete=True)
        )
        _run_concurrent(gen_tcs, lambda tc: tc.check_gen_transfer_status(None))

        # 4. Simulate generation-only server CUDA graph warmup + capture on a separate capture stream!
        #    Verify _fwd_stream stays on the main replay stream (NOT the temporary capture stream).
        main_stream = torch.cuda.current_stream()
        cap_stream = torch.cuda.Stream()
        static_in = torch.zeros((1,), dtype=torch.int32, device=dev)
        static_kv_lens = torch.tensor([prompt_len + 1], dtype=torch.int32, device=dev)
        static_bo = torch.full(
            (gen_mgr.num_pools, 1, 1, max_blocks), -1, dtype=torch.int32, device=dev
        )
        for layer_idx in range(4):
            pool_idx = gen_mgr.pool_index_for_layer(layer_idx)
            for blk_pos, page in enumerate(
                gen_mgr.get_batch_cache_indices([gen_req.py_request_id], layer_idx)[0]
            ):
                if blk_pos < max_blocks:
                    static_bo[pool_idx, 0, 0, blk_pos] = int(page)

        static_meta = SimpleNamespace(
            num_seqs=1,
            num_contexts=0,
            seq_lens=torch.tensor([1], dtype=torch.int32),
            kv_lens_cuda=static_kv_lens,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[prompt_len]),
            kv_cache_manager=gen_mgr,
            kv_cache_block_offsets=static_bo,
            all_rank_num_tokens=None,
        )
        # Warmup on main_stream (sets _fwd_stream = main_stream) using dummy slot (req_slot[0]==dummy)
        # Use a temporary dummy block_offsets pointing to page 0 so warmup doesn't overwrite real pages!
        warmup_bo = torch.zeros_like(static_bo)
        warmup_meta = SimpleNamespace(
            **{**static_meta.__dict__, "kv_cache_block_offsets": warmup_bo}
        )
        # Save page 0 of every pool before warmup/capture and restore after!
        saved_p0_kv = [gen_mgr.get_kv_cache_4d(i)[0].clone() for i in range(4)]
        saved_p0_idx = [
            tuple(v[0].clone() for v in gen_mgr.get_indexpool_views(i)[:4])
            for i in gen_mgr.sparse_layer_ids
        ]
        with torch.no_grad():
            _ = gen_model.model.forward(warmup_meta, input_ids=static_in)
        assert gen_model.model._fwd_stream == main_stream

        # Capture CUDA graph on cap_stream (reads static_in, static_kv_lens, static_bo)
        # Point static_bo temporarily to page 0 during capture, then restore real block offsets!
        real_bo_snapshot = static_bo.clone()
        static_bo.zero_()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            with torch.no_grad():
                g_hidden = gen_model.model.forward(static_meta, input_ids=static_in)
                g_logits = gen_model.lm_head(g_hidden)
        torch.cuda.synchronize()

        # CRITICAL ASSERTION: capture on cap_stream must NOT poison _fwd_stream!
        assert gen_model.model._fwd_stream == main_stream
        assert gen_model.model._fwd_stream != cap_stream

        # Restore page 0 contents and real block offsets
        for i in range(4):
            gen_mgr.get_kv_cache_4d(i)[0].copy_(saved_p0_kv[i])
        for i, saved in zip(gen_mgr.sparse_layer_ids, saved_p0_idx):
            views = gen_mgr.get_indexpool_views(i)[:4]
            for v, s_val in zip(views, saved):
                v[0].copy_(s_val)
        static_bo.copy_(real_bo_snapshot)

        # 5. Now run transferred generation request on GEN-ONLY server using CUDA graph replay!
        gen_model.prepare_disagg_generation_request(gen_req)

        gen_decode_logits: List[torch.Tensor] = []
        gen_tokens: List[int] = [ctx_first_tok]
        cur_tok = ctx_first_tok
        for step_i in range(num_decode_steps):
            assert gen_mgr.try_allocate_generation(gen_req)
            for layer_idx in range(4):
                pool_idx = gen_mgr.pool_index_for_layer(layer_idx)
                indices = gen_mgr.get_batch_cache_indices([gen_req.py_request_id], layer_idx)[0]
                static_bo[pool_idx, 0, 0, :].fill_(-1)
                for blk_pos, page in enumerate(indices):
                    if blk_pos < max_blocks:
                        static_bo[pool_idx, 0, 0, blk_pos] = int(page)
            static_kv_lens.fill_(prompt_len + step_i + 1)
            static_in.fill_(cur_tok)

            gen_model.prepare_request_inputs(
                SimpleNamespace(context_requests=[], generation_requests=[gen_req]),
                static_meta,
                frozenset(),
            )
            graph.replay()
            logits = g_logits.clone()
            gen_decode_logits.append(logits)
            cur_tok = int(logits.argmax(dim=-1).item())
            gen_tokens.append(cur_tok)
            gen_req.add_new_token(cur_tok, 0)
            b_dec = ScheduledRequests()
            b_dec.generation_requests = [gen_req]
            gen_mgr.update_resources(b_dec)

        # Every single decode step must match the aggregated baseline bit-for-bit!
        assert gen_tokens == agg_tokens, f"disagg tokens {gen_tokens} != agg tokens {agg_tokens}"
        for step_i, (g_l, a_l) in enumerate(zip(gen_decode_logits, agg_decode_logits)):
            torch.testing.assert_close(
                g_l,
                a_l,
                rtol=0,
                atol=0,
                msg=f"step {step_i} disagg gen-only CUDA-graph logits diverged from aggregated",
            )

        gen_model.release_request_state(gen_req.py_request_id)
        assert gen_req.py_request_id not in gen_model.model.engram_slots._rid_to_slot
    finally:
        for tc in ctx_tcs + gen_tcs:
            try:
                tc.shutdown()
            except Exception:
                pass
        for mgr in (agg_mgr, ctx_mgr, gen_mgr):
            try:
                mgr.shutdown()
            except Exception:
                pass
