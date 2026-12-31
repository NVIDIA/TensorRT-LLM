# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os
import threading
import uuid
from typing import Dict, List

import numpy as np
import pytest
import torch

# Force a deterministic UCX/NIXL config regardless of what the cluster/CI
# injects; see test_kv_transfer.py for the full rationale.
os.environ["UCX_TLS"] = "^ib,gdr_copy"
os.environ["TRTLLM_NIXL_NUM_THREADS"] = "1"
# Deliberately do NOT clear UCX_NET_DEVICES: cluster images pin it to a
# working interface (e.g. eth0), and without the pin UCX tries every
# interface and dies on unbindable ones (rdma_vf_rail0 IPv6 bind failure).

import tensorrt_llm
import tensorrt_llm.bindings
import tensorrt_llm.tensorrt_llm_transfer_agent_binding  # noqa: F401
from tensorrt_llm import DisaggregatedParams, Mapping, SamplingParams
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.ssm import peer
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
    Qwen4ExpHybridCacheManager,
    Qwen4ExpPLECacheParams,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    MambaHybridCacheManagerV2,
    MixedMambaHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmRequestType,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig

# ---------------------------------------------------------------------------
# Mamba parameters (under test)
# ---------------------------------------------------------------------------
NUM_MAMBA_LAYERS = 4
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_NUM_HEADS = 4
MAMBA_N_GROUPS = 4  # divisible by all tested TP sizes; satisfies nheads % ngroups == 0
MAMBA_HEAD_DIM = 64
MAX_BATCH_SIZE = 4
REQUEST_LENGTHS = [16, 32]

# Internal: layer 0 is a dummy attention layer required by page table infra;
# layers 1..NUM_MAMBA_LAYERS are mamba (under test).
_NUM_TOTAL_LAYERS = NUM_MAMBA_LAYERS + 1
_MAMBA_MASK = [False] + [True] * NUM_MAMBA_LAYERS
_ATTN_MASK = [True] + [False] * NUM_MAMBA_LAYERS


# ---------------------------------------------------------------------------
# ThreadSafeDistributed: barrier-based mock for single-process testing (PP=1)
# ---------------------------------------------------------------------------
class ThreadSafeDistributed:
    def __init__(self, rank, tp_size, shared):
        self.rank = rank
        self._world_size = tp_size
        self._tp_size = tp_size
        self._tp_rank = rank
        self._s = shared
        self._bcast_idx = 0
        self._ag_idx = 0
        self._pp_ag_idx = 0
        self._tp_ag_idx = 0

    @property
    def tp_size(self):
        return self._tp_size

    @property
    def pp_size(self):
        return 1

    @property
    def world_size(self):
        return self._world_size

    def broadcast(self, obj, root=0):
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
                self._s[key] = [None]
            self._s[key][0] = obj
        self._s["barrier"].wait()
        result = list(self._s[key])
        self._s["barrier"].wait()
        return result

    def tp_allgather(self, obj):
        idx = self._tp_ag_idx
        self._tp_ag_idx += 1
        key = f"tp_ag_{idx}_pp0"
        with self._s["lock"]:
            if key not in self._s:
                self._s[key] = [None] * self._tp_size
            self._s[key][self._tp_rank] = obj
        self._s["barrier"].wait()
        result = list(self._s[key])
        self._s["barrier"].wait()
        return result


# ---------------------------------------------------------------------------
# Infrastructure helpers
# ---------------------------------------------------------------------------
def _run_concurrent(items, fn):
    errors = [None] * len(items)

    def _worker(idx, item):
        try:
            fn(item)
        except Exception as e:
            errors[idx] = e

    threads = [threading.Thread(target=_worker, args=(i, it)) for i, it in enumerate(items)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for err in errors:
        if err is not None:
            raise err


def _create_transceivers(tp, managers, config, enable_attention_dp=False):
    shared = {"barrier": threading.Barrier(tp), "lock": threading.Lock()}
    results = [None] * tp
    errors = [None] * tp

    def _init(rank):
        try:
            mapping = Mapping(
                world_size=tp,
                rank=rank,
                tp_size=tp,
                pp_size=1,
                enable_attention_dp=enable_attention_dp,
            )
            dist = ThreadSafeDistributed(rank, tp, shared)
            results[rank] = KvCacheTransceiverV2(
                mapping=mapping,
                dist=dist,
                kv_cache_manager=managers[rank],
                cache_transceiver_config=config,
            )
        except Exception as e:
            errors[rank] = e

    threads = [threading.Thread(target=_init, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for err in errors:
        if err is not None:
            raise err
    return results


def _create_managers(
    tp,
    max_batch_size=MAX_BATCH_SIZE,
    enable_attention_dp=False,
    use_v2=True,
    conv_state_layout="x_b_c",
    with_ple=False,
):
    """Create Mamba hybrid cache managers for all TP ranks (PP=1).

    Layer 0 is a dummy attention layer required by page table infrastructure.
    Layers 1..NUM_MAMBA_LAYERS are mamba layers under test.
    """
    managers = []
    for rank in range(tp):
        mapping = Mapping(
            world_size=tp, rank=rank, tp_size=tp, pp_size=1, enable_attention_dp=enable_attention_dp
        )
        if use_v2:
            from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

            if with_ple:
                v2_manager_cls = Qwen4ExpHybridCacheManager
            elif conv_state_layout == "q_k_v":
                v2_manager_cls = Qwen35HybridCacheManager
            else:
                v2_manager_cls = NemotronHybridCacheManager
            manager_kwargs: dict[str, object] = {
                "is_disagg": True,
                "conv_state_layout": conv_state_layout,
            }
            if with_ple:
                manager_kwargs["qwen4_exp_ple_cache_params"] = Qwen4ExpPLECacheParams(
                    ple_layer_mask=[False, False, True, False, False],
                    num_ple_layers=1,
                    short_conv_channels=12,
                    short_conv_state_len=3,
                    ngram_context_len=2,
                    conv_state_dtype=torch.float32,
                )
            mgr = v2_manager_cls(
                mamba_params=MambaKVCacheParams(
                    state_size=MAMBA_D_STATE,
                    conv_kernel=MAMBA_D_CONV,
                    num_heads=MAMBA_NUM_HEADS,
                    n_groups=MAMBA_N_GROUPS,
                    head_dim=MAMBA_HEAD_DIM,
                    mamba_layer_mask=_MAMBA_MASK,
                    target_full_attention_layer_mask=_ATTN_MASK,
                    num_mamba_layers=NUM_MAMBA_LAYERS,
                    num_draft_layers=0,
                    dtype=torch.float32,
                    mamba_ssm_cache_dtype=torch.float32,
                ),
                # dummy attention layer (page table scaffolding)
                kv_cache_config=KvCacheConfig(
                    max_tokens=256 * max_batch_size,
                    enable_block_reuse=False,
                    event_buffer_max_size=0,
                ),
                kv_cache_type=CacheTypeCpp.SELF,
                layer_mask=_ATTN_MASK,
                num_kv_heads=4,
                head_dim=64,
                tokens_per_block=8,
                max_seq_len=256,
                max_batch_size=max_batch_size,
                mapping=mapping,
                dtype=DataType.FLOAT,
                **manager_kwargs,
            )
        else:
            if with_ple:
                raise ValueError("PLE state requires the V2 cache manager")
            mgr = MixedMambaHybridCacheManager(
                mamba_d_state=MAMBA_D_STATE,
                mamba_d_conv=MAMBA_D_CONV,
                mamba_num_heads=MAMBA_NUM_HEADS,
                mamba_n_groups=MAMBA_N_GROUPS,
                mamba_head_dim=MAMBA_HEAD_DIM,
                mamba_num_layers=NUM_MAMBA_LAYERS,
                mamba_layer_mask=_MAMBA_MASK,
                mamba_cache_dtype=torch.float32,
                mamba_ssm_cache_dtype=torch.float32,
                # dummy attention layer (page table scaffolding)
                kv_cache_config=KvCacheConfig(
                    max_tokens=256 * max_batch_size,
                    enable_block_reuse=False,
                    event_buffer_max_size=0,
                ),
                kv_cache_type=CacheTypeCpp.SELF,
                num_layers=1,
                layer_mask=_ATTN_MASK,
                num_kv_heads=4,
                head_dim=64,
                tokens_per_block=8,
                max_seq_len=256,
                max_batch_size=max_batch_size,
                mapping=mapping,
                dtype=DataType.FLOAT,
            )
        managers.append(mgr)
    return managers


def _mamba_layer_ids(manager):
    if isinstance(manager, MambaHybridCacheManagerV2):
        return manager.mamba_layer_offsets
    return manager._impl.mamba_layer_offsets


def _mamba_state_slot(manager, request_id):
    if isinstance(manager, MambaHybridCacheManagerV2):
        return manager._request_id_to_state_index[request_id]
    return manager.mamba_cache_index[request_id]


def _zero_mamba_states(manager):
    for layer_idx in _mamba_layer_ids(manager):
        manager.get_conv_states(layer_idx).zero_()
        manager.get_ssm_states(layer_idx).zero_()
    if isinstance(manager, Qwen4ExpHybridCacheManager):
        for state in manager._ple_conv_states.values():
            state.zero_()
        for state in manager._ple_ngram_contexts.values():
            state.zero_()


def _make_rank_info(*, tp_size: int, tp_rank: int = 0) -> RankInfo:
    return RankInfo(
        instance_name="test",
        instance_rank=tp_rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
    )


def _make_side_state_page_table(*, include_side: bool = True):
    from tensorrt_llm._torch.disaggregation.resource.page import (
        BUFFER_ENTRY_DTYPE,
        MAMBA_CONV_ROLE,
        MAMBA_SSM_ROLE,
        KVCachePageTable,
        LocalLayer,
        MambaLayerGroup,
        MapperKind,
        PhysicalPool,
        PhysicalPoolGroup,
        PoolView,
    )

    local_layers = [
        LocalLayer(local_layer_id=0, global_layer_id=1),
        LocalLayer(local_layer_id=1, global_layer_id=2),
    ]
    pools = [
        PhysicalPool(base_address=1000, slot_bytes=16, num_slots=4),
        PhysicalPool(base_address=2000, slot_bytes=16, num_slots=4),
    ]
    views = [
        PoolView(
            pool_idx=0,
            buffer_entries=np.array([(0, 0, 16), (1, 16, 16)], dtype=BUFFER_ENTRY_DTYPE),
            pool_role=MAMBA_CONV_ROLE,
            mapper_kind=MapperKind.SECTIONED,
            bytes_per_layer=16,
            section_bytes=[4, 4, 8],
        ),
        PoolView(
            pool_idx=1,
            buffer_entries=np.array([(0, 0, 16), (1, 16, 16)], dtype=BUFFER_ENTRY_DTYPE),
            pool_role=MAMBA_SSM_ROLE,
            mapper_kind=MapperKind.INDEXED,
            bytes_per_layer=16,
            bytes_per_head=16,
        ),
    ]
    if include_side:
        pools.append(PhysicalPool(base_address=3000, slot_bytes=8, num_slots=4))
        views.append(
            PoolView(
                pool_idx=2,
                buffer_entries=np.array([(1, 0, 8)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"ple_ngram_context"}),
                mapper_kind=MapperKind.REPLICATED,
                bytes_per_layer=8,
            )
        )
    return KVCachePageTable(
        tokens_per_block=8,
        layer_groups=[
            MambaLayerGroup(
                pool_group_idx=0,
                local_layers=local_layers,
                pool_views=views,
            )
        ],
        pool_groups=[PhysicalPoolGroup(pools=pools)],
    )


@pytest.mark.cpu_only
def test_recurrent_registration_rejects_incompatible_shards_with_equal_global_bytes() -> None:
    local = _make_side_state_page_table(include_side=False)
    remote = _make_side_state_page_table(include_side=False)
    for view in remote.layer_groups[0].pool_views:
        view.bytes_per_layer = 24
        if view.section_bytes:
            view.section_bytes = [6, 6, 12]
    with pytest.raises(ValueError, match="Recurrent head group sizes must divide"):
        peer.MambaPolicy.validate_peer_compatible(
            _make_rank_info(tp_size=3), _make_rank_info(tp_size=2), local, remote
        )


@pytest.mark.cpu_only
def test_mamba_policy_rejects_incompatible_replicated_side_state():
    rank_info = _make_rank_info(tp_size=1)
    pt_with_side = _make_side_state_page_table()
    pt_without_side = _make_side_state_page_table(include_side=False)

    # Replicated recurrent state is validated by MambaPolicy; the attention
    # policy only looks at PAGED groups and must not reject this pair.
    with pytest.raises(ValueError, match="differ on overlapping layers"):
        peer.MambaPolicy.validate_peer_compatible(
            rank_info, rank_info, pt_with_side, pt_without_side
        )
    AttentionPolicy.validate_peer_compatible(pt_with_side, pt_without_side)

    # Same roles but a different per-layer size is rejected up front.
    pt_wider_side = _make_side_state_page_table()
    side_view = pt_wider_side.layer_groups[0].pool_views[2]
    side_view.buffer_entries = np.array([(1, 0, 16)], dtype=side_view.buffer_entries.dtype)
    side_view.bytes_per_layer = 16
    with pytest.raises(ValueError, match="replicated state size differs"):
        peer.MambaPolicy.validate_peer_compatible(rank_info, rank_info, pt_with_side, pt_wider_side)

    # REPLICATED state under the STATE life cycle uses the per-layer-pointer
    # head-match mapper and requires equal per-layer sizes.
    state_lg = pt_with_side.layer_groups[0]
    common = dict(
        peer_ri=rank_info,
        mapper_kind=peer.MapperKind.REPLICATED,
        self_layer_offsets=np.array([0], dtype=np.int64),
        peer_layer_offsets=np.array([0], dtype=np.int64),
        src_layer_off=0,
        dst_layer_off=0,
        self_lg=state_lg,
        peer_lg=state_lg,
    )
    with pytest.raises(ValueError, match="Replicated state size differs"):
        peer.MambaPolicy(rank_info).build_mapper(
            self_bytes_per_layer=8, peer_bytes_per_layer=16, **common
        )
    mapper = peer.MambaPolicy(rank_info).build_mapper(
        self_bytes_per_layer=8, peer_bytes_per_layer=8, **common
    )
    assert isinstance(mapper, peer.MambaHeadMatchMapper)


@pytest.mark.cpu_only
@pytest.mark.parametrize("drop_index", [0, 1], ids=["missing_conv", "missing_ssm"])
@pytest.mark.parametrize("missing_on_peer", [True, False], ids=["peer_missing", "local_missing"])
def test_mamba_policy_rejects_one_sided_sharded_state_role(
    drop_index: int, missing_on_peer: bool
) -> None:
    """Any one-sided transferable STATE role on a shared layer is rejected in both directions."""
    rank_info = _make_rank_info(tp_size=1)
    pt_full = _make_side_state_page_table(include_side=False)
    pt_partial = _make_side_state_page_table(include_side=False)
    pt_partial.layer_groups[0].pool_views.pop(drop_index)

    local_pt, peer_pt = (pt_full, pt_partial) if missing_on_peer else (pt_partial, pt_full)
    expected_side = "local_only" if missing_on_peer else "peer_only"
    with pytest.raises(
        ValueError,
        match=rf"roles differ on overlapping layers.*{expected_side}=.*get_disagg_ignored_roles\(\)",
    ):
        peer.MambaPolicy.validate_peer_compatible(rank_info, rank_info, local_pt, peer_pt)

    # Disjoint PP stages have no shared layers and remain accepted.
    lg = pt_partial.layer_groups[0]
    lg.local_layers = [
        type(ll)(local_layer_id=ll.local_layer_id, global_layer_id=ll.global_layer_id + 10)
        for ll in lg.local_layers
    ]
    peer.MambaPolicy.validate_peer_compatible(rank_info, rank_info, local_pt, peer_pt)


@pytest.mark.cpu_only
@pytest.mark.parametrize("missing_on_peer", [True, False], ids=["peer_missing", "local_missing"])
def test_mamba_policy_rejects_role_missing_on_one_shared_layer(missing_on_peer: bool) -> None:
    """Reject when both peers declare a role overall but one peer omits it on a shared layer."""
    rank_info = _make_rank_info(tp_size=1)
    pt_full = _make_side_state_page_table(include_side=False)
    pt_partial = _make_side_state_page_table(include_side=False)
    # Keep conv on global layer 1 (local 0) and drop only global layer 2 (local 1).
    conv_view = pt_partial.layer_groups[0].pool_views[0]
    conv_view.buffer_entries = conv_view.buffer_entries[:1].copy()

    local_pt, peer_pt = (pt_full, pt_partial) if missing_on_peer else (pt_partial, pt_full)
    expected_side = "local_only" if missing_on_peer else "peer_only"
    with pytest.raises(
        ValueError,
        match=rf"roles differ on overlapping layers.*{expected_side}=.*conv_state.*\[2\]",
    ):
        peer.MambaPolicy.validate_peer_compatible(rank_info, rank_info, local_pt, peer_pt)


# ---------------------------------------------------------------------------
# Ground truth: generate, shard, write, compute expected, read actual
# ---------------------------------------------------------------------------
def _full_conv_section_dims(conv_state_layout="x_b_c") -> List[int]:
    """Full first-dimension sizes in the model's convolution-state order."""
    d_inner = MAMBA_HEAD_DIM * MAMBA_NUM_HEADS
    ng_ds = MAMBA_N_GROUPS * MAMBA_D_STATE
    if conv_state_layout == "x_b_c":
        return [d_inner, ng_ds, ng_ds]
    if conv_state_layout == "q_k_v":
        return [ng_ds, ng_ds, d_inner]
    raise ValueError(f"Unsupported convolution state layout: {conv_state_layout!r}")


def _generate_ground_truth(num_requests: int, seed: int = 12345):
    """Generate full unsharded mamba states per (request, mamba_layer).

    Returns: [{global_layer_idx: {"conv": Tensor, "ssm": Tensor}}, ...]
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    full_conv_dim = sum(_full_conv_section_dims())
    results = []
    for _ in range(num_requests):
        layers = {}
        for i, is_mamba in enumerate(_MAMBA_MASK):
            if not is_mamba:
                continue
            layers[i] = {
                "conv": torch.rand(
                    full_conv_dim, MAMBA_D_CONV - 1, generator=gen, dtype=torch.float32
                ),
                "ssm": torch.rand(
                    MAMBA_NUM_HEADS,
                    MAMBA_HEAD_DIM,
                    MAMBA_D_STATE,
                    generator=gen,
                    dtype=torch.float32,
                ),
            }
        results.append(layers)
    return results


def _shard_ssm(full_ssm: torch.Tensor, tp: int, tp_rank: int) -> torch.Tensor:
    """Shard SSM along nheads (dim 0)."""
    n = full_ssm.shape[0] // tp
    return full_ssm[tp_rank * n : (tp_rank + 1) * n].clone()


def _shard_conv(
    full_conv: torch.Tensor,
    tp: int,
    tp_rank: int,
    conv_state_layout="x_b_c",
) -> torch.Tensor:
    """Shard each semantic convolution-state section independently."""
    parts = []
    offset = 0
    for sec_dim in _full_conv_section_dims(conv_state_layout):
        n = sec_dim // tp
        parts.append(full_conv[offset + tp_rank * n : offset + (tp_rank + 1) * n])
        offset += sec_dim
    return torch.cat(parts, dim=0).clone()


def _write_ground_truth_to_ctx(
    managers,
    tp,
    ground_truth,
    request_ids,
    conv_state_layout="x_b_c",
):
    """Write sharded ground truth into ctx managers' allocated mamba slots."""
    for rank, mgr in enumerate(managers):
        for req_idx, rid in enumerate(request_ids):
            slot = _mamba_state_slot(mgr, rid)
            for layer_idx in _mamba_layer_ids(mgr):
                full = ground_truth[req_idx][layer_idx]
                mgr.get_ssm_states(layer_idx)[slot] = _shard_ssm(full["ssm"], tp, rank)
                mgr.get_conv_states(layer_idx)[slot] = _shard_conv(
                    full["conv"], tp, rank, conv_state_layout
                )


def _compute_expected(
    ground_truth,
    gen_managers,
    gen_tp,
    gen_request_ids,
    conv_state_layout="x_b_c",
) -> Dict:
    """Compute expected mamba states BEFORE transfer.

    Returns: {(gen_rank, req_idx, layer_idx): {"conv": Tensor, "ssm": Tensor}}
    """
    expected = {}
    for gen_rank, mgr in enumerate(gen_managers):
        for req_idx in range(len(gen_request_ids)):
            for layer_idx in _mamba_layer_ids(mgr):
                full = ground_truth[req_idx][layer_idx]
                expected[(gen_rank, req_idx, layer_idx)] = {
                    "ssm": _shard_ssm(full["ssm"], gen_tp, gen_rank),
                    "conv": _shard_conv(full["conv"], gen_tp, gen_rank, conv_state_layout),
                }
    return expected


def _read_actual(gen_managers, gen_request_ids) -> Dict:
    """Read actual mamba states AFTER transfer.

    Returns: {(gen_rank, req_idx, layer_idx): {"conv": Tensor, "ssm": Tensor}}
    """
    actual = {}
    for gen_rank, mgr in enumerate(gen_managers):
        for req_idx, rid in enumerate(gen_request_ids):
            slot = _mamba_state_slot(mgr, rid)
            for layer_idx in _mamba_layer_ids(mgr):
                actual[(gen_rank, req_idx, layer_idx)] = {
                    "conv": mgr.get_conv_states(layer_idx)[slot].cpu().clone(),
                    "ssm": mgr.get_ssm_states(layer_idx)[slot].cpu().clone(),
                }
    return actual


def _write_ple_ground_truth_to_ctx(managers, request_ids):
    """Populate the replicated PLE state and return CPU reference tensors."""
    expected = {}
    for req_idx, request_id in enumerate(request_ids):
        for layer_idx in sorted(managers[0]._ple_conv_states):
            conv_state = managers[0]._ple_conv_states[layer_idx]
            ngram_context = managers[0]._ple_ngram_contexts[layer_idx]
            conv = (
                torch.arange(conv_state[0].numel(), dtype=conv_state.dtype)
                .reshape(conv_state[0].shape)
                .add_(1000 * (req_idx + 1) + layer_idx)
            )
            ngram = (
                torch.arange(ngram_context[0].numel(), dtype=ngram_context.dtype)
                .reshape(ngram_context[0].shape)
                .add_(100 * (req_idx + 1) + layer_idx)
            )
            expected[(req_idx, layer_idx)] = (conv, ngram)
            for manager in managers:
                slot = _mamba_state_slot(manager, request_id)
                manager._ple_conv_states[layer_idx][slot].copy_(conv)
                manager._ple_ngram_contexts[layer_idx][slot].copy_(ngram)
    return expected


# ---------------------------------------------------------------------------
# Main test logic
# ---------------------------------------------------------------------------
@pytest.mark.post_merge
def test_mamba_disagg_attention_dp_dummy_with_batch_size_one():
    mgr = _create_managers(1, max_batch_size=1, enable_attention_dp=True, use_v2=False)[0]
    try:
        req = LlmRequest(
            request_id=100,
            max_new_tokens=1,
            input_tokens=list(range(16)),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(
                SamplingParams()._get_sampling_config()
            ),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        )
        batch = ScheduledRequests()
        batch.reset_context_requests([req])
        mgr.prepare_resources(batch)

        mgr.add_dummy_requests([ATTENTION_DP_DUMMY_REQUEST_ID], is_gen=True)

        assert mgr._impl.mamba_cache_free_blocks == []
        assert (
            mgr._impl.mamba_cache_index[ATTENTION_DP_DUMMY_REQUEST_ID]
            == mgr._impl._attention_dp_dummy_slot
        )
        assert mgr._impl.mamba_cache_index[100] != mgr._impl._attention_dp_dummy_slot
    finally:
        mgr.shutdown()


def run_mamba_transfer_test(
    ctx_tp: int,
    gen_tp: int,
    use_v2: bool = True,
    conv_state_layout: str = "x_b_c",
    with_ple: bool = False,
    cpp_bounce: bool = False,
):
    """Test mamba transfer: ctx_tp -> gen_tp (PP=1, no DP).

    With cpp_bounce, the C++ transfer-agent bounce carries every write, using the relaxed gate of
    the Qwen3.5 GB300 agentic configs.
    """
    # -- 1. Create managers, zero mamba caches --
    ctx_mgrs = _create_managers(
        ctx_tp,
        use_v2=use_v2,
        conv_state_layout=conv_state_layout,
        with_ple=with_ple,
    )
    gen_mgrs = _create_managers(
        gen_tp,
        use_v2=use_v2,
        conv_state_layout=conv_state_layout,
        with_ple=with_ple,
    )
    for mgr in ctx_mgrs + gen_mgrs:
        _zero_mamba_states(mgr)

    # -- 2. Create transceivers --
    config = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        max_tokens_in_buffer=512,
        kv_cache_bounce_size_mb=64 if cpp_bounce else 0,
        agent_bounce_params=(
            {"min_descriptor_count": "1", "max_average_descriptor_size": "4MB"}
            if cpp_bounce
            else None
        ),
    )
    ctx_tcs = _create_transceivers(ctx_tp, ctx_mgrs, config)
    gen_tcs = _create_transceivers(gen_tp, gen_mgrs, config)
    ctx_endpoint = ctx_tcs[0]._context_info_endpoint

    # -- 3. Create requests --
    sampling_params = SamplingParams()
    ctx_rids, gen_rids = [], []
    ctx_reqs, gen_reqs = [], []

    for req_idx, req_len in enumerate(REQUEST_LENGTHS):
        unique_rid = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        ctx_rid, gen_rid = req_idx * 2, req_idx * 2 + 1
        ctx_rids.append(ctx_rid)
        gen_rids.append(gen_rid)

        sc = tensorrt_llm.bindings.SamplingConfig(sampling_params._get_sampling_config())
        ctx_req = LlmRequest(
            request_id=ctx_rid,
            max_new_tokens=1,
            input_tokens=list(range(req_len)),
            sampling_config=sc,
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        )
        ctx_req.py_disaggregated_params = DisaggregatedParams(
            disagg_request_id=unique_rid,
        )
        gen_req = LlmRequest(
            request_id=gen_rid,
            max_new_tokens=1,
            input_tokens=list(range(req_len)),
            sampling_config=sc,
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        )
        gen_req.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=ctx_rid,
            ctx_dp_rank=0,
            ctx_info_endpoint=ctx_endpoint,
            disagg_request_id=unique_rid,
        )
        ctx_reqs.append(ctx_req)
        gen_reqs.append(gen_req)

    # -- 4. Allocate slots --
    ctx_batch = ScheduledRequests()
    ctx_batch.context_requests_last_chunk = ctx_reqs
    for mgr in ctx_mgrs:
        for req in ctx_reqs:
            assert mgr.prepare_context(req)
            assert mgr.resize_context(req, req.context_chunk_size)
        mgr.prepare_resources(ctx_batch)

    gen_batch = ScheduledRequests()
    gen_batch.context_requests_last_chunk = gen_reqs
    for mgr in gen_mgrs:
        for req in gen_reqs:
            assert mgr.prepare_disagg_gen_init(req)
        mgr.prepare_resources(gen_batch)

    for req in ctx_reqs + gen_reqs:
        req.context_current_position = req.prompt_len
        req.add_new_token(req.prompt_len, 0)
    for mgr in ctx_mgrs:
        mgr.update_resources(ctx_batch)
    for mgr in gen_mgrs:
        mgr.update_resources(gen_batch)

    # -- 5. Ground truth -> shard -> write to ctx --
    ground_truth = _generate_ground_truth(len(REQUEST_LENGTHS))
    _write_ground_truth_to_ctx(
        ctx_mgrs,
        ctx_tp,
        ground_truth,
        ctx_rids,
        conv_state_layout,
    )
    expected_ple = _write_ple_ground_truth_to_ctx(ctx_mgrs, ctx_rids) if with_ple else {}

    # -- 6. Compute expected BEFORE transfer --
    expected = _compute_expected(
        ground_truth,
        gen_mgrs,
        gen_tp,
        gen_rids,
        conv_state_layout,
    )

    # -- 7. Transfer --
    for rank in range(gen_tp):
        for req in gen_reqs:
            gen_tcs[rank].request_and_receive_async(req)
    for rank in range(ctx_tp):
        for req in ctx_reqs:
            ctx_tcs[rank].respond_and_send_async(req)

    _run_concurrent(
        ctx_tcs,
        lambda tc: tc.check_context_transfer_status(None, mark_complete=True),
    )
    _run_concurrent(
        gen_tcs,
        lambda tc: tc.check_gen_transfer_status(None),
    )
    if cpp_bounce:
        # Only context ranks write, and every write must take the bounce.
        agents = [tc._transfer_worker._agent for tc in ctx_tcs + gen_tcs]
        assert all(agent.bounce_enabled for agent in agents)
        ctx_agents = agents[:ctx_tp]
        assert all(agent.bounce_reject_count == 0 for agent in ctx_agents), [
            agent.bounce_reject_counts for agent in ctx_agents
        ]
        assert sum(agent.bounce_submit_count for agent in ctx_agents) > 0

    # -- 8. Read actual AFTER transfer --
    actual = _read_actual(gen_mgrs, gen_rids)

    # -- 9. Compare --
    for key in sorted(expected.keys()):
        gen_rank, req_idx, layer_idx = key
        for name in ["ssm", "conv"]:
            torch.testing.assert_close(
                actual[key][name],
                expected[key][name],
                rtol=0,
                atol=0,
                msg=lambda m, n=name, r=gen_rank, ri=req_idx, li=layer_idx: (
                    f"{n} mismatch: gen_rank={r} req={ri} layer={li} "
                    f"ctx_tp={ctx_tp} gen_tp={gen_tp}: {m}"
                ),
            )

    # PLE buffers are owned by the Qwen4 manager.
    if with_ple:
        for gen_rank, manager in enumerate(gen_mgrs):
            for req_idx, request_id in enumerate(gen_rids):
                slot = _mamba_state_slot(manager, request_id)
                for layer_idx in sorted(manager._ple_conv_states):
                    expected_conv, expected_ngram = expected_ple[(req_idx, layer_idx)]
                    torch.testing.assert_close(
                        manager._ple_conv_states[layer_idx][slot].cpu(),
                        expected_conv,
                        rtol=0,
                        atol=0,
                        msg=lambda msg, r=gen_rank: f"PLE conv mismatch on gen rank {r}: {msg}",
                    )
                    torch.testing.assert_close(
                        manager._ple_ngram_contexts[layer_idx][slot].cpu(),
                        expected_ngram,
                        rtol=0,
                        atol=0,
                        msg=lambda msg, r=gen_rank: f"PLE n-gram mismatch on gen rank {r}: {msg}",
                    )

    # -- 10. Cleanup --
    for mgr in ctx_mgrs + gen_mgrs:
        mgr.shutdown()
    for tc in ctx_tcs + gen_tcs:
        tc.shutdown()


# ---------------------------------------------------------------------------
# Test parametrization
# ---------------------------------------------------------------------------
@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "ctx_tp,gen_tp",
    [(4, 4), (2, 4), (4, 2)],
    ids=["ctx_tp4_gen_tp4", "ctx_tp2_gen_tp4", "ctx_tp4_gen_tp2"],
)
def test_mamba_transfer(ctx_tp, gen_tp):
    """Test mamba state transfer: ctx_tp -> gen_tp."""
    print(f"\nMamba transfer test: ctx_tp={ctx_tp} -> gen_tp={gen_tp}")
    run_mamba_transfer_test(ctx_tp, gen_tp)
    print("PASSED")


@pytest.mark.timeout(180)
@pytest.mark.parametrize("cpp_bounce", [False, True], ids=["no_bounce", "cpp_bounce"])
@pytest.mark.parametrize(
    "ctx_tp,gen_tp,conv_state_layout",
    [
        (2, 2, "x_b_c"),
        (2, 4, "q_k_v"),
        (4, 2, "x_b_c"),
    ],
    ids=["same_tp_xbc", "expand_tp_qkv", "contract_tp_xbc"],
)
def test_v2_mamba_transfer(ctx_tp, gen_tp, conv_state_layout, cpp_bounce):
    """Transfer slot-major V2 Mamba states through Python/NIXL."""
    run_mamba_transfer_test(
        ctx_tp,
        gen_tp,
        use_v2=True,
        conv_state_layout=conv_state_layout,
        cpp_bounce=cpp_bounce,
    )


@pytest.mark.timeout(180)
@pytest.mark.parametrize("cpp_bounce", [False, True], ids=["no_bounce", "cpp_bounce"])
def test_v2_mamba_transfer_with_replicated_ple_state(cpp_bounce):
    """Transfer PLE state once while standard Mamba state contracts from TP2 to TP1."""
    run_mamba_transfer_test(2, 1, use_v2=True, with_ple=True, cpp_bounce=cpp_bounce)
