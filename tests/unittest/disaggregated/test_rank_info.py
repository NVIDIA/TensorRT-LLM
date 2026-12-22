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

from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from tensorrt_llm import bindings
from tensorrt_llm._torch.disaggregation.native import rank_info as rank_info_module
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBufferMeta
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    _LEGACY_PROTOCOL_VERSION,
    NATIVE_TRANSFER_PROTOCOL_VERSION,
    RankInfo,
)
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    KVCachePageTable,
    LocalLayer,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.placement import Shard
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def test_rank_info_construction():
    ri = RankInfo(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[32],
        sender_endpoints=["tcp://10.0.0.1:5000"],
        self_endpoint="tcp://10.0.0.1:5001",
        transfer_engine_info=b"\x00\x01\x02",
    )
    assert ri.instance_name == "gen_0"
    assert ri.tp_size == 2
    assert ri.pp_size == 1
    assert ri.layer_num_per_pp == [32]
    assert ri.sender_endpoints == ["tcp://10.0.0.1:5000"]
    assert ri.bounded_replay_on_generation is False


@pytest.mark.parametrize("bounded_replay_on_generation", [False, True])
def test_rank_info_msgpack_roundtrip(bounded_replay_on_generation: bool) -> None:
    ri = RankInfo(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[32],
        sender_endpoints=["tcp://10.0.0.1:5000"],
        self_endpoint="tcp://10.0.0.1:5001",
        transfer_engine_info=b"\x00\x01\x02",
        bounded_replay_on_generation=bounded_replay_on_generation,
    )
    data = ri.to_bytes()
    restored = RankInfo.from_bytes(data)
    assert restored.instance_name == ri.instance_name
    assert restored.tp_size == ri.tp_size
    assert restored.transfer_engine_info == ri.transfer_engine_info
    assert restored.aux_meta is None
    assert restored.bounded_replay_on_generation is bounded_replay_on_generation


@pytest.mark.parametrize("exponent", [None, 0, -3, 2])
def test_rank_info_carries_csa2_swa_fp8_scale_exponent(exponent) -> None:
    """The CSA2 swa_fp8 storage-scale exponent reaches the peer.

    A cache without swa_fp8 rows keeps the wire shape of peers that predate the field.
    """
    ri = RankInfo(
        instance_name="ctx_0",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[4],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        swa_fp8_scale_exponent=exponent,
    )
    data = ri.to_bytes()
    assert ("swa_fp8_scale_exponent" in msgpack.unpackb(data)) == (exponent is not None)
    assert RankInfo.from_bytes(data).swa_fp8_scale_exponent == exponent


def test_rank_info_roundtrip_with_aux_meta():
    meta = AuxBufferMeta(
        ptrs=np.array([0x4000, 0x5000], dtype=np.int64),
        size=np.array([1024, 2048], dtype=np.int64),
        item_sizes=np.array([64, 128], dtype=np.int64),
        device="cpu",
    )
    ri = RankInfo(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[32],
        sender_endpoints=["tcp://10.0.0.1:5000"],
        self_endpoint="tcp://10.0.0.1:5001",
        transfer_engine_info=b"",
        aux_meta=meta,
    )
    data = ri.to_bytes()
    restored = RankInfo.from_bytes(data)
    assert restored.aux_meta is not None
    np.testing.assert_array_equal(restored.aux_meta.ptrs, [0x4000, 0x5000])
    np.testing.assert_array_equal(restored.aux_meta.size, [1024, 2048])
    np.testing.assert_array_equal(restored.aux_meta.item_sizes, [64, 128])
    assert restored.aux_meta.device == "cpu"


def test_from_kv_cache_manager_uses_first_nonzero_kv_head_count(monkeypatch) -> None:
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _: None)
    manager = SimpleNamespace(
        mapping=Mapping(),
        num_kv_heads_per_layer=[0, 8, 0],
        pp_layers=[0, 1, 2],
        tokens_per_block=32,
        head_dim=128,
        dtype=bindings.DataType.HALF,
        kv_factor=2,
    )

    info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)

    assert info.attention.kv_heads_per_rank == 8
    assert info.bounded_replay_on_generation is False

    manager.bounded_replay_on_generation = True
    info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)
    assert info.bounded_replay_on_generation is True


def test_from_kv_cache_manager_preserves_attention_dp_on_attention_free_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _: None)
    manager = SimpleNamespace(
        mapping=Mapping(world_size=2, rank=1, tp_size=2, enable_attention_dp=True),
        num_kv_heads_per_layer=[0, 0],
        pp_layers=[0, 1],
        tokens_per_block=32,
        head_dim=128,
        dtype=bindings.DataType.HALF,
        kv_factor=2,
    )

    info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)

    assert info.attention is not None
    assert info.attention.kv_heads_per_rank == 0
    assert info.attention.enable_attention_dp
    # A peer table without placements replicates recurrent state on this stage.
    assert info.placement(MambaLayerGroup(pool_group_idx=0)).heads(info.topology) == Shard(1, 0)


@pytest.mark.parametrize(
    ("dtype", "expected_element_bytes", "expected_type"),
    [(bindings.DataType.NVFP4, 0.5, float), (bindings.DataType.HALF, 2, int)],
)
def test_rank_info_represents_cache_element_bytes(
    monkeypatch, dtype, expected_element_bytes, expected_type
):
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _manager: None)
    manager = SimpleNamespace(
        mapping=Mapping(world_size=2, rank=0, tp_size=2),
        pp_layers=[0],
        num_kv_heads_per_layer=[4],
        tokens_per_block=64,
        head_dim=128,
        dtype=dtype,
        kv_factor=2,
    )

    rank_info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)

    assert rank_info.attention.element_bytes == expected_element_bytes
    assert isinstance(rank_info.attention.element_bytes, expected_type)

    restored = RankInfo.from_bytes(rank_info.to_bytes())
    assert restored.attention.element_bytes == expected_element_bytes
    assert isinstance(restored.attention.element_bytes, expected_type)


@pytest.mark.parametrize(
    (
        "shares_draft_layers",
        "draft_layer_ids",
        "hosts",
        "ignored_roles",
        "draft_roles",
        "expected",
        "reshards",
    ),
    [
        (False, (), False, (), ("key",), 0, False),
        # Folded MTP/Eagle draft layers have no explicit storage and travel as
        # ordinary layers, so they are not advertised.
        (False, (36,), False, (), ("key",), 0, False),
        # Explicit draft layers: a plain manager's layer specs or the layers a
        # hybrid manager appends.
        (True, (36, 37), False, (), ("key",), 2, False),
        # A manager hosting the draft layers reshards them across attention TP.
        (True, (36, 37), True, (), ("key",), 2, True),
        (False, (36, 37), True, (), ("key",), 0, False),
        (True, (36, 37), True, ("key",), ("key",), 0, False),
        (True, (36, 37), True, ("key",), ("key", "value"), 2, True),
    ],
)
def test_from_kv_cache_manager_reports_unified_draft_layers(
    monkeypatch: pytest.MonkeyPatch,
    shares_draft_layers: bool,
    draft_layer_ids: tuple,
    hosts: bool,
    ignored_roles: tuple[str, ...],
    draft_roles: tuple[str, ...],
    expected: int,
    reshards: bool,
) -> None:
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _: None)
    manager = SimpleNamespace(
        mapping=Mapping(),
        num_kv_heads_per_layer=[8, 8],
        pp_layers=[0, 1],
        tokens_per_block=32,
        head_dim=128,
        dtype=bindings.DataType.HALF,
        kv_factor=2,
        draft_layer_ids=draft_layer_ids,
        hosts_unified_draft_layers=hosts,
    )
    manager.get_draft_kv_cache_view = lambda: manager if shares_draft_layers else None
    manager.get_disagg_ignored_roles = lambda: ignored_roles
    manager.get_layer_buffer_roles = lambda _: draft_roles
    # The drafter declares an FP8 pool (draft_kv_dtype); the target keeps HALF.
    manager.get_layer_dtype = lambda layer_id: bindings.DataType.FP8

    info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)

    assert info.num_draft_layers == expected
    assert info.draft_kv_dtype == ("FP8" if expected else None)
    assert info.draft_layers_reshard_across_tp is reshards
    payload = msgpack.unpackb(info.to_bytes(), strict_map_key=False)
    # Without shared draft layers the wire shape is unchanged, and only a hosting
    # manager's peers carry the reshard flag.
    assert ("draft_kv_dtype" in payload) == bool(expected)
    assert ("draft_layers_reshard_across_tp" in payload) is reshards
    restored = RankInfo.from_bytes(info.to_bytes())
    assert (
        restored.num_draft_layers,
        restored.draft_kv_dtype,
        restored.draft_layers_reshard_across_tp,
    ) == (expected, info.draft_kv_dtype, reshards)


def test_rank_info_from_bytes_defaults_missing_draft_layer_count() -> None:
    ri = RankInfo(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[32],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
    )
    payload = msgpack.unpackb(ri.to_bytes(), strict_map_key=False)
    del payload["num_draft_layers"]

    assert RankInfo.from_bytes(msgpack.packb(payload)).num_draft_layers == 0


_STATE_HEADS = 16
_STATE_HEAD_BYTES = 16


def _mamba_rank_info(
    name="rank", tp_size=1, tp_rank=0, cp_size=1, cp_rank=0, attention_dp=False
) -> RankInfo:
    """A rank whose peer table omits placements, so the implied placement of each kind applies."""
    return RankInfo(
        instance_name=name,
        instance_rank=tp_rank * cp_size + cp_rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        dp_size=tp_size if attention_dp else 1,
        dp_rank=tp_rank if attention_dp else 0,
        cp_size=cp_size,
        cp_rank=cp_rank,
        attention=AttentionInfo(1, 4, 8, 1, attention_dp, False),
    )


def _state_shard(info: RankInfo) -> Shard:
    """The recurrent-state heads that ``info`` holds."""
    return info.placement(MambaLayerGroup(pool_group_idx=0)).heads(info.topology)


def _with_state(info: RankInfo) -> RankInfo:
    """Give ``info`` one recurrent layer that holds its share of ``_STATE_HEADS`` heads."""
    state_bytes = _STATE_HEADS // _state_shard(info).count * _STATE_HEAD_BYTES
    group = MambaLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(0, 0)],
        pool_views=[
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(0, 0, state_bytes)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"ssm_state"}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=state_bytes,
                bytes_per_head=_STATE_HEAD_BYTES,
            )
        ],
    )
    pool = PhysicalPool(base_address=1 << 20, slot_bytes=state_bytes, num_slots=2)
    info.page_table = KVCachePageTable(
        tokens_per_block=4, layer_groups=[group], pool_groups=[PhysicalPoolGroup(pools=[pool])]
    )
    return info


def _sends_state(sender: RankInfo, receiver: RankInfo) -> bool:
    """Whether ``sender`` writes its recurrent state to the connected ``receiver``."""
    registrar = PeerRegistrar(sender, KVRegionExtractorV1(sender.page_table))
    registrar.register(receiver.instance_name, receiver.instance_rank, receiver)
    overlap = registrar.get_peer_overlap(receiver, receiver.dp_rank)
    assert receiver.instance_rank in overlap.ranks
    return registrar.should_send_pool(overlap, receiver, 0, 0)


class TestMambaHelixCP:
    """Recurrent state under decode CP (Helix): shard grid and sender pairing."""

    def test_state_shard_grid_is_cp_minor(self):
        # cp == 1 keeps the plain TP grid; cp > 1 flattens tp*cp CP-minor.
        assert _state_shard(_mamba_rank_info()) == Shard(1, 0)
        assert _state_shard(_mamba_rank_info(cp_size=32, cp_rank=5)) == Shard(32, 5)
        ri = _mamba_rank_info(tp_size=2, tp_rank=1, cp_size=4, cp_rank=3)
        assert _state_shard(ri) == Shard(8, 7)

    def test_helix_attention_dp_shards_state_over_cp(self):
        # Helix + attention DP (K3 helix_a2a): the CP group shares every
        # request, so the state stays head-sharded across it; must match the
        # executor's pool sizing in config_utils.mamba_effective_tp_size.
        from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

        ri = _mamba_rank_info(cp_size=16, cp_rank=5, attention_dp=True)
        assert _state_shard(ri) == Shard(16, 5)
        mapping = SimpleNamespace(
            enable_attention_dp=True, tp_size=1, cp_size=16, has_cp_helix=lambda: True
        )
        assert mamba_effective_tp_size(mapping) == 16
        # Attention DP without CP still replicates.
        ri = _mamba_rank_info(tp_size=4, tp_rank=2, attention_dp=True)
        assert _state_shard(ri) == Shard(1, 0)

    def test_equal_width_pairs_only_matching_rank(self):
        # Regression lock for the fan-in collapse: with equal shard widths the
        # mapper is a whole-slot copy, so only the same-index sender may pair;
        # any other sender would overwrite the receiver slot with the wrong heads.
        for sender_rank in range(2):
            for gen_cp_rank in range(2):
                sender_ri = _with_state(_mamba_rank_info("ctx", tp_size=2, tp_rank=sender_rank))
                peer_ri = _with_state(_mamba_rank_info("gen", cp_size=2, cp_rank=gen_cp_rank))
                paired = _sends_state(sender_ri, peer_ri)
                if sender_rank == gen_cp_rank:
                    assert paired
                else:
                    assert not paired

    def test_narrow_to_wide_pairing_follows_covering_tree(self):
        # Sender grid 2, receiver grid 4: receiver g pairs with sender g // 2.
        for sender_rank in range(2):
            for gen_cp_rank in range(4):
                sender_ri = _with_state(_mamba_rank_info("ctx", tp_size=2, tp_rank=sender_rank))
                peer_ri = _with_state(_mamba_rank_info("gen", cp_size=4, cp_rank=gen_cp_rank))
                paired = _sends_state(sender_ri, peer_ri)
                if gen_cp_rank // 2 == sender_rank:
                    assert paired, (sender_rank, gen_cp_rank)
                else:
                    assert not paired, (sender_rank, gen_cp_rank)


def test_from_bytes_rejects_another_protocol_version_before_decoding_fields():
    import msgpack

    ri = RankInfo(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
    )
    # A current RankInfo defaults to the current version and carries it on the wire.
    assert ri.protocol_version == NATIVE_TRANSFER_PROTOCOL_VERSION
    assert RankInfo.from_bytes(ri.to_bytes()).protocol_version == NATIVE_TRANSFER_PROTOCOL_VERSION

    # A peer that predates the versioned frames sends no version field; it is
    # read as the legacy version and rejected rather than adopting ours.
    assert _LEGACY_PROTOCOL_VERSION != NATIVE_TRANSFER_PROTOCOL_VERSION
    older = msgpack.unpackb(ri.to_bytes(), strict_map_key=False)
    older.pop("protocol_version")
    with pytest.raises(ValueError, match=f"peer={_LEGACY_PROTOCOL_VERSION}"):
        RankInfo.from_bytes(msgpack.packb(older))

    # A newer peer may add fields this release does not define; the version
    # mismatch is reported instead of a TypeError from the dataclass.
    newer = msgpack.unpackb(ri.to_bytes(), strict_map_key=False)
    newer["protocol_version"] = NATIVE_TRANSFER_PROTOCOL_VERSION + 1
    newer["field_from_a_newer_release"] = 1
    with pytest.raises(ValueError, match="protocol version mismatch"):
        RankInfo.from_bytes(msgpack.packb(newer))

    # On the same version, a field this build does not define (a peer built
    # with a newer RankInfo) is an incompatible peer, not a TypeError.
    same_version = msgpack.unpackb(ri.to_bytes(), strict_map_key=False)
    same_version["field_from_a_newer_build"] = True
    with pytest.raises(ValueError, match=r"does not define: \['field_from_a_newer_build'\]"):
        RankInfo.from_bytes(msgpack.packb(same_version))
