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
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    _LEGACY_PROTOCOL_VERSION,
    NATIVE_TRANSFER_PROTOCOL_VERSION,
    RankInfo,
    validate_rank_info_layout,
)

pytestmark = pytest.mark.cpu_only


def _layout_rank_info(**overrides: object) -> RankInfo:
    fields = dict(
        instance_name="gen_0",
        instance_rank=0,
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[32],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
    )
    fields.update(overrides)
    return RankInfo(**fields)


@pytest.mark.parametrize(
    "overrides",
    [{"dp_size": 2, "dp_rank": 1}, {"pp_size": 2, "pp_rank": 1, "layer_num_per_pp": [16, 0]}],
    ids=["attention-dp", "pp"],
)
def test_rank_info_layout_accepts_consistent_fields(overrides: dict) -> None:
    validate_rank_info_layout(_layout_rank_info(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pp_size": 2, "pp_rank": 2, "layer_num_per_pp": [1, 1]}, "pp_rank=2 is outside"),
        ({"tp_size": 4096, "cp_size": 2}, "at most 4096"),
        ({"pp_size": 2}, "layer_num_per_pp"),
        ({"layer_num_per_pp": [-1]}, "layer_num_per_pp"),
        ({"layer_num_per_pp": [True]}, "layer_num_per_pp"),
    ],
    ids=["rank-outside-size", "too-many-ranks", "layers-per-pp", "negative-layers", "bool-layers"],
)
def test_rank_info_layout_rejects_contradicting_fields(overrides: dict, message: str) -> None:
    """The peer overlap indexes and divides by these fields."""
    with pytest.raises(ValueError, match=message):
        validate_rank_info_layout(_layout_rank_info(**overrides))


@pytest.mark.parametrize(
    "change",
    [
        {"kv_heads_per_rank": "1"},
        {"tokens_per_block": -1},
        {"dims_per_head": [8, "16"]},
        {"element_bytes": float("nan")},
        {"is_mla": 1},
    ],
    ids=["string-heads", "negative-block", "per-layer-dims", "nan-bytes", "int-flag"],
)
def test_rank_info_rejects_attention_fields_of_the_wrong_type(change: dict) -> None:
    """Head arithmetic on the executor thread would otherwise run on the peer's values."""
    attention = AttentionInfo(
        kv_heads_per_rank=2,
        tokens_per_block=16,
        dims_per_head=8,
        element_bytes=2,
        enable_attention_dp=False,
        is_mla=False,
    )
    payload = msgpack.unpackb(
        _layout_rank_info(attention=attention).to_bytes(), strict_map_key=False
    )
    payload["attention"].update(change)
    with pytest.raises(ValueError, match="AttentionInfo"):
        RankInfo.from_bytes(msgpack.packb(payload))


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
    mapping = SimpleNamespace(
        rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        dp_size=1,
        cp_size=1,
        cp_rank=0,
        enable_attention_dp=False,
    )
    manager = SimpleNamespace(
        mapping=mapping,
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


def test_per_layer_head_sizes_survive_the_rank_info_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A KV cache manager that sizes heads per layer publishes one size per layer."""
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _: None)
    manager = SimpleNamespace(
        mapping=SimpleNamespace(
            rank=0,
            tp_size=1,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            dp_size=1,
            cp_size=1,
            cp_rank=0,
            enable_attention_dp=False,
        ),
        num_kv_heads_per_layer=[8, 2],
        pp_layers=[0, 1],
        tokens_per_block=32,
        head_dim=[256, 512],
        dtype=bindings.DataType.HALF,
        kv_factor=2,
    )

    info = RankInfo.from_kv_cache_manager("ctx", manager, device_id=0)

    assert RankInfo.from_bytes(info.to_bytes()).attention.dims_per_head == [256, 512]


def test_from_kv_cache_manager_preserves_attention_dp_on_attention_free_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _: None)
    mapping = SimpleNamespace(
        rank=1,
        tp_size=2,
        tp_rank=1,
        pp_size=1,
        pp_rank=0,
        dp_size=1,
        cp_size=1,
        cp_rank=0,
        enable_attention_dp=True,
    )
    manager = SimpleNamespace(
        mapping=mapping,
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
    assert MambaPolicy._mamba_tp(info) == (1, 0)


@pytest.mark.parametrize(
    ("dtype", "expected_element_bytes", "expected_type"),
    [(bindings.DataType.NVFP4, 0.5, float), (bindings.DataType.HALF, 2, int)],
)
def test_rank_info_represents_cache_element_bytes(
    monkeypatch, dtype, expected_element_bytes, expected_type
):
    monkeypatch.setattr(rank_info_module, "build_page_table_from_manager", lambda _manager: None)
    manager = SimpleNamespace(
        mapping=SimpleNamespace(
            rank=0,
            tp_size=2,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            dp_size=1,
            cp_size=1,
            cp_rank=0,
            enable_attention_dp=False,
        ),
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
        mapping=SimpleNamespace(
            rank=0,
            tp_size=1,
            tp_rank=0,
            pp_size=1,
            pp_rank=0,
            dp_size=1,
            cp_size=1,
            cp_rank=0,
            enable_attention_dp=False,
        ),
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


def _rank_info_payload() -> dict[str, object]:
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
    return msgpack.unpackb(ri.to_bytes(), strict_map_key=False)


def test_rank_info_from_bytes_defaults_missing_draft_layer_count() -> None:
    payload = _rank_info_payload()
    del payload["num_draft_layers"]

    assert RankInfo.from_bytes(msgpack.packb(payload)).num_draft_layers == 0


_MISSING = object()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pp_size": True}, "pp_size must be an integer"),
        ({"cp_size": 0}, "cp_size must be at least 1"),
        ({"tp_size": _MISSING}, r"Invalid RankInfo metadata \(TypeError: .*tp_size"),
        ({"protocol_version": "4"}, "protocol_version must be an integer"),
        ({"transfer_engine_info": 7}, "transfer_engine_info has the wrong type"),
    ],
    ids=[
        "bool-size",
        "zero-size",
        "missing-size",
        "string-version",
        "int-agent-descriptor",
    ],
)
def test_rank_info_rejects_fields_it_cannot_use(change: dict, message: str) -> None:
    """RankInfo fields that later code cannot use are rejected while decoding.

    The peer overlap divides by the parallel sizes, and a bool would pass an
    isinstance check. A decode error names its cause. No peer value is compared
    or formatted before its type is checked.
    """
    payload = {**_rank_info_payload(), **change}
    payload = {name: value for name, value in payload.items() if value is not _MISSING}

    with pytest.raises(ValueError, match=message):
        RankInfo.from_bytes(msgpack.packb(payload))


def test_rank_info_rejects_a_payload_that_is_not_a_mapping() -> None:
    with pytest.raises(ValueError, match="must contain a mapping"):
        RankInfo.from_bytes(msgpack.packb([1, 2]))


def _mamba_rank_info(tp_size=1, tp_rank=0, cp_size=1, cp_rank=0, attention_dp=None):
    # MambaPolicy reads tp_size / tp_rank / cp_size / cp_rank /
    # attention.enable_attention_dp.
    attention = None if attention_dp is None else SimpleNamespace(enable_attention_dp=attention_dp)
    return SimpleNamespace(
        tp_size=tp_size, tp_rank=tp_rank, cp_size=cp_size, cp_rank=cp_rank, attention=attention
    )


class TestMambaHelixCP:
    """MambaPolicy under decode-CP (helix): shard grid and pairing."""

    def test_mamba_tp_helix_grid_is_cp_minor(self):
        # cp == 1 keeps the plain TP grid; cp > 1 flattens tp*cp CP-minor.
        assert MambaPolicy._mamba_tp(_mamba_rank_info()) == (1, 0)
        assert MambaPolicy._mamba_tp(_mamba_rank_info(cp_size=32, cp_rank=5)) == (32, 5)
        ri = _mamba_rank_info(tp_size=2, tp_rank=1, cp_size=4, cp_rank=3)
        assert MambaPolicy._mamba_tp(ri) == (8, 7)

    def test_mamba_tp_helix_attention_dp_shards_over_cp(self):
        # Helix + attention DP (K3 helix_a2a): the CP group shares every
        # request, so the state stays head-sharded across it; must match the
        # executor's pool sizing in config_utils.mamba_effective_tp_size.
        from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

        ri = _mamba_rank_info(cp_size=16, cp_rank=5, attention_dp=True)
        assert MambaPolicy._mamba_tp(ri) == (16, 5)
        mapping = SimpleNamespace(
            enable_attention_dp=True, tp_size=1, cp_size=16, has_cp_helix=lambda: True
        )
        assert mamba_effective_tp_size(mapping) == 16
        # Attention DP without CP still replicates.
        assert MambaPolicy._mamba_tp(_mamba_rank_info(tp_size=4, tp_rank=2, attention_dp=True)) == (
            1,
            0,
        )

    def test_equal_width_pairs_only_matching_rank(self):
        # Regression lock for the fan-in collapse: with equal shard widths the
        # mapper is a whole-slot copy, so only the same-index sender may pair;
        # any other sender would overwrite the receiver slot with the wrong heads.
        for sender_rank in range(2):
            for gen_cp_rank in range(2):
                sender_ri = _mamba_rank_info(tp_size=2, tp_rank=sender_rank)
                peer_ri = _mamba_rank_info(cp_size=2, cp_rank=gen_cp_rank)
                paired = MambaPolicy.is_paired(sender_ri, peer_ri)
                if sender_rank == gen_cp_rank:
                    assert paired
                else:
                    assert not paired

    def test_narrow_to_wide_pairing_follows_covering_tree(self):
        # Sender grid 2, receiver grid 4: receiver g pairs with sender g // 2.
        for sender_rank in range(2):
            for gen_cp_rank in range(4):
                sender_ri = _mamba_rank_info(tp_size=2, tp_rank=sender_rank)
                peer_ri = _mamba_rank_info(cp_size=4, cp_rank=gen_cp_rank)
                paired = MambaPolicy.is_paired(sender_ri, peer_ri)
                if gen_cp_rank // 2 == sender_rank:
                    assert paired, (sender_rank, gen_cp_rank)
                else:
                    assert not paired, (sender_rank, gen_cp_rank)

    def test_is_paired_unpaired_vs_paired(self):
        # Unpaired: sender rank 0 is not paired with receiver cp_rank 1
        sender_ri = _mamba_rank_info(tp_size=2, tp_rank=0)
        peer_ri = _mamba_rank_info(cp_size=2, cp_rank=1)
        assert not MambaPolicy.is_paired(sender_ri, peer_ri)
        # Paired sender
        paired_ri = _mamba_rank_info(tp_size=2, tp_rank=1)
        assert MambaPolicy.is_paired(paired_ri, peer_ri)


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
