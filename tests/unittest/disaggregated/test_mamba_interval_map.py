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
"""Opt-in interval-intersection mapping of TP-sharded recurrent (Mamba / KDA) state.

With ``TRTLLM_KV_MAMBA_INTERVAL_MAP=1``, ``MambaPolicy.build_mamba_frags`` maps
the context and generation shards of the recurrent state by byte-interval
intersection on the TP-aggregated axis, so the two sides' shard counts need not
divide each other (e.g. a TP12 context server feeding a Helix16 generation
server: 12 vs 16 shards).

CPU only. Every sender rank builds its fragments for every receiver rank (the
transceiver fans a Helix write out to every generation rank), the fragments are
applied to simulated per-rank memory whose cells hold a (layer, role, slot,
global byte) label, and every receiver slot must end up holding exactly its own
global slice with each byte written exactly once. For nested shard counts, and
for equal ones, the fragments are identical to the default mappers'.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import (
    INTERVAL_MAP_ENV,
    MambaPolicy,
    _interval_plan,
)
from tensorrt_llm._torch.disaggregation.resource.page import (
    KVCachePageTable,
    MambaLayerGroup,
    PhysicalPool,
)

# Scaled-down Kimi K3 KDA geometry: 96 heads; three short-conv sections.
_NUM_HEADS = 96
_SSM_BYTES_PER_HEAD = 16  # stands in for head_dim * d_state * sizeof(fp32)
_CONV_CHANNEL_BYTES = 6  # stands in for (d_conv - 1) * sizeof(bf16)
_EQUAL_SECTIONS = (192, 192, 192)  # global channels per [Q | K | V] section
_UNEQUAL_SECTIONS = (384, 96, 96)  # Mamba2-like [x | B | C]
_LAYER_IDS = (3, 5, 8)  # global ids of the recurrent layers
_NUM_SLOTS = 4
_SRC_SLOT = 1
_DST_SLOT = 2
_CONV_BASE = 1 << 20
_SSM_BASE = 2 << 20
_CONV, _SSM = 0, 1

_NON_NESTED = [(12, 16), (16, 12), (6, 16), (16, 6), (8, 12), (12, 8)]
_NESTED = [(8, 16), (16, 8), (4, 16), (1, 16), (16, 1), (6, 12), (12, 6), (12, 12), (16, 16)]
_SECTIONS = pytest.mark.parametrize(
    "sections", [_EQUAL_SECTIONS, _UNEQUAL_SECTIONS], ids=["equal_sections", "unequal_sections"]
)


def _tp_ranks(shards):
    """Plain TP grid (attention-DP off): mamba rank == tp_rank."""
    return [
        SimpleNamespace(tp_size=shards, tp_rank=r, cp_size=1, cp_rank=0, attention=None)
        for r in range(shards)
    ]


def _helix_ranks(shards, tp_size=1):
    """Helix grid: mamba shards over tp * cp, CP-minor flat rank."""
    cp_size = shards // tp_size
    return [
        SimpleNamespace(tp_size=tp_size, tp_rank=t, cp_size=cp_size, cp_rank=c, attention=None)
        for t in range(tp_size)
        for c in range(cp_size)
    ]


def _receiver_ranks(shards, layout):
    if layout == "tp" or shards == 1:
        return _tp_ranks(shards)
    if layout == "helix":
        return _helix_ranks(shards)
    assert layout == "helix_tp2"
    return _helix_ranks(shards, tp_size=2)


def _per_rank_bytes(shards, sections):
    ssm = _NUM_HEADS // shards * _SSM_BYTES_PER_HEAD
    conv = [ch // shards * _CONV_CHANNEL_BYTES for ch in sections]
    return ssm, conv


def _page_table(shards, sections, layer_ids):
    ssm, conv = _per_rank_bytes(shards, sections)
    mlg = MambaLayerGroup(
        pool_group_idx=0,
        mamba_layer_offsets={gid: i for i, gid in enumerate(layer_ids)},
        conv_states=PhysicalPool(
            base_address=_CONV_BASE, slot_bytes=sum(conv), num_slots=_NUM_SLOTS
        ),
        ssm_states=PhysicalPool(base_address=_SSM_BASE, slot_bytes=ssm, num_slots=_NUM_SLOTS),
        conv_section_bytes=conv,
        ssm_bytes_per_head=_SSM_BYTES_PER_HEAD,
    )
    return KVCachePageTable(tokens_per_block=32, layer_groups=[mlg], pool_groups=[])


def _label(layer, role, slot, global_byte):
    return ((layer * 2 + role) * _NUM_SLOTS + slot) * 1_000_000 + global_byte


class _Rank:
    """Simulated recurrent-state memory of one rank: a label and a write count per byte."""

    def __init__(self, shards, rank, sections, fill_labels, layer_ids=_LAYER_IDS):
        self.layer_ids = tuple(layer_ids)
        self.page_table = _page_table(shards, sections, self.layer_ids)
        mlg = self.page_table.layer_groups[0]
        self.pools = {_CONV: mlg.conv_states, _SSM: mlg.ssm_states}
        self.labels = {}
        self.writes = {}
        for role, pool in self.pools.items():
            nbytes = len(self.layer_ids) * pool.layer_stride_bytes
            self.labels[role] = np.full(nbytes, -1, dtype=np.int64)
            self.writes[role] = np.zeros(nbytes, dtype=np.int64)
        self.expected = {}  # (role, layer_idx) -> labels the slot holds after a correct transfer
        ssm, conv = _per_rank_bytes(shards, sections)
        for li, layer in enumerate(self.layer_ids):
            ssm_global = rank * ssm + np.arange(ssm)
            conv_global = np.concatenate(
                [
                    sum(ch * _CONV_CHANNEL_BYTES for ch in sections[:i])
                    + rank * sec
                    + np.arange(sec)
                    for i, sec in enumerate(conv)
                ]
            )
            for role, glob in ((_SSM, ssm_global), (_CONV, conv_global)):
                self.expected[(role, li)] = _label(layer, role, _SRC_SLOT, glob)
                if fill_labels:
                    for slot in range(_NUM_SLOTS):
                        start = self._offset(role, li, slot)
                        self.labels[role][start : start + glob.size] = _label(
                            layer, role, slot, glob
                        )

    def _offset(self, role, layer_idx, slot):
        pool = self.pools[role]
        return layer_idx * pool.layer_stride_bytes + slot * pool.slot_stride_bytes

    def locate(self, ptr, nbytes):
        """(role, offset) of a fragment that must lie inside one pool."""
        hits = [
            (role, ptr - pool.base_address)
            for role, pool in self.pools.items()
            if 0 <= ptr - pool.base_address
            and ptr - pool.base_address + nbytes <= self.labels[role].size
        ]
        assert len(hits) == 1, f"fragment [{ptr:#x}, +{nbytes}) is not inside exactly one pool"
        return hits[0]

    def slot_view(self, arrays, role, layer_idx, slot):
        start = self._offset(role, layer_idx, slot)
        return arrays[role][start : start + self.pools[role].slot_bytes]


def _apply(frags, sender, receiver):
    src_ptrs, dst_ptrs, sizes = frags
    assert len(src_ptrs) == len(dst_ptrs) == len(sizes)
    for src, dst, n in zip(src_ptrs, dst_ptrs, sizes):
        assert n > 0
        src_role, src_off = sender.locate(int(src), int(n))
        dst_role, dst_off = receiver.locate(int(dst), int(n))
        assert src_role == dst_role
        receiver.labels[dst_role][dst_off : dst_off + n] = sender.labels[src_role][
            src_off : src_off + n
        ]
        receiver.writes[dst_role][dst_off : dst_off + n] += 1


def _collect(sender, sender_ri, receiver, receiver_ri):
    return MambaPolicy.collect_frags(
        self_page_table=sender.page_table,
        peer_page_table=receiver.page_table,
        src_slot=_SRC_SLOT,
        dst_slot=_DST_SLOT,
        self_ri=sender_ri,
        peer_ri=receiver_ri,
    )


def _simulate_transfer(
    num_senders,
    num_receivers,
    sections,
    layout,
    sender_layers=_LAYER_IDS,
    receiver_layers=_LAYER_IDS,
    sender_ris=None,
):
    senders = [_Rank(num_senders, s, sections, True, sender_layers) for s in range(num_senders)]
    receivers = [
        _Rank(num_receivers, r, sections, False, receiver_layers) for r in range(num_receivers)
    ]
    sender_ris = sender_ris or _tp_ranks(num_senders)
    receiver_ris = _receiver_ranks(num_receivers, layout)
    payload = np.zeros((num_senders, num_receivers), dtype=np.int64)
    for s, (sender, sender_ri) in enumerate(zip(senders, sender_ris)):
        for r, (receiver, receiver_ri) in enumerate(zip(receivers, receiver_ris)):
            frags = _collect(sender, sender_ri, receiver, receiver_ri)
            _apply(frags, sender, receiver)
            payload[s, r] = sum(frags[2])
            assert payload[s, r] == MambaPolicy.payload_bytes(
                sender_page_table=sender.page_table,
                receiver_page_table=receiver.page_table,
                dst_slot=_DST_SLOT,
                sender_ri=sender_ri,
                receiver_ri=receiver_ri,
            )
    return senders, receivers, payload


def _assert_receivers_complete(senders, receivers, payload):
    for r, receiver in enumerate(receivers):
        # Only the recurrent layers both sides hold move (pipeline stages may differ).
        shared = set(senders[0].layer_ids) & set(receiver.layer_ids)
        for role in (_CONV, _SSM):
            for li, layer in enumerate(receiver.layer_ids):
                for slot in range(_NUM_SLOTS):
                    labels = receiver.slot_view(receiver.labels, role, li, slot)
                    writes = receiver.slot_view(receiver.writes, role, li, slot)
                    if slot == _DST_SLOT and layer in shared:
                        np.testing.assert_array_equal(labels, receiver.expected[(role, li)])
                        assert (writes == 1).all(), (r, role, li, "byte not written exactly once")
                    else:
                        assert (labels == -1).all() and (writes == 0).all(), (r, role, li, slot)
        # No write outside the slot payloads (strides here are dense, so this covers the pool).
        for role in (_CONV, _SSM):
            assert receiver.writes[role].sum() == len(shared) * receiver.pools[role].slot_bytes
        # The receiver-local bounce sizing equals what its senders actually ship.
        assert payload[:, r].sum() == MambaPolicy.receiver_payload_bytes(
            sender_page_table=senders[0].page_table,
            receiver_page_table=receiver.page_table,
            dst_slot=_DST_SLOT,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["tp", "helix", "helix_tp2"])
@_SECTIONS
@pytest.mark.parametrize("num_senders,num_receivers", _NON_NESTED + _NESTED)
def test_interval_map_transfers_every_byte_once(
    monkeypatch, num_senders, num_receivers, sections, layout
):
    if layout == "helix_tp2" and num_receivers % 2:
        pytest.skip("tp2 x cp grid needs an even shard count")
    monkeypatch.setenv(INTERVAL_MAP_ENV, "1")
    senders, receivers, payload = _simulate_transfer(num_senders, num_receivers, sections, layout)
    _assert_receivers_complete(senders, receivers, payload)
    # Each sender contributes iff its shard overlaps the receiver's (contiguous run of
    # receivers); e.g. TP12 -> 16: sender c meets receivers floor(8c/6) .. floor((8c+7)/6).
    for s in range(num_senders):
        hit = np.flatnonzero(payload[s])
        assert hit.size and (np.diff(hit) == 1).all()


@pytest.mark.cpu_only
@_SECTIONS
@pytest.mark.parametrize("num_senders,num_receivers", _NESTED)
def test_default_map_nested_transfers_every_byte_once(
    monkeypatch, num_senders, num_receivers, sections
):
    # Baseline of the simulation itself: the default mappers on nested shards.
    monkeypatch.delenv(INTERVAL_MAP_ENV, raising=False)
    senders, receivers, payload = _simulate_transfer(num_senders, num_receivers, sections, "helix")
    _assert_receivers_complete(senders, receivers, payload)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["tp", "helix", "helix_tp2"])
@_SECTIONS
@pytest.mark.parametrize("num_senders,num_receivers", _NESTED)
def test_interval_map_nested_frags_identical_to_default(
    monkeypatch, num_senders, num_receivers, sections, layout
):
    if layout == "helix_tp2" and num_receivers % 2:
        pytest.skip("tp2 x cp grid needs an even shard count")
    senders = [_Rank(num_senders, s, sections, False) for s in range(num_senders)]
    receivers = [_Rank(num_receivers, r, sections, False) for r in range(num_receivers)]
    for sender, sender_ri in zip(senders, _tp_ranks(num_senders)):
        for receiver, receiver_ri in zip(receivers, _receiver_ranks(num_receivers, layout)):
            monkeypatch.delenv(INTERVAL_MAP_ENV, raising=False)
            default = _collect(sender, sender_ri, receiver, receiver_ri)
            monkeypatch.setenv(INTERVAL_MAP_ENV, "1")
            interval = _collect(sender, sender_ri, receiver, receiver_ri)
            assert [list(map(int, x)) for x in interval] == [list(map(int, x)) for x in default]


@pytest.mark.cpu_only
@pytest.mark.parametrize("value", [None, "0"], ids=["unset", "zero"])
def test_default_map_unchanged_rejects_non_nested_shards(monkeypatch, value):
    # The gate is opt-in: without it, non-nested shard counts keep the default
    # mappers, which require one shard count to divide the other.
    if value is None:
        monkeypatch.delenv(INTERVAL_MAP_ENV, raising=False)
    else:
        monkeypatch.setenv(INTERVAL_MAP_ENV, value)
    sender = _Rank(12, 0, _EQUAL_SECTIONS, False)
    receiver = _Rank(16, 0, _EQUAL_SECTIONS, False)
    with pytest.raises(AssertionError, match="TP sizes must be divisible"):
        _collect(sender, _tp_ranks(12)[0], receiver, _helix_ranks(16)[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_senders,num_receivers", [(12, 16), (16, 12), (8, 16)])
def test_interval_map_partial_layer_overlap(monkeypatch, num_senders, num_receivers):
    # Pipeline stages may hold different recurrent layers: only the shared ones move.
    monkeypatch.setenv(INTERVAL_MAP_ENV, "1")
    senders, receivers, payload = _simulate_transfer(
        num_senders,
        num_receivers,
        _UNEQUAL_SECTIONS,
        "helix",
        sender_layers=(3, 5, 8),
        receiver_layers=(5, 8, 9),
    )
    _assert_receivers_complete(senders, receivers, payload)


@pytest.mark.cpu_only
@pytest.mark.parametrize("value", [None, "1"], ids=["default", "interval"])
@pytest.mark.parametrize("num_receivers", [12, 16])
def test_attention_dp_sender_transfers_every_byte_once(monkeypatch, value, num_receivers):
    # An attention-DP context rank keeps the whole (unsharded) state of its own requests.
    if value is None:
        monkeypatch.delenv(INTERVAL_MAP_ENV, raising=False)
    else:
        monkeypatch.setenv(INTERVAL_MAP_ENV, value)
    adp_rank = SimpleNamespace(
        tp_size=4,
        tp_rank=2,
        cp_size=1,
        cp_rank=0,
        attention=SimpleNamespace(enable_attention_dp=True),
    )
    senders, receivers, payload = _simulate_transfer(
        1, num_receivers, _EQUAL_SECTIONS, "helix", sender_ris=[adp_rank]
    )
    _assert_receivers_complete(senders, receivers, payload)


@pytest.mark.cpu_only
def test_interval_plan_matches_brute_force():
    for self_shards, peer_shards in _NON_NESTED + _NESTED:
        self_bytes = 48 // self_shards * 5
        peer_bytes = 48 // peer_shards * 5
        for s in range(self_shards):
            for r in range(peer_shards):
                mine = set(range(s * self_bytes, (s + 1) * self_bytes))
                peer = set(range(r * peer_bytes, (r + 1) * peer_bytes))
                both = sorted(mine & peer)
                plan = _interval_plan(self_bytes, self_shards, s, peer_bytes, peer_shards, r)
                if not both:
                    assert plan is None
                else:
                    assert plan == (
                        both[0] - s * self_bytes,
                        both[0] - r * peer_bytes,
                        len(both),
                    )


@pytest.mark.cpu_only
def test_interval_plan_rejects_mismatched_global_size():
    with pytest.raises(ValueError, match="global"):
        _interval_plan(8, 12, 0, 8, 16, 0)
