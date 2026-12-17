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
"""A DKV context rank's transfer layout, the pages it sends, and its pairings.

A page goes to the attention-DP rank holding the request or its Helix owner.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base.region import MemRegionGroup, SpecRegion
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap, PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    MambaLayerGroup,
    MapperKind,
    PoolView,
)

pytestmark = pytest.mark.cpu_only


def _rank_info(*, tp=1, rank=0, cp=1, cp_rank=0, dkv=False, adp=False):
    return RankInfo(
        instance_name="ctx" if dkv else "gen",
        instance_rank=rank * cp + cp_rank,
        tp_size=tp,
        tp_rank=rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        cp_size=cp,
        cp_rank=cp_rank,
        dp_size=tp if adp else 1,
        attention=AttentionInfo(1, 64, 576, 1, adp, True),
        dkv_size=tp if dkv else 1,
    )


@pytest.mark.parametrize(
    "peer",
    [
        pytest.param(_rank_info(tp=2), id="plain-tp"),
        pytest.param(_rank_info(cp=3), id="incompatible-widths"),
        pytest.param(_rank_info(tp=2, cp=2), id="tp-inside-helix"),
    ],
)
def test_registration_rejects_incompatible_dkv_peers(peer):
    ctx = _rank_info(tp=2, dkv=True)
    for local, remote in ((ctx, peer), (peer, ctx)):
        registrar = PeerRegistrar(local, SimpleNamespace(page_table=None))
        with pytest.raises(ValueError, match="attention DP or Helix"):
            registrar.register(remote.instance_name, remote.instance_rank, remote)


def test_dkv_requires_matching_physical_page_sizes():
    sender = PeerRegistrar(_rank_info(tp=2, dkv=True), SimpleNamespace(page_table=None))
    peer = _rank_info(tp=2, cp=2, adp=True)
    peer.head_tp = (2, 0)
    peer.attention.tokens_per_block = 32
    with pytest.raises(ValueError, match="matching page size"):
        sender.register(peer.instance_name, peer.instance_rank, peer)


@pytest.mark.parametrize("size, helix_size", [(2, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("kind", [MapperKind.INDEXED, MapperKind.SECTIONED])
def test_kda_transfers_each_head_once_per_section(size, helix_size, kind):
    """Each convolution section follows the same contiguous head ranges as the recurrent state."""
    heads, head_bytes = 8, 16
    sections = 1 if kind == MapperKind.INDEXED else 3

    def view(ranks):
        section = heads // ranks * head_bytes
        return PoolView(
            pool_idx=0,
            buffer_entries=np.zeros(0, dtype=BUFFER_ENTRY_DTYPE),
            pool_role=frozenset({"ssm" if kind == MapperKind.INDEXED else "conv"}),
            mapper_kind=kind,
            bytes_per_layer=sections * section,
            section_bytes=[section] * sections if kind == MapperKind.SECTIONED else None,
            bytes_per_head=head_bytes if kind == MapperKind.INDEXED else None,
        )

    def region():
        return SpecRegion(
            memory=MemRegionGroup(ptrs=np.zeros(1, dtype=np.int64), bytes_per_region=0)
        )

    src_view, dst_view = view(size), view(helix_size)
    src_section, dst_section = heads // size * head_bytes, heads // helix_size * head_bytes
    received = []
    for rank in range(size):
        ri = _rank_info(tp=size, rank=rank, dkv=True)
        state = MambaLayerGroup(pool_group_idx=0, pool_views=[src_view])
        registrar = PeerRegistrar(
            ri, SimpleNamespace(page_table=SimpleNamespace(layer_groups=[state]))
        )
        for cp_rank in range(helix_size):
            helix = _rank_info(cp=helix_size, cp_rank=cp_rank)
            if not MambaPolicy.is_paired(ri, helix):
                continue
            # A paired rank sends recurrent state even when it owns no target page for this peer.
            assert registrar.should_send_pool(PeerOverlap(), helix, 0, 0)
            mapper = MambaPolicy(ri).build_mapper(
                peer_ri=helix,
                mapper_kind=kind,
                self_layer_offsets=[0],
                peer_layer_offsets=[0],
                self_bytes_per_layer=src_view.bytes_per_layer,
                peer_bytes_per_layer=dst_view.bytes_per_layer,
                self_pv=src_view,
                peer_pv=dst_view,
            )
            pairs = mapper.map(region(), region())
            for pair in pairs if isinstance(pairs, list) else [pairs]:
                source, target = pair.src.memory, pair.dst.memory
                assert isinstance(source, MemRegionGroup)
                assert isinstance(target, MemRegionGroup)
                (src,), (dst,) = source.ptrs, target.ptrs
                length = source.bytes_per_region
                assert length == target.bytes_per_region
                assert length > 0 and length % head_bytes == 0
                for offset in range(0, length, head_bytes):
                    src_sec, src_off = divmod(src + offset, src_section)
                    dst_sec, dst_off = divmod(dst + offset, dst_section)
                    assert src_sec == dst_sec
                    assert rank * src_section + src_off == cp_rank * dst_section + dst_off
                    received.append((dst_sec, cp_rank * dst_section + dst_off))
    assert sorted(received) == [
        (section, head * head_bytes) for section in range(sections) for head in range(heads)
    ]
