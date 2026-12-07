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
"""Unit tests for opt-in 4-slot PeerOffload V2 (contract, planner, reserve, emulated GPU)."""

from __future__ import annotations

import time

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    _PEER_OFFLOAD_FIELDS,
    CSA2TrtllmMetadata,
    plan_peer_offload,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import peer_offload_v2 as po
from tensorrt_llm.mapping import Mapping


def _blk(flag: int, pieces: list[tuple[int, int, int, int]]) -> list[int]:
    b = [0] * _PEER_OFFLOAD_FIELDS
    b[0], b[1] = flag, len(pieces)
    for i, p in enumerate(pieces):
        b[2 + 4 * i : 6 + 4 * i] = list(p)
    return b


@pytest.mark.cpu_only
def test_opt_in_default_off_and_reserved_bytes(monkeypatch):
    monkeypatch.delenv(po.PEER_OFFLOAD_V2_ENV, raising=False)
    m = Mapping(world_size=2, tp_size=2, rank=0, enable_attention_dp=True)
    assert not po.peer_offload_v2_enabled() and po.peer_offload_v2_min_gap_us() == 0
    assert po.peer_offload_v2_reserved_bytes(m) == 0
    meta = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    meta.decoder_replay_plan, meta.padded_num_tokens = None, 128
    assert meta.get_adp_token_counts() == [128, 128, 0]

    monkeypatch.setenv(po.PEER_OFFLOAD_V2_ENV, "1")
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_PAY_MB_ENV, "16")
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_RES_MB_ENV, "8")
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, "0")
    assert po.peer_offload_v2_enabled() and po.peer_offload_v2_timeout_ms() >= 1
    assert po.peer_offload_v2_reserved_bytes(m) == 4 * ((16 + 8) << 20) + 512
    assert po.peer_offload_v2_reserved_bytes(Mapping(world_size=2, tp_size=2, rank=0)) == 0
    po.close_peer_offload_v2_channels()


@pytest.mark.cpu_only
def test_plan_peer_offload_balance_and_health_agreement():
    heavy = _blk(2, [(0, 8192, 65536, 65536), (1, 8192, 131072, 131072)])
    light = _blk(2, [(0, 64, 0, 128)])
    assert plan_peer_offload([heavy, heavy], 500, 2, 132) is None
    plan = plan_peer_offload([heavy, light], 500, 2, 132)
    assert plan is not None and (plan.sender, plan.receiver) == (0, 1) and plan.use_v2
    fb = plan_peer_offload([heavy, _blk(1, [(0, 64, 0, 128)])], 500, 2, 132)
    assert fb is not None and not fb.use_v2
    assert plan_peer_offload([_blk(0, []), light], 500, 2, 132) is None


def _pair(dev: torch.device, slot: int, name: str, ms: int):
    n = po.PeerOffloadV2Channel.buffer_bytes(slot)
    bufs = [torch.zeros(n, dtype=torch.uint8, device=dev) for _ in range(2)]
    return bufs, [
        po.PeerOffloadV2Channel(
            bufs[r].data_ptr(), bufs[1 - r].data_ptr(), r, slot, name, device=dev, timeout_ms=ms
        )
        for r in range(2)
    ]


@pytest.mark.skipif(
    not (torch.cuda.is_available() and IS_CUTLASS_DSL_AVAILABLE), reason="needs CUDA + CuTe DSL"
)
def test_emulated_4slot_roundtrip_multipart_and_wraparound():
    dev = torch.device("cuda", 0)
    _pb, ch_pay = _pair(dev, 1 << 20, "pay", 2000)
    _rb, ch_res = _pair(dev, 1 << 18, "res", 2000)
    heads, rows, keys, topk, split, koff = 32, 16, 64, 32, 4, 12
    segs = CSA2Indexer._offload_segments(rows, keys, heads)
    pb = -(-(segs[-1][0] + segs[-1][1]) // 256) * 256
    for batch in range(4):
        sr, rr, items = batch & 1, 1 - (batch & 1), []
        for s in range(4):
            q_sl = (
                torch.randint(-128, 127, (rows, heads, 64), dtype=torch.int8, device=dev),
                torch.randint(-1000, 1000, (rows, heads), dtype=torch.int32, device=dev),
                torch.randn((rows, heads), dtype=torch.float32, device=dev),
            )
            k_sl = (
                torch.randint(-128, 127, (keys, 64), dtype=torch.int8, device=dev),
                torch.randint(-1000, 1000, (keys,), dtype=torch.int32, device=dev),
                torch.randint(0, 2, (keys,), dtype=torch.bool, device=dev),
            )
            bnd = torch.arange(5 * (rows + split), dtype=torch.int32, device=dev).view(5, -1) + s
            sel = torch.randint(0, 10000, (2 * rows, topk), dtype=torch.int32, device=dev)
            ch_pay[sr].pack_push_part(segs, 0, 1, q_sl, k_sl, bnd, split, rows, koff)
            ch_pay[sr].pack_push_part(segs, pb, 2, q_sl, k_sl, bnd, split, rows, koff)
            items.append((q_sl, k_sl, bnd, sel))
        for q_sl, k_sl, bnd, sel in items:
            got_p = ch_pay[rr].wait_payload(2 * pb, dev).clone()
            ch_res[rr].push_results_and_ack(sel, ack_channel=ch_pay[rr])
            got_s = ch_res[sr].wait_results(2 * rows, topk, dev).clone()
            ch_res[sr].ack_results()
            torch.cuda.synchronize()
            assert torch.equal(got_s, sel)
            eb = bnd[:, split:].clone()
            eb[:2] -= koff
            for pi in range(2):
                c = got_p[pi * pb : (pi + 1) * pb]
                for (o, sl), ref in zip(segs, (*q_sl, eb, *k_sl)):
                    assert torch.equal(c[o : o + sl], ref.contiguous().view(torch.uint8).view(-1))
        ch_pay[sr].check_fault(sync=True)
        ch_res[rr].check_fault(sync=True)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and IS_CUTLASS_DSL_AVAILABLE), reason="needs CUDA + CuTe DSL"
)
def test_emulated_bounded_wait_timeout_and_backpressure():
    dev = torch.device("cuda", 0)
    _b0, chs = _pair(dev, 4096, "tw", 25)
    t0 = time.monotonic()
    chs[0].wait_payload(256, dev)
    with pytest.raises(po.PeerOffloadTimeoutError):
        chs[0].check_fault(sync=True)
    assert time.monotonic() - t0 < 5.0 and chs[0].faulted and int(chs[0].recv_state[0].item()) == 0
    with pytest.raises(po.PeerOffloadTimeoutError):
        chs[0].wait_payload(256, dev)
    chs[0].close()

    _b1, pchs = _pair(dev, 4096, "ta", 25)
    data = torch.ones((4, 8), dtype=torch.int32, device=dev)
    for _ in range(4):
        pchs[0].push_results_and_ack(data)
    pchs[0].check_fault(sync=True)
    pchs[0].push_results_and_ack(data)
    with pytest.raises(po.PeerOffloadTimeoutError):
        pchs[0].check_fault(sync=True)
    assert pchs[0].faulted and int(pchs[0].send_state[0].item()) == 4
    pchs[0].close()
