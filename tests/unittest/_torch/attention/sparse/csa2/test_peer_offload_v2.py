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
"""Unit tests for auto-enabled CSA2 4-slot PeerOffload V2 (scenario gate, planner, emulated GPU)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import (
    enter_decoder_replay,
    enter_remote_tail_decoder,
)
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
def test_auto_enable_scenario_gating_kill_switch_and_reserved_bytes(monkeypatch):
    monkeypatch.delenv(po.PEER_OFFLOAD_V2_ENV, raising=False)
    monkeypatch.delenv(po.PEER_OFFLOAD_V2_MIN_GAP_ENV, raising=False)
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_PAY_MB_ENV, "16")
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_RES_MB_ENV, "8")
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, "0")
    m = Mapping(world_size=2, tp_size=2, rank=0, enable_attention_dp=True)
    csa2_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    csa2_dec = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: object())
    other_sparse = SimpleNamespace(algorithm="dsa", get_kv_cache_offload_config=lambda: None)

    # Auto-enabled by default on eligible SM100+ TP=2 ADP CSA2 context workers (max_num_tokens>=4096).
    assert po.peer_offload_v2_enabled() and po.peer_offload_v2_min_gap_us() == 500
    assert po.peer_offload_v2_timeout_ms() >= 1
    assert po.peer_offload_v2_scenario_eligible(
        m, sparse_attention_config=csa2_ctx, max_num_tokens=4096
    )
    # 2 MiB IPC-aligned: (64 MiB + 256 B -> 66 MiB) + (32 MiB + 256 B -> 34 MiB) = 100 MiB.
    assert (
        po.peer_offload_v2_reserved_bytes(m, sparse_attention_config=csa2_ctx, max_num_tokens=4096)
        == (66 + 34) << 20
    )

    # Scenario exclusions: decode-only, non-CSA2, small max_num_tokens, non-TP2, non-ADP, PP>1, CP>1.
    assert (
        po.peer_offload_v2_reserved_bytes(m, sparse_attention_config=csa2_dec, max_num_tokens=8192)
        == 0
    )
    assert (
        po.peer_offload_v2_reserved_bytes(
            m, sparse_attention_config=other_sparse, max_num_tokens=8192
        )
        == 0
    )
    assert (
        po.peer_offload_v2_reserved_bytes(m, sparse_attention_config=csa2_ctx, max_num_tokens=2048)
        == 0
    )
    tp4 = Mapping(world_size=4, tp_size=4, rank=0, enable_attention_dp=True)
    pp2 = Mapping(world_size=4, tp_size=2, pp_size=2, rank=0, enable_attention_dp=True)
    cp2 = Mapping(world_size=4, tp_size=2, cp_size=2, rank=0, enable_attention_dp=True)
    assert po.peer_offload_v2_reserved_bytes(tp4, max_num_tokens=8192) == 0
    assert po.peer_offload_v2_reserved_bytes(pp2, max_num_tokens=8192) == 0
    assert po.peer_offload_v2_reserved_bytes(cp2, max_num_tokens=8192) == 0
    assert (
        po.peer_offload_v2_reserved_bytes(
            Mapping(world_size=2, tp_size=2, rank=0), max_num_tokens=8192
        )
        == 0
    )

    # Unallocated channels keep get_adp_token_counts at its exact 3-int contract (zero overhead/breakage).
    po.close_peer_offload_v2_channels()
    assert not po.peer_offload_v2_is_allocated(m)
    meta = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    meta.decoder_replay_plan, meta.padded_num_tokens, meta.mapping = None, 128, m
    assert meta.get_adp_token_counts() == [128, 128, 0]

    # Once allocated, is_allocated stays True across sticky faults so ADP collective widths match.
    pay, res = po.peer_offload_v2_slot_bytes()
    stub_pay = SimpleNamespace(_closed=False, faulted=True)
    stub_res = SimpleNamespace(_closed=False, faulted=False)
    po._CHAN_CACHE[po._ckey(m, "pay", pay)] = stub_pay  # type: ignore[assignment]
    po._CHAN_CACHE[po._ckey(m, "res", res)] = stub_res  # type: ignore[assignment]
    assert po.peer_offload_v2_is_allocated(m)
    assert not po.peer_offload_v2_is_ready(m) and not po.peer_offload_v2_available(m)
    po._CHAN_CACHE.clear()

    # Failed prealloc caches None and must stop reserving memory.
    po._CHAN_CACHE[po._ckey(m, "pay", pay)] = None
    po._CHAN_CACHE[po._ckey(m, "res", res)] = None
    assert not po.peer_offload_v2_is_allocated(m)
    assert not po.peer_offload_v2_available(m) and po.peer_offload_v2_reserved_bytes(m) == 0
    po.close_peer_offload_v2_channels()

    # Explicit kill-switch (=0) or MIN_GAP_US=0 disables offload and reservation completely.
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_ENV, "0")
    assert not po.peer_offload_v2_enabled() and po.peer_offload_v2_min_gap_us() == 0
    assert (
        po.peer_offload_v2_reserved_bytes(m, sparse_attention_config=csa2_ctx, max_num_tokens=8192)
        == 0
    )
    monkeypatch.delenv(po.PEER_OFFLOAD_V2_ENV, raising=False)
    monkeypatch.setenv(po.PEER_OFFLOAD_V2_MIN_GAP_ENV, "0")
    assert not po.peer_offload_v2_enabled() and po.peer_offload_v2_reserved_bytes(m) == 0


@pytest.mark.cpu_only
def test_plan_peer_offload_and_decoder_replay_clear():
    heavy = _blk(2, [(0, 8192, 65536, 65536), (1, 8192, 131072, 131072)])
    light = _blk(2, [(0, 64, 0, 128)])
    assert plan_peer_offload([heavy, heavy], 500, 2, 132) is None
    plan = plan_peer_offload([heavy, light], 500, 2, 132)
    assert plan is not None and (plan.sender, plan.receiver) == (0, 1) and plan.use_v2
    fb = plan_peer_offload([heavy, _blk(1, [(0, 64, 0, 128)])], 500, 2, 132)
    assert fb is not None and not fb.use_v2
    assert plan_peer_offload([_blk(0, []), light], 500, 2, 132) is None

    # enter_decoder_replay and enter_remote_tail_decoder must clear stale offload plans.
    meta = SimpleNamespace(
        csa2_indexer_offload=plan, _csa2_offload_pieces=[(0, 64, 0, 128)], all_rank_num_tokens=None
    )
    replay_plan = SimpleNamespace(replay_all_rank_num_tokens=[64, 64], updates_local_metadata=False)
    enter_decoder_replay(meta, replay_plan)  # type: ignore[arg-type]
    assert meta.csa2_indexer_offload is None and meta._csa2_offload_pieces is None

    rt_meta = SimpleNamespace(
        csa2_indexer_offload=plan,
        _csa2_offload_pieces=[(0, 64, 0, 128)],
        num_contexts=0,
        num_generations=1,
        _copy_csa2_tensor=lambda _name, t: t,
        _get_csa2_buffer=lambda _name, shape, dtype: torch.zeros(shape, dtype=dtype),
        csa2_replay_start_positions=torch.zeros(1, dtype=torch.int64),
    )
    enter_remote_tail_decoder(rt_meta, [])  # type: ignore[arg-type]
    assert rt_meta.csa2_indexer_offload is None and rt_meta._csa2_offload_pieces is None

    # Empty dummy receiver (0 pieces, flag=2) must still produce a valid offload plan.
    dummy_plan = plan_peer_offload([heavy, _blk(2, [])], 500, 2, 132)
    assert dummy_plan is not None and (dummy_plan.sender, dummy_plan.receiver) == (0, 1)
    assert dummy_plan.use_v2


@pytest.mark.skipif(
    not (torch.cuda.is_available() and IS_CUTLASS_DSL_AVAILABLE), reason="needs CUDA + CuTe DSL"
)
def test_short_seq_receiver_does_not_skip_peer_offload():
    # Regression guard for DEP2 asymmetric dummy/short receiver deadlock:
    # dummy context (num_contexts=1, short_bound=0), dummy generation (num_contexts=0,
    # short_bound=0), and short real context (short_bound<=topk) receivers must ALL execute
    # _run_groups_with_peer_offload(groups=()) AND retain the short-seq fast path (never calling
    # prepare_indexer / _paged_decode on 0-key dummy generation requests).
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode

    dev = torch.device("cuda", 0)
    heavy = _blk(2, [(0, 8192, 65536, 65536), (1, 8192, 131072, 131072)])
    plan = plan_peer_offload([heavy, _blk(2, [])], 500, 2, 132)
    assert plan is not None and plan.receiver == 1

    for case, num_ctx, count, vis_len, expected_sel in (
        ("dummy_ctx", 1, 1, 0, -1),
        ("dummy_gen", 0, 1, 0, -1),
        ("short_ctx", 1, 8, 4, 0),
    ):
        called = {"offload": False, "groups": None}
        idx = CSA2Indexer.__new__(CSA2Indexer)
        idx.layer_idx, idx.index_topk = 2, 512
        idx.top_k = SimpleNamespace(needs_gvr_prior=False)
        idx.options = SimpleNamespace(skip_indexer_for_short_seqs=True)
        idx.layout = SimpleNamespace(
            layer=lambda _: SimpleNamespace(
                mode=CSA2Mode.FULL,
                kv_source=2,
                candidate_source=None,
                consumes_candidates=False,
                compress_ratio=2,
            ),
            compress_ratios={2: 2},
        )
        idx._join_index_ready = lambda: None
        idx._native_decode = lambda _m, _c: (0 if num_ctx == 0 else _c, num_ctx == 0)

        def _rec_offload(_m, _kv, groups, *_a, _c=called, **_kw):
            _c["offload"] = True
            _c["groups"] = groups

        idx._run_groups_with_peer_offload = _rec_offload

        def _fail_prepare_indexer(*_a, **_kw):
            raise AssertionError(f"prepare_indexer must not run on {case} short/dummy receiver")

        meta = SimpleNamespace(
            is_cuda_graph=False,
            csa2_indices={},
            csa2_visible_lengths={2: torch.full((count,), vis_len, dtype=torch.int32, device=dev)},
            csa2_global_max_positions={2: 131072},
            csa2_request_start_positions=[0],
            csa2_request_query_ranges=[(0, count)],
            csa2_num_context_requests=num_ctx,
            csa2_indexer_offload=plan,
            csa2_indexer_groups={2: []},
            csa2_indexer_decode_planned=False,
            mapping=Mapping(world_size=2, tp_size=2, rank=1, enable_attention_dp=True),
            prepare_indexer=_fail_prepare_indexer,
            global_slot_tile=lambda _l, _s, _c, pos: pos.clone(),
        )
        out = idx.sparse_attn_indexer(
            meta,
            torch.zeros((count, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((count, 32, 64), dtype=torch.int8, device=dev),
            None,
            None,
            torch.zeros((count, 32), dtype=torch.float32, device=dev),
            torch.zeros((count, 32), dtype=torch.int32, device=dev),
        )
        assert called["offload"] is True and called["groups"] == (), case
        if vis_len == 0:
            assert torch.all(out == expected_sel), case
        else:
            ref = torch.arange(vis_len, dtype=torch.int32, device=dev).expand(count, -1)
            assert torch.equal(out[:, :vis_len], ref) and torch.all(out[:, vis_len:] == -1), case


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
def test_emulated_4slot_roundtrip_multipart_unaligned_and_ring_wrap():
    dev = torch.device("cuda", 0)
    _pb, ch_pay = _pair(dev, 1 << 20, "pay", 2000)
    _rb, ch_res = _pair(dev, 1 << 18, "res", 2000)
    # Odd keys=37 + unaligned key_offset=3 exercises 32B v8, 16B v4, 4B b32, and 1B tail paths.
    heads, rows, keys, topk, split, koff = 32, 13, 37, 29, 3, 3
    segs = CSA2Indexer._offload_segments(rows, keys, heads)
    pb = -(-(segs[-1][0] + segs[-1][1]) // 256) * 256
    # 3-part push (flags=1, 0, 2) across 4-slot pipelined batches + bidirectional flips.
    for batch in range(4):
        sr, rr, items = batch & 1, 1 - (batch & 1), []
        for s in range(4):
            q_sl = (
                torch.randint(-128, 127, (rows, heads, 64), dtype=torch.int8, device=dev),
                torch.randint(-1000, 1000, (rows, heads), dtype=torch.int32, device=dev),
                torch.randn((rows, heads), dtype=torch.float32, device=dev),
            )
            k_full = torch.randint(-128, 127, (keys + koff, 64), dtype=torch.int8, device=dev)
            ks_full = torch.randint(-1000, 1000, (keys + koff,), dtype=torch.int32, device=dev)
            kv_full = torch.randint(0, 2, (keys + koff,), dtype=torch.bool, device=dev)
            k_sl = (k_full[koff:], ks_full[koff:], kv_full[koff:])
            bnd = torch.arange(5 * (rows + split), dtype=torch.int32, device=dev).view(5, -1) + s
            sel = torch.randint(0, 10000, (3 * rows, topk), dtype=torch.int32, device=dev)
            ch_pay[sr].pack_push_part(segs, 0, 1, q_sl, k_sl, bnd, split, rows, koff)
            ch_pay[sr].pack_push_part(segs, pb, 0, q_sl, k_sl, bnd, split, rows, koff)
            ch_pay[sr].pack_push_part(segs, 2 * pb, 2, q_sl, k_sl, bnd, split, rows, koff)
            items.append((q_sl, k_sl, bnd, sel))
        for q_sl, k_sl, bnd, sel in items:
            got_p = ch_pay[rr].wait_payload(3 * pb, dev).clone()
            ch_res[rr].push_results_and_ack(sel, ack_channel=ch_pay[rr])
            got_s = ch_res[sr].wait_results(3 * rows, topk, dev).clone()
            ch_res[sr].ack_results()
            torch.cuda.synchronize()
            assert torch.equal(got_s, sel)
            eb = bnd[:, split:].clone()
            eb[:2] -= koff
            for pi in range(3):
                c = got_p[pi * pb : (pi + 1) * pb]
                for (o, sl), ref in zip(segs, (*q_sl, eb, *k_sl)):
                    assert torch.equal(c[o : o + sl], ref.contiguous().view(torch.uint8).view(-1))
        ch_pay[sr].check_fault(sync=True)
        ch_res[rr].check_fault(sync=True)

    # Exercise > _DESC_RING (512) pushes to verify half-ring event fencing without descriptor clobber.
    _b2, rch = _pair(dev, 4096, "ring_wrap", 2000)
    small = torch.arange(16, dtype=torch.int32, device=dev).view(4, 4)
    for step in range(530):
        val = small + step
        rch[0].push_results_and_ack(val)
        got = rch[1].wait_results(4, 4, dev).clone()
        rch[1].ack_results()
        if step in (0, 255, 256, 511, 512, 529):
            torch.cuda.synchronize()
            assert torch.equal(got, val)
    rch[0].check_fault(sync=True)
    rch[1].check_fault(sync=True)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and IS_CUTLASS_DSL_AVAILABLE), reason="needs CUDA + CuTe DSL"
)
def test_emulated_bounded_wait_backpressure_and_receiver_fault_suppression():
    dev = torch.device("cuda", 0)
    # 1. Consumer missing-producer bounded wait timeout.
    _b0, chs = _pair(dev, 4096, "tw", 25)
    t0 = time.monotonic()
    chs[0].wait_payload(256, dev)
    with pytest.raises(po.PeerOffloadTimeoutError):
        chs[0].check_fault(sync=True)
    assert time.monotonic() - t0 < 5.0 and chs[0].faulted and int(chs[0].recv_state[0].item()) == 0
    with pytest.raises(po.PeerOffloadTimeoutError):
        chs[0].wait_payload(256, dev)
    chs[0].close()

    # 2. Producer 1-CTA CL1 ack backpressure bounded timeout on 5th un-acked push.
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

    # 3. Faulted pay ack_channel must suppress publishing corrupted results to sender.
    _bp, pay_chs = _pair(dev, 4096, "pf", 25)
    res_bufs, res_chs = _pair(dev, 4096, "rf", 25)
    pay_chs[1].recv_state[1] = 1
    res_chs[1].push_results_and_ack(data, ack_channel=pay_chs[1])
    with pytest.raises(po.PeerOffloadTimeoutError):
        res_chs[1].check_fault(sync=True)
    ready_slot1 = int(res_bufs[0][4 * 4096 + 4 : 4 * 4096 + 8].view(torch.int32).item())
    assert ready_slot1 == 0 and int(res_chs[1].send_state[0].item()) == 0
    pay_chs[1].close()
    res_chs[1].close()
