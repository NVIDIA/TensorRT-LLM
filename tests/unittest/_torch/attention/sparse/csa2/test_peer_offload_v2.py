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
"""Unit tests for CSA2 4-slot PeerOffload V2 (CPU + 1-GPU emulated)."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import tensorrt_llm._torch.distributed.peer_offload_v2 as po_mod
from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import (
    enter_decoder_replay,
    enter_remote_tail_decoder,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    _PEER_OFFLOAD_FIELDS,
    CSA2IndexerGroup,
    CSA2OffloadPart,
    CSA2PeerOffload,
    CSA2TrtllmMetadata,
    plan_peer_offload,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode
from tensorrt_llm._torch.distributed.peer_offload_v2 import (
    FLAG_FIRST_PART,
    FLAG_LAST_PART,
    FLAG_SINGLE_PART,
    PEER_OFFLOAD_V2_ENV,
    PEER_OFFLOAD_V2_MIN_GAP_ENV,
    PEER_OFFLOAD_V2_PAY_MB_ENV,
    PEER_OFFLOAD_V2_RES_MB_ENV,
    PeerOffloadTimeoutError,
    PeerOffloadV2Channel,
    PeerOffloadV2Session,
    csa2_layout_has_peer_offload_layers,
    peer_offload_v2_enabled,
    peer_offload_v2_reserved_bytes,
    peer_offload_v2_scenario_eligible,
)


def _blk(flag: int, pcs: list[tuple[int, int, int, int]]) -> list[int]:
    out = [0] * _PEER_OFFLOAD_FIELDS
    out[0], out[1] = flag, len(pcs)
    for i, piece in enumerate(pcs):
        out[2 + 4 * i : 6 + 4 * i] = list(piece)
    return out


def _fake_layout(*, has_ratio2_full: bool = True):
    layer = SimpleNamespace(
        mode=CSA2Mode.FULL if has_ratio2_full else CSA2Mode.SWA,
        candidate_source=None,
        kv_source=0,
    )
    return SimpleNamespace(
        candidate_source_layer_id=None,
        index_source_layer_ids=(0,),
        compress_ratios={0: 2},
        layer=lambda _i: layer,
    )


def _emulated_pair(slot_bytes: int, name: str, *, timeout_ms: int = 2000):
    dev = torch.device("cuda", torch.cuda.current_device())
    nb = PeerOffloadV2Channel.buffer_bytes(slot_bytes)
    b0 = torch.zeros(nb, dtype=torch.uint8, device=dev)
    b1 = torch.zeros(nb, dtype=torch.uint8, device=dev)
    c0 = PeerOffloadV2Channel(
        b0.data_ptr(), b1.data_ptr(), 0, slot_bytes, name, device=dev, timeout_ms=timeout_ms
    )
    c1 = PeerOffloadV2Channel(
        b1.data_ptr(), b0.data_ptr(), 1, slot_bytes, name, device=dev, timeout_ms=timeout_ms
    )
    return b0, b1, c0, c1


@pytest.mark.cpu_only
def test_auto_enable_scenario_gating_and_reserve(monkeypatch):
    # Control hardware capability probes so CPU-only CI passes without CUTLASS or SM100+.
    monkeypatch.setattr(po_mod, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(po_mod, "_sm_supported", lambda _dev=None: True)
    for env in (
        PEER_OFFLOAD_V2_ENV,
        PEER_OFFLOAD_V2_MIN_GAP_ENV,
        PEER_OFFLOAD_V2_PAY_MB_ENV,
        PEER_OFFLOAD_V2_RES_MB_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    m_ok = SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=1, tp_rank=0)
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    cfg_dec = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: object())
    cfg_other = SimpleNamespace(algorithm="dsa", get_kv_cache_offload_config=lambda: None)
    layout_ok = _fake_layout(has_ratio2_full=True)
    layout_swa = _fake_layout(has_ratio2_full=False)

    assert peer_offload_v2_enabled()
    assert peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_swa
    )
    assert not csa2_layout_has_peer_offload_layers(layout_swa)
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_dec, max_num_tokens=8192, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_other, max_num_tokens=8192, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=2048, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=4, enable_attention_dp=True, pp_size=1, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=False, pp_size=1, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=2, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=2),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    # 2 MiB IPC-aligned: ceil(4*160 MiB + 256 B, 2 MiB)=642 MiB + ceil(4*64 MiB + 256 B, 2 MiB)=258 MiB.
    assert peer_offload_v2_reserved_bytes(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
    ) == (900 << 20)
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_dec, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_swa
        )
        == 0
    )
    monkeypatch.setenv(PEER_OFFLOAD_V2_ENV, "0")
    assert not peer_offload_v2_enabled()
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )
    monkeypatch.delenv(PEER_OFFLOAD_V2_ENV)
    monkeypatch.setenv(PEER_OFFLOAD_V2_MIN_GAP_ENV, "0")
    assert not peer_offload_v2_enabled()
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )


@pytest.mark.cpu_only
def test_planner_split_width_slot_fit_and_replay_clear():
    heavy = _blk(2, [(0, 4096, 131072, 65536)])
    light = _blk(2, [(0, 64, 0, 128)])
    empty_dummy = _blk(2, [])

    p_v2 = plan_peer_offload(
        [heavy, light],
        500,
        2,
        132,
        heads=16,
        topk=512,
        pay_slot_bytes=160 << 20,
        res_slot_bytes=64 << 20,
    )
    assert p_v2 is not None and p_v2.use_v2 and p_v2.sender == 0 and p_v2.receiver == 1
    assert p_v2.signature != 0

    # Faulted / non-V2 rank unanimously falls back to local scoring (no unbudgeted NCCL).
    assert plan_peer_offload([heavy, _blk(0, [])], 500, 2, 132) is None
    assert plan_peer_offload([heavy, _blk(1, [(0, 64, 0, 128)])], 500, 2, 132) is None

    # Oversized payload or result slot rejects unanimously.
    assert (
        plan_peer_offload(
            [heavy, empty_dummy],
            500,
            2,
            132,
            heads=16,
            topk=512,
            pay_slot_bytes=1 << 20,
            res_slot_bytes=64 << 20,
        )
        is None
    )
    assert (
        plan_peer_offload(
            [heavy, empty_dummy],
            500,
            2,
            132,
            heads=16,
            topk=512,
            pay_slot_bytes=160 << 20,
            res_slot_bytes=1024,
        )
        is None
    )

    # Multi-request group with wide prefix (65535) followed by narrow prefix (8184) must NOT split
    # into a narrower suffix (which would switch Top-K from GVR to radix and alter cutoff ties).
    mixed_wide_then_narrow = _blk(2, [(0, 2048, 131070, 65535), (0, 2048, 16368, 8184)])
    p_mix = plan_peer_offload([mixed_wide_then_narrow, empty_dummy], 500, 2, 132)
    assert p_mix is None or all(part.width == 65535 for part in p_mix.parts)

    # Empty dummy receiver (flag=2, 0 pieces) still produces a valid V2 plan.
    p_dummy = plan_peer_offload([heavy, empty_dummy], 500, 2, 132)
    assert p_dummy is not None and p_dummy.use_v2 and p_dummy.sender == 0 and p_dummy.receiver == 1
    assert plan_peer_offload([heavy, heavy], 500, 2, 132) is None
    assert plan_peer_offload([heavy, light], 0, 2, 132) is None

    # Metadata gating: Breakable CUDA graph disables offload; unallocated session keeps 3-int ADP.
    fake_session = SimpleNamespace(
        is_allocated=True,
        is_ready=True,
        min_gap_us=500,
        num_sms=132,
        pay_slot_bytes=160 << 20,
        res_slot_bytes=64 << 20,
    )
    meta = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    meta.mapping = SimpleNamespace(tp_size=2, enable_attention_dp=True, tp_rank=0)
    meta.is_cuda_graph = False
    meta._num_tokens = 128
    meta.padded_num_tokens = 128
    meta.decoder_replay_plan = None
    meta._csa2_offload_pieces = [(0, 4096, 0, 65536)]
    meta._csa2_offload_decoded = False
    meta._peer_offload_session = None
    assert len(meta.get_adp_token_counts()) == 3
    meta._peer_offload_session = fake_session
    assert meta._peer_offload_block()[0] == 2
    with mock.patch(
        "tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.is_in_breakable_cuda_graph",
        return_value=True,
    ):
        assert meta._peer_offload_block()[0] == 0

    # Faulted session still keeps 3 + 98 collective width parity while advertising flag=0.
    fake_session.is_ready = False
    counts_faulted = meta.get_adp_token_counts()
    assert len(counts_faulted) == 3 + _PEER_OFFLOAD_FIELDS
    assert counts_faulted[3] == 0

    # Both enter_decoder_replay and enter_remote_tail_decoder clear stale offload plans.
    plan_meta = SimpleNamespace(
        csa2_indexer_offload=p_dummy,
        _csa2_offload_pieces=[(0, 128, 0, 2048)],
        all_rank_num_tokens=None,
    )
    replay_plan = SimpleNamespace(replay_all_rank_num_tokens=[64, 64], updates_local_metadata=False)
    enter_decoder_replay(plan_meta, replay_plan)  # type: ignore[arg-type]
    assert plan_meta.csa2_indexer_offload is None and plan_meta._csa2_offload_pieces is None
    tail_meta = SimpleNamespace(
        csa2_indexer_offload=p_dummy,
        _csa2_offload_pieces=[(0, 128, 0, 2048)],
        num_contexts=0,
        num_generations=1,
        _copy_csa2_tensor=lambda _name, t: t,
        _get_csa2_buffer=lambda _name, shape, dtype: torch.zeros(shape, dtype=dtype),
        csa2_replay_start_positions=torch.zeros(1, dtype=torch.int64),
    )
    enter_remote_tail_decoder(tail_meta, [])  # type: ignore[arg-type]
    assert tail_meta.csa2_indexer_offload is None and tail_meta._csa2_offload_pieces is None


def test_short_seq_receiver_does_not_skip_peer_offload():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params
    from tensorrt_llm.mapping import Mapping

    dev = torch.device("cuda")
    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
    opts = CSA2Params(layout=layout, skip_indexer_for_short_seqs=True, enable_heuristic_topk=False)
    idx = CSA2Indexer(layout, layer_idx=0, heads=32, head_dim=128, options=opts)
    plan = CSA2PeerOffload(
        sender=0,
        receiver=1,
        parts=(CSA2OffloadPart(0, 0, 64, 0, 256, 256, False, False),),
        gap_us=1200.0,
        shipped_us=600.0,
        use_v2=True,
    )
    fake_session = SimpleNamespace(is_allocated=True, is_ready=True)
    for case, num_ctx, count, start_pos, vis_len in (
        ("dummy_ctx", 1, 1, 0, 0),
        ("dummy_gen", 0, 1, 0, 0),
        ("short_ctx", 1, 4, 16, 8),
    ):
        called: dict[str, object] = {"offload": False, "groups": None}

        def _fake_offload(_m, _src, groups, _plan, *_rest, _c=called):
            _c["offload"] = True
            _c["groups"] = tuple(groups)

        def _fail_prepare_indexer(*_args, _case=case, **_kwargs):
            raise AssertionError(f"{_case}: short/dummy receiver must not invoke prepare_indexer")

        idx._run_groups_with_peer_offload = _fake_offload  # type: ignore[method-assign]
        meta = SimpleNamespace(
            is_cuda_graph=False,
            csa2_indices={},
            csa2_visible_lengths={0: torch.full((count,), vis_len, dtype=torch.int32, device=dev)},
            csa2_global_max_positions={0: vis_len},
            csa2_request_start_positions=[start_pos],
            csa2_request_query_ranges=[(0, count)],
            csa2_num_context_requests=num_ctx,
            csa2_indexer_offload=plan,
            _peer_offload_session=fake_session,
            csa2_indexer_groups={
                0: [CSA2IndexerGroup(True, 0, count, 0, count, None, vis_len, vis_len, None)]
            }
            if num_ctx
            else {},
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
            assert (out == -1).all(), case
        else:
            assert torch.equal(
                out[:, :vis_len],
                torch.arange(vis_len, dtype=torch.int32, device=dev).expand(count, vis_len),
            )
            assert (out[:, vis_len:] == -1).all()


def test_emulated_4slot_validation_wraparound_rollover_and_stream_handoff():
    if not torch.cuda.is_available() or not po_mod.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    dev = torch.device("cuda")
    h, topk = 4, 8
    _, _, pay_s, pay_r = _emulated_pair(1 << 20, "pay")
    _, _, res_s, res_r = _emulated_pair(1 << 20, "res")

    # 1. Raw-pointer API bounds / flag / device validation (P1 #4).
    small_segs = CSA2Indexer._offload_segments(4, 8, h)
    qd0 = torch.zeros((4, h, 64), dtype=torch.int8, device=dev)
    qs0 = torch.zeros((4, h), dtype=torch.int32, device=dev)
    wt0 = torch.zeros((4, h), dtype=torch.float32, device=dev)
    kd0 = torch.zeros((8, 64), dtype=torch.int8, device=dev)
    ks0 = torch.zeros(8, dtype=torch.int32, device=dev)
    kv0 = torch.ones(8, dtype=torch.bool, device=dev)
    bn0 = torch.zeros((5, 4), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError):
        pay_s.pack_push_part(
            small_segs,
            pay_s.slot_bytes,
            FLAG_SINGLE_PART,
            (qd0, qs0, wt0),
            (kd0, ks0, kv0),
            bn0,
            0,
            4,
            0,
        )
    with pytest.raises(ValueError):
        pay_s.pack_push_part(
            small_segs, 0, FLAG_LAST_PART, (qd0, qs0, wt0), (kd0, ks0, kv0), bn0, 0, 4, 0
        )
    with pytest.raises(ValueError):
        pay_r.wait_payload(pay_r.slot_bytes + 1, dev)
    with pytest.raises(ValueError):
        res_s.push_results_and_ack(torch.zeros((1, 1), dtype=torch.int32))  # CPU tensor rejected

    # 2. Multi-part 3-part unaligned ko=3, odd keys=37 + changing data across >4 slots + stream handoff.
    stream_alt = torch.cuda.Stream(device=dev)
    for rnd in range(10):
        part_specs = [(6, 17, 1), (4, 37, 3), (5, 29, 2)]
        pbytes, refs, off = [], [], 0
        for p_idx, (r, k, ko) in enumerate(part_specs):
            segs = CSA2Indexer._offload_segments(r, k, h)
            sz = -(-(segs[-1][0] + segs[-1][1]) // 256) * 256
            pbytes.append((segs, sz, r, k, ko))
            qd = torch.randint(-120, 120, (r, h, 64), dtype=torch.int8, device=dev)
            qs = torch.randint(0, 1000, (r, h), dtype=torch.int32, device=dev)
            wt = torch.randn((r, h), dtype=torch.float32, device=dev)
            kd = torch.randint(-120, 120, (k + ko, 64), dtype=torch.int8, device=dev)
            ks = torch.randint(0, 1000, (k + ko,), dtype=torch.int32, device=dev)
            kv = torch.randint(0, 2, (k + ko,), dtype=torch.bool, device=dev)
            bn = torch.arange(5 * (r + 2), dtype=torch.int32, device=dev).view(5, r + 2) + 10 + rnd
            fl = (FLAG_FIRST_PART if p_idx == 0 else 0) | (
                FLAG_LAST_PART if p_idx == len(part_specs) - 1 else 0
            )
            # Exercise cross-stream handoff on alternating parts.
            ctx = (
                torch.cuda.stream(stream_alt)
                if (rnd + p_idx) % 2 == 1
                else torch.cuda.stream(torch.cuda.default_stream(dev))
            )
            with ctx:
                pay_s.pack_push_part(
                    segs,
                    off,
                    fl,
                    (qd, qs, wt),
                    (kd[ko : ko + k], ks[ko : ko + k], kv[ko : ko + k]),
                    bn,
                    2,
                    r,
                    ko,
                )
            exp_bn = bn[:, 2 : 2 + r].clone()
            exp_bn[:2] -= ko
            refs.append((qd, qs, wt, exp_bn, kd[ko : ko + k], ks[ko : ko + k], kv[ko : ko + k]))
            off += sz
        recv = pay_r.wait_payload(off, dev)
        torch.cuda.synchronize()
        poff = 0
        for (segs, sz, r, k, _), ref in zip(pbytes, refs):
            c = recv[poff : poff + sz]
            got = [c[o : o + s] for o, s in segs]
            assert torch.equal(got[0].view(torch.int8).view(r, h, 64), ref[0])
            assert torch.equal(got[1].view(torch.int32).view(r, h), ref[1])
            assert torch.equal(got[2].view(torch.float32).view(r, h), ref[2])
            assert torch.equal(got[3].view(torch.int32).view(5, r), ref[3])
            assert torch.equal(got[4].view(torch.int8).view(k, 64), ref[4])
            assert torch.equal(got[5].view(torch.int32).view(k), ref[5])
            assert torch.equal(got[6].view(torch.bool), ref[6])
            poff += sz
        sels = torch.randint(0, 64, (15, topk), dtype=torch.int32, device=dev) + rnd
        res_r.push_results_and_ack(sels, ack_channel=pay_r)
        got_sel = res_s.wait_results(15, topk, dev)
        torch.cuda.synchronize()
        assert torch.equal(got_sel, sels)
        res_s.ack_results()
        torch.cuda.synchronize()

    # 3. 32-bit epoch rollover near 0xFFFFFFFE (signed wraparound safety) + 530-push ring wrap.
    _, _, roll_s, roll_r = _emulated_pair(4096, "roll")
    near_max = -2  # 0xFFFFFFFE in int32; +1 -> -1, +2 -> 0, +3 -> 1
    roll_s.send_state[0] = near_max
    roll_r.recv_state[0] = near_max
    roll_s.host_send_ep = 0xFFFFFFFE
    roll_r.host_recv_ep = 0xFFFFFFFE
    # Seed consistent post-0xFFFFFFFE footer state: ready[0..3] = [-4, -3, -2, -5], ack = -2.
    roll_r_ready_view = po_mod._cuda_view(
        roll_r.local_ptr + 4 * roll_r.slot_bytes, (4,), torch.int32, dev
    )
    roll_r_ready_view.copy_(torch.tensor([-4, -3, -2, -5], dtype=torch.int32, device=dev))
    roll_s_ack_view = po_mod._cuda_view(
        roll_s.local_ptr + 4 * roll_s.slot_bytes + po_mod._ACK_OFF_BYTES, (1,), torch.int32, dev
    )
    roll_s_ack_view.fill_(near_max)
    torch.cuda.synchronize()
    for step in range(8):
        sels = torch.full((4, topk), step + 100, dtype=torch.int32, device=dev)
        roll_s.push_results_and_ack(sels)
        got = roll_r.wait_results(4, topk, dev)
        torch.cuda.synchronize()
        assert torch.equal(got, sels)
        roll_r.ack_results()
        torch.cuda.synchronize()

    for i in range(530):
        sels = torch.full((4, topk), i, dtype=torch.int32, device=dev)
        res_r.push_results_and_ack(sels)
        got = res_s.wait_results(4, topk, dev)
        res_s.ack_results()
        if i in (255, 256, 511, 512, 529):
            torch.cuda.synchronize()
            assert torch.equal(got, sels)


def test_bounded_timeout_slot_sanitization_and_fault_suppression():
    if not torch.cuda.is_available() or not po_mod.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    dev = torch.device("cuda")
    # Warm up kernels BEFORE measuring wall-clock timeout (P3 #2).
    _, _, warm_s, warm_r = _emulated_pair(4096, "warm", timeout_ms=2000)
    warm_s.push_results_and_ack(torch.ones((4, 4), dtype=torch.int32, device=dev))
    warm_r.wait_results(4, 4, dev)
    warm_r.ack_results()
    torch.cuda.synchronize()

    # 1. Consumer timeout sanitizes payload slot to 0 (no OOB bounds) & result slot to -1.
    pb0, pb1, _, pay_r = _emulated_pair(4096, "tpay", timeout_ms=40)
    rb0, rb1, _, res_r = _emulated_pair(4096, "tres", timeout_ms=40)
    # Fill data slots (preserving zero footer ready[0..3] so wait actually times out).
    pb1[: 4 * pay_r.slot_bytes].fill_(0x5A)
    rb1[: 4 * res_r.slot_bytes].fill_(0x5A)
    t0 = time.monotonic()
    pay_view = pay_r.wait_payload(256, dev)
    res_view = res_r.wait_results(4, 8, dev)
    torch.cuda.synchronize()
    assert time.monotonic() - t0 < 5.0
    assert torch.all(pay_view == 0), "Payload wait timeout must zero slot to prevent OOB bounds"
    assert torch.all(res_view == -1), "Result wait timeout must fill slot with -1"
    with pytest.raises(PeerOffloadTimeoutError):
        pay_r.check_fault(sync=True)
    with pytest.raises(PeerOffloadTimeoutError):
        res_r.check_fault(sync=True)

    # 2. Producer CL1 backpressure timeout on 5th push without consumer ack.
    _, _, p2, _ = _emulated_pair(4096, "tb", timeout_ms=40)
    for _ in range(5):
        p2.push_results_and_ack(torch.zeros((4, 4), dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    with pytest.raises(PeerOffloadTimeoutError):
        p2.check_fault(sync=True)

    # 3. Receiver fault suppression: push_results_and_ack must suppress copy+publish if ack_channel faulted.
    _, _, _, pay_rx_bad = _emulated_pair(4096, "bad_pay", timeout_ms=20)
    _, _, res_tx, res_rx = _emulated_pair(4096, "bad_res", timeout_ms=40)
    pay_rx_bad.wait_payload(64, dev)
    torch.cuda.synchronize()
    assert pay_rx_bad.faulted
    res_tx.push_results_and_ack(
        torch.full((4, 4), 42, dtype=torch.int32, device=dev), ack_channel=pay_rx_bad
    )
    torch.cuda.synchronize()
    assert res_tx.faulted
    res_rx.wait_results(4, 4, dev)
    torch.cuda.synchronize()
    with pytest.raises(PeerOffloadTimeoutError):
        res_rx.check_fault(sync=True)
    # Session check_fault propagates PeerOffloadTimeoutError cleanly.
    sess = PeerOffloadV2Session(None, pay_rx_bad, res_rx, min_gap_us=500, num_sms=132)
    with pytest.raises(PeerOffloadTimeoutError):
        sess.check_fault()
