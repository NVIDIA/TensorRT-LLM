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
"""2-GPU PeerOffload V2 tests over real PeerBuffers + real CSA2Metadata / CSA2Indexer."""

from __future__ import annotations

import os
import pickle
import sys
import traceback
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    CSA2IndexerGroup,
    CSA2TrtllmMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import peer_offload_v2 as po
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)


def _sm100_two_gpus_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    if min((p.major, p.minor) for p in (torch.cuda.get_device_properties(i) for i in range(2))) < (
        10,
        0,
    ):
        return False
    try:
        from cuda.bindings import runtime as cudart
    except (ImportError, ModuleNotFoundError):
        return False
    err01, p01 = cudart.cudaDeviceCanAccessPeer(0, 1)
    err10, p10 = cudart.cudaDeviceCanAccessPeer(1, 0)
    return (
        err01 == cudart.cudaError_t.cudaSuccess
        and err10 == cudart.cudaError_t.cudaSuccess
        and bool(p01)
        and bool(p10)
    )


def _assert_both_ranks(dist: Distributed, local_err: str | None) -> None:
    """Exchange rank-local assertion status before raising so peers never strand on MPI Barrier."""
    errs = dist.tp_allgather(local_err)
    bad = [f"rank {r}: {e}" for r, e in enumerate(errs) if e is not None]
    if bad:
        raise AssertionError("; ".join(bad))


def _exchange_adp_counts(dist: Distributed, meta: CSA2TrtllmMetadata) -> None:
    """Run real CSA2TrtllmMetadata get_adp_token_counts -> tp_allgather -> set_adp_token_counts."""
    local_counts = meta.get_adp_token_counts()
    gathered = dist.tp_allgather(local_counts)
    assert len({len(g) for g in gathered}) == 1
    transposed = [[g[i] for g in gathered] for i in range(len(local_counts))]
    meta.set_adp_token_counts(transposed)


def _make_real_metadata(
    m: Mapping,
    session: po.PeerOffloadV2Session,
    layout: CSA2Layout,
    *,
    num_tokens: int,
    num_ctx: int,
    vis_lens: torch.Tensor,
    max_pos: int,
    start_pos: int,
    group: CSA2IndexerGroup | list[CSA2IndexerGroup] | None,
    pieces: list[tuple[int, int, int, int]],
) -> CSA2TrtllmMetadata:
    meta = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    meta.mapping = m
    meta.is_cuda_graph = False
    meta._num_tokens = num_tokens
    meta.padded_num_tokens = num_tokens
    meta.decoder_replay_plan = None
    meta.kv_cache_manager = SimpleNamespace(layout=layout)
    meta._peer_offload_session = session
    meta._csa2_offload_pieces = pieces
    meta._csa2_offload_decoded = False
    meta.csa2_indexer_offload = None
    meta.csa2_indices = {}
    meta.csa2_token_requests = torch.zeros((num_tokens,), dtype=torch.int32, device=vis_lens.device)
    meta.csa2_visible_lengths = {0: vis_lens}
    meta.csa2_global_max_positions = {0: max_pos}
    meta.csa2_request_start_positions = [start_pos]
    meta.csa2_request_query_ranges = [(0, num_tokens)]
    meta.csa2_num_context_requests = num_ctx
    if group is None:
        meta.csa2_indexer_groups = {0: []}
    elif isinstance(group, list):
        meta.csa2_indexer_groups = {0: group}
    else:
        meta.csa2_indexer_groups = {0: [group]}
    meta.csa2_indexer_decode_planned = False
    meta.global_slot_tile = lambda _l, _s, _c, pos: pos.clone()  # type: ignore[method-assign]
    return meta


def _verify_asymmetric_dep2_dummy_indexer(
    dist: Distributed,
    m: Mapping,
    session: po.PeerOffloadV2Session,
    layout: CSA2Layout,
    rank: int,
    dev: torch.device,
) -> None:
    """End-to-end 2-GPU real CSA2TrtllmMetadata + CSA2Indexer check across 8 DEP2 scenarios."""
    opts = CSA2Params(layout=layout, skip_indexer_for_short_seqs=True, enable_heuristic_topk=False)
    indexer = CSA2Indexer(layout, layer_idx=0, heads=32, head_dim=128, options=opts)
    rows, keys, heads, pos0 = 4096, 65536, 32, 131072
    g = torch.Generator(device=dev).manual_seed(2026)
    q_heavy = torch.randint(-64, 64, (rows, heads, 64), dtype=torch.int8, device=dev, generator=g)
    qs_heavy = torch.full((rows, heads), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    w_heavy = torch.rand((rows, heads), dtype=torch.float32, device=dev, generator=g) + 0.1
    h_heavy = torch.zeros((rows, 16), dtype=torch.bfloat16, device=dev)
    k_data = torch.randint(-64, 64, (keys, 64), dtype=torch.int8, device=dev, generator=g)
    k_scale = torch.full((keys,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    # Force an exact Top-K cutoff tie: make keys [0:2048] all share the same maximal vector so >512
    # keys tie at the Top-K boundary (index_topk=512) and tie-breaking must be bitwise identical.
    top_vec = torch.full((64,), 127, dtype=torch.int8, device=dev)
    k_data[0:2048].copy_(top_vec.unsqueeze(0))
    k_data[32768 : 32768 + 2048].copy_(top_vec.unsqueeze(0))
    k_valid = torch.ones((keys,), dtype=torch.bool, device=dev)

    def _make_bnd(n_r: int, n_k: int) -> torch.Tensor:
        z = torch.zeros(n_r, dtype=torch.int32, device=dev)
        e = torch.full((n_r,), n_k, dtype=torch.int32, device=dev)
        return torch.stack((z, e, e, e, z), dim=0)

    def _desc(tag: int) -> torch.Tensor:
        return torch.full((1, 5), tag, dtype=torch.int32, device=dev)

    # Prefix slices keyed by group descriptor tag so single-group, multi-part, nonzero-key_offset,
    # and light-prefill receiver scenarios share one deterministic gather stub with distinct keys.
    mp_keys, lp_rows, lp_keys = 32768, 64, 1024
    ko_r0, ko_r1 = 512, 3584
    ko_rows = ko_r0 + ko_r1
    ko_bnd_lo = torch.cat(
        (
            torch.zeros(ko_r0, dtype=torch.int32, device=dev),
            torch.full((ko_r1,), mp_keys, dtype=torch.int32, device=dev),
        )
    )
    ko_bnd_hi = torch.cat(
        (
            torch.full((ko_r0,), mp_keys, dtype=torch.int32, device=dev),
            torch.full((ko_r1,), 2 * mp_keys, dtype=torch.int32, device=dev),
        )
    )
    ko_vis_row = torch.full((ko_rows,), mp_keys, dtype=torch.int32, device=dev)
    ko_zero_row = torch.zeros(ko_rows, dtype=torch.int32, device=dev)
    ko_bnd = torch.stack((ko_bnd_lo, ko_bnd_hi, ko_vis_row, ko_vis_row, ko_zero_row), dim=0)
    gather_table = {
        0: (k_data, k_scale, k_valid, _make_bnd(rows, keys)),
        10: (k_data[0:mp_keys], k_scale[0:mp_keys], k_valid[0:mp_keys], _make_bnd(768, mp_keys)),
        11: (
            k_data[16384 : 16384 + mp_keys],
            k_scale[16384 : 16384 + mp_keys],
            k_valid[16384 : 16384 + mp_keys],
            _make_bnd(1024, mp_keys),
        ),
        12: (
            k_data[32768 : 32768 + mp_keys],
            k_scale[32768 : 32768 + mp_keys],
            k_valid[32768 : 32768 + mp_keys],
            _make_bnd(768, mp_keys),
        ),
        20: (
            k_data[4096 : 4096 + lp_keys],
            k_scale[4096 : 4096 + lp_keys],
            k_valid[4096 : 4096 + lp_keys],
            _make_bnd(lp_rows, lp_keys),
        ),
        30: (k_data, k_scale, k_valid, ko_bnd),
    }
    vis_heavy = torch.full((rows,), keys, dtype=torch.int32, device=dev)
    grp_heavy = CSA2IndexerGroup(
        is_prefill=True,
        first=0,
        last=rows,
        lo=0,
        hi=rows,
        sizes=None,
        width=keys,
        keys=keys,
        descriptors=_desc(0),
    )

    def _gather_stub(_m, _s, desc, req_keys, req_rows, *_a, **_kw):
        tag = int(desc[0, 0].item())
        kg, ksg, kvg, bg = gather_table[tag]
        assert int(req_keys) == int(kg.shape[0]), (
            f"gather tag={tag} requested keys={req_keys} != fixture keys={kg.shape[0]}"
        )
        assert int(req_rows) == int(bg.shape[1]), (
            f"gather tag={tag} requested rows={req_rows} != fixture rows={bg.shape[1]}"
        )
        return kg, ksg, kvg, bg

    indexer._gather_prefix = _gather_stub  # type: ignore[method-assign]
    indexer._packed_group_schedule = lambda *_a, **_kw: None

    # Compute local single-rank reference (plan=None) for 100% bitwise comparison.
    ref_meta = _make_real_metadata(
        m,
        session,
        layout,
        num_tokens=rows,
        num_ctx=1,
        vis_lens=vis_heavy,
        max_pos=keys,
        start_pos=pos0,
        group=grp_heavy,
        pieces=[],
    )
    ref_out = indexer.sparse_attn_indexer(
        ref_meta, h_heavy, q_heavy, None, None, w_heavy, q_scale=qs_heavy
    ).clone()

    # Multi-part workload (3 prefill groups: 768 + 1024 + 768 rows @ 32768 keys) guarantees a
    # 2-part plan with whole-shipped higher-index group 1 (split == 0) ordered BEFORE a split
    # from lower-index group 0 (split > 0), while group 2 stays local (#39).
    mp_rows = 768 + 1024 + 768
    vis_mp = torch.full((mp_rows,), mp_keys, dtype=torch.int32, device=dev)
    grps_mp = [
        CSA2IndexerGroup(True, 0, 768, 0, 768, None, mp_keys, mp_keys, _desc(10)),
        CSA2IndexerGroup(True, 768, 1792, 768, 1792, None, mp_keys, mp_keys, _desc(11)),
        CSA2IndexerGroup(True, 1792, mp_rows, 1792, mp_rows, None, mp_keys, mp_keys, _desc(12)),
    ]
    mp_pieces = [
        (0, 768, 2 * mp_keys, mp_keys),
        (1, 1024, 2 * mp_keys, mp_keys),
        (2, 768, 2 * mp_keys, mp_keys),
    ]
    q_mp, qs_mp, w_mp, h_mp = (
        q_heavy[:mp_rows],
        qs_heavy[:mp_rows],
        w_heavy[:mp_rows],
        h_heavy[:mp_rows],
    )
    ref_mp_meta = _make_real_metadata(
        m,
        session,
        layout,
        num_tokens=mp_rows,
        num_ctx=3,
        vis_lens=vis_mp,
        max_pos=mp_keys,
        start_pos=2 * mp_keys,
        group=grps_mp,
        pieces=[],
    )
    ref_mp_out = indexer.sparse_attn_indexer(
        ref_mp_meta, h_mp, q_mp, None, None, w_mp, q_scale=qs_mp
    ).clone()

    # Two requests packed in one group (512 + 3584 rows @ 32768 keys each) force the split inside
    # the second request so part.key_offset == 32768 > 0 and bounds shifting (val - k_off) is
    # exercised end-to-end against distinct key slices k_data[0:32768] vs k_data[32768:65536].
    grp_ko = CSA2IndexerGroup(
        is_prefill=True,
        first=0,
        last=ko_rows,
        lo=0,
        hi=ko_rows,
        sizes=None,
        width=mp_keys,
        keys=2 * mp_keys,
        descriptors=_desc(30),
    )
    ko_pieces = [(0, ko_r0, 2 * mp_keys, mp_keys), (0, ko_r1, 2 * mp_keys, mp_keys)]
    q_ko, qs_ko, w_ko, h_ko = (
        q_heavy[:ko_rows],
        qs_heavy[:ko_rows],
        w_heavy[:ko_rows],
        h_heavy[:ko_rows],
    )
    ref_ko_meta = _make_real_metadata(
        m,
        session,
        layout,
        num_tokens=ko_rows,
        num_ctx=2,
        vis_lens=ko_vis_row,
        max_pos=mp_keys,
        start_pos=2 * mp_keys,
        group=grp_ko,
        pieces=[],
    )
    ref_ko_out = indexer.sparse_attn_indexer(
        ref_ko_meta, h_ko, q_ko, None, None, w_ko, q_scale=qs_ko
    ).clone()

    # Light non-short prefill receiver (64 rows, 1024 keys > index_topk=512) must score BOTH the
    # offloaded peer part and its own prefill group inside _run_groups_with_peer_offload().
    vis_lp = torch.full((lp_rows,), lp_keys, dtype=torch.int32, device=dev)
    grp_lp = CSA2IndexerGroup(True, 0, lp_rows, 0, lp_rows, None, lp_keys, lp_keys, _desc(20))
    q_lp, qs_lp, w_lp, h_lp = (
        q_heavy[:lp_rows],
        qs_heavy[:lp_rows],
        w_heavy[:lp_rows],
        h_heavy[:lp_rows],
    )
    ref_lp_meta = _make_real_metadata(
        m,
        session,
        layout,
        num_tokens=lp_rows,
        num_ctx=1,
        vis_lens=vis_lp,
        max_pos=lp_keys,
        start_pos=2 * lp_keys,
        group=grp_lp,
        pieces=[],
    )
    ref_lp_out = indexer.sparse_attn_indexer(
        ref_lp_meta, h_lp, q_lp, None, None, w_lp, q_scale=qs_lp
    ).clone()

    # Deterministic decode reference for real-generation receiver (> index_topk visible prefix).
    decode_ref = torch.arange(layout.index_topk, dtype=torch.int32, device=dev).unsqueeze(0) + 17
    paged_calls: list[int] = []
    orig_paged_decode = indexer._paged_decode

    def _mock_paged_decode(_meta, _q, _w, _qs, logical, decode_start, *_rest, **_kw):
        n_dec = int(logical.shape[0]) - int(decode_start)
        paged_calls.append(n_dec)
        logical[decode_start:].copy_(decode_ref[:n_dec])

    indexer._paged_decode = _mock_paged_decode  # type: ignore[method-assign]

    # Exercise 8 DEP2 asymmetric scenarios x 6 layers each (48 layers > 4-slot wraparound):
    # real_gen has visible prefix 1024 > index_topk=512; multipart has whole + split + local groups;
    # nonzero_koff splits inside the 2nd request of a packed group (part.key_offset > 0);
    # light_prefill gives the receiver a real non-short prefill group alongside offloaded peer work.
    scenarios = (
        ("r0_real_r1_dummy_ctx", 0, "single", "dummy_ctx"),
        ("r0_dummy_ctx_r1_real", 1, "single", "dummy_ctx"),
        ("r0_real_r1_dummy_gen", 0, "single", "dummy_gen"),
        ("r0_real_r1_real_gen", 0, "single", "real_gen"),
        ("r0_real_r1_short_ctx", 0, "single", "short_ctx"),
        ("r0_multipart_r1_dummy_ctx", 0, "multipart", "dummy_ctx"),
        ("r0_nonzero_koff_r1_dummy_ctx", 0, "nonzero_koff", "dummy_ctx"),
        ("r0_real_r1_light_prefill", 0, "single", "light_prefill"),
    )
    try:
        for name, sender, sender_kind, light_kind in scenarios:
            for layer_i in range(6):
                prep_calls: list[str] = []
                paged_calls.clear()
                n_rows = (
                    mp_rows
                    if sender_kind == "multipart"
                    else (ko_rows if sender_kind == "nonzero_koff" else rows)
                )
                if rank == sender:
                    if sender_kind == "multipart":
                        meta = _make_real_metadata(
                            m,
                            session,
                            layout,
                            num_tokens=mp_rows,
                            num_ctx=3,
                            vis_lens=vis_mp,
                            max_pos=mp_keys,
                            start_pos=2 * mp_keys,
                            group=grps_mp,
                            pieces=mp_pieces,
                        )
                        h_in, q_in, w_in, qs_in = h_mp, q_mp, w_mp, qs_mp
                    elif sender_kind == "nonzero_koff":
                        meta = _make_real_metadata(
                            m,
                            session,
                            layout,
                            num_tokens=ko_rows,
                            num_ctx=2,
                            vis_lens=ko_vis_row,
                            max_pos=mp_keys,
                            start_pos=2 * mp_keys,
                            group=grp_ko,
                            pieces=ko_pieces,
                        )
                        h_in, q_in, w_in, qs_in = h_ko, q_ko, w_ko, qs_ko
                    else:
                        meta = _make_real_metadata(
                            m,
                            session,
                            layout,
                            num_tokens=rows,
                            num_ctx=1,
                            vis_lens=vis_heavy,
                            max_pos=keys,
                            start_pos=pos0,
                            group=grp_heavy,
                            pieces=[(0, rows, pos0, keys)],
                        )
                        h_in, q_in, w_in, qs_in = h_heavy, q_heavy, w_heavy, qs_heavy
                elif light_kind == "light_prefill":
                    n_rows = lp_rows
                    meta = _make_real_metadata(
                        m,
                        session,
                        layout,
                        num_tokens=lp_rows,
                        num_ctx=1,
                        vis_lens=vis_lp,
                        max_pos=lp_keys,
                        start_pos=2 * lp_keys,
                        group=grp_lp,
                        pieces=[(0, lp_rows, 2 * lp_keys, lp_keys)],
                    )
                    h_in, q_in, w_in, qs_in = h_lp, q_lp, w_lp, qs_lp
                else:
                    if light_kind == "dummy_gen":
                        n_ctx, n_rows, vis_len, start_p, grp = 0, 1, 0, 0, None
                    elif light_kind == "real_gen":
                        n_ctx, n_rows, vis_len, start_p, grp = 0, 1, 1024, 2048, None
                    elif light_kind == "dummy_ctx":
                        n_ctx, n_rows, vis_len, start_p = 1, 1, 0, 0
                        grp = CSA2IndexerGroup(True, 0, 1, 0, 1, None, 0, 0, None)
                    else:
                        n_ctx, n_rows, vis_len, start_p = 1, 16, 8, 16
                        grp = CSA2IndexerGroup(True, 0, 16, 0, 16, None, 8, 8, None)
                    meta = _make_real_metadata(
                        m,
                        session,
                        layout,
                        num_tokens=n_rows,
                        num_ctx=n_ctx,
                        vis_lens=torch.full((n_rows,), vis_len, dtype=torch.int32, device=dev),
                        max_pos=vis_len,
                        start_pos=start_p,
                        group=grp,
                        pieces=[],
                    )
                    if light_kind == "real_gen":
                        meta.prepare_indexer = (  # type: ignore[method-assign]
                            lambda *_a, _c=prep_calls, **_kw: (_c.append(name), object())[1]
                        )
                    else:
                        meta.prepare_indexer = (  # type: ignore[method-assign]
                            lambda *_a, _c=prep_calls, **_kw: _c.append(name)
                        )
                    h_in = torch.zeros((n_rows, 16), dtype=torch.bfloat16, device=dev)
                    q_in = torch.zeros((n_rows, heads, 64), dtype=torch.int8, device=dev)
                    w_in = torch.zeros((n_rows, heads), dtype=torch.float32, device=dev)
                    qs_in = torch.zeros((n_rows, heads), dtype=torch.int32, device=dev)

                _exchange_adp_counts(dist, meta)
                plan = meta.csa2_indexer_offload
                plan_ok = plan is not None and plan.use_v2 and plan.sender == sender
                if plan_ok and sender_kind == "multipart":
                    plan_ok = (
                        len(plan.parts) == 2
                        and plan.parts[0].group == 1
                        and plan.parts[0].split == 0
                        and plan.parts[1].group == 0
                        and plan.parts[1].split > 0
                    )
                elif plan_ok and sender_kind == "nonzero_koff":
                    plan_ok = (
                        len(plan.parts) == 1
                        and plan.parts[0].group == 0
                        and plan.parts[0].split > ko_r0
                        and plan.parts[0].key_offset == mp_keys
                        and plan.parts[0].keys == mp_keys
                    )
                plan_err = None if plan_ok else f"{name}: unexpected plan {plan}"
                _assert_both_ranks(dist, plan_err)
                assert plan is not None
                sigs = dist.tp_allgather(plan.signature)
                _assert_both_ranks(
                    dist, None if sigs[0] == sigs[1] else f"{name}: plan signature diverged"
                )

                pay_send0, pay_recv0 = session.pay.host_send_ep, session.pay.host_recv_ep
                res_send0, res_recv0 = session.res.host_send_ep, session.res.host_recv_ep
                local_err: str | None = None
                try:
                    out = indexer.sparse_attn_indexer(
                        meta, h_in, q_in, None, None, w_in, q_scale=qs_in
                    )
                    torch.cuda.synchronize()
                    got_eps = (
                        session.pay.host_send_ep - pay_send0,
                        session.pay.host_recv_ep - pay_recv0,
                        session.res.host_send_ep - res_send0,
                        session.res.host_recv_ep - res_recv0,
                    )
                    exp_eps = (1, 0, 0, 1) if rank == sender else (0, 1, 1, 0)
                    if got_eps != exp_eps:
                        local_err = (
                            f"{name} layer={layer_i}: expected peer transfer epoch delta "
                            f"{exp_eps}, got {got_eps}"
                        )
                    elif rank == sender:
                        expected_ref = (
                            ref_mp_out
                            if sender_kind == "multipart"
                            else (ref_ko_out if sender_kind == "nonzero_koff" else ref_out)
                        )
                        if not torch.equal(out, expected_ref):
                            local_err = f"{name} layer={layer_i}: sender bitwise mismatch"
                    elif light_kind == "light_prefill":
                        if not torch.equal(out, ref_lp_out):
                            local_err = f"{name} layer={layer_i}: receiver light prefill mismatch"
                    elif light_kind == "real_gen":
                        if len(prep_calls) != 1 or paged_calls != [1]:
                            local_err = (
                                f"{name}: expected receiver paged decode (prep={prep_calls}, "
                                f"paged={paged_calls})"
                            )
                        elif not torch.equal(out, decode_ref):
                            local_err = f"{name}: receiver paged decode output mismatch"
                    else:
                        if prep_calls:
                            local_err = f"{name}: short/dummy receiver invoked prepare_indexer"
                        elif out.shape != (n_rows, layout.index_topk):
                            local_err = (
                                f"{name}: receiver output shape {tuple(out.shape)} != "
                                f"{(n_rows, layout.index_topk)}"
                            )
                        elif light_kind in ("dummy_ctx", "dummy_gen"):
                            if not bool((out == -1).all()):
                                local_err = f"{name}: dummy receiver output must be -1"
                        else:
                            exp_short = torch.arange(8, dtype=torch.int32, device=dev).expand(16, 8)
                            if not (
                                torch.equal(out[:, :8], exp_short)
                                and bool((out[:, 8:] == -1).all())
                            ):
                                local_err = f"{name}: short_ctx receiver output mismatch"
                except Exception as exc:  # noqa: BLE001 - report rank error before barrier
                    local_err = f"{name} layer={layer_i}: {exc!r}"
                # Exchange assertion status before advancing so a rank mismatch never strands MPI.
                _assert_both_ranks(dist, local_err)
    finally:
        indexer._paged_decode = orig_paged_decode  # type: ignore[method-assign]


def _run_2gpu_roundtrip_and_timeout(_task_idx: int) -> bool:
    from tensorrt_llm._utils import mpi_comm

    rank = int(mpi_comm().Get_rank())
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    m = Mapping(world_size=2, tp_size=2, rank=rank, gpus_per_node=2, enable_attention_dp=True)
    dist = Distributed.get(m)
    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    env_keys = (
        po.PEER_OFFLOAD_V2_ENV,
        po.PEER_OFFLOAD_V2_MIN_GAP_ENV,
        po.PEER_OFFLOAD_V2_PAY_MB_ENV,
        po.PEER_OFFLOAD_V2_RES_MB_ENV,
        po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV,
        po.PEER_OFFLOAD_V2_OWN_FIRST_ENV,
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    session: po.PeerOffloadV2Session | None = None
    t_sess: po.PeerOffloadV2Session | None = None
    try:
        # 1. Collective startup mismatch vote must cleanly return None on BOTH ranks without hang.
        os.environ[po.PEER_OFFLOAD_V2_ENV] = "0" if rank == 1 else "1"
        os.environ.pop(po.PEER_OFFLOAD_V2_MIN_GAP_ENV, None)
        mismatch = po.PeerOffloadV2Session.create_collective(
            m, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout
        )
        _assert_both_ranks(dist, None if mismatch is None else "expected mismatch decline")

        # 2. Zero-config auto-enable collective startup (clear BOTH V2 and MIN_GAP overrides, #24).
        os.environ.pop(po.PEER_OFFLOAD_V2_ENV, None)
        os.environ.pop(po.PEER_OFFLOAD_V2_MIN_GAP_ENV, None)
        os.environ.pop(po.PEER_OFFLOAD_V2_OWN_FIRST_ENV, None)
        os.environ[po.PEER_OFFLOAD_V2_PAY_MB_ENV] = "16"
        os.environ[po.PEER_OFFLOAD_V2_RES_MB_ENV] = "8"
        os.environ[po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV] = "5000"
        assert po.peer_offload_v2_enabled()
        assert po.peer_offload_v2_reserved_bytes(
            m, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout
        ) == ((66 + 34) << 20)
        from tensorrt_llm._ipc_utils import IpcMemory
        from tensorrt_llm._torch.distributed.peer_buffers import PeerTransport

        ipc_before = IpcMemory.live_allocations(rank).get("TP peer buffers", (0, 0))
        session = po.PeerOffloadV2Session.create_collective(
            m, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout
        )
        _assert_both_ranks(
            dist,
            None
            if (session is not None and session.is_ready and session.is_allocated)
            else "create_collective failed on SM100+ pair",
        )
        assert session is not None
        ch_pay, ch_res = session.pay, session.res
        uses_ipc = (
            getattr(ch_pay._keepalive, "transport", None) == PeerTransport.IPC
            and getattr(ch_res._keepalive, "transport", None) == PeerTransport.IPC
        )
        if uses_ipc:
            ipc_live = IpcMemory.live_allocations(rank).get("TP peer buffers", (0, 0))
            _assert_both_ranks(
                dist,
                None
                if ipc_live[0] == ipc_before[0] + 2 and ipc_live[1] > ipc_before[1]
                else f"expected 2 live IPC buffers, got before={ipc_before} live={ipc_live}",
            )

        # 3. 24-round changing-data bidirectional IPC wraparound.
        heads, rows, keys, topk, split, koff = 32, 32, 128, 64, 8, 16
        segs = CSA2Indexer._offload_segments(rows, keys, heads)
        pb = -(-(segs[-1][0] + segs[-1][1]) // 256) * 256
        for step in range(24):
            g = torch.Generator(device=dev).manual_seed(1000 + step)
            q_sl = (
                torch.randint(
                    -128, 127, (rows, heads, 64), dtype=torch.int8, device=dev, generator=g
                ),
                torch.randint(-500, 500, (rows, heads), dtype=torch.int32, device=dev, generator=g),
                torch.randn((rows, heads), dtype=torch.float32, device=dev, generator=g),
            )
            k_sl = (
                torch.randint(-128, 127, (keys, 64), dtype=torch.int8, device=dev, generator=g),
                torch.randint(-500, 500, (keys,), dtype=torch.int32, device=dev, generator=g),
                torch.randint(0, 2, (keys,), dtype=torch.bool, device=dev, generator=g),
            )
            bnd = torch.arange(5 * (rows + split), dtype=torch.int32, device=dev).view(5, -1) + step
            sel = torch.arange(rows * topk, dtype=torch.int32, device=dev).view(rows, topk) + step
            step_err: str | None = None
            try:
                if rank == (step & 1):
                    ch_pay.pack_push_part(
                        segs, 0, po.FLAG_SINGLE_PART, q_sl, k_sl, bnd, split, rows, koff
                    )
                    got_s = ch_res.wait_results(rows, topk, dev).clone()
                    ch_res.ack_results()
                    if not torch.equal(got_s, sel):
                        step_err = f"step {step}: result mismatch"
                else:
                    got_p = ch_pay.wait_payload(pb, dev).clone()
                    eb = bnd[:, split:].clone()
                    eb[:2] -= koff
                    for (o, s), ref in zip(segs, (*q_sl, eb, *k_sl)):
                        if not torch.equal(
                            got_p[o : o + s], ref.contiguous().view(torch.uint8).view(-1)
                        ):
                            step_err = f"step {step}: payload mismatch"
                            break
                    ch_res.push_results_and_ack(sel, ack_channel=ch_pay)
            except Exception as exc:  # noqa: BLE001 - report rank error before collective exchange
                step_err = f"step {step}: {exc!r}"
            _assert_both_ranks(dist, step_err)
        fault_err: str | None = None
        try:
            session.check_fault(sync=True)
        except Exception as exc:  # noqa: BLE001 - report rank fault before barrier
            fault_err = repr(exc)
        _assert_both_ranks(dist, fault_err)
        dist.tp_barrier()

        # 4. Real CSA2TrtllmMetadata + CSA2Indexer end-to-end 8-scenario DEP2 test + cutoff ties.
        _verify_asymmetric_dep2_dummy_indexer(dist, m, session, layout, rank, dev)
        fault_err = None
        try:
            session.check_fault(sync=True)
        except Exception as exc:  # noqa: BLE001 - report rank fault before barrier
            fault_err = repr(exc)
        _assert_both_ranks(dist, fault_err)
        dist.tp_barrier()

        # 5. Two-phase collective IPC teardown (close peer imports -> vote -> free exports).
        close_err: str | None = None
        try:
            session.close_collective(collective_safe=True)
            if session.is_allocated or session.is_ready:
                close_err = "session still allocated/ready after close_collective"
        except Exception as exc:  # noqa: BLE001 - exchange close error before barrier
            close_err = f"session close raised: {exc!r}"
        session = None
        _assert_both_ranks(dist, close_err)
        ipc_after = IpcMemory.live_allocations(rank).get("TP peer buffers", (0, 0))
        _assert_both_ranks(
            dist,
            None
            if ipc_after == ipc_before
            else f"post-close state mismatch: ipc_before={ipc_before} ipc_after={ipc_after}",
        )

        # 6. Bounded 30 ms timeout + private fault-gated copy_if_ok (-1 / 0) + collective teardown.
        os.environ[po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV] = "30"
        t_pay = po.PeerOffloadV2Channel.create(m, "tmo_pay", 4096)
        t_res = po.PeerOffloadV2Channel.create(m, "tmo_res", 4096)
        _assert_both_ranks(
            dist, None if (t_pay is not None and t_res is not None) else "tmo create failed"
        )
        assert t_pay is not None and t_res is not None
        t_sess = po.PeerOffloadV2Session(m, t_pay, t_res, min_gap_us=500, num_sms=132)
        tmo_err: str | None = None
        if rank == 0:
            try:
                p_view = t_pay.wait_payload(256, dev)
                r_view = t_res.wait_results(4, 4, dev)
                p_priv = torch.full((256,), 7, dtype=torch.uint8, device=dev)
                r_priv = torch.full((4, 4), 7, dtype=torch.int32, device=dev)
                t_pay.copy_if_ok(p_priv, p_view, fallback_word=0)
                t_res.copy_if_ok(r_priv, r_view, fallback_word=-1)
                torch.cuda.synchronize()
                if not (bool(torch.all(p_priv == 0)) and bool(torch.all(r_priv == -1))):
                    tmo_err = "timeout private copy_if_ok isolation failed"
                else:
                    try:
                        t_sess.check_fault(sync=True)
                        tmo_err = "expected PeerOffloadTimeoutError"
                    except po.PeerOffloadTimeoutError:
                        if not (t_pay.faulted and t_res.faulted):
                            tmo_err = "channels not marked faulted"
            except Exception as exc:  # noqa: BLE001 - report rank-0 error before collective exchange
                tmo_err = f"timeout probe raised: {exc!r}"
        _assert_both_ranks(dist, tmo_err)
        t_close_err: str | None = None
        try:
            t_sess.close_collective(collective_safe=True)
        except Exception as exc:  # noqa: BLE001 - exchange close error before barrier
            t_close_err = f"tmo close raised: {exc!r}"
        t_sess = None
        _assert_both_ranks(dist, t_close_err)
        dist.tp_barrier()
        return True
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if t_sess is not None:
            t_sess.close_collective(collective_safe=False)
        if session is not None:
            session.close_collective(collective_safe=False)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.timeout(180, method="thread")
@pytest.mark.skipif(
    not _sm100_two_gpus_available() or not IS_CUTLASS_DSL_AVAILABLE,
    reason="needs >=2 SM100+ GPUs and CUTLASS CuTe DSL",
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_peer_offload_v2_2gpu_roundtrip_and_timeout(mpi_pool_executor):
    assert list(mpi_pool_executor.map(_run_2gpu_roundtrip_and_timeout, [0, 1])) == [True, True]
