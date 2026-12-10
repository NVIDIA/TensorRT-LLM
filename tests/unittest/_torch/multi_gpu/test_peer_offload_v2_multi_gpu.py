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
"""2-GPU PeerOffload V2 tests over real PeerBuffers (round-trip, wraparound, timeout, prealloc)."""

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

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    _PEER_OFFLOAD_FIELDS,
    CSA2IndexerGroup,
    plan_peer_offload,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import peer_offload_v2 as po
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)


def _make_blk(flag: int, pieces: list[tuple[int, int, int, int]]) -> list[int]:
    blk = [0] * _PEER_OFFLOAD_FIELDS
    blk[0], blk[1] = flag, len(pieces)
    for i, piece in enumerate(pieces):
        blk[2 + 4 * i : 6 + 4 * i] = list(piece)
    return blk


def _verify_asymmetric_dep2_dummy_indexer(m: Mapping, rank: int, dev: torch.device) -> None:
    """End-to-end 2-GPU CSA2Indexer.sparse_attn_indexer check for DEP2 real + dummy/short rank."""
    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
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
    k_valid = torch.ones((keys,), dtype=torch.bool, device=dev)
    rs = torch.zeros(rows, dtype=torch.int32, device=dev)
    re = torch.full((rows,), keys, dtype=torch.int32, device=dev)
    bnd = torch.stack((rs, re, re, re, rs), dim=0)
    vis_heavy = torch.full((rows,), keys, dtype=torch.int32, device=dev)
    grp_heavy = CSA2IndexerGroup(
        True, 0, rows, 0, rows, None, keys, keys, torch.zeros((1, 5), dtype=torch.int32, device=dev)
    )
    indexer._gather_prefix = lambda *_a, **_kw: (k_data, k_scale, k_valid, bnd)
    indexer._packed_group_schedule = lambda *_a, **_kw: None

    # Compute local single-rank reference (plan=None) on every rank for bitwise comparison.
    ref_meta = SimpleNamespace(
        is_cuda_graph=False,
        csa2_indices={},
        csa2_visible_lengths={0: vis_heavy},
        csa2_global_max_positions={0: keys},
        csa2_request_start_positions=[pos0],
        csa2_request_query_ranges=[(0, rows)],
        csa2_num_context_requests=1,
        csa2_indexer_offload=None,
        csa2_indexer_groups={0: [grp_heavy]},
        csa2_indexer_decode_planned=False,
        mapping=m,
    )
    ref_out = indexer.sparse_attn_indexer(
        ref_meta, h_heavy, q_heavy, None, None, w_heavy, q_scale=qs_heavy
    ).clone()

    heavy_blk = _make_blk(2, [(0, rows, pos0, keys)])
    empty_blk = _make_blk(2, [])
    short_blk = _make_blk(2, [(0, 16, 0, 8)])

    # Exercise all 4 DEP2 asymmetric scenarios across 6 layers each (>4-slot ring wraparound):
    # (1) Rank 0 real + Rank 1 dummy context; (2) Role flip: Rank 0 dummy context + Rank 1 real;
    # (3) Rank 0 real + Rank 1 dummy generation (must NOT invoke prepare_indexer);
    # (4) Rank 0 real + Rank 1 short real context (must select all 8 visible keys).
    scenarios = (
        ("r0_real_r1_dummy_ctx", 0, 1, 1, 0, [heavy_blk, empty_blk]),
        ("r0_dummy_ctx_r1_real", 1, 1, 1, 0, [empty_blk, heavy_blk]),
        ("r0_real_r1_dummy_gen", 0, 0, 1, 0, [heavy_blk, empty_blk]),
        ("r0_real_r1_short_ctx", 0, 1, 16, 8, [heavy_blk, short_blk]),
    )
    for name, sender, recv_num_ctx, recv_cnt, recv_vis, blks in scenarios:
        plan = plan_peer_offload(blks, 500, 2, 132)
        assert plan is not None and plan.sender == sender and plan.use_v2, name
        for _layer in range(6):
            if rank == sender:
                meta = SimpleNamespace(
                    is_cuda_graph=False,
                    csa2_indices={},
                    csa2_visible_lengths={0: vis_heavy},
                    csa2_global_max_positions={0: keys},
                    csa2_request_start_positions=[pos0],
                    csa2_request_query_ranges=[(0, rows)],
                    csa2_num_context_requests=1,
                    csa2_indexer_offload=plan,
                    csa2_indexer_groups={0: [grp_heavy]},
                    csa2_indexer_decode_planned=False,
                    mapping=m,
                )
                out = indexer.sparse_attn_indexer(
                    meta, h_heavy, q_heavy, None, None, w_heavy, q_scale=qs_heavy
                )
                assert torch.equal(out, ref_out), f"{name} sender output mismatch"
            else:

                def _fail_prepare_indexer(*_a, _n=name, **_kw):
                    raise AssertionError(f"prepare_indexer must not run on {_n} receiver")

                meta = SimpleNamespace(
                    is_cuda_graph=False,
                    csa2_indices={},
                    csa2_visible_lengths={
                        0: torch.full((recv_cnt,), recv_vis, dtype=torch.int32, device=dev)
                    },
                    csa2_global_max_positions={0: keys},
                    csa2_request_start_positions=[0],
                    csa2_request_query_ranges=[(0, recv_cnt)],
                    csa2_num_context_requests=recv_num_ctx,
                    csa2_indexer_offload=plan,
                    csa2_indexer_groups={0: []},
                    csa2_indexer_decode_planned=False,
                    mapping=m,
                    prepare_indexer=_fail_prepare_indexer,
                    global_slot_tile=lambda _l, _s, _c, pos: pos.clone(),
                )
                out = indexer.sparse_attn_indexer(
                    meta,
                    torch.zeros((recv_cnt, 16), dtype=torch.bfloat16, device=dev),
                    torch.zeros((recv_cnt, heads, 64), dtype=torch.int8, device=dev),
                    None,
                    None,
                    torch.zeros((recv_cnt, heads), dtype=torch.float32, device=dev),
                    q_scale=torch.zeros((recv_cnt, heads), dtype=torch.int32, device=dev),
                )
                if recv_vis == 0:
                    assert torch.all(out == -1), f"{name} dummy receiver output must be -1"
                else:
                    exp = torch.arange(recv_vis, dtype=torch.int32, device=dev).expand(recv_cnt, -1)
                    assert torch.equal(out[:, :recv_vis], exp) and torch.all(
                        out[:, recv_vis:] == -1
                    ), name


@torch.inference_mode()
def _run_2gpu_roundtrip_and_timeout(_worker_idx: int) -> bool:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    n_gpu = torch.cuda.device_count()
    m = Mapping(world_size=2, tp_size=2, rank=rank, gpus_per_node=n_gpu, enable_attention_dp=True)
    env_keys = (
        po.PEER_OFFLOAD_V2_ENV,
        po.PEER_OFFLOAD_V2_PAY_MB_ENV,
        po.PEER_OFFLOAD_V2_RES_MB_ENV,
        po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV,
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    os.environ.pop(po.PEER_OFFLOAD_V2_ENV, None)
    os.environ[po.PEER_OFFLOAD_V2_PAY_MB_ENV] = "16"
    os.environ[po.PEER_OFFLOAD_V2_RES_MB_ENV] = "8"
    os.environ[po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV] = "5000"
    t_ch = None
    try:
        po.close_peer_offload_v2_channels(m)
        assert po.peer_offload_v2_enabled() and not po.peer_offload_v2_is_allocated(m)
        assert po.peer_offload_v2_prealloc(m) and po.peer_offload_v2_is_ready(m)
        assert po.peer_offload_v2_is_allocated(m) and po.peer_offload_v2_available(m)
        # 2 MiB IPC-aligned: (64 MiB + 256 B -> 66 MiB) + (32 MiB + 256 B -> 34 MiB) = 100 MiB.
        assert po.peer_offload_v2_reserved_bytes(m) == (66 + 34) << 20
        chs = po.peer_offload_v2_channels(m)
        assert chs is not None
        ch_pay, ch_res = chs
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
            if rank == (step & 1):
                ch_pay.pack_push_part(segs, 0, 3, q_sl, k_sl, bnd, split, rows, koff)
                got_s = ch_res.wait_results(rows, topk, dev).clone()
                ch_res.ack_results()
                assert torch.equal(got_s, sel)
            else:
                got_p = ch_pay.wait_payload(pb, dev).clone()
                eb = bnd[:, split:].clone()
                eb[:2] -= koff
                for (o, s), ref in zip(segs, (*q_sl, eb, *k_sl)):
                    assert torch.equal(
                        got_p[o : o + s], ref.contiguous().view(torch.uint8).view(-1)
                    )
                ch_res.push_results_and_ack(sel, ack_channel=ch_pay)
        ch_pay.check_fault(sync=True)
        ch_res.check_fault(sync=True)
        tensorrt_llm.mpi_barrier()
        _verify_asymmetric_dep2_dummy_indexer(m, rank, dev)
        ch_pay.check_fault(sync=True)
        ch_res.check_fault(sync=True)
        tensorrt_llm.mpi_barrier()
        os.environ[po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV] = "30"
        t_ch = po.PeerOffloadV2Channel.create(m, "timeout_2gpu", 4096)
        assert t_ch is not None
        if rank == 0:
            t_ch.wait_payload(256, dev)
            with pytest.raises(po.PeerOffloadTimeoutError):
                t_ch.check_fault(sync=True)
            assert t_ch.faulted
        tensorrt_llm.mpi_barrier()
        return True
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if t_ch is not None:
            t_ch.close()
        po.close_peer_offload_v2_channels(m)
        assert not po.peer_offload_v2_is_ready(m) and not po.peer_offload_v2_is_allocated(m)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not IS_CUTLASS_DSL_AVAILABLE,
    reason="needs >=2 GPUs and CUTLASS CuTe DSL",
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_peer_offload_v2_2gpu_roundtrip_and_timeout(mpi_pool_executor):
    assert list(mpi_pool_executor.map(_run_2gpu_roundtrip_and_timeout, [0, 1])) == [True, True]
