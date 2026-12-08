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

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import peer_offload_v2 as po
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)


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
    os.environ[po.PEER_OFFLOAD_V2_ENV] = "1"
    os.environ[po.PEER_OFFLOAD_V2_PAY_MB_ENV] = "4"
    os.environ[po.PEER_OFFLOAD_V2_RES_MB_ENV] = "2"
    os.environ[po.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV] = "2000"
    t_ch = None
    try:
        po.close_peer_offload_v2_channels(m)
        assert po.peer_offload_v2_prealloc(m) and po.peer_offload_v2_is_ready(m)
        assert po.peer_offload_v2_available(m)
        # 2 MiB IPC-aligned: (16 MiB + 256 B -> 18 MiB) + (8 MiB + 256 B -> 10 MiB) = 28 MiB.
        assert po.peer_offload_v2_reserved_bytes(m) == (18 + 10) << 20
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
        assert not po.peer_offload_v2_is_ready(m)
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
