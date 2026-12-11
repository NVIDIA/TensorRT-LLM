# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-rank host-mailbox all-reduce vs NCCL (bf16, <=16 tokens)."""
import importlib
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_MOD = ("tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4."
        "ops.comm.host_mailbox_allreduce")
HIDDEN = 5120


def _worker(rank, port, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=4, device_id=torch.device("cuda", rank))
        mod = importlib.import_module(_MOD)
        mapping = SimpleNamespace(tp_size=4, tp_rank=rank, pp_size=1, cp_size=1, world_size=4,
                                  gpus_per_node=8, node_rank=0, enable_attention_dp=False)

        def bcast(obj):
            lst = [obj]
            dist.broadcast_object_list(lst, src=0, device=torch.device("cuda", rank))
            return lst[0]

        ar = mod.HostMailboxAllReduce.create(mapping, HIDDEN, 16, 8, bcast, dist.barrier)
        g = torch.Generator(device="cuda").manual_seed(1234 + rank)
        max_err, results = 0.0, []
        for it in range(200):
            n = [1, 2, 4, 5, 8, 16][it % 6]
            x = torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
            assert ar.supports(x)
            y = ar(x)
            ref = x.clone()
            dist.all_reduce(ref)
            max_err = max(max_err, (y.float() - ref.float()).abs().max().item())
            results.append(y.float().sum().item())
        assert not ar.has_error()
        # bit-identical across ranks
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        assert all(r == gathered[0] for r in gathered)
        # unsupported shapes are refused
        assert not ar.supports(torch.zeros(17, HIDDEN, device="cuda", dtype=torch.bfloat16))
        assert not ar.supports(torch.zeros(2, HIDDEN, device="cuda", dtype=torch.float16))
        ar.close()
        # gating
        bad = SimpleNamespace(**{**mapping.__dict__, "tp_size": 2})
        assert mod.is_supported(bad) is not None
        assert mod.is_supported(mapping, enable_attention_dp=True) is not None
        q.put((rank, None, max_err))
    except BaseException as e:  # noqa: BLE001 - reported to parent
        import traceback
        q.put((rank, traceback.format_exc(), 0.0))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_host_mailbox_allreduce_matches_nccl():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, port, q)) for r in range(4)]
    for p in procs:
        p.start()
    res = [q.get(timeout=600) for _ in range(4)]
    for p in procs:
        p.join(60)
    errs = [r for r in res if r[1]]
    assert not errs, errs[0][1]
    # bf16 sum of 4 values: rank-order fp32 sum vs NCCL differ by at most a couple of bf16 ulps
    assert max(r[2] for r in res) < 0.25, res
    print("max abs err vs NCCL:", max(r[2] for r in res))
