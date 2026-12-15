# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-rank host-mailbox all-reduce op: its CELLS against NCCL and its own reference, the fallback
above max_tokens, the guard."""

import importlib
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_MOD = (
    "tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4."
    "ops.comm.host_mailbox_allreduce"
)
HIDDEN = 5120


def _worker(rank, port, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", rank=rank, world_size=4, device_id=torch.device("cuda", rank)
        )
        mod = importlib.import_module(_MOD)
        mapping = SimpleNamespace(
            tp_size=4,
            tp_rank=rank,
            pp_size=1,
            cp_size=1,
            world_size=4,
            gpus_per_node=8,
            node_rank=0,
            enable_attention_dp=False,
        )

        def bcast(obj):
            lst = [obj]
            dist.broadcast_object_list(lst, src=0, device=torch.device("cuda", rank))
            return lst[0]

        def nccl_sum(x):
            y = x.clone()
            dist.all_reduce(y)
            return y

        op = mod.host_mailbox_allreduce
        box = mod.HostMailbox.create(mapping, HIDDEN, 16, 8, bcast, dist.barrier, nccl_sum)
        g = torch.Generator(device="cuda").manual_seed(1234 + rank)
        max_err, results = 0.0, []
        sizes = [c.spec["rows"] for c in op.CELLS] + [2, 4, 8]
        for it in range(200):
            n = sizes[it % len(sizes)]
            x = torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
            op.is_valid(x, box)
            y = op(x, box)
            ref = nccl_sum(x)
            max_err = max(max_err, (y.float() - ref.float()).abs().max().item())
            # the op's own reference: the rank-order fp32 sum of the group's inputs, exact for n <= max_tokens
            xs = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(xs, x)
            own = op.reference(xs, box)
            if n <= 16:
                assert torch.equal(y, own), (n, (y.float() - own.float()).abs().max().item())
            results.append(y.float().sum().item())
        assert not box.has_error()
        # bit-identical across ranks
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        assert all(r == gathered[0] for r in gathered)
        # the guard refuses a dtype the kernel would misread
        with pytest.raises(AssertionError, match="BF16"):
            op.is_valid(torch.zeros(2, HIDDEN, device="cuda", dtype=torch.float16), box)
        box.close()
        # gating
        bad = SimpleNamespace(**{**mapping.__dict__, "tp_size": 2})
        assert mod.is_supported(bad) is not None
        assert mod.is_supported(mapping, enable_attention_dp=True) is not None
        q.put((rank, None, max_err))
    except BaseException:  # noqa: BLE001 - reported to parent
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
