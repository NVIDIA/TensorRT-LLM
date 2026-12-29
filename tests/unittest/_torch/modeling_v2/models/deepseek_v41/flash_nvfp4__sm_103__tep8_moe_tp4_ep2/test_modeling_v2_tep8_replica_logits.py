# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 low-latency LM head of the NVFP4 tep8 target: each of the 16 ranks projects its replica's half of its TP8
vocabulary shard, and every rank gets the 16 halves in vocabulary order: the head's logits.

One GPU emulates the 16 ranks' peer-memory gather, as `test_modeling_v2_tep8_peer_logits.py` does for eight: every
rank has its own buffer and stream. The multicast gather that replaces it on a real group has its own 16-rank test.
"""

import pytest
import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling import (
    _REPLICA_SHARD_BYTES,
    _ReplicaLogits,
)
from tensorrt_llm._torch.speculative.head16 import half_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NRANKS, REPLICA_TP, HIDDEN, VOCAB = 16, 8, 5120, 129280
SHARD = VOCAB // REPLICA_TP
HALF = SHARD // 2
# A batch-one step's verify rows and draft block (DSpark k5), the shapes the target compiles at load.
SHAPES = ((6, HIDDEN), (1, 5, HIDDEN))


@torch.inference_mode()
@pytest.mark.parametrize("rows", [(6,), (1, 5)], ids=["verify_rows", "draft_block"])
def test_every_rank_gets_the_vocabulary_in_order(rows):
    size = LowLatencyAllGather.buffer_bytes(NRANKS, _REPLICA_SHARD_BYTES)
    buffers = [torch.zeros(size // 8, dtype=torch.int64, device="cuda") for _ in range(NRANKS)]
    ptrs = [b.data_ptr() for b in buffers]
    gen = torch.Generator(device="cpu").manual_seed(16)
    weight = (torch.randn(VOCAB, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16).cuda()
    x = (torch.randn(*rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    # World rank 8 p + r (replica p, replica rank r) holds TP8 shard r; its gather rank is vocabulary half 2 r + p.
    heads, shards = {}, {}
    for world in range(NRANKS):
        replica, rank = divmod(world, REPLICA_TP)
        first, half = half_rows(SHARD, replica)
        assert half == HALF
        gather = LowLatencyAllGather(2 * rank + replica, NRANKS, ptrs, _REPLICA_SHARD_BYTES)
        heads[gather.rank] = (
            _ReplicaLogits(gather, first, half, SHAPES),
            weight[rank * SHARD : (rank + 1) * SHARD],
        )
    for s in range(NRANKS):
        shards[s] = torch.nn.functional.linear(x, weight[s * HALF : (s + 1) * HALF]).view(-1, HALF)
    want = torch.cat([shards[s] for s in range(NRANKS)], dim=-1).view(*rows, VOCAB)
    # The halves are the head's logits up to the GEMM's summation order.
    torch.testing.assert_close(
        want.float(), torch.nn.functional.linear(x, weight).float(), rtol=2e-2, atol=2e-2
    )
    streams = [torch.cuda.Stream() for _ in range(NRANKS)]
    torch.cuda.synchronize()
    # Each round runs one rank's head and gathers the other ranks' precomputed halves: on one GPU a spinning gather
    # would keep a later rank's projection from launching. Consecutive rounds alternate the gather's slots. The peers'
    # grids are capped so that all 16 launches stay resident on one GPU while they spin.
    for s in range(NRANKS):
        outs = []
        head, shard_weight = heads[s]
        with torch.cuda.stream(streams[s]):
            outs.append(head(x, shard_weight))
        for peer in range(NRANKS):
            if peer != s:
                with torch.cuda.stream(streams[peer]):
                    gathered = heads[peer][0].workspace.gather(shards[peer], max_programs=4)
                    outs.append(gathered.view(*rows, VOCAB))
        torch.cuda.synchronize()
        for got in outs:
            assert got.shape == want.shape
            assert torch.equal(got, want)
    # Another shape declines, so the head keeps its replica's gather.
    assert (
        heads[0][0](torch.zeros(2, HIDDEN, dtype=torch.bfloat16, device="cuda"), heads[0][1])
        is None
    )
