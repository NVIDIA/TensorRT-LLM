# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NVFP4 tep8 target's peer-memory gather of the LM head's vocabulary shards.

Every rank's `LMHead` with the gather installed must return what the stock all-gather does: all ranks' shards side by
side in rank order, bit for bit, for the verify rows and the draft block. One GPU emulates the group, as in
`tests/unittest/_torch/distributed/test_ll_allgather.py`: every rank has its own buffer, head and stream.
"""

import pytest
import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling import (
    _PeerLogits,
)
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NRANKS, HIDDEN, VOCAB = 8, 5120, 129280
SHARD = VOCAB // NRANKS
# A batch-one step's verify rows and draft block (DSpark k5), the shapes the target compiles at load.
SHAPES = ((6, SHARD), (1, 5, SHARD))


@torch.inference_mode()
@pytest.mark.parametrize("rows", [(6,), (1, 5)], ids=["verify_rows", "draft_block"])
def test_every_rank_gets_every_shard_in_rank_order(rows):
    shard_bytes = 6 * SHARD * 2
    size = LowLatencyAllGather.buffer_bytes(NRANKS, shard_bytes)
    buffers = [torch.zeros(size // 8, dtype=torch.int64, device="cuda") for _ in range(NRANKS)]
    ptrs = [b.data_ptr() for b in buffers]
    gen = torch.Generator(device="cpu").manual_seed(41)
    heads, gathers = [], []
    for rank in range(NRANKS):
        head = LMHead(
            VOCAB, HIDDEN, dtype=torch.bfloat16,
            mapping=Mapping(world_size=NRANKS, tp_size=NRANKS, rank=rank),
            tensor_parallel_mode=TensorParallelMode.COLUMN, gather_output=True,
            reduce_output=False,  # no AllReduce workspace: one GPU emulates the eight ranks
        ).cuda()  # fmt: skip
        assert head.weight.shape == (SHARD, HIDDEN)
        head.weight.copy_(torch.randn(SHARD, HIDDEN, generator=gen).to(torch.bfloat16) * 0.05)
        gather = _PeerLogits(LowLatencyAllGather(rank, NRANKS, ptrs, shard_bytes), SHAPES)
        head.enable_logits_gather_op(gather)
        heads.append(head)
        gathers.append(gather)
    x = (torch.randn(*rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    shards = [head.local_logits(x) for head in heads]
    want = torch.cat(shards, dim=-1)
    assert want.shape == (*rows, VOCAB)
    streams = [torch.cuda.Stream() for _ in range(NRANKS)]
    torch.cuda.synchronize()
    # Each round runs one rank's head and gathers the other ranks' precomputed shards: on one GPU a spinning gather
    # would keep a later rank's projection from launching. Consecutive rounds alternate the gather's slots.
    for rank in range(NRANKS):
        outs = []
        with torch.cuda.stream(streams[rank]):
            outs.append(heads[rank](x))
        for peer in range(NRANKS):
            if peer != rank:
                with torch.cuda.stream(streams[peer]):
                    outs.append(gathers[peer](shards[peer]))
        torch.cuda.synchronize()
        for got in outs:
            assert got.shape == want.shape
            assert torch.equal(got, want)
