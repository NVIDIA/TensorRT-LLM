# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM107 fused DSpark draft head + Markov chain (``bf16_head_markov``) over a vocabulary-sharded TP group."""

import pickle
import platform
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

LOCAL, HIDDEN, RANK_DIM = 16160, 5120, 256


def _sixteenths(gen, *shape):
    return (torch.randint(-2, 3, shape, generator=gen, device="cuda") / 16).bfloat16()


def _reference(x, head, w1, w2, bonus):
    """Tokens of the head GEMM then the Markov chain: float64 dots (exact here) rounded to FP32 then BF16, FP32 sum,
    NaN-free argmax with ties to the smaller id; ``bonus`` outside the vocabulary embeds as zeros."""
    vocab = head.shape[0]
    base = (x.double() @ head.double().T).float().bfloat16().float()
    w2d = w2.double()
    prev = int(bonus)
    out = []
    for k in range(x.shape[0]):
        latent = (
            w1[prev].double()
            if 0 <= prev < vocab
            else torch.zeros(RANK_DIM, dtype=torch.float64, device="cuda")
        )
        logits = base[k] + (w2d @ latent).float().bfloat16().float()
        prev = int((logits == logits.max()).int().argmax())
        out.append(prev)
    return torch.tensor(out, dtype=torch.int32, device="cuda")


@torch.inference_mode()
def _run(tp_size: int, fabric: bool = False, tep16: bool = False) -> bool:
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import bf16_head_markov as markov
    from tensorrt_llm._torch.speculative.dspark_markov_chain import (
        MarkovWorkspace,
        markov_chain_fused,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    try:
        mapping = Mapping(
            world_size=tp_size, tp_size=tp_size, rank=rank, gpus_per_node=torch.cuda.device_count()
        )
        workspace = MarkovWorkspace(mapping, fabric=fabric)
        # A fabric workspace on SM107 carries the multicast view (both kernels push through it).
        assert workspace.mcast == fabric
        # The flag word holds the launch epoch: start close to the launch-tag wrap (2^14 - 1).
        workspace._buffers[3][2] = (1 << 14) - 12
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        vocab, offset = tp_size * LOCAL, rank * LOCAL
        gen = torch.Generator(device="cuda").manual_seed(
            4100
        )  # the same full weights on every rank
        head_full = _sixteenths(gen, vocab, HIDDEN)
        w1 = _sixteenths(gen, vocab, RANK_DIM)
        w2_full = _sixteenths(gen, vocab, RANK_DIM)
        head = head_full[offset : offset + LOCAL].contiguous()
        w2 = w2_full[offset : offset + LOCAL].contiguous()
        table = workspace.launch_table("fused draft head + Markov chain")

        def fused(x, bonus, next_tokens):
            return markov.markov_head(
                x, head, w2, w1, bonus, table, rank=rank, nranks=tp_size, vocab_offset=offset, vocab=vocab,
                mcast=workspace.mcast, slot_bytes=workspace.slot_bytes, next_tokens=next_tokens, tep16=tep16,
            )  # fmt: skip

        def inputs(m, seed):
            g = torch.Generator(device="cuda").manual_seed(seed)
            x = _sixteenths(g, m, HIDDEN)
            bonus = torch.randint(0, vocab, (1,), generator=g, device="cuda")
            if seed % 4 == 1:
                bonus.fill_(-1)
            elif seed % 4 == 2:
                bonus.fill_(vocab + 3)
            return x, bonus

        for mirror in (False, True):
            if mirror:
                # The die-local copy of the shard: the same values, each SM reading its own die's rows.
                assert (
                    markov.prepare_head(head) is not None
                    or markov.die_topology(head.device.index) is None
                )
            for m in (5, 2, 6, 8):
                for seed in range(3):
                    x, bonus = inputs(m, 1000 * m + seed + 7 * mirror)
                    want = _reference(x, head_full, w1, w2_full, bonus)
                    got = fused(x, bonus, False)
                    assert got is not None and got.shape == (1, m)
                    assert torch.equal(got[0], want), (mirror, m, seed)
                    got, nxt = fused(x, bonus, True)
                    assert torch.equal(got[0], want)
                    assert int(nxt[0, 0]) == int(bonus) and torch.equal(nxt[0, 1:], want)
        # Declines (nothing launched) outside its shapes.
        x, bonus = inputs(5, 3)
        assert fused(x[:1], bonus, False) is None
        assert fused(torch.cat([x, x]), bonus, False) is None

        # Graph replays: the fused launch, the chain on the same workspace, the fused launch again.
        m = 5
        x, bonus = inputs(m, 11)
        x2, bonus2 = inputs(m, 12)
        base2 = torch.empty(1, m, LOCAL, dtype=torch.bfloat16, device="cuda")

        def body():
            a = fused(x, bonus, True)
            base2.copy_((x2.float() @ head.float().T).bfloat16().unsqueeze(0))
            b = markov_chain_fused(base2, w2, w1, bonus2, offset, vocab, workspace)
            c = fused(x2, bonus2, False)
            return a, b, c

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            body()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (a_tok, a_nxt), b_tok, c_tok = body()
        for replay in range(6):
            nx, nb = inputs(m, 50 + replay)
            nx2, nb2 = inputs(m, 80 + replay)
            x.copy_(nx), bonus.copy_(nb), x2.copy_(nx2), bonus2.copy_(nb2)
            graph.replay()
            torch.cuda.synchronize()
            want_a, want_c = (
                _reference(x, head_full, w1, w2_full, bonus),
                _reference(x2, head_full, w1, w2_full, bonus2),
            )
            assert torch.equal(a_tok[0], want_a) and torch.equal(a_nxt[0, 1:], want_a)
            assert torch.equal(b_tok[0].int(), want_c) and torch.equal(c_tok[0], want_c), replay
    except Exception:
        traceback.print_exc()
        raise
    return True


def _fabric_supported() -> bool:
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    return platform.machine().lower() in ("aarch64", "arm64") and MnnvlMemory.supports_mnnvl()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability() != (10, 7),
    reason="needs 2 SM107 GPUs",
)
@pytest.mark.parametrize("tep16", [False, True], ids=["tp", "tep16_schedule"])
@pytest.mark.parametrize("fabric", [False, True], ids=["ipc", "fabric_mcast"])
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_markov_head_matches_reference(mpi_pool_executor, fabric, tep16):
    if fabric and not _fabric_supported():
        pytest.skip("needs fabric-mapped (MNNVL) memory")
    tp_size = mpi_pool_executor.num_workers
    for r in mpi_pool_executor.map(_run, *zip(*[(tp_size, fabric, tep16)] * tp_size)):
        assert r is True
