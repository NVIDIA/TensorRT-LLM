# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused DSpark Markov chains for full-vocabulary and vocabulary-sharded draft heads.

Weights are multiples of 1/16 in [-2/16, 2/16], so every Markov bias dot product is exact in FP32 in any
summation order and the reference (float64 dot -> FP32 -> BF16, FP32 logit addition, NaN-first and
smallest-id argmax) must match bit for bit. The chain's dedicated exchange workspace must not interact
with the model's all-reduce workspace: CUDA-graph replays mix batch sizes (so consecutive launches clear
different extents), interleave library one-shot all-reduces and cross the launch-tag wrap, every value
checked. The chain also writes the next step's input tokens as ``dspark_next_new_tokens`` forms them.
"""

import pickle
import platform
import random
import sys
import traceback
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

VOCAB, RANK_DIM, BLOCK, HIDDEN = 129280, 256, 5, 5120


def _make_inputs(batch, seed, vocab):
    """Full [B, K, vocab] logits and [B] bonus ids (identical on every rank), with ties, NaN, -0.0
    and out-of-vocabulary bonus ids."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(batch, BLOCK, vocab, generator=gen, device="cuda") * 3
    for b in range(batch):
        for k in range(BLOCK):
            mode = (seed + 7 * b + k) % 5
            row = base[b, k]
            if mode == 1:
                j = int(row.argmax())
                row[(j + vocab // 4 + 17) % vocab] = row[j]
            elif mode == 2:
                row[(seed * 31 + b) % vocab] = float("nan")
                row[(seed * 57 + 5 * b + 3) % vocab] = float("nan")
            elif mode == 3:
                row.mul_(1e-3)
            elif mode == 4:
                row.clamp_(max=0.0)
                row[(seed * 13 + b) % vocab] = -0.0
    bonus = torch.randint(0, vocab, (batch,), generator=gen, device="cuda")
    if seed % 3 == 0:
        bonus[0] = -1
    if seed % 3 == 1 and batch > 1:
        bonus[batch - 1] = vocab + 5
    return base.bfloat16(), bonus


def _reference(base, bonus, w1, w2_double):
    vocab = w1.shape[0]
    prev = bonus.clone()
    out = torch.empty(base.shape[0], BLOCK, dtype=torch.int64, device="cuda")
    for k in range(BLOCK):
        valid = (prev >= 0) & (prev < vocab)
        latent = torch.where(
            valid[:, None], w1[prev.clamp(0, vocab - 1)].double(), torch.zeros_like(w2_double[:1])
        )
        logits = base[:, k].float() + (latent @ w2_double.T).float().bfloat16().float()
        nan = torch.isnan(logits)
        best = torch.where(nan, torch.full_like(logits, float("-inf")), logits).max(1).values
        first_max = (logits == best[:, None]).int().argmax(1)
        tok = torch.where(nan.any(1), nan.int().argmax(1), first_max)
        out[:, k] = tok
        prev = tok
    return out


def _next_new_tokens(bonus, tokens, gen):
    """``dspark_next_new_tokens`` of an acceptance whose bonus tokens are ``bonus``."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
        dspark_next_new_tokens,
    )

    batch = bonus.shape[0]
    num_accepted = torch.randint(1, BLOCK + 2, (batch,), generator=gen, device="cuda").int()
    accepted = torch.randint(0, VOCAB, (batch, BLOCK + 1), generator=gen, device="cuda").int()
    accepted[torch.arange(batch, device="cuda"), num_accepted.long() - 1] = bonus.int()
    rows = torch.arange(batch, dtype=torch.int32, device="cuda")
    return dspark_next_new_tokens(accepted, tokens, rows, num_accepted)


@torch.inference_mode()
def _run(tp_size: int, fabric: bool) -> bool:
    from tensorrt_llm._torch.speculative.dspark_markov_chain import (
        MarkovWorkspace,
        markov_chain_fused,
        markov_chain_supported,
    )

    rank = tensorrt_llm.mpi_rank()
    gpus_per_node = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpus_per_node)
    try:
        mapping = Mapping(
            world_size=tp_size, tp_size=tp_size, rank=rank, gpus_per_node=gpus_per_node
        )
        workspace = MarkovWorkspace(mapping, fabric=fabric)
        # The flag word holds the launch epoch: start close to the launch-tag wrap (2^14 - 1).
        workspace._buffers[3][2] = (1 << 14) - 30
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        # The model's one-shot all-reduces: IPC within a node, MNNVL across nodes.
        strategy = AllReduceStrategy.MNNVL if mapping.is_multi_node() else AllReduceStrategy.ONESHOT
        allreduce = AllReduce(mapping=mapping, strategy=strategy, dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(1234)
        w1 = (torch.randint(-2, 3, (VOCAB, RANK_DIM), generator=gen, device="cuda") / 16).bfloat16()
        w2 = (torch.randint(-2, 3, (VOCAB, RANK_DIM), generator=gen, device="cuda") / 16).bfloat16()
        w2_double = w2.double()
        local = VOCAB // tp_size
        offset = rank * local
        w2_shard = w2[offset : offset + local].contiguous()

        def fused(base, bonus, next_tokens=True):
            shard = base[:, :, offset : offset + local].contiguous()
            supported = markov_chain_supported(shard, w2_shard, w1, workspace)
            assert supported == (
                torch.cuda.get_device_capability() != (10, 7) or shard.shape[0] <= 2
            )
            return markov_chain_fused(
                shard, w2_shard, w1, bonus, offset, VOCAB, workspace, next_tokens=next_tokens
            )

        sm107 = torch.cuda.get_device_capability() == (10, 7)
        batches = (1, 2) if sm107 else (1, 2, 4, 8)
        if sm107:
            unsupported = torch.empty(3, BLOCK, local, dtype=torch.bfloat16, device="cuda")
            assert not markov_chain_supported(unsupported, w2_shard, w1, workspace)
        base, bonus = _make_inputs(1, 99, VOCAB)
        got = fused(base, bonus, next_tokens=False)
        assert isinstance(got, torch.Tensor)
        torch.testing.assert_close(
            got.long(), _reference(base, bonus, w1, w2_double), rtol=0, atol=0
        )
        for batch in batches:
            for trial in range(3):
                base, bonus = _make_inputs(batch, 100 * batch + trial, VOCAB)
                got, nxt = fused(base, bonus)
                torch.testing.assert_close(
                    got.long(), _reference(base, bonus, w1, w2_double), rtol=0, atol=0
                )
                assert torch.equal(nxt, _next_new_tokens(bonus, got, gen))

        graphs = {}
        for batch in batches:
            shard = torch.zeros(batch, BLOCK, local, dtype=torch.bfloat16, device="cuda")
            bonus = torch.zeros(batch, dtype=torch.int64, device="cuda")
            x1 = torch.zeros(6 * batch, HIDDEN, dtype=torch.bfloat16, device="cuda")
            x2 = torch.zeros(3 * batch, HIDDEN, dtype=torch.bfloat16, device="cuda")

            def body(shard=shard, bonus=bonus, x1=x1, x2=x2):
                y1 = allreduce(x1)
                tokens, nxt = markov_chain_fused(
                    shard, w2_shard, w1, bonus, offset, VOCAB, workspace, next_tokens=True
                )
                return y1, tokens, nxt, allreduce(x2)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                body()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = body()
            graphs[batch] = (graph, shard, bonus, x1, x2, outs)

        order = random.Random(99)  # same sequence on every rank
        for it in range(60):
            batch = order.choice(sorted(graphs))
            graph, shard, bonus, x1, x2, (y1, tokens, nxt, y2) = graphs[batch]
            base, bonus_ids = _make_inputs(batch, 1000 + 37 * it + batch, VOCAB)
            shard.copy_(base[:, :, offset : offset + local])
            bonus.copy_(bonus_ids)
            gen_x = torch.Generator(device="cuda").manual_seed(it)
            xs1 = [
                torch.randn(x1.shape, generator=gen_x, device="cuda").bfloat16()
                for _ in range(tp_size)
            ]
            xs2 = [
                torch.randn(x2.shape, generator=gen_x, device="cuda").bfloat16()
                for _ in range(tp_size)
            ]
            x1.copy_(xs1[rank])
            x2.copy_(xs2[rank])
            graph.replay()
            torch.testing.assert_close(
                tokens.long(), _reference(base, bonus_ids, w1, w2_double), rtol=0, atol=0
            )
            assert torch.equal(nxt, _next_new_tokens(bonus_ids, tokens, gen))
            sum1, sum2 = xs1[0].float(), xs2[0].float()
            for r in range(1, tp_size):
                sum1 = sum1 + xs1[r].float()
                sum2 = sum2 + xs2[r].float()
            torch.testing.assert_close(y1, sum1.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(y2, sum2.bfloat16(), rtol=0, atol=0)
    except Exception:
        traceback.print_exc()
        raise
    return True


def _fabric_supported() -> bool:
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    return platform.machine().lower() in ("aarch64", "arm64") and MnnvlMemory.supports_mnnvl()


_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_TP_SIZE = 8 if _SM107 else 4
_HAS_SM103_MARKOV_OP = hasattr(torch.ops.trtllm, "dspark_markov_chain_sm103")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires one SM103 GPU",
)
@pytest.mark.skipif(not _HAS_SM103_MARKOV_OP, reason="requires the native SM103 Markov operator")
@pytest.mark.parametrize("vocab,hops", [(4104, 2), (131072, 8)])
@torch.inference_mode()
def test_sm103_markov_hop_replay(vocab: int, hops: int) -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import tp_argmax
    from tensorrt_llm._torch.speculative.dspark_markov_chain import try_unsharded_markov_chain

    gen = torch.Generator(device="cuda").manual_seed(143)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    base = torch.randn(1, hops, vocab, **options)
    w1 = torch.randn(vocab, RANK_DIM, **options)
    w2 = torch.randn(vocab, RANK_DIM, **options)
    bonus = torch.tensor([vocab - 1], device="cuda")
    parts = (vocab + tp_argmax.WORDS_PER_PART - 1) // tp_argmax.WORDS_PER_PART

    def reference() -> torch.Tensor:
        latent = torch.empty((1, RANK_DIM), dtype=torch.bfloat16, device="cuda")
        tp_argmax.masked_embedding(bonus, w1, latent)
        tokens = []
        for step in range(hops):
            bias = torch.nn.functional.linear(latent, w2)
            packet = torch.empty((1, parts, 2), dtype=torch.float32, device="cuda")
            tp_argmax.local_candidates(base[:, step], bias, 0, vocab, packet)
            token = torch.empty((1,), dtype=torch.int64, device="cuda")
            tp_argmax.global_argmax(
                packet, token, vocab, embedding_weight=w1, embedding_output=latent
            )
            tokens.append(token)
        return torch.stack(tokens, dim=1)

    output = try_unsharded_markov_chain(base, w2, w1, bonus)
    assert output is not None and output[0].dtype == torch.int32
    assert torch.equal(output[0], reference()) and output[1] is None
    op = torch.ops.trtllm.dspark_markov_chain_sm103.default
    if hops == 2:
        for next_tokens in (False, True):
            torch.library.opcheck(
                op,
                (base, w2, w1, bonus, next_tokens),
                test_utils=("test_schema", "test_faketensor"),
            )
        for unsupported_vocab in (4088, 4103):
            args = (
                base[:, :, :unsupported_vocab].contiguous(),
                w2[:unsupported_vocab],
                w1[:unsupported_vocab],
                bonus,
            )
            assert try_unsharded_markov_chain(*args) is None
            with pytest.raises(RuntimeError, match="Expected a Markov vocabulary"):
                op(*args, False)
        more_hops = base.new_empty((1, 9, vocab))
        assert try_unsharded_markov_chain(more_hops, w2, w1, bonus) is None
        with pytest.raises(RuntimeError, match="Expected 2 to 8 Markov hops"):
            op(more_hops, w2, w1, bonus, False)
        narrow = w1[:, :-1].contiguous()
        assert try_unsharded_markov_chain(base, narrow, narrow, bonus) is None
        with pytest.raises(RuntimeError, match=r"BF16 \[vocab, 256\] Markov weights"):
            op(base, narrow, narrow, bonus, False)
    assert try_unsharded_markov_chain(base.expand(2, -1, -1), w2, w1, bonus.expand(2)) is None
    if vocab == 131072:
        larger_base = torch.empty((1, hops, vocab + 8), dtype=base.dtype, device=base.device)
        larger_weights = torch.empty((vocab + 8, RANK_DIM), dtype=w1.dtype, device=w1.device)
        assert (
            try_unsharded_markov_chain(larger_base, larger_weights, larger_weights, bonus) is None
        )
        with pytest.raises(RuntimeError, match="Expected a Markov vocabulary"):
            op(larger_base, larger_weights, larger_weights, bonus, False)

    graphs = []
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = try_unsharded_markov_chain(base, w2, w1, bonus, next_tokens=True)
        assert output is not None
        graphs.append((graph, output))

    for step in range(32):
        base.normal_(generator=gen)
        if step % 4 == 0:
            bonus.fill_(-1)
            base[:, 0].fill_(-float("inf"))
            base[:, 0, 7], base[:, 0, -1] = -0.0, 0.0
        elif step % 4 == 1:
            bonus.fill_(vocab)
            base[:, 0, [9, vocab - 1]] = float("nan")
        elif step % 4 == 2:
            bonus.fill_(-1)
            base[:, 0].zero_()
            base[:, 0, -1] = torch.finfo(torch.bfloat16).tiny / 128
        else:
            bonus.fill_(step)
        graph, (tokens, next_inputs) = graphs[step % 2]
        graph.replay()
        want = reference()
        if step % 4 == 2:
            assert want[0, 0].item() == vocab - 1
        assert tokens.dtype == torch.int32 and torch.equal(tokens, want)
        assert next_inputs is not None and next_inputs.dtype == torch.int32
        assert torch.equal(next_inputs, torch.cat((bonus.view(1, 1), want), dim=1).int())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires one SM103 GPU",
)
@torch.inference_mode()
def test_sm103_markov_hop_compact_proposal() -> None:
    from tensorrt_llm._torch.models.modeling_dspark import CompactTPArgmax, VanillaMarkov
    from tensorrt_llm._torch.modules.embedding import LMHead

    vocab, hidden, hops = 4096, 16, 2
    head = LMHead(vocab, hidden, dtype=torch.bfloat16).cuda()
    markov = VanillaMarkov(vocab_size=vocab, markov_rank=RANK_DIM).cuda()
    for parameter in (*head.parameters(), *markov.parameters()):
        parameter.zero_()
    states = torch.zeros(1, hops + 1, hidden, dtype=torch.bfloat16, device="cuda")
    head.weight[19, 0] = 1.0
    states[..., 0] = 1.0
    bonus = torch.tensor([15], device="cuda")
    # W1(15) drives W2(17), then W1(17) drives W2(23).
    markov.markov_w1.weight[15, 0] = 1.0
    markov.markov_w2.weight[17, 0] = 2.0
    markov.markov_w1.weight[17, 1] = 1.0
    markov.markov_w2.weight[23, 1] = 3.0
    state = CompactTPArgmax()
    for inputs in (states[:, :hops], states):
        tokens = state.try_propose(
            head,
            markov,
            inputs,
            bonus,
            block_size=hops,
            temperature=0.0,
            return_logits=False,
            next_tokens=True,
        )
        assert tokens is not None and tokens.tolist() == [[17, 23]]
        if _HAS_SM103_MARKOV_OP and inputs.shape[1] == hops:
            assert tokens.dtype == torch.int32
            assert state.next_new_tokens is not None
            assert state.next_new_tokens.tolist() == [[15, 17, 23]]
        else:
            assert tokens.dtype == torch.int64
            assert state.next_new_tokens is None


def test_markov_exchange_uses_only_nonempty_vocabulary_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.speculative import dspark_markov_chain as markov

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=(128, 148)[device]),
    )
    num_ctas = markov._num_ctas.__wrapped__
    assert num_ctas(17, 0) == 17
    assert num_ctas(128 * 256, 0) == 128
    assert num_ctas(128 * 256 + 1, 0) == 0
    assert num_ctas(16160, 1) == 147


def test_sm107_markov_requires_tp8(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch import cute_dsl_utils
    from tensorrt_llm._torch.speculative import dspark_markov_chain as markov

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    device_supported = markov._device_supported.__wrapped__
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    assert device_supported(8)
    assert not device_supported(4)
    assert not device_supported(2)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", False)
    assert not device_supported(8)

    monkeypatch.setattr(markov, "_num_ctas", lambda vocab, device: 128)
    base = torch.empty((2, 5, 16160), device="meta", dtype=torch.bfloat16)
    w2 = torch.empty((16160, RANK_DIM), device="meta")
    w1 = torch.empty((VOCAB, RANK_DIM), device="meta")
    assert markov.markov_chain_supported(
        base, w2, w1, SimpleNamespace(nranks=8, slot_bytes=1 << 24)
    )
    assert not markov.markov_chain_supported(
        base, w2, w1, SimpleNamespace(nranks=4, slot_bytes=1 << 24)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < _TP_SIZE
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires TP4 on SM100/SM103 or TP8 on SM107",
)
@pytest.mark.parametrize("fabric", [False, True], ids=["ipc", "fabric"])
@pytest.mark.parametrize("mpi_pool_executor", [_TP_SIZE], indirect=True)
def test_dspark_markov_chain_matches_reference(mpi_pool_executor, fabric):
    if fabric and not _fabric_supported():
        pytest.skip("needs fabric-mapped (MNNVL) memory")
    tp_size = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run, *zip(*[(tp_size, fabric)] * tp_size))
    for r in results:
        assert r is True
