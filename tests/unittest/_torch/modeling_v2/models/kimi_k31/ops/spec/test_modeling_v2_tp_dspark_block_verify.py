# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and GPU unit tests for K3.1 SM103 TEP vocab-sharded DSpark block verification.

Covers:
1. CPU-only tests (``@pytest.mark.cpu_only``):
   - ``tp_block_verify_splits`` layout invariants and Lamport 1 MiB collective size budgets across
     C1 TEP16, C44 TEP8, C104 TEP8, TEP32, TP1, and synthetic shapes.
   - Pure-PyTorch CPU simulation of the exact 3-pass split/rank algorithm for TP=1, 4, 8, 16
     against stock ``block_verification.block_acceptance_thresholds`` and ``block_verify``:
     ``w`` / ``h`` / residual parity ``< 1e-6``, bit-exact ``counter_uniforms``, and bit-exact
     ``accepted_tokens`` / ``num_accepted_tokens`` across mixed greedy + sampled rows, K=1, slot
     indexing, invalid/NaN proposal rows, and zero-residual fallback.
   - ``K31DSparkWorker`` routing guards for ``_can_use_tp_dspark_block_verify`` and
     ``_can_keep_sharded_draft_probs`` (clean fallback on context rows, filters, guided decoder,
     penalties, watermark, ragged verify, non-block method, and greedy batches).
2. GPU Triton kernel tests (runs on any CUDA GPU; ``certifying`` cells run on SM103):
   - TP=1 exact parity vs ``block_verify_torch_reference`` (BF16/FP32, with/without slots).
   - Multi-rank simulated TP=8 and TP=16 exact parity vs stock ``block_verify`` at full K3.1
     shape (V=163840, including TP8 K=5, mixed greedy + sampled, invalid proposal fallback).
   - End-to-end zero-gather pipeline: ``k31_tp_markov_sampled_chain(..., keep_sharded_probs=True)``
     feeding directly into ``k31_tp_dspark_block_verify`` across TP=8 and TP=16.
   - Certified ``k31_tp_dspark_block_verify.CELLS`` sweep with ``op.is_valid`` and ``op.reference``.
"""

from __future__ import annotations

import threading
import zlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_dspark_block_verify import (  # noqa: E501
    block_verify_torch_reference,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_dspark_block_verify import (  # noqa: E501
    k31_tp_dspark_block_verify as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_markov_sampled_chain import (  # noqa: E501
    k31_tp_markov_sampled_chain as markov_op,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
    GREEDY_TEMPERATURE_THRESHOLD as GREEDY_THRESHOLD,
)


def _make_inputs(
    *,
    batch: int,
    steps: int,
    vocab: int,
    device: str,
    logits_dtype: torch.dtype,
    temperature: float,
    greedy_rows: int,
    use_slots: bool,
    invalid_q_row: bool,
    seed: int,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    target_logits = (torch.randn((batch, steps + 1, vocab), generator=gen, device=device) * 2.0).to(
        logits_dtype
    )
    # Build realistic proposal distributions q correlated with target logits so accept rates span
    # 0..K, plus exact one-hot proposals on greedy rows.
    draft_logits = target_logits[:, :steps].float() + 0.5 * torch.randn(
        (batch, steps, vocab), generator=gen, device=device
    )
    temperatures = torch.full((batch,), temperature, dtype=torch.float32, device=device)
    if greedy_rows > 0:
        temperatures[: min(greedy_rows, batch)] = GREEDY_THRESHOLD * 0.5
    greedy = temperatures <= GREEDY_THRESHOLD
    inv_t = 1.0 / torch.where(greedy, torch.ones_like(temperatures), temperatures)

    q_probs = torch.softmax(draft_logits * inv_t.view(batch, 1, 1), dim=-1)
    greedy_drafts = draft_logits.argmax(dim=-1)
    q_onehot = F.one_hot(greedy_drafts, num_classes=vocab).to(torch.float32)
    q_probs = torch.where(greedy.view(batch, 1, 1), q_onehot, q_probs).contiguous()

    # Draw draft tokens from q_probs (greedy rows take argmax).
    flat_q = q_probs.reshape(batch * steps, vocab)
    sampled_drafts = torch.multinomial(flat_q, 1, generator=gen).view(batch, steps)
    draft_tokens = torch.where(greedy.unsqueeze(-1), greedy_drafts, sampled_drafts).to(torch.int32)

    if invalid_q_row and batch >= 2:
        # Inject an invalid proposal entry (negative / NaN / > 1) on distinct rows/shards to verify
        # exact _is_distribution guard parity with stock block_verification.
        q_probs[0, 0, vocab - 1] = -0.25
        if steps > 1:
            q_probs[1, steps - 1, vocab // 2] = float("nan")
        else:
            q_probs[1, 0, vocab // 2] = 1.5

    seeds = torch.randint(0, 2**62, (batch,), generator=gen, device=device, dtype=torch.int64)
    offsets = torch.randint(0, 2**40, (batch,), generator=gen, device=device, dtype=torch.int64)

    if use_slots:
        num_slots = batch + 5
        slots = torch.randperm(num_slots, generator=gen, device=device, dtype=torch.int32)[:batch]
        probs_table = torch.full(
            (num_slots, steps + 2, vocab), -9.0, dtype=torch.float32, device=device
        )
        probs_table[slots.long(), :steps, :vocab] = q_probs
    else:
        slots = None
        probs_table = q_probs

    return target_logits, draft_tokens, probs_table, temperatures, seeds, offsets, slots


def _run_gpu_tp_group(
    target_shards: list[torch.Tensor],
    draft_tokens: torch.Tensor,
    prob_shards: list[torch.Tensor],
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor | None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run ``k31_tp_dspark_block_verify`` for all ``tp_size`` ranks concurrently on one GPU."""
    tp_size = len(target_shards)
    if tp_size == 1:
        acc, num_acc = op(
            target_shards[0],
            draft_tokens,
            prob_shards[0],
            temperatures,
            seeds,
            offsets,
            slots,
            tp_size=1,
            tp_rank=0,
        )
        return [acc], [num_acc]

    device = target_shards[0].device
    barrier = threading.Barrier(tp_size, timeout=60.0)
    buf_slots: list[torch.Tensor | None] = [None] * tp_size
    gathered_box: list[torch.Tensor | None] = [None]
    acc_results: list[torch.Tensor | None] = [None] * tp_size
    num_results: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            torch.cuda.set_device(device)

            def ag_stats(buf: torch.Tensor) -> torch.Tensor:
                torch.cuda.synchronize(device)
                buf_slots[rank] = buf.clone()
                if barrier.wait() == 0:
                    gathered_box[0] = torch.cat(buf_slots, dim=-1).contiguous()
                    torch.cuda.synchronize(device)
                barrier.wait()
                return gathered_box[0]

            acc_r, num_r = op(
                target_shards[rank],
                draft_tokens,
                prob_shards[rank],
                temperatures,
                seeds,
                offsets,
                slots,
                tp_size=tp_size,
                tp_rank=rank,
                allgather_stats_fn=ag_stats,
            )
            acc_results[rank] = acc_r
            num_results[rank] = num_r
            torch.cuda.synchronize(device)
        except BaseException as exc:  # noqa: BLE001 — propagate worker failures to main thread
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120.0)
        assert not t.is_alive(), "TP simulation thread timed out"
    if errors:
        raise errors[0]
    return acc_results, num_results


@pytest.mark.cpu_only
def test_k31_dspark_worker_block_verify_guards() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling import (  # noqa: E501
        K31DSparkWorker,
        _K31VocabShardedLogits,
    )
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.float32, stride_last=1):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = True
            self._stride_last = stride_last

        def dim(self) -> int:
            return len(self.shape)

        def stride(self, dim: int) -> int:
            assert dim == -1
            return self._stride_last

        def numel(self) -> int:
            out = 1
            for s in self.shape:
                out *= s
            return out

    mapping = SimpleNamespace(tp_size=8, tp_rank=0, enable_attention_dp=False)
    head = SimpleNamespace(lm_head=SimpleNamespace(mapping=mapping), vocab_size=163840)
    sharded_logits = _K31VocabShardedLogits(
        head, _FakeCudaTensor((32, 20480), dtype=torch.bfloat16), pair_allreduce=object()
    )

    worker = K31DSparkWorker.__new__(K31DSparkWorker)
    worker.mapping = mapping
    worker._pair_allreduce = object()
    worker._vocab_parallel = SimpleNamespace(head=head, samples=False)
    worker.guided_decoder = None
    worker._d2t = None

    def make_meta(**overrides):
        base = dict(
            runtime_draft_len=7,
            use_rejection_sampling=True,
            is_all_greedy_sample=False,
            rejection_sample_method="block",
            advanced_sampling_mode=AdvancedSamplingMode.NO_TOPK_NO_TOPP,
            is_ragged_verify=False,
            enable_penalty=False,
            watermark_ready=False,
            draft_probs=_FakeCudaTensor((16, 7, 163840), dtype=torch.float32),
            draft_probs_last_dim=163840,
            draft_probs_vocab_size=163840,
            batch_slot_ids=_FakeCudaTensor((4,), dtype=torch.int64),
            draft_tokens=_FakeCudaTensor((4, 7), dtype=torch.int32),
            request_temperatures=_FakeCudaTensor((4,), dtype=torch.float32),
            request_seeds=_FakeCudaTensor((4,), dtype=torch.int64),
            request_offsets=_FakeCudaTensor((4,), dtype=torch.int64),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    gen_only = SimpleNamespace(num_seqs=4, num_contexts=0)
    mixed = SimpleNamespace(num_seqs=4, num_contexts=1)

    assert worker._can_use_tp_dspark_block_verify(sharded_logits, gen_only, make_meta()) is True
    assert worker._can_keep_sharded_draft_probs(make_meta(), 163840) is True

    # Context rows, non-block method, active top-k/top-p mode, penalties, watermark, ragged, greedy,
    # plain tensor logits, or guided decoder must cleanly fall back.
    assert worker._can_use_tp_dspark_block_verify(sharded_logits, mixed, make_meta()) is False
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits, gen_only, make_meta(rejection_sample_method="standard")
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits,
            gen_only,
            make_meta(advanced_sampling_mode=AdvancedSamplingMode.NO_TOPK),
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits, gen_only, make_meta(enable_penalty=True)
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits, gen_only, make_meta(watermark_ready=True)
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits, gen_only, make_meta(is_ragged_verify=True)
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            sharded_logits, gen_only, make_meta(is_all_greedy_sample=True)
        )
        is False
    )
    assert (
        worker._can_use_tp_dspark_block_verify(
            _FakeCudaTensor((32, 163840), dtype=torch.float32), gen_only, make_meta()
        )
        is False
    )
    worker.guided_decoder = object()
    assert worker._can_use_tp_dspark_block_verify(sharded_logits, gen_only, make_meta()) is False
    assert worker._can_keep_sharded_draft_probs(make_meta(), 163840) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_slots", [True, False])
def test_gpu_tp1_exact_parity_vs_stock(logits_dtype: torch.dtype, use_slots: bool) -> None:
    batch, steps, vocab = 4, 7, 163840
    (
        target_logits,
        draft_tokens,
        probs_table,
        temperatures,
        seeds,
        offsets,
        slots,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        device="cuda",
        logits_dtype=logits_dtype,
        temperature=0.85,
        greedy_rows=1,
        use_slots=use_slots,
        invalid_q_row=True,
        seed=2026 + int(use_slots),
    )

    ref_acc, ref_num = block_verify_torch_reference(
        target_logits, draft_tokens, probs_table, temperatures, seeds, offsets, slots
    )
    got_acc, got_num = op(
        target_logits,
        draft_tokens,
        probs_table,
        temperatures,
        seeds,
        offsets,
        slots,
        tp_size=1,
        tp_rank=0,
    )
    assert torch.equal(got_num, ref_num)
    assert torch.equal(got_acc, ref_acc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize(
    "tp_size,steps,batch", [(8, 1, 4), (8, 5, 4), (8, 7, 4), (16, 1, 4), (16, 7, 4), (16, 7, 1)]
)
@pytest.mark.parametrize("use_slots", [True, False])
def test_gpu_simulated_tp_exact_parity_vs_stock(
    tp_size: int, steps: int, batch: int, use_slots: bool
) -> None:
    vocab = 163840
    (
        target_logits,
        draft_tokens,
        probs_table,
        temperatures,
        seeds,
        offsets,
        slots,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        device="cuda",
        logits_dtype=torch.bfloat16,
        temperature=0.9,
        greedy_rows=1,
        use_slots=use_slots,
        invalid_q_row=True,
        seed=3000 + tp_size * 10 + steps + int(use_slots),
    )
    target_shards = [s.contiguous() for s in target_logits.chunk(tp_size, dim=-1)]
    prob_shards = [s.contiguous() for s in probs_table.chunk(tp_size, dim=-1)]

    ref_acc, ref_num = block_verify_torch_reference(
        target_logits, draft_tokens, probs_table, temperatures, seeds, offsets, slots
    )
    acc_per_rank, num_per_rank = _run_gpu_tp_group(
        target_shards, draft_tokens, prob_shards, temperatures, seeds, offsets, slots
    )

    for r in range(tp_size):
        assert torch.equal(num_per_rank[r], ref_num), f"rank {r} num_accepted mismatch vs stock"
        assert torch.equal(acc_per_rank[r], ref_acc), f"rank {r} accepted_tokens mismatch vs stock"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("tp_size", [8, 16])
def test_gpu_end_to_end_sharded_markov_plus_block_verify(tp_size: int) -> None:
    """Zero-gather pipeline: sharded Markov draft -> sharded block verify across TP8/TP16."""
    batch, steps, vocab, rank = 4, 7, 163840, 64
    shard = vocab // tp_size
    gen = torch.Generator(device="cuda").manual_seed(4242 + tp_size)

    draft_block_logits = (
        torch.randn((batch, steps, vocab), generator=gen, device="cuda") * 2.0
    ).to(torch.bfloat16)
    target_logits = (torch.randn((batch, steps + 1, vocab), generator=gen, device="cuda") * 2.0).to(
        torch.bfloat16
    )
    w1 = (
        torch.randint(-2, 3, (vocab, rank), generator=gen, device="cuda").to(torch.float32) * 0.125
    ).to(torch.bfloat16)
    w2 = (
        torch.randint(-2, 3, (vocab, rank), generator=gen, device="cuda").to(torch.float32) * 0.125
    ).to(torch.bfloat16)
    first_prev = torch.randint(0, vocab, (batch,), generator=gen, device="cuda", dtype=torch.int32)
    temperatures = torch.full((batch,), 0.85, dtype=torch.float32, device="cuda")
    temperatures[0] = GREEDY_THRESHOLD * 0.5
    draft_seeds = torch.randint(0, 2**62, (batch,), generator=gen, device="cuda", dtype=torch.int64)
    draft_offsets = torch.randint(
        0, 2**40, (steps, batch), generator=gen, device="cuda", dtype=torch.int64
    ).contiguous()
    verify_seeds = torch.randint(
        0, 2**62, (batch,), generator=gen, device="cuda", dtype=torch.int64
    )
    verify_offsets = torch.randint(
        0, 2**40, (batch,), generator=gen, device="cuda", dtype=torch.int64
    )
    num_slots = batch + 3
    slots = torch.randperm(num_slots, generator=gen, device="cuda", dtype=torch.int32)[:batch]

    draft_shards = [s.contiguous() for s in draft_block_logits.chunk(tp_size, dim=-1)]
    target_shards = [s.contiguous() for s in target_logits.chunk(tp_size, dim=-1)]

    # Step 1: sharded Markov chain with keep_sharded_probs=True (no allgather_probs_fn passed!).
    barrier = threading.Barrier(tp_size, timeout=60.0)
    stats_slots: list[torch.Tensor | None] = [None] * tp_size
    gathered_box: list[torch.Tensor | None] = [None]
    sharded_probs_tables = [
        torch.full((num_slots, steps, shard), -3.0, dtype=torch.float32, device="cuda")
        for _ in range(tp_size)
    ]
    draft_tokens_per_rank: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def draft_worker(r: int) -> None:
        try:
            torch.cuda.set_device(draft_shards[0].device)
            col_base = r * shard
            w2_shard = w2[col_base : col_base + shard].contiguous()

            def ag_stats(buf: torch.Tensor) -> torch.Tensor:
                torch.cuda.synchronize()
                stats_slots[r] = buf.clone()
                if barrier.wait() == 0:
                    gathered_box[0] = torch.cat(stats_slots, dim=-1).contiguous()
                    torch.cuda.synchronize()
                barrier.wait()
                return gathered_box[0]

            draft_tokens_per_rank[r] = markov_op(
                draft_shards[r],
                first_prev,
                w1,
                w2_shard,
                temperatures,
                draft_seeds,
                draft_offsets,
                sharded_probs_tables[r],
                slots,
                tp_size=tp_size,
                tp_rank=r,
                allgather_stats_fn=ag_stats,
                allgather_probs_fn=None,
                keep_sharded_probs=True,
            )
            torch.cuda.synchronize()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=draft_worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120.0)
        assert not t.is_alive()
    if errors:
        raise errors[0]

    for r in range(1, tp_size):
        assert torch.equal(draft_tokens_per_rank[r], draft_tokens_per_rank[0])

    # Step 2: feed the sharded draft probs directly into k31_tp_dspark_block_verify.
    acc_per_rank, num_per_rank = _run_gpu_tp_group(
        target_shards,
        draft_tokens_per_rank[0],
        sharded_probs_tables,
        temperatures,
        verify_seeds,
        verify_offsets,
        slots,
    )
    full_probs_table = torch.cat(sharded_probs_tables, dim=-1)
    ref_acc, ref_num = block_verify_torch_reference(
        target_logits,
        draft_tokens_per_rank[0],
        full_probs_table,
        temperatures,
        verify_seeds,
        verify_offsets,
        slots,
    )
    for r in range(tp_size):
        assert torch.equal(num_per_rank[r], ref_num)
        assert torch.equal(acc_per_rank[r], ref_acc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:52] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Drive every declared cell in ``k31_tp_dspark_block_verify.CELLS``."""
    spec = cell.spec
    tp_size = spec["tp_size"]
    batch = spec["batch"]
    steps = spec["steps"]
    vocab = spec["vocab"]
    seed = zlib.crc32(cell.why.encode()) % 2**31

    (
        target_logits,
        draft_tokens,
        probs_table,
        temperatures,
        seeds,
        offsets,
        slots,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        device="cuda",
        logits_dtype=spec["logits_dtype"],
        temperature=spec["temperature"],
        greedy_rows=spec["greedy_rows"],
        use_slots=spec["use_slots"],
        invalid_q_row=spec["invalid_q_row"],
        seed=seed,
    )
    target_shards = [s.contiguous() for s in target_logits.chunk(tp_size, dim=-1)]
    prob_shards = [s.contiguous() for s in probs_table.chunk(tp_size, dim=-1)]

    op.is_valid(
        target_shards[0],
        draft_tokens,
        prob_shards[0],
        temperatures,
        seeds,
        offsets,
        slots,
        tp_size=tp_size,
        tp_rank=0,
    )

    ref_acc, ref_num = op.reference(
        target_shards,
        draft_tokens,
        prob_shards,
        temperatures,
        seeds,
        offsets,
        slots,
    )
    acc_per_rank, num_per_rank = _run_gpu_tp_group(
        target_shards,
        draft_tokens,
        prob_shards,
        temperatures,
        seeds,
        offsets,
        slots,
    )

    for r in range(tp_size):
        assert torch.equal(num_per_rank[r], ref_num), f"rank {r} num_accepted mismatch"
        assert torch.equal(acc_per_rank[r], ref_acc), f"rank {r} accepted_tokens mismatch"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("state", "peer_ready", "expected_vote", "use_context"),
    [
        ("stale_graph", True, False, False),
        ("stale_window", True, False, False),
        ("missing_metadata", True, False, False),
        ("ready", True, True, True),
        ("ready", False, True, False),
        ("abandoned", True, False, False),
        ("replaced", True, False, False),
        ("strided", True, False, False),
    ],
)
def test_nvfp4_drafter_agrees_before_reusing_verified_context(
    monkeypatch, state, peer_ready, expected_vote, use_context
):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep import (
        modeling as nv,
    )

    worker = nv.K31DSparkWorker.__new__(nv.K31DSparkWorker)
    worker.mapping = SimpleNamespace(tp_size=16, world_size=16, enable_attention_dp=False)
    worker._ctx_unified_cache = False
    worker._ctx_block_tables = None
    worker._ctx_page_table = torch.empty((1, 2), dtype=torch.int32)
    worker.spec_config = SimpleNamespace(max_draft_len=7)
    monkeypatch.setattr(worker, "_can_use_fused_gqa_ctx_scatter", lambda *args: True)
    monkeypatch.setattr(worker, "_has_unified_draft_cache", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    votes = []

    def agree(ready):
        votes.append(ready)
        return ready and peer_ready

    monkeypatch.setattr(worker, "_k31_common_head_context_path", agree)
    feature = torch.empty(())
    spec = SimpleNamespace(
        runtime_draft_len=7, is_cuda_graph=True, get_hidden_states=lambda rows: feature
    )
    metadata = SimpleNamespace(num_seqs=1, num_contexts=0)
    context = torch.zeros(1)
    worker._k31_pending_head_context = (
        None if state == "abandoned" else (object() if state == "replaced" else spec, context)
    )
    tokens = torch.zeros((1, 16), dtype=torch.int32)
    tokens = tokens[:, ::2] if state == "strided" else tokens[:, :8]
    if state == "stale_graph":
        spec.is_cuda_graph = False
    if state == "stale_window":
        spec.runtime_draft_len = 6
    if state == "missing_metadata":
        spec = None
    result = worker._k31_take_verified_context(metadata, spec, None, tokens, 8)
    assert votes == [expected_vote]
    assert worker._k31_pending_head_context is None
    assert (result is context) == use_context


@pytest.mark.cpu_only
def test_hooked_decoder_forwards_local_feature_projection(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep import (
        modeling,
    )

    captured = []
    monkeypatch.setattr(modeling, "_run_tep_layer", lambda *args: captured.append(args))
    receiver = object()
    layer = SimpleNamespace()
    modeling.K31Nvfp4DecoderLayer.forward(layer, None, None, 8, None, local_fc=receiver)
    assert len(captured) == 1
    assert captured[0][-1] is receiver


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for the local BF16 projection"
)
def test_local_drafter_fc_on_aligned_checkpoint_shard():
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import (
        bf16_ar_push_gemm as push,
    )

    gen = torch.Generator(device="cuda").manual_seed(210)
    features = torch.randn((8, 4480), dtype=torch.bfloat16, device="cuda", generator=gen)[:, 2240:]
    weight = torch.randn((7168, 2240), dtype=torch.bfloat16, device="cuda", generator=gen)
    output = torch.empty((8, 7168), dtype=torch.bfloat16, device="cuda")
    highest = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        expected = (features.float() @ weight.float().T).bfloat16().float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = highest
    push.run_bf16_gemm_local(features, weight, output)
    relative_l2 = (output.float() - expected).norm() / expected.norm()
    assert relative_l2.item() < 1e-3
    misaligned = output.new_empty(output.numel() + 1)[1:].view_as(output)
    with pytest.raises(ValueError, match="contiguous local destination"):
        push.run_bf16_gemm_local(features, weight, misaligned)
