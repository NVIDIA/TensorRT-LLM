# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused DSpark acceptance / next-token / draft-block-input launches against the eager paths
they replace."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
    dspark_accept_prepare,
    dspark_capture_mean,
    dspark_draft_block_inputs,
    dspark_next_new_tokens,
)
from tensorrt_llm._torch.models.modeling_dspark import (
    DSv4DSparkDraftModel,
    _prepare_dspark_attention_rope,
    build_draft_input_ids,
    precompute_dspark_freqs_cis,
)
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _StubWorker(SpecWorkerBase):
    """Acceptance on given target tokens (the sampler is stubbed out)."""

    _fused_accept = DSv4DSparkWorker._fused_accept

    def __init__(self, target_tokens, force):
        super().__init__()
        self._target_tokens = target_tokens
        self.force_num_accepted_tokens = force

    @property
    def max_draft_len(self) -> int:
        return 8

    def _forward_impl(self, *args, **kwargs):
        raise NotImplementedError

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        return self._target_tokens


@pytest.mark.parametrize("force", [0.0, 2.51])
def test_fused_accept_matches_eager_path(force):
    """Strict acceptance (with the forced counts) on greedy logits, whose argmax the fused path
    takes itself: ties to the lowest column, -0.0 == 0.0, the first NaN wins, padded rows."""
    K, num_gens, vocab = 5, 4, 129280
    torch.manual_seed(int(force * 10))
    rows = num_gens * (K + 1)
    logits = torch.empty((rows, vocab + 64), dtype=torch.bfloat16, device="cuda")[:, :vocab]
    logits.copy_(torch.randint(-3, 4, (rows, vocab)))
    logits[1] = -1.0
    logits[1, 3], logits[1, 7] = -0.0, 0.0
    logits[2, [9, 300]] = float("nan")
    target = torch.argmax(logits, dim=-1)
    draft = target.view(num_gens, K + 1)[:, :K].clone().to(torch.int32)
    # Partial matches: request g keeps g % (K + 1) leading draft tokens.
    for g in range(num_gens):
        draft[g, g % (K + 1) :] += 1
    spec = SimpleNamespace(
        runtime_draft_len=K,
        draft_tokens=draft.reshape(-1),
        is_ragged_verify=False,
        is_cuda_graph=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
    )
    attn = SimpleNamespace(num_seqs=num_gens, num_contexts=0)
    eager, fused = _StubWorker(target, force), _StubWorker(target, force)
    # Later steps see the RNG counter the earlier ones advanced.
    mask = torch.tensor([False, False, True, True], device="cuda") if force else None
    for real_rows in (None, mask, None):
        spec.real_draft_rows = real_rows
        want = eager.sample_and_accept_draft_tokens(logits, attn, spec)
        got = fused._fused_accept(logits, attn, spec)
        if real_rows is not None:
            assert got[1][:2].tolist() == [1, 2]
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and torch.equal(g, w)


def test_next_new_tokens_matches_eager_path():
    batch, k = 3, 5
    torch.manual_seed(batch * 100 + k)
    accepted = torch.randint(-(1 << 30), 1 << 30, (batch + 2, k + 1), dtype=torch.int32).cuda()
    draft = torch.randint(-(1 << 30), 1 << 30, (batch, k), dtype=torch.int32).cuda()
    accepted = accepted.t().contiguous().t()  # column-major rows
    draft = torch.cat([draft, draft], dim=1)[:, :k]  # row stride 2k
    # 0 accepted tokens index column -1, which wraps to the last column.
    num_accepted = torch.randint(0, k + 2, (batch,), dtype=torch.int32).cuda()
    orders = (
        torch.arange(batch + 3, dtype=torch.int32),
        torch.randperm(batch + 2)[:batch].to(torch.int32),
    )
    for batch_indices in orders:
        batch_indices = batch_indices.cuda()
        want = SpecWorkerBase._prepare_next_new_tokens(
            None, accepted, draft, batch_indices, batch, num_accepted
        )
        got = dspark_next_new_tokens(accepted, draft, batch_indices, num_accepted)
        assert got.dtype == want.dtype and torch.equal(got, want)


@pytest.mark.parametrize("gens", [65, 1025])
def test_accept_prepare_keeps_bonus_after_64_requests(gens: int) -> None:
    hops, eos = 5, 2
    rows = gens * (hops + 1)
    target = torch.arange(4, rows + 4, dtype=torch.int32, device="cuda").view(gens, hops + 1)
    draft = target[:, :hops].contiguous()
    # The last request rejects a draft EOS and accepts the target bonus at position 1.
    draft[-1, 1] = eos
    target[-1, 2] = eos
    positions = torch.arange(rows, device="cuda")
    slots = torch.arange(gens, device="cuda")
    ctx_len = torch.zeros(gens + 1, dtype=torch.int64, device="cuda")
    valid_len = torch.zeros_like(ctx_len)
    initialized = torch.zeros(gens + 1, dtype=torch.bool, device="cuda")
    expected = torch.full((gens,), hops + 1, device="cuda")
    expected[-1] = 2
    real = None
    if gens == 1025:
        # The two-launch fallback must also preserve the natural counts of masked rows.
        draft[:-1].zero_()
        real = slots == gens - 2
        expected[:-1] = 1
        expected[-2] = 3
    accepted, counts, bonus, main_rows, start, valid, *_ = dspark_accept_prepare(
        target.flatten(),
        draft,
        positions,
        slots,
        ctx_len,
        valid_len,
        initialized,
        gen_start=0,
        num_rows=rows,
        scratch_slot=gens,
        window=128,
        position_cap=None,
        force_base=3 if real is not None else None,
        real_draft_rows=real,
    )
    assert torch.equal(accepted, target)
    assert torch.equal(counts, expected)
    want_rows = positions[:: hops + 1] + expected - 1
    assert torch.equal(start, want_rows + 1)
    assert torch.equal(ctx_len[:gens], start)
    assert torch.equal(valid, expected)
    assert torch.equal(valid_len[:gens], expected)
    assert torch.equal(main_rows, want_rows)
    assert torch.equal(bonus, target.flatten()[want_rows].long())
    assert not torch.any(bonus == eos)


@torch.inference_mode()
def test_accept_prepare_replay_advances_rng() -> None:
    hops = 2
    target = torch.tensor([4, 5, 6], device="cuda")
    worker = _StubWorker(target, force=0.5)
    eager = _StubWorker(target, force=0.5)
    spec = SimpleNamespace(
        runtime_draft_len=hops,
        draft_tokens=target[:hops],
        is_ragged_verify=False,
        is_cuda_graph=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=False,
    )
    attn = SimpleNamespace(num_seqs=1, num_contexts=0, num_ctx_tokens=0)
    logits = torch.empty((hops + 1, 1), device="cuda")
    worker._win = 16
    worker._position_cap = None
    worker._scratch_slot = 1
    worker._batch_to_slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    worker._ctx_len = torch.zeros(2, dtype=torch.int64, device="cuda")
    worker._valid_len = torch.zeros_like(worker._ctx_len)
    worker._position_initialized = torch.zeros(2, dtype=torch.bool, device="cuda")
    positions = torch.arange(hops + 1, device="cuda")

    def step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, counts, bonus, main_rows, *_ = worker._fused_accept(
            logits, attn, spec, prepare=(positions, hops + 1)
        )
        return counts, bonus, main_rows

    expected_counts = [
        eager.sample_and_accept_draft_tokens(logits, attn, spec)[1].item() for _ in range(8)
    ]
    assert set(expected_counts) == {1, 2}

    # Compile the forced branch eagerly, then emulate a graph-eligible verify step.
    spec.real_draft_rows = torch.ones(1, dtype=torch.bool, device="cuda")
    step()
    spec.is_cuda_graph = True
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts, bonus, main_rows = step()
    counter = worker._force_accept_rng_counter
    assert counter is not None
    counter.zero_()
    for replay, want_count in enumerate(expected_counts, start=1):
        # A masked row keeps both matching drafts. The next draw keeps its original index.
        real = replay != 3
        spec.real_draft_rows.fill_(real)
        if not real:
            want_count = hops + 1
        graph.replay()
        assert counter.item() == replay
        assert counts.item() == want_count
        assert main_rows.item() == want_count - 1
        assert bonus.item() == target[want_count - 1].item()


def test_draft_block_inputs_match_eager_path():
    gens, noise, block, hc, vocab, hidden, positions = 5, 64, 5, 4, 64, 7168, 128
    torch.manual_seed(gens)
    embedding = Embedding(vocab, hidden, dtype=torch.bfloat16)
    embedding.weight.data = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda")
    freqs = precompute_dspark_freqs_cis(64, positions, device="cuda")
    # Ids outside the table (and the noise id == vocab) embed to zero rows.
    bonus = torch.randint(-2, vocab + 2, (gens,), device="cuda")
    start_pos = torch.randint(0, positions - block, (gens,), device="cuda")

    ids = build_draft_input_ids(bonus, block_size=block, noise_token_id=noise)
    x = torch.stack([embedding(ids)] * hc, dim=-2)
    want = (
        x,
        ids,
        *_prepare_dspark_attention_rope(start_pos, block, freqs),
        DSv4DSparkDraftModel._initial_pre_mix(SimpleNamespace(uses_lagged_pre=True), x),
    )
    x, ids, (main_freqs, block_freqs), pre_mix = dspark_draft_block_inputs(
        bonus,
        start_pos,
        embedding.weight,
        freqs,
        block_size=block,
        noise_token_id=noise,
        hc_mult=hc,
        pre_mix=True,
    )
    for g, w in zip((x, ids, main_freqs, block_freqs, pre_mix), want):
        assert g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w)


@pytest.mark.parametrize("gens", [1, 2, 5])
def test_tail_pdl_forms_match_plain_launches(gens, monkeypatch):
    """At most 64 requests the fused acceptance + prepare (at most two on a 64-thread CTA) and the draft block-input
    launches run as programmatic dependents; every result is the plain launches' bit for bit, eagerly and replayed."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import generation_prepare as gp

    hops, vocab, hidden, block, hc, positions = 5, 64, 7168, 5, 4, 128
    torch.manual_seed(gens + 17)
    rows = gens * (hops + 1)
    target = torch.randint(4, vocab, (rows,), dtype=torch.int32, device="cuda")
    draft = target.view(gens, hops + 1)[:, :hops].clone()
    draft[:, gens % hops :] += 1
    args = (
        target,
        draft,
        torch.arange(rows, device="cuda"),
        torch.arange(gens, device="cuda"),
        torch.randint(0, 50, (gens + 1,), dtype=torch.int64, device="cuda"),
        torch.randint(0, 50, (gens + 1,), dtype=torch.int64, device="cuda"),
        torch.randint(0, 2, (gens + 1,), dtype=torch.bool, device="cuda"),
    )
    kw = dict(gen_start=0, num_rows=rows, scratch_slot=gens, window=128, position_cap=None)
    embedding = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda")
    freqs = precompute_dspark_freqs_cis(64, positions, device="cuda")
    bonus = torch.randint(-2, vocab + 2, (gens,), device="cuda")
    start_pos = torch.randint(0, positions - block, (gens,), device="cuda")
    block_kw = dict(block_size=block, noise_token_id=vocab - 1, hc_mult=hc, pre_mix=True)

    def flat(out):
        res = []
        for t in out:
            res.extend(t if isinstance(t, tuple) else (t,))
        return res

    def run():
        # the slot state (ctx_len, valid_len, initialized) advances in place: every run starts from the same state
        state = tuple(t.clone() for t in args[4:])
        return (
            flat(dspark_accept_prepare(*args[:4], *state, **kw))
            + list(state)
            + flat(dspark_draft_block_inputs(bonus, start_pos, embedding, freqs, **block_kw))
        )

    pdl = run()
    if torch.cuda.get_device_capability()[0] == 10:
        assert gp._tail_pdl(gens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    monkeypatch.setattr(gp, "_tail_pdl", lambda n: False)
    plain = run()
    for got, replayed, want in zip(pdl, captured, plain):
        assert torch.equal(got, want) and torch.equal(replayed, want)


def test_capture_mean_matches_torch_mean():
    """The capture mean writes ``torch.mean`` over the mHC streams byte for byte into a strided
    capture slot: mixed magnitudes, cancellations and signed zeros."""
    rows, hc, hidden, layers = 3, 4, 5120, 3
    torch.manual_seed(rows)
    x = torch.randn(rows, hc, hidden, device="cuda")
    scale = torch.tensor([1e4, 1e-3, 1.0, 3e-38], device="cuda")
    x = (x * scale[torch.randint(0, 4, x.shape, device="cuda")]).bfloat16()
    x[:, 1] = -x[:, 0]
    x[0] = -0.0
    x[1, :, :64] = torch.tensor([-0.0, 0.0, -0.0, 0.0], device="cuda").bfloat16().view(-1, 1)
    capture = torch.full((rows, layers * hidden), float("nan"), device="cuda").bfloat16()
    want = capture.clone()
    torch.mean(x, dim=1, out=want[:, hidden : 2 * hidden])
    dspark_capture_mean(x.view(rows, hc * hidden), capture[:, hidden : 2 * hidden])
    assert torch.equal(capture.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("temperature_only", [False, True], ids=["greedy", "gumbel_temp"])
def test_dspark_replicated_bf16_fused_target_head_e2e(temperature_only):
    """Replicated BF16 DSv4DSparkWorker skips logits materialization in _verify_logits + _fused_accept."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("Fused Blackwell persistent GEMM argmax/Gumbel requires CuTe DSL")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Fused Blackwell persistent GEMM argmax/Gumbel requires SM100/SM103")
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpeculativeDecodingMode
    from tensorrt_llm.mapping import Mapping

    num_gens, K, vocab, hidden = 4, 5, 4096, 1024
    rows = num_gens * (K + 1)
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(8801 + int(temperature_only))
    with torch.inference_mode():
        mapping = Mapping(world_size=1, tp_size=1, rank=0)
        lm_head = LMHead(vocab, hidden, dtype=torch.bfloat16, mapping=mapping).to(device)
        lm_head.weight.copy_(
            torch.randn((vocab, hidden), device=device, dtype=torch.bfloat16, generator=gen) * 0.05
        )
        worker = DSv4DSparkWorker(
            SimpleNamespace(
                max_draft_len=K,
                spec_dec_mode=SpeculativeDecodingMode.DSPARK,
                use_rejection_sampling=False,
                enable_penalty=False,
            ),
            mapping,
        )
        model = SimpleNamespace(
            logits_processor=LogitsProcessor(allow_context_logits_plan=False),
            lm_head=lm_head,
            spec_worker=worker,
            draft_model=None,
        )
        hidden_states = torch.randn(
            (rows, hidden), device=device, dtype=torch.bfloat16, generator=gen
        )
        ref_logits = lm_head(hidden_states)
        ref_argmax = torch.argmax(ref_logits, dim=-1)
        draft = ref_argmax.view(num_gens, K + 1)[:, :K].to(torch.int32).clone()
        draft[-1, 2:] += 1

        attn = SimpleNamespace(num_seqs=num_gens, num_contexts=0)
        spec = SimpleNamespace(
            runtime_draft_len=K,
            draft_tokens=draft.reshape(-1),
            gather_ids=torch.arange(rows, device=device),
            is_ragged_verify=False,
            is_cuda_graph=False,
            use_rejection_sampling=False,
            enable_penalty=False,
            skip_verify_row_gather=False,
            is_all_greedy_sample=not temperature_only,
            is_all_temperature_only=False,
            temperature_only=temperature_only,
            local_all_temperature_only=temperature_only,
            watermark_ready=False,
            temperatures=torch.full((rows,), 0.8 if temperature_only else 0.0, device=device),
            seeds=torch.full((rows,), 4242, dtype=torch.int64, device=device),
            offsets=torch.arange(rows, dtype=torch.int64, device=device),
        )

        def step():
            logits, vocab_sharded = SpecDecOneEngineForCausalLM._verify_logits(
                model, hidden_states, attn, spec
            )
            assert not vocab_sharded
            # Zero-width placeholder proves no [rows, vocab] logits buffer was materialized.
            assert logits.shape == (rows, 0)
            return worker._fused_accept(logits, attn, spec, vocab_sharded=False)

        def ref_accept(h_in):
            if not temperature_only:
                return worker._fused_accept(lm_head(h_in), attn, spec)
            from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
                dspark_strict_accept,
            )
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import bf16_head_gumbel

            ref_tokens = bf16_head_gumbel(
                h_in, lm_head.weight, spec.temperatures, spec.seeds, spec.offsets, valid_n=vocab
            )
            return dspark_strict_accept(ref_tokens, draft)

        orig_hidden = hidden_states.clone()
        orig_offsets = spec.offsets.clone()
        accepted, num_accepted = step()
        assert worker._fused_target_tokens is None
        want_accepted, want_num = ref_accept(hidden_states)
        assert torch.equal(accepted, want_accepted)
        assert torch.equal(num_accepted, want_num)

        # Capture and replay in a CUDA graph with updated inputs and RNG offsets.
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                g_accepted, g_num = step()
        new_hidden = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16, generator=gen)
        hidden_states.copy_(new_hidden)
        if temperature_only:
            spec.offsets.add_(1024)
        graph.replay()
        torch.cuda.synchronize()
        want_accepted, want_num = ref_accept(new_hidden)
        assert torch.equal(g_accepted, want_accepted)
        assert torch.equal(g_num, want_num)

        # Restoring original inputs and RNG state reproduces the exact same sequence.
        hidden_states.copy_(orig_hidden)
        spec.offsets.copy_(orig_offsets)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_accepted, accepted)
        assert torch.equal(g_num, num_accepted)

        # Verify production SpecMetadata reachability on replicated head + prepare slot advancement.
        if temperature_only:
            worker.prepare_vocab_sharded_sampling(lm_head)
            assert worker.samples_fused_target_temperature is True
            prod_meta = SpecMetadata(
                max_num_requests=num_gens,
                max_draft_len=K,
                max_total_draft_tokens=K,
                spec_dec_mode=SpeculativeDecodingMode.DSPARK,
            )
            prod_meta.runtime_draft_len = K
            prod_meta.gather_ids = torch.arange(rows, device=device)
            prod_meta.draft_tokens = draft.reshape(-1)
            prod_meta.is_cuda_graph = False
            temp_reqs = [
                SimpleNamespace(
                    sampling_config=SimpleNamespace(
                        temperature=0.8, top_k=0, top_p=1.0, min_p=0.0, seed=None
                    ),
                    state=LlmRequestState.GENERATION_IN_PROGRESS,
                    py_seq_slot=s,
                    py_request_id=100 + s,
                    py_spec_sampling_params=None,
                )
                for s in range(num_gens)
            ]
            prod_meta.populate_sampling_params_for_one_model(temp_reqs)
            assert worker.takes_fused_target_head(lm_head, attn, prod_meta) is True
            topk_reqs = [
                SimpleNamespace(
                    sampling_config=SimpleNamespace(
                        temperature=0.8, top_k=2, top_p=1.0, min_p=0.0, seed=None
                    ),
                    state=LlmRequestState.GENERATION_IN_PROGRESS,
                    py_seq_slot=s,
                    py_request_id=200 + s,
                    py_spec_sampling_params=None,
                )
                for s in range(num_gens)
            ]
            prod_meta.populate_sampling_params_for_one_model(topk_reqs)
            assert worker.takes_fused_target_head(lm_head, attn, prod_meta) is False
        else:
            # Verify cached target tokens with prepare=(position_ids, rows) advance slots identically.
            worker._win = 16
            worker._scratch_slot = num_gens
            worker._position_cap = None
            worker._batch_to_slot = torch.arange(num_gens, dtype=torch.long, device=device)
            position_ids = torch.arange(rows, dtype=torch.int32, device=device)
            attn_prep = SimpleNamespace(num_seqs=num_gens, num_contexts=0, num_ctx_tokens=0)

            def run_with_prepare(use_fused: bool):
                worker._ctx_len = torch.full((num_gens + 1,), 10, dtype=torch.long, device=device)
                worker._valid_len = torch.full((num_gens + 1,), 4, dtype=torch.long, device=device)
                worker._position_initialized = torch.ones(
                    (num_gens + 1,), dtype=torch.bool, device=device
                )
                if use_fused:
                    lg, _ = SpecDecOneEngineForCausalLM._verify_logits(
                        model, orig_hidden, attn_prep, spec
                    )
                    assert lg.shape == (rows, 0)
                else:
                    worker._fused_target_tokens = None
                    lg = lm_head(orig_hidden)
                res = worker._fused_accept(
                    lg, attn_prep, spec, vocab_sharded=False, prepare=(position_ids, rows)
                )
                return res[0], res[1], res[2], worker._ctx_len[:num_gens].clone()

            got_acc, got_num, got_bonus, got_ctx = run_with_prepare(True)
            want_acc, want_num, want_bonus, want_ctx = run_with_prepare(False)
            assert torch.equal(got_acc, want_acc)
            assert torch.equal(got_num, want_num)
            assert torch.equal(got_bonus, want_bonus)
            assert torch.equal(got_ctx, want_ctx)

            # FP32-output LMHead must bypass BF16 fusion and preserve FP32 tie-breaking precision.
            fp32_head = LMHead(
                vocab, hidden, dtype=torch.bfloat16, output_dtype=torch.float32, mapping=mapping
            ).to(device)
            fp32_head.weight.data.zero_()
            # Two candidates that tie after BF16 rounding (1.0 == bf16(1.0 + 2**-10)) but differ in FP32.
            fp32_head.weight.data[10, 0] = 1.0
            fp32_head.weight.data[20, 0] = 1.0
            fp32_head.weight.data[20, 1] = 2.0**-10
            fp32_hidden = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            fp32_hidden[:, 0] = 1.0
            fp32_hidden[:, 1] = 1.0
            assert worker.takes_fused_target_head(fp32_head, attn, spec) is False
            fp32_model = SimpleNamespace(
                spec_worker=worker,
                lm_head=fp32_head,
                logits_processor=LogitsProcessor(),
                model_config=SimpleNamespace(mapping=mapping),
            )
            fp32_logits, sharded = SpecDecOneEngineForCausalLM._verify_logits(
                fp32_model, fp32_hidden, attn, spec
            )
            assert not sharded and fp32_logits.dtype == torch.float32
            assert fp32_logits.shape == (rows, vocab)
            assert torch.all(fp32_logits.argmax(dim=-1) == 20)

            # Pipeline parallelism: non-last PP stages strip LMHead weights/bias via remove_weights,
            # and samples_fused_target_temperature must stay False on all PP stages to avoid
            # asymmetric temperature-only CUDA graph capture warmup hangs.
            from tensorrt_llm._torch.models.modeling_utils import remove_weights

            for pp_rank in (0, 1):
                pp_map = Mapping(world_size=2, pp_size=2, rank=pp_rank)
                pp_worker = DSv4DSparkWorker(worker.spec_config, pp_map)
                pp_head = LMHead(vocab, hidden, dtype=torch.bfloat16, mapping=pp_map).to(device)
                if pp_rank == 0:
                    remove_weights(pp_head)
                pp_worker.prepare_vocab_sharded_sampling(pp_head)
                assert pp_worker.samples_fused_target_temperature is False
                assert pp_worker.takes_fused_target_head(pp_head, attn, spec) is (pp_rank == 1)
                pp_model = SimpleNamespace(
                    spec_worker=pp_worker,
                    lm_head=pp_head,
                    draft_model=None,
                    logits_processor=LogitsProcessor(),
                    model_config=SimpleNamespace(mapping=pp_map, max_batch_size=None),
                )
                if pp_rank == 0:
                    assert (
                        SpecDecOneEngineForCausalLM.prewarm_decode_kernels(pp_model, 64, True) == 0
                    )

            # prewarm_decode_kernels populates both greedy/Gumbel verify buckets and K=1
            # CompactTPArgmax buckets through the DSv4DSparkForCausalLM wrapper, while
            # spec_samples_sharded_temperature reports True for replicated fused BF16 heads.
            from unittest.mock import patch

            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                is_bf16_argmax_ready,
                is_mxfp8_argmax_ready,
            )
            from tensorrt_llm._torch.models import modeling_dspark
            from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkDraftModel
            from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov

            worker.prepare_vocab_sharded_sampling(lm_head)
            markov = VanillaMarkov(vocab_size=vocab, markov_rank=16).to(device)

            def _make_dspark_wrapper(block_size: int):
                draft_inner = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
                torch.nn.Module.__init__(draft_inner)
                draft_inner.block_size = block_size
                draft_inner.lm_head = lm_head
                draft_inner._compact_tp_argmax = modeling_dspark.CompactTPArgmax()
                draft_inner.mtp_layers = [SimpleNamespace(markov_head=markov, confidence_head=None)]
                wrapper = modeling_dspark.DSv4DSparkForCausalLM.__new__(
                    modeling_dspark.DSv4DSparkForCausalLM
                )
                torch.nn.Module.__init__(wrapper)
                wrapper.dspark_model = draft_inner
                return wrapper

            k1_wrapper = _make_dspark_wrapper(block_size=1)
            worker.set_draft_model(k1_wrapper)

            class _TransformingLogitsProcessor(LogitsProcessor):
                def forward(
                    self,
                    hidden_states,
                    lm_head,
                    attn_metadata,
                    return_context_logits=False,
                    *,
                    keep_lm_head_dtype=False,
                ):
                    logits = super().forward(
                        hidden_states,
                        lm_head,
                        attn_metadata,
                        return_context_logits,
                        keep_lm_head_dtype=keep_lm_head_dtype,
                    )
                    logits = logits.clone()
                    logits[:, 0] = logits.max(dim=-1, keepdim=True).values.squeeze(-1) + 10.0
                    return logits

            class _OptedLogitsProcessor(LogitsProcessor):
                supports_fused_target_head = True

            unopted_lp = _TransformingLogitsProcessor()
            opted_lp = _OptedLogitsProcessor()
            unopted_model = SimpleNamespace(
                spec_worker=worker,
                lm_head=lm_head,
                draft_model=k1_wrapper,
                logits_processor=unopted_lp,
                model_config=SimpleNamespace(mapping=mapping, max_batch_size=160),
            )
            assert not SpecDecOneEngineForCausalLM.spec_samples_sharded_temperature.fget(
                unopted_model
            )
            prewarm_model = SimpleNamespace(
                spec_worker=worker,
                lm_head=lm_head,
                draft_model=k1_wrapper,
                logits_processor=opted_lp,
                model_config=SimpleNamespace(mapping=mapping, max_batch_size=160),
            )
            assert SpecDecOneEngineForCausalLM.spec_samples_sharded_temperature.fget(prewarm_model)
            # Exercise _verify_logits dispatch directly: an unopted transforming processor must
            # bypass fusion and return full-width transformed logits; an opted-in control fuses.
            lp_hidden = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            lp_hidden[:, 0] = 1.0
            with torch.no_grad():
                orig_col0 = lm_head.weight.data[:, 0].clone()
                lm_head.weight.data[:, 0] = 0.0
                lm_head.weight.data[7, 0] = 5.0
                try:
                    unopted_logits, unopted_sharded = SpecDecOneEngineForCausalLM._verify_logits(
                        unopted_model, lp_hidden, attn, spec
                    )
                    assert not unopted_sharded and unopted_logits.shape == (rows, vocab)
                    assert torch.all(unopted_logits.argmax(dim=-1) == 0)
                    opted_logits, opted_sharded = SpecDecOneEngineForCausalLM._verify_logits(
                        prewarm_model, lp_hidden, attn, spec
                    )
                    assert not opted_sharded and opted_logits.shape == (rows, 0)
                    worker._fused_target_tokens = None
                finally:
                    lm_head.weight.data[:, 0] = orig_col0
            k1_calls: list[int] = []
            orig_k1 = k1_wrapper.dspark_model._compact_tp_argmax.prewarm_fused_k1

            def _spy_k1(head_arg, max_rows_arg):
                k1_calls.append(max_rows_arg)
                return orig_k1(head_arg, max_rows_arg)

            with patch.object(
                k1_wrapper.dspark_model._compact_tp_argmax, "prewarm_fused_k1", side_effect=_spy_k1
            ):
                SpecDecOneEngineForCausalLM.prewarm_decode_kernels(prewarm_model, 200, True)
            assert k1_calls == [160]
            for check_m in (1, 64, 200):
                assert is_bf16_argmax_ready(check_m, vocab, device, gumbel=False)
                assert is_bf16_argmax_ready(check_m, vocab, device, gumbel=True)
            assert is_bf16_argmax_ready(129, vocab, device, add_base=True) or is_mxfp8_argmax_ready(
                129, vocab, device, add_base=True
            )

            # block_size=2 must skip K=1 prewarm completely.
            k2_wrapper = _make_dspark_wrapper(block_size=2)
            assert k2_wrapper.prewarm_greedy_proposals(160) == 0
