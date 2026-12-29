# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 DSpark draft kernels."""

import functools
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.speculative.test_dspark_cute_dsl_attention import (
    _copy_queries_with_early_pdl,
    _make_inputs,
    _reference,
)

from tensorrt_llm._torch.attention.kernels.blackwell.dspark import generation_prepare as prepare
from tensorrt_llm._torch.custom_ops import dspark_attention_custom_op as attention
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.kernels.blackwell import utils as blackwell_utils
from tensorrt_llm._torch.models import modeling_dspark as dspark
from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkDraftModel
from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC
from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_post_update
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires SM103 and CuTe DSL",
)


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize(("batch", "k"), [(64, 3), (65, 3), (256, 1), (1025, 1)])
def test_multi_cta_prepare(batch, k):
    rows = batch * (k + 1)
    tokens = torch.arange(4, rows + 4, dtype=torch.int32, device="cuda")
    draft = tokens.view(batch, k + 1)[:, :k].contiguous()
    draft[::3, 0] += 1
    draft[1::3, -1] += 1
    positions = torch.arange(rows + 2, device="cuda")
    slots = torch.randperm(batch, device="cuda")
    ctx = torch.arange(batch + 1, device="cuda")
    state = (ctx, ctx.clamp(max=128), ctx % 2 == 0)
    expected_state = tuple(x.clone() for x in state)
    kwargs = dict(gen_start=2, num_rows=rows + 2, scratch_slot=batch, window=128, position_cap=512)
    accepted = prepare.dspark_strict_accept(tokens, draft)
    expected = prepare.dspark_generation_prepare(
        *accepted, positions, slots, *expected_state, draft_len=k, **kwargs
    )
    with patch.object(
        prepare, "_compile_accept_prepare", wraps=prepare._compile_accept_prepare
    ) as compile_kernel:
        actual = prepare.dspark_accept_prepare(tokens, draft, positions, slots, *state, **kwargs)
    compile_kernel.assert_called_once()
    assert compile_kernel.call_args.args[-2] is True  # multi_cta
    torch.testing.assert_close(
        (*actual, *state), (*accepted, *expected, *expected_state), rtol=0, atol=0
    )


@pytest.mark.skipif(
    not dspark.IS_FLASHINFER_AVAILABLE, reason="The fused boundary requires FlashInfer RMSNorm"
)
def test_post_collapse_norm():
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.head_post_norm import (
        dspark_head_post_norm,
    )

    m, h = 256, 5120
    x, res = _bf16(m, h), _bf16(m, 4, h)
    post, comb, pre = [torch.rand(m, n, device="cuda") for n in (4, 16, 4)]
    norm = RMSNorm(hidden_size=h, eps=1e-6, dtype=torch.bfloat16, device=torch.device("cuda"))
    norm.weight.data.copy_(_bf16(h))
    want = norm(mHC.collapse(mhc_post_update(x, res, post, comb), pre))
    got = dspark_head_post_norm(x, res, post, comb, pre, norm.weight, 1e-6)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_head_argmax_add_base():
    from tensorrt_llm._torch.kernels.blackwell import argmax_epilogue as head

    torch.manual_seed(42)
    assert head.select_add_base_tile(256) == ((256, 256), (2, 1))
    x, w, base = _bf16(257, 5120), _bf16(1024, 5120), _bf16(257, 1024)
    x[0].zero_()
    base[0].zero_()
    base[0, 3] = base[0, 999] = 1
    want = ((x @ w.T).float() + base.float()).argmax(-1)
    got = head.bf16_head_argmax_add_base(x, w, base)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def _ordinary_attention(inputs):
    ordinary = attention._get_dspark_attention_kernel(1, 64, 128, "sm_103")
    with patch.object(attention, "_get_dspark_k64_kernel", return_value=ordinary):
        return attention.fused_dsv4_dspark_attention(**inputs)


@pytest.mark.parametrize("edge", ["last_pair", "first_single", "second_wave"])
def test_k64_dispatch_and_rounding(edge):
    ctas = attention._k64_grid_size(torch.device("cuda"))
    batch = {"last_pair": ctas // 2, "first_single": ctas // 2 + 1, "second_wave": ctas + 1}[edge]
    inputs = _make_inputs(batch=batch, block=1, heads=64, page_size=128)
    with patch.object(
        attention, "_get_dspark_k64_kernel", wraps=attention._get_dspark_k64_kernel
    ) as select:
        actual = attention.fused_dsv4_dspark_attention(**inputs)
    assert select.called == (edge != "last_pair")
    baseline = _ordinary_attention(inputs)
    assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))


def test_k64_compile_failure_falls_back_once_per_mode(monkeypatch):
    monkeypatch.setattr(blackwell_utils, "TRTLLM_ENABLE_PDL", True)
    monkeypatch.setattr(attention, "_dspark_k64_cache", {})
    monkeypatch.setattr(attention, "_dspark_attention_kernel_cache", {})
    ordinary = {False: Mock(), True: Mock()}
    attempts = []

    def compile_attention(block, arch, page, heads, use_pdl, fold_draft=False, *, k64_ctas=0):
        if k64_ctas:
            attempts.append(use_pdl)
            raise RuntimeError("K64 unavailable")
        return ordinary[use_pdl]

    monkeypatch.setattr(attention, "_compile_dspark_attention", compile_attention)
    ctas = attention._k64_grid_size(torch.device("cuda"))
    inputs = _make_inputs(batch=ctas // 2 + 1, block=1, heads=64, page_size=128)
    attention.warmup_paged_dspark(inputs["q"].device, 128, 1, 1e-6, 1, {64}, tp_heads={64})
    assert attention._dspark_k64_cache == {(ctas, False): None, (ctas, True): None}
    for pdl in (False, True):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            attention.fused_dsv4_dspark_attention(**inputs, pdl=pdl)
        attention.fused_dsv4_dspark_attention(**inputs, pdl=pdl)
        assert ordinary[pdl].call_count == 2
    assert attempts == [False, True]

    attention._dspark_k64_cache.clear()
    for _ in range(2):
        attention.fused_dsv4_dspark_attention(**inputs)
    assert attempts == [False, True, False]
    assert ordinary[False].call_count == 4

    attention._dspark_k64_cache[ctas, False] = Mock(side_effect=RuntimeError("launch failed"))
    with pytest.raises(RuntimeError, match="launch failed"):
        attention.fused_dsv4_dspark_attention(**inputs)
    assert ordinary[False].call_count == 4


@pytest.mark.parametrize("pdl", [False, True])
def test_k64_paged_attention(pdl, monkeypatch):
    monkeypatch.setattr(blackwell_utils, "TRTLLM_ENABLE_PDL", True)
    monkeypatch.setattr(attention, "_dspark_k64_cache", {})
    inputs = _make_inputs(
        block=1,
        heads=64,
        page_size=128,
        positions=[0, 1, 17, 63, 64, 65, 127, 128, 129, 145, 257, 257, 257, 99, 302, 511] * 16,
        valid_lengths=[0, 1, 17, 63, 64, 65, 127, 128, 128, 128, 1, 63, 65, 99, 128, 128] * 16,
        capacities=([512] * 13 + [0, 256, 512]) * 16,
    )
    # A rolling window at position 145 wraps from offset 127 to 0 in the same page.
    inputs["block_tables"][9, 1] = inputs["block_tables"][9, 0]
    expected = _reference(**inputs)
    ctas = attention._k64_grid_size(inputs["q"].device)
    if pdl:
        attention.warmup_paged_dspark(inputs["q"].device, 128, 1, 1e-6, 1, {64}, tp_heads={64})
        assert set(attention._dspark_k64_cache) == {(ctas, False), (ctas, True)}
    else:
        attention.warmup_fused_dsv4_dspark_attention(1, 1e-6, 64)
        assert set(attention._dspark_k64_cache) == {(ctas, False)}

    assert attention._dspark_k64_cache[ctas, pdl] is not None
    launch = Mock(wraps=attention._dspark_k64_cache[ctas, pdl])
    attention._dspark_k64_cache[ctas, pdl] = launch
    queries = inputs["q"]
    src = queries.clone()

    def update_queries():
        _copy_queries_with_early_pdl[(queries.numel() // 4096,)](
            src,
            queries,
            20_000,
            BLOCK=4096,
            # pyrefly: ignore [unexpected-keyword]
            launch_pdl=True,
        )

    if pdl:
        update_queries()
    # No eager high-batch attention call between worker warmup and capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if pdl:
            update_queries()
        actual = attention.fused_dsv4_dspark_attention(**inputs, pdl=pdl)
    launch.assert_called_once()
    if pdl:
        queries.zero_()
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=3e-2)
    # Compare against the ordinary kernel on the same strided page table.
    baseline = _ordinary_attention(inputs)
    assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))
    inputs["positions"].zero_()
    inputs["valid_lengths"].zero_()
    inputs["kv_pages"].fill_(float("nan"))
    inputs["attn_sink"][0] = -torch.inf
    graph.replay()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, _reference(**inputs), rtol=5e-2, atol=3e-2)


def test_k64_persistent_buffer_reuse(monkeypatch):
    # CTA 0 processes five requests, reusing both the two- and four-stage buffers.
    ctas = attention._k64_grid_size(torch.device("cuda"))
    batch = 4 * ctas + 1
    positions = [0, 1, 63, 128, 145, 257, 390]
    inputs = _make_inputs(block=1, heads=64, page_size=128, positions=positions)
    # Share read-only pages while keeping queries and draft tokens distinct.
    rows = torch.arange(batch, device="cuda") % len(positions)
    for key in ("positions", "valid_lengths", "capacities", "block_tables", "inverse_rope_freqs"):
        inputs[key] = inputs[key].index_select(0, rows)
    inputs["q"] = _bf16(batch, 1, 64, 512)
    inputs["draft_block"] = _bf16(batch, 8, 512)
    compiled = attention._get_dspark_k64_kernel(ctas=ctas)
    assert attention._dspark_k64_cache[ctas, False] is compiled
    launch = Mock(wraps=compiled)
    monkeypatch.setitem(attention._dspark_k64_cache, (ctas, False), launch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = attention.fused_dsv4_dspark_attention(**inputs)
    launch.assert_called_once()
    graph.replay()
    torch.testing.assert_close(actual, _reference(**inputs), rtol=5e-2, atol=3e-2)


@torch.inference_mode()
@pytest.mark.parametrize("use_fp8", [False, True])
def test_single_step_adp_proposal(monkeypatch, use_fp8):
    """The local folded boundary and high-batch head also run during graph replay."""
    from tensorrt_llm._torch.custom_ops import torch_custom_ops
    from tensorrt_llm._torch.models.modeling_speculative import (
        VanillaMarkov,
        markov_prev_embeddings,
    )
    from tensorrt_llm._torch.modules.embedding import LMHead

    if not dspark.IS_FLASHINFER_AVAILABLE:
        pytest.skip("The folded boundary requires FlashInfer RMSNorm")
    torch.manual_seed(42)
    if use_fp8 and not torch_custom_ops.IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
        pytest.skip("MXFP8 draft head requires FlashInfer CuTe DSL")
    monkeypatch.setattr(torch_custom_ops, "IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE", use_fp8)
    batch, hidden, vocab = 256, 5120, 2048
    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=True))
    model.block_size = 1
    model.lm_head = LMHead(vocab, hidden, dtype=torch.bfloat16).cuda()
    model.lm_head.weight.copy_(_bf16(vocab, hidden) / 64)
    markov = VanillaMarkov(vocab_size=vocab, markov_rank=128).cuda()
    for weight in (markov.markov_w1.weight, markov.markov_w2.weight):
        weight.copy_(_bf16(*weight.shape) / 16)
    norm = RMSNorm(hidden_size=hidden, eps=1e-6, dtype=torch.bfloat16, device=torch.device("cuda"))
    norm.weight.data.fill_(1)
    model.mtp_layers = [SimpleNamespace(norm=norm, markov_head=markov, confidence_head=None)]
    state = model._compact_tp_argmax = dspark.CompactTPArgmax()
    state.prepare(model.lm_head, markov)
    assert (state._head_fp8 is not None) == use_fp8
    from tensorrt_llm._torch.kernels.blackwell import argmax_epilogue as head

    if not use_fp8:
        monkeypatch.setattr(head, "_COMPILED_HEADS", {})
    state.prewarm_fused_k1(model.lm_head, batch)
    if not use_fp8:
        assert head.is_bf16_argmax_ready(batch, vocab, model.lm_head.weight.device, add_base=True)
    residual = _bf16(batch, 1, 4, hidden)
    assert model._fuses_local_moe_boundary(residual, batch)
    dense = _bf16(batch, hidden)
    post, comb, pre = [torch.rand(batch, n, device="cuda") for n in (4, 16, 4)]
    deferred = dspark.DSparkDeferredMoe(dense, post, comb, None, None)
    bonus = torch.arange(batch, device="cuda")

    def propose():
        return model.forward_head(residual, bonus, pre_mix=pre, deferred=deferred)[0]

    def expected():
        updated = mhc_post_update(dense, residual[:, 0], post, comb)
        normalized = norm(mHC.collapse(updated, pre))
        if use_fp8:
            base = state._fp8_head_logits(model.lm_head, normalized[:, None])
            assert base is not None
            logits = base[:, 0]
        else:
            logits = torch.nn.functional.linear(normalized, model.lm_head.weight)
        bias = torch.nn.functional.linear(markov_prev_embeddings(bonus, state._w1), state._w2)
        return (logits.float() + bias.float()).argmax(-1, keepdim=True)

    assert torch.equal(propose(), expected())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = propose()
    dense.normal_()
    bonus.add_(17)
    graph.replay()
    assert torch.equal(tokens, expected())


def _local_draft_model(batch, hidden):
    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=True))
    model.block_size = 1
    model.embed_tokens = SimpleNamespace(tp_size=2)
    model._attn_params = {"window_size": 1}
    model._projection_gemm = None
    ids = torch.arange(batch, device="cuda")
    residual = _bf16(batch, 1, 4, hidden)
    layer = _bf16(batch, 1, hidden)
    model.forward_embed = Mock(return_value=(residual, layer[:, 0], ids))
    model._dspark_freqs_table = Mock(return_value=torch.ones(batch + 1, 1, device="cuda"))
    model.forward_head = Mock(return_value=(ids, None))
    norm = RMSNorm(hidden_size=hidden, eps=1e-6, dtype=torch.bfloat16, device=torch.device("cuda"))
    norm.weight.data.fill_(1)
    return model, ids, residual, layer, norm


def test_local_moe_eligibility():
    model, _, residual, _, norm = _local_draft_model(1, 5120)
    model.mtp_layers = [SimpleNamespace(norm=norm, markov_head=None)]
    with patch.object(dspark, "IS_FLASHINFER_AVAILABLE", False):
        assert not model._fuses_local_moe_boundary(residual.expand(64, -1, -1, -1), 64)
    with patch.object(dspark, "IS_FLASHINFER_AVAILABLE", True):
        for rows in (63, 64, 1536, 1537):
            x = residual.expand(rows, -1, -1, -1)
            assert model._fuses_local_moe_boundary(x, rows) == (64 <= rows <= 1536)


@pytest.mark.skipif(
    not dspark.IS_FLASHINFER_AVAILABLE, reason="The local boundary requires FlashInfer RMSNorm"
)
@pytest.mark.parametrize(("batch", "defer_stage"), [(1023, True), (1024, False)])
def test_local_moe_stage_and_head_limits(batch, defer_stage):
    model, ids, residual, _, norm = _local_draft_model(batch, 5120)
    model.mtp_layers = [
        SimpleNamespace(
            _dspark_attn={}, norm=norm, markov_head=None, _mhc_split=Mock(return_value=False)
        )
        for _ in range(2)
    ]
    first, last = object(), object()
    stage_out = (residual, None, first) if defer_stage else (residual, None)
    model._forward_stage = Mock(side_effect=[stage_out, (residual, None, last)])
    model.forward_batched(None, ids, ids, kv_windows=_bf16(batch, 2, 1, 1), slots=ids)
    stage, head = model._forward_stage.call_args_list
    assert stage.kwargs["defer_out"] is defer_stage
    assert head.kwargs["deferred_in"] is (first if defer_stage else None)
    assert head.kwargs["defer_out"] is True
    assert model.forward_head.call_args.kwargs["deferred"] is last


@pytest.mark.skipif(
    not dspark.IS_FLASHINFER_AVAILABLE, reason="The local boundary requires FlashInfer RMSNorm"
)
@pytest.mark.parametrize("split", [False, True])
def test_local_moe_stage_handoff(monkeypatch, split):
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane

    batch, hidden = 64, 5120
    model, ids, residual, layer, norm = _local_draft_model(batch, hidden)
    monkeypatch.setattr(dspark, "dspark_attention_forward_batched", Mock(return_value=layer))

    pre, post, comb = [torch.rand(batch, 1, 4, n, device="cuda") for n in (1, 1, 4)]
    dense = _bf16(batch, hidden)
    plane = MoeCombinePlane(_bf16(batch, hidden), _bf16(batch, 3, hidden), None, 0)

    def moe(*args, **kwargs):
        return plane if kwargs.get("defer_moe_fold") else dense

    ffn = Mock(return_value=(residual, pre, post, comb, layer, None))
    if split:
        first, entry = [
            SimpleNamespace(split_hc_lagged=Mock(return_value=ffn.return_value)) for _ in range(2)
        ]
    else:
        entry = mHC(4, hidden, 1, single_pass_boundary=True).cuda()
        for param in entry.parameters():
            param.zero_()
        entry.post_load_weights()
        first = SimpleNamespace(
            pre_mapping_lagged=Mock(return_value=(pre, post, comb, layer, None))
        )
    model.mtp_layers = [
        SimpleNamespace(
            _dspark_attn={},
            _mhc_split=Mock(return_value=split),
            _mhc_coeff_stream=None,
            _mhc_attn_events=None,
            _mhc_ffn_events=None,
            hc_attn=mixer,
            hc_ffn=SimpleNamespace(fused_hc_lagged=ffn, split_hc_lagged=ffn),
            input_layernorm=norm,
            post_attention_layernorm=norm,
            mlp=Mock(side_effect=moe),
            markov_head=None,
            norm=norm,
        )
        for mixer in (first, entry)
    ]
    model.forward_batched(None, ids, ids, kv_windows=_bf16(batch, 2, 1, 1), slots=ids)
    assert ffn.call_count == 2
    first_stage, last_stage = model.mtp_layers
    assert "defer_moe_fold" not in last_stage.mlp.call_args.kwargs
    assert isinstance(model.forward_head.call_args.kwargs["deferred"].x, torch.Tensor)
    if split:
        assert first_stage.mlp.call_args.kwargs["defer_moe_fold"] is True
        assert entry.split_hc_lagged.call_args.args[0] is plane
        return
    assert "defer_moe_fold" not in first_stage.mlp.call_args.kwargs
    second_residual = ffn.call_args.args[1]
    expected = mhc_post_update(dense, residual[:, 0], post, comb)
    torch.testing.assert_close(second_residual[:, 0], expected)


def test_multi_cta_padding_and_forced_accept_replay():
    batch = 65
    positions = torch.arange(2 * batch, device="cuda")
    logits = torch.zeros(2 * batch, 256, dtype=torch.bfloat16, device="cuda")
    logits.scatter_(1, positions[:, None], 1.0)
    draft = torch.zeros(batch, 1, device="cuda", dtype=torch.int32)
    ids = torch.arange(batch, device="cuda")
    # Adjacent padding rows share scratch but draw different acceptance counts.
    padded = ids % 8 <= 1
    slots = torch.where(padded, batch, ids)
    ctx = torch.full((batch + 1,), 13, device="cuda", dtype=torch.int64)
    valid = ctx.clone()
    initialized = torch.ones_like(ctx, dtype=torch.bool)
    pool = (torch.arange(256, device="cuda") % 2).float()
    counter = ids[:1].clone()

    def step():
        return prepare.dspark_accept_prepare(
            logits,
            draft,
            positions,
            slots,
            ctx,
            valid,
            initialized,
            gen_start=0,
            num_rows=2 * batch,
            scratch_slot=batch,
            window=128,
            position_cap=None,
            force_base=1,
            force_frac=0.5,
            rng_pool=pool,
            rng_counter=counter,
            rng=(17, 5, 255),
        )

    step()
    initialized[1::3] = False
    expected_state = tuple(t.clone() for t in (ctx, valid, initialized))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        accepted, counts, bonus, rows, start, valid_out, *_ = step()
    for step_id in (1, 2):
        counter.fill_(step_id)
        graph.replay()
        want = 1 + (pool[(step_id * 17 + ids * 5) % 256] < 0.5).long()
        assert counter.item() == step_id
        assert torch.equal(counts.long(), want)
        assert want[0] != want[1]
        reference = prepare.dspark_generation_prepare(
            positions.int().view(batch, 2),
            want.to(counts.dtype),
            positions,
            slots,
            *expected_state,
            gen_start=0,
            num_rows=2 * batch,
            scratch_slot=batch,
            draft_len=1,
            window=128,
            position_cap=None,
        )
        for actual, expected in zip((ctx, valid, initialized), expected_state):
            assert torch.equal(actual[:-1], expected[:-1])
        assert torch.equal(accepted.flatten().long(), positions)
        assert torch.equal(rows, 2 * ids + want - 1)
        assert torch.equal(bonus, rows)
        assert torch.equal(start[padded], (2 * ids + want)[padded])
        assert torch.equal(valid_out[~padded], reference[3][~padded])
        assert torch.equal(valid_out[padded], want[padded])
        assert ctx[-1].item() == valid[-1].item() == 0 and not initialized[-1].item()


@pytest.mark.parametrize("with_prepare", [False, True])
@pytest.mark.parametrize("force", [0.5, 1.0])
@torch.inference_mode()
def test_worker_warmup_then_capture(monkeypatch, with_prepare, force):
    """The first graph must use the warmed specialization and start at draw one."""
    from _torch.speculative.test_dspark_fused_accept import _StubWorker

    from tensorrt_llm._torch.speculative.interface import (
        _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
        _FORCE_ACCEPT_RNG_POOL_SIZE,
        _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    )

    batch = 65
    rows = 2 * batch
    positions = torch.arange(rows, device="cuda")
    worker = _StubWorker(positions, force)
    worker._win = 128
    worker._position_cap = None
    worker._scratch_slot = batch
    slots = torch.arange(batch, device="cuda")
    worker._batch_to_slot = slots
    worker._ctx_len = torch.zeros(batch + 1, dtype=torch.int64, device="cuda")
    worker._valid_len = torch.zeros_like(worker._ctx_len)
    worker._position_initialized = torch.zeros_like(worker._ctx_len, dtype=torch.bool)
    spec = SimpleNamespace(
        runtime_draft_len=1,
        real_draft_rows=slots.remainder(2).bool(),
        draft_tokens=positions[::2].contiguous() + 1,
        is_ragged_verify=False,
        is_cuda_graph=True,
        use_rejection_sampling=False,
        is_all_greedy_sample=False,
    )
    attn = SimpleNamespace(num_seqs=batch, num_contexts=0, num_ctx_tokens=0)
    logits = torch.empty(rows, 1, device="cuda")
    args = (positions, rows) if with_prepare else None
    name = "_compile_accept_prepare" if with_prepare else "_compile_strict_accept"
    compiler = functools.cache(getattr(prepare, name).__wrapped__)
    monkeypatch.setattr(prepare, name, compiler)

    def step():
        return worker._fused_accept(logits, attn, spec, prepare=args)[1]

    assert (step() == 1).all()
    if force == 0.5:
        assert worker._force_accept_rng_counter.item() == 0
    misses = compiler.cache_info().misses
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts = step()
    assert compiler.cache_info().misses == misses
    for draw in (1, 2, 3):
        spec.real_draft_rows.logical_not_()
        graph.replay()
        if force == 0.5:
            assert worker._force_accept_rng_counter.item() == draw
            indices = (
                draw * _FORCE_ACCEPT_RNG_COUNTER_STRIDE + slots * _FORCE_ACCEPT_RNG_SLOT_STRIDE
            ) % _FORCE_ACCEPT_RNG_POOL_SIZE
            expected = 1 + (worker._force_accept_rng_pool[indices] < 0.5).int()
        else:
            expected = torch.full_like(counts, 2)
        assert torch.equal(counts, torch.where(spec.real_draft_rows, expected, 1))


def test_draft_early_release_matches_plain():
    """The five-row draft chain with the attention's early PDL release and the early O-A weight conversion gives the
    plain chain's bits, eagerly and over graph replays with fresh queries (an early read would see the last ones)."""
    from tensorrt_llm._torch.modules import low_m_gemm
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    if not low_m_gemm.get_env_enable_pdl():
        pytest.skip("Requires PDL")
    b, t, h, d, page, n, k = 1, 5, 8, 512, 64, 1024, 4096
    assert attention._get_dspark_h8_op(torch.device("cuda"), h, b) is not None
    g = torch.Generator(device="cuda").manual_seed(1017)
    pages = 512 // page
    storage = torch.randn(b * pages + 3, page, d, device="cuda", generator=g).to(torch.bfloat16)
    perm = torch.randperm(b * pages + 3, device="cuda", generator=g)[: b * pages]
    tables = perm.to(torch.int32).view(b, pages).contiguous()
    positions = torch.tensor([390], device="cuda", dtype=torch.int64)
    lengths = torch.tensor([128], device="cuda", dtype=torch.int64)
    capacities = torch.tensor([512], device="cuda", dtype=torch.int64)
    theta = torch.rand(b, t, 32, device="cuda", generator=g) * 6.283185
    freqs = torch.stack((theta.cos(), theta.sin()), -1).contiguous()
    sink = torch.randn(h, device="cuda", generator=g)
    draft = torch.randn(b, 8, d, device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(118, 124, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    tiles = low_m_gemm.lowm_tiles(n, b * t, n)

    def chain(q, early):
        o = attention.fused_dsv4_dspark_attention(
            q,
            draft,
            storage,
            tables,
            positions,
            lengths,
            capacities,
            sink,
            freqs,
            d**-0.5,
            pdl=True,
            early_release=early,
        )
        return o, low_m_gemm.fp8_grouped_lowm(
            o.view(b * t, h * d), w, s, n, n_tiles=tiles, early_oa=early
        )

    def same(xs, ys):
        return all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(xs, ys))

    q = torch.randn(b, t, h, d, device="cuda", generator=g).to(torch.bfloat16)
    with flashinfer_mxfp8_decode_graph_capture():
        assert same(chain(q, False), chain(q, True))
        graphs, outs = {}, {}
        for early in (False, True):
            chain(q, early)
            torch.cuda.synchronize()
            graphs[early] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[early]):
                outs[early] = chain(q, early)
    for _ in range(20):
        q.copy_(torch.randn(b, t, h, d, device="cuda", generator=g).to(torch.bfloat16))
        graphs[False].replay()
        plain = [x.clone() for x in outs[False]]
        graphs[True].replay()
        assert same(plain, outs[True])
