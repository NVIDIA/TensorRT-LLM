# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 V4.1 draft kernels and placement."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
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
from tensorrt_llm._torch.models import modeling_dspark as dspark
from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkDraftModel
from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC
from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_post_update
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import (
    copy_transfers,
    is_replicated_cover,
    plan_layer_copy_moves,
)
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires SM103 and CuTe DSL",
)


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize(("batch", "k"), [(64, 3), (65, 3), (256, 1), (512, 1), (768, 1)])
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
    actual = prepare.dspark_accept_prepare(tokens, draft, positions, slots, *state, **kwargs)
    torch.testing.assert_close(
        (*actual, *state), (*accepted, *expected, *expected_state), rtol=0, atol=0
    )


@pytest.mark.parametrize("ep", [8, 16, 32])
def test_draft_replicas(ep):
    config = SimpleNamespace(
        moe_load_balancer=MoeLoadBalancerConfig(num_slots=128, layer_updates_per_iter=0),
        pretrained_config=SimpleNamespace(n_routed_experts=128),
        mapping=SimpleNamespace(moe_ep_size=ep, moe_ep_rank=0),
    )
    with patch.object(dspark, "_draft_learns_placement", return_value=True):
        lb = DSv41DSparkDraftModel._draft_load_balancer_config(config)
        assert dspark.DSv4DSparkDraftModel._draft_load_balancer_config(config).num_slots == 128
    assert lb.num_slots == 128 + ep and config.moe_load_balancer.num_slots == 128
    loads = np.ones(128)
    loads[0] = 512
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
        _replica_slots,
        replica_slot_table,
    )

    per_rank = lb.num_local_slots
    assert per_rank == 128 // ep + 1
    old = []
    for rank in range(ep):
        first = rank * (per_rank - 1)
        old.extend(range(first, first + per_rank - 1))
        old.append((first + per_rank - 1) % 128)
    new, moves = plan_layer_copy_moves(loads, old, per_rank, lambda x: x, ep)
    assert moves > 0 and new.count(0) > old.count(0)
    assert is_replicated_cover(new, 128, per_rank, ep)
    # Execute the actual transfer plan, preserving both expert weights and scales.
    src, dst = zip(*copy_transfers(old, new, per_rank))
    ids = torch.arange(128, device="cuda")
    selected = torch.stack((torch.zeros_like(ids), ids, (ids + 1) % 128), dim=-1)
    for values in (_bf16(128, 128), torch.rand(128, 8, device="cuda")):
        physical = values[old]
        physical[list(dst)] = physical[list(src)]
        assert torch.equal(physical, values[new])
        for rank in (0, ep - 1):
            slots = _replica_slots(replica_slot_table(new, 128, rank).cuda(), selected, 128)
            assert slots[:, 0].unique().numel() > 1
            assert torch.equal(physical[slots.long()], values[selected])


@pytest.mark.parametrize("m", [65, 128, 129, 191, 192])
def test_router_fp32(m):
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_glue_track2 import (
        dspark_mid_router_gemm_fp32,
    )

    # Every product and partial is representable. Rounding the result to BF16 would lose bits.
    x, w = [
        torch.randint(-16, 17, (rows, 5120), device="cuda").bfloat16() / 16 for rows in (m, 128)
    ]
    logits = dspark_mid_router_gemm_fp32(x, w)
    assert logits is not None and logits.dtype == torch.float32
    torch.testing.assert_close(logits, x.float() @ w.float().T, rtol=0, atol=0)
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import router_gemm_autotuned

    x.normal_()
    w.normal_()
    actual = dspark_mid_router_gemm_fp32(x, w)
    expected = router_gemm_autotuned(x, w)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert dspark_mid_router_gemm_fp32(x[:64], w) is None
    assert dspark_mid_router_gemm_fp32(x, w[:-1]) is None
    shifted = x.new_empty(x.numel() + 1)[1:].view_as(x)
    assert shifted.is_contiguous() and shifted.data_ptr() % 16
    assert dspark_mid_router_gemm_fp32(shifted, w) is None


def _draft_gate():
    from tensorrt_llm._torch.models import modeling_deepseekv4 as v4

    gate = v4.DeepseekV4Gate.__new__(v4.DeepseekV4Gate)
    torch.nn.Module.__init__(gate)
    gate.is_hashed = False
    gate.is_dspark_draft = True
    gate.weight = torch.nn.Parameter(_bf16(128, 5120))
    return gate


@pytest.mark.parametrize("rows", [1, 192])
def test_router_tuning_uses_rank_agreement(rows):
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.models import modeling_deepseekv4 as v4

    gate = _draft_gate()
    x = _bf16(rows, 5120)
    with (
        patch.object(AutoTuner.get(), "is_tuning_mode", True),
        patch.object(v4, "router_gemm_autotuned") as router,
    ):
        assert gate(x) is router.return_value
        router.assert_called_once_with(x, gate.weight)


@torch.inference_mode()
def test_router_small_m_preserves_tuned_reduction():
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import RouterGemmRunner

    gate = _draft_gate()
    x = torch.ones((64, 5120), device="cuda", dtype=torch.bfloat16)
    gate.weight.zero_()
    gate.weight[:, 0] = -1
    gate.weight[:, 1024] = 1
    gate.weight[:, 1280] = 2**-28
    # With a different split-K order the small term rounds away before cancellation.
    expected = RouterGemmRunner().forward([x, gate.weight], tactic=0)
    with patch.object(AutoTuner.get(), "choose_one", return_value=(0, 0)) as choose:
        result = gate(x)
        choose.assert_called_once()
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))


@torch.inference_mode()
def test_draft_gate_capture_and_replay(monkeypatch):
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import draft_glue_track2 as glue
    from tensorrt_llm._torch.models import modeling_deepseekv4 as v4

    gate = _draft_gate()
    monkeypatch.setattr(glue, "_router_cache", {})
    x = _bf16(193, 5120)
    expected = v4.router_gemm_autotuned(x, gate.weight)
    assert torch.equal(gate(x), expected)
    assert not glue._router_cache

    x = x[:192]
    expected = v4.router_gemm_autotuned(x, gate.weight)
    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold):
        fallback = gate(x)
    cold.replay()
    assert not glue._router_cache
    assert torch.equal(fallback, expected)

    assert torch.equal(gate(x), expected)
    assert glue._router_cache
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = gate(x)
    x.normal_()
    graph.replay()
    expected = v4.router_gemm_autotuned(x, gate.weight)
    assert torch.equal(logits.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(
    not dspark.IS_FLASHINFER_AVAILABLE, reason="The fused boundary requires FlashInfer RMSNorm"
)
@pytest.mark.parametrize("add", [False, True])
def test_post_collapse_norm(add):
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_glue_track2 import (
        dspark_head_close,
    )

    m, h = 256, 5120
    x, res = _bf16(m, h), _bf16(m, 4, h)
    shared = _bf16(m, h) if add else None
    post, comb, pre = [torch.rand(m, n, device="cuda") for n in (4, 16, 4)]
    norm = RMSNorm(hidden_size=h, eps=1e-6, dtype=torch.bfloat16, device=torch.device("cuda"))
    norm.weight.data.copy_(_bf16(h))
    want = norm(
        mHC.collapse(mhc_post_update(x if shared is None else x + shared, res, post, comb), pre)
    )
    got = dspark_head_close(x, res, post, comb, pre, norm.weight, 1e-6, addend=shared)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_head_argmax_add_base():
    from tensorrt_llm._torch.kernels.blackwell import argmax_epilogue as head

    assert head.select_add_base_tile(256) == ((256, 256), (2, 1))
    x, w, base = _bf16(257, 5120), _bf16(1024, 5120), _bf16(257, 1024)
    x[0].zero_()
    base[0].zero_()
    base[0, 3] = base[0, 999] = 1
    want = ((x @ w.T).float() + base.float()).argmax(-1)
    got = head.bf16_head_argmax_add_base(x, w, base)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("pdl", [False, True])
def test_k64_paged_attention(pdl, monkeypatch):
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setattr(attention, "_dspark_k64_cache", {})
    inputs = _make_inputs(
        block=1,
        heads=64,
        page_size=128,
        positions=[0, 1, 17, 63, 64, 65, 127, 128, 129, 151, 193, 257, 390, 99, 302, 511] * 16,
        capacities=([512] * 13 + [0, 256, 512]) * 16,
    )
    expected = _reference(**inputs)
    monkeypatch.setattr(attention, "_dspark_attention_kernel_cache", {})
    if pdl:
        attention.warmup_paged_dspark(inputs["q"].device, 128, 1, 1e-6, 1, {64}, tp_heads={64})
        assert set(attention._dspark_k64_cache) == {False, True}
    else:
        attention.warmup_fused_dsv4_dspark_attention(1, 1e-6, 64)
        assert set(attention._dspark_k64_cache) == {False}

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
    if pdl:
        queries.zero_()
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=3e-2)
    # Invoke the ordinary paged kernel on two smaller batches to check its exact
    # rounding, including the inverse RoPE and a split across physical pages.
    outputs = []
    for start in (0, 128):
        part = {
            key: (
                value[start : start + 128]
                if key not in ("kv_pages", "attn_sink", "softmax_scale")
                else value
            )
            for key, value in inputs.items()
        }
        outputs.append(attention.fused_dsv4_dspark_attention(**part))
    torch.testing.assert_close(actual, torch.cat(outputs), rtol=0, atol=0)
    inputs["positions"].zero_()
    inputs["valid_lengths"].zero_()
    inputs["kv_pages"].fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(actual, _reference(**inputs), rtol=5e-2, atol=3e-2)


@torch.inference_mode()
def test_single_step_adp_proposal():
    """The local folded boundary and high-batch head also run during graph replay."""
    from tensorrt_llm._torch.models.modeling_speculative import (
        VanillaMarkov,
        markov_prev_embeddings,
    )
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeSharedAdd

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
    residual = _bf16(batch, 1, 4, hidden)
    with patch.object(dspark, "IS_FLASHINFER_AVAILABLE", False):
        assert not model._fuses_local_moe_boundary(residual, batch)
    if not dspark.IS_FLASHINFER_AVAILABLE:
        return
    assert model._fuses_local_moe_boundary(residual, batch)
    assert not model._fuses_local_moe_boundary(residual[:1], 1)
    shared = MoeSharedAdd(_bf16(batch, hidden), _bf16(batch, hidden))
    post, comb, pre = [torch.rand(batch, n, device="cuda") for n in (4, 16, 4)]
    deferred = dspark.DSparkDeferredMoe(shared, post, comb, None, None)
    bonus = torch.arange(batch, device="cuda")

    def propose():
        return model.forward_head(residual, bonus, pre_mix=pre, deferred=deferred)[0]

    def expected():
        updated = mhc_post_update(shared.finalize(), residual[:, 0], post, comb)
        normalized = norm(mHC.collapse(updated, pre))
        logits = torch.nn.functional.linear(normalized, model.lm_head.weight)
        bias = torch.nn.functional.linear(markov_prev_embeddings(bonus, state._w1), state._w2)
        return (logits.float() + bias.float()).argmax(-1, keepdim=True)

    assert torch.equal(propose(), expected())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = propose()
    shared.routed.normal_()
    bonus.add_(17)
    graph.replay()
    assert torch.equal(tokens, expected())


def test_deepgemm_warmup_moves_live_draft_weights():
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_deepgemm import MegaMoEDeepGemm
    from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import (
        _pack_slot,
        _resolve_slot_tensors,
        _unpack_slot,
    )

    # Post-transform layout. FC2 aliases w2_weight and must be transferred once.
    owner = MegaMoEDeepGemm.__new__(MegaMoEDeepGemm)
    torch.nn.Module.__init__(owner)
    owner.num_slots = 144
    owner._t_l1_weight = _bf16(9, 16, 32)
    owner._t_l2_weight = owner.w2_weight = _bf16(9, 32, 8)
    owner._t_l1_scale_slot = torch.randn(9, 2, 16, device="cuda")
    owner._t_l2_scale_slot = torch.randn(9, 1, 32, device="cuda")
    layer = SimpleNamespace(moe=lambda: owner, slots_per_rank=9, index=0)
    layer.slot_tensors, size = _resolve_slot_tensors(layer)
    assert len(layer.slot_tensors) == 4
    buf = torch.empty(size, device="cuda", dtype=torch.uint8)
    _pack_slot(layer, 1, buf)
    _unpack_slot(layer, 8, buf)
    owner._refresh_draft_views(list(range(128)) + list(range(16)))
    for weights, scales in (owner._t_l1, owner._t_l2):
        assert torch.equal(weights[8], weights[1])
        assert torch.equal(scales[8], scales[1])


def test_multi_cta_padding_and_forced_accept_replay():
    batch = 65
    positions = torch.arange(2 * batch, device="cuda")
    logits = torch.zeros(2 * batch, 256, dtype=torch.bfloat16, device="cuda")
    logits.scatter_(1, positions[:, None], 1.0)
    draft = torch.zeros(batch, 1, device="cuda", dtype=torch.int32)
    ids = torch.arange(batch, device="cuda")
    padded = ids % 8 == 0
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
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        accepted, counts, bonus, rows, start, valid_out, *_ = step()
    for step_id in (1, 2):
        counter.fill_(step_id)
        graph.replay()
        want = 1 + (pool[(step_id * 17 + ids * 5) % 256] < 0.5).long()
        assert counter.item() == step_id
        assert torch.equal(counts.long(), want)
        assert torch.equal(accepted.flatten().long(), positions)
        assert torch.equal(rows, 2 * ids + want - 1)
        assert torch.equal(bonus, rows)
        assert torch.equal(start[padded], (2 * ids + want)[padded])
        assert torch.equal(valid_out[padded], want[padded])
        assert ctx[-1].item() == valid[-1].item() == 0 and not initialized[-1].item()
