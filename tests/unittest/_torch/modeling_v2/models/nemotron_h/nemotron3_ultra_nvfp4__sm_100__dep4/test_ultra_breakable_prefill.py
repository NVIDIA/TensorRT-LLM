# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Ultra recurrent kernels under changing breakable-graph batch metadata.

The graph is captured once on a full fresh context, then replays shorter carried,
mixed, generation-only and idle steps. Identical restored pools and explicit SR5
seeds permit bitwise comparisons of output, convolution state and FP16 SSM state.
This is a component gate; the four-rank model/accuracy gates remain separate.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.nemotron_h import breakable as boundaries
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.cache import BoundCache
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
    breakable,
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.breakable import (
    BreakablePrefillTarget,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.layers import (
    _Attention,
    _Mamba,
    _Moe,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.cake_ssd_fp32 import CakeSsdRunners
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.gather_initial_state_fp32 import (
    gather_initial_state_fp32,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner

HEADS, HEAD_DIM, GROUPS, STATE_DIM = 256, 64, 8, 128
INNER = HEADS * HEAD_DIM
GROUP_WIDTH = GROUPS * STATE_DIM
CONV = INNER + 2 * GROUP_WIDTH
PROJECTED = INNER + CONV + HEADS
BUCKET, SLOTS = 256, 6


def _random(shape, generator, dtype=torch.bfloat16, scale=0.1):
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator) * scale


def _decoder(dims, bound):
    cls = modeling.NemotronUltraDep4ModelingV2
    core = cls.__new__(cls)
    nn.Module.__init__(core)
    core.dims, core._bound = dims, bound
    core.max_norm_fp8_rows = core.max_shared_fp8_rows = 0
    return core


def _target(generator):
    dims = SimpleNamespace(
        q_width_r=4,
        norm_group=INNER // GROUPS,
        d_inner_r=INNER,
        gn_r=GROUP_WIDTH,
        conv_r=CONV,
        heads_r=HEADS,
        head_dim_ssm=HEAD_DIM,
        groups_r=GROUPS,
        ssm_state=STATE_DIM,
    )
    values = dict.fromkeys(_Mamba._fields)
    a = -torch.linspace(0.25, 1.25, HEADS, device="cuda", dtype=torch.float32)
    d = torch.ones(HEADS, device="cuda", dtype=torch.float32)
    bias = torch.linspace(-4.0, -3.0, HEADS, device="cuda", dtype=torch.float32)
    values.update(
        conv_w=_random((CONV, 4), generator),
        conv_b=_random((CONV,), generator),
        A=a,
        A_hd=a[:, None, None].expand(HEADS, HEAD_DIM, STATE_DIM),
        D=d,
        D_hd=d[:, None].expand(HEADS, HEAD_DIM),
        D_cake=d.to(torch.bfloat16),
        dt_bias=bias,
        dt_bias_hd=bias[:, None].expand(HEADS, HEAD_DIM),
    )
    bound = BoundCache(
        cm=None,
        pool_row={},
        conv={0: _random((SLOTS, CONV, 3), generator)},
        ssm={0: _random((SLOTS, HEADS, HEAD_DIM, STATE_DIM), generator, torch.float16, 0.05)},
        verify_states={},
        stochastic_rounding=True,
        philox_rounds=5,
        seed_base=12345,
    )
    target = BreakablePrefillTarget.__new__(BreakablePrefillTarget)
    target.core = _decoder(dims, bound)
    target.core.initial_state = gather_initial_state_fp32
    target.core.cake_runners = CakeSsdRunners()
    target.core.side_stream = torch.cuda.Stream()
    target.core.compact_moe = True
    target.core.model_config = SimpleNamespace(mapping=None)
    target.core.moe_token_cap = BUCKET
    target.core.dp_group = target.core.dp_process_group = None
    target.core.moe_output_norm = lambda out, shared, residual, *_: (out + shared, residual)
    target._layers = [(_Mamba(**values), None), (_Moe(**dict.fromkeys(_Moe._fields)), None)]
    target._step = None
    return target


def _metadata(lengths, context_slots, carried, generation_slots=()):
    nc, nct = len(lengths), sum(lengths)
    ns, nt = nc + len(generation_slots), nct + len(generation_slots)
    mm = None
    if nt:
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        mm = SimpleNamespace(
            state_indices=torch.tensor(
                (*context_slots, *generation_slots), device="cuda", dtype=torch.int32
            ),
            has_initial_states=torch.tensor(carried, device="cuda", dtype=torch.bool),
            query_start_loc=torch.tensor(boundaries, device="cuda", dtype=torch.int32),
            use_initial_states=any(carried),
            chunk_size=128,
        )
    return SimpleNamespace(
        num_contexts=nc,
        num_ctx_tokens=nct,
        num_seqs=ns,
        num_tokens=nt,
        seq_lens=torch.tensor([*lengths, *([1] * len(generation_slots))], dtype=torch.int32),
        mamba_metadata=mm,
        kv_cache_manager=None,
        padded_num_tokens=None,
        all_rank_num_tokens=[BUCKET] * 4,
    )


def _shell(target, monkeypatch):
    # Exercise both real forwards without allocating an Ultra checkpoint or LM head.
    cls = modeling.ModelingV2Nemotron3UltraNvfp4Sm100Dep4
    shell = cls.__new__(cls)
    nn.Module.__init__(shell)
    shell.model = target.core
    shell.model._breakable = target
    shell.spec_worker = shell.lm_head = None
    shell.logits_processor = SimpleNamespace(forward=lambda x, *_: x)
    target._norm0, target._eps = None, 1e-5
    monkeypatch.setattr(breakable, "flashinfer_rmsnorm", lambda x, *_: x)
    monkeypatch.setattr(breakable, "flashinfer_fused_add_rmsnorm", lambda x, r, *_: (x, r))
    monkeypatch.setattr(breakable, "cublas_mm", lambda x, _: x)
    return shell


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires GB200/SM100",
)
def test_ultra_breakable_mamba_refreshes_metadata_and_states(monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(921744)
    target = _target(generator)
    inputs = _random((BUCKET, PROJECTED), generator)
    seeds = torch.tensor([717321, 827491], device="cuda", dtype=torch.int64)
    shell = _shell(target, monkeypatch)
    # Keep the real Mamba boundary and MoE side-stream fork/join. Cloning the
    # projection protects the inputs from the in-place generation convolution.
    monkeypatch.setattr(breakable, "rounding_seeds", lambda *_: seeds[None])
    monkeypatch.setattr(breakable, "static_quantize_e4m3_per_tensor", lambda x, _: x)
    monkeypatch.setattr(breakable, "cublas_scaled_mm", lambda x, *a, **kw: x.clone())
    monkeypatch.setattr(breakable, "rms_norm_gated_grouped", lambda x, *a, **kw: x)
    monkeypatch.setattr(breakable, "_compact_routed_experts", lambda layer, x, *a, **kw: x.clone())
    monkeypatch.setattr(breakable, "reducescatter", lambda x, *_: x)

    bound = target.core._bound
    conv, ssm = bound.conv[0], bound.ssm[0]
    initial_conv, initial_ssm = conv.clone(), ssm.clone()

    cases = (
        ("full_fresh", (256,), (1,), (False,), ()),
        ("ragged_carried_and_fresh", (19, 7), (1, 3), (True, False), ()),
        ("mixed_carried_and_generation", (17,), (2,), (True,), (0, 4)),
        ("generation_only", (), (), (), (1, 3)),
        ("idle_without_mamba_metadata", (), (), (), ()),
        ("short_fresh_after_idle", (3,), (0,), (False,), ()),
        ("ragged_chunk_boundary", (129, 13), (2, 4), (False, False), ()),
        ("carried_partial_chunks", (1, 127, 3), (1, 2, 5), (True, False, True), ()),
    )
    # Warm all dynamic boundary paths and their stream-local Cake plans before
    # capture. Their Python must still run with new metadata at every replay.
    with enable_breakable_cuda_graph():
        for _, lengths, slots, carried, gen_slots in cases:
            shell(_metadata(lengths, slots, carried, gen_slots), inputs_embeds=inputs)
    torch.cuda.synchronize()
    md = _metadata((BUCKET,), (1,), (False,))
    runner = BreakableCUDAGraphRunner(shell.model)

    def body():
        return shell(md, inputs_embeds=inputs)

    def engine_forward():
        return runner.capture_model_body(body) if runner.is_capturing else body()

    assert runner.capture(BUCKET, engine_forward)
    assert runner.has_graph(BUCKET)

    for index, (name, lengths, slots, carried, gen_slots) in enumerate(cases):
        md = _metadata(lengths, slots, carried, gen_slots)
        inputs.copy_(_random(inputs.shape, generator))
        seeds.add_(index + 1)
        conv.copy_(initial_conv)
        ssm.copy_(initial_ssm)
        actual = runner.execute(BUCKET, body)
        actual_conv, actual_ssm = conv.clone(), ssm.clone()
        conv.copy_(initial_conv)
        ssm.copy_(initial_ssm)
        with enable_breakable_cuda_graph():
            expected = body()
        torch.cuda.synchronize()
        for label, result, reference in (
            ("output", actual, expected),
            ("conv_state", actual_conv, conv),
            ("ssm_state", actual_ssm, ssm),
        ):
            torch.testing.assert_close(result, reference, rtol=0, atol=0, msg=f"{name}: {label}")
        active = sum(lengths) + len(gen_slots)
        assert torch.count_nonzero(actual[active:]).item() == 0, name
        print("ULTRA_BCG_MAMBA_STATE", name, "output_conv_ssm_exact", flush=True)
    runner.clear()


@pytest.mark.cpu_only
def test_shell_refreshes_attention_across_context_mixed_and_idle_steps(monkeypatch):
    target = BreakablePrefillTarget.__new__(BreakablePrefillTarget)
    target.core = _decoder(
        SimpleNamespace(q_heads_r=1, q_width_r=4, kv_heads=1, head_dim=4),
        SimpleNamespace(cm=None, pool_row={0: 0}, stochastic_rounding=False),
    )
    target.core.kv_unit_scale = torch.ones(1)
    target._layers = [(_Attention(qkv=torch.eye(4), o=torch.eye(4)), None)]
    target._step = None
    shell = _shell(target, monkeypatch)
    qkv = torch.arange(32, dtype=torch.float32).reshape(8, 4)

    def write_attention(q, output, slot, **kwargs):
        assert torch.count_nonzero(output) == 0
        output.copy_(q + slot)

    monkeypatch.setattr(boundaries, "thop_attention", write_attention)
    monkeypatch.setattr(
        boundaries, "attention_step_args", lambda md: {"slot": md.kv_cache_block_offsets[0]}
    )
    for slot, (context, generation) in enumerate([(8, 0), (3, 0), (2, 2), (0, 1), (0, 0)]):
        md = SimpleNamespace(
            num_contexts=int(context > 0),
            num_ctx_tokens=context,
            num_seqs=int(context > 0) + generation,
            num_tokens=context + generation,
            seq_lens=torch.tensor(
                ([context] if context else []) + [1] * generation, dtype=torch.int32
            ),
            max_seq_len=98304,
            kv_cache_manager=None,
            padded_num_tokens=None,
            all_rank_num_tokens=[8] * 4,
            kv_cache_block_offsets=[slot],
        )
        with enable_breakable_cuda_graph():
            out = shell(md, inputs_embeds=qkv)
        active = context + generation
        torch.testing.assert_close(out[:active], qkv[:active] + slot)
        assert torch.count_nonzero(out[active:]) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_cls", [modeling.PrefillTarget, modeling.DecodeTarget, BreakablePrefillTarget]
)
@pytest.mark.parametrize("rows,limit,fused", [(2, 2, True), (3, 2, False), (2, 0, False)])
def test_shared_down_input_obeys_projection_row_limit(monkeypatch, target_cls, rows, limit, fused):
    """Drive the actual step body with small, distinguishable projection inputs."""
    module = breakable if target_cls is BreakablePrefillTarget else modeling
    # Mixed prefill has two requests, verify has one, and breakable has one
    # active token. Only the projected row count crosses the launch limit.
    context = rows - 1 if target_cls is modeling.PrefillTarget else 0
    lengths = [context, 1] if context else [rows]
    if module is breakable:
        context, lengths = 1, [1]
    md = SimpleNamespace(
        num_contexts=int(context > 0),
        num_ctx_tokens=context,
        num_seqs=len(lengths),
        num_tokens=sum(lengths),
        seq_lens=torch.tensor(lengths),
        max_seq_len=32,
        all_rank_num_tokens=[rows] * 4,
        mamba_metadata=SimpleNamespace(
            state_indices=torch.arange(len(lengths)),
            query_start_loc=torch.tensor([0, context]),
            has_initial_states=torch.tensor([False]),
            use_initial_states=False,
        ),
    )
    spec = SimpleNamespace(runtime_draft_len=rows - 1 if target_cls is modeling.DecodeTarget else 0)
    stream = SimpleNamespace(wait_stream=lambda _: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    if module is modeling:
        monkeypatch.setattr(module, "attention_step_args", lambda _: {})
    monkeypatch.setattr(module, "flashinfer_rmsnorm", lambda x, *_: x)
    monkeypatch.setattr(module, "cublas_mm", lambda x, _: x)
    monkeypatch.setattr(module, "static_quantize_e4m3_per_tensor", lambda x, _: x)
    monkeypatch.setattr(module, "_compact_routed_experts", lambda layer, x, *a, **kw: x)
    monkeypatch.setattr(module, "reducescatter", lambda x, *_: x)
    down_inputs = []
    layer = _Moe(**{name: torch.ones(1) for name in _Moe._fields})

    def project(x, weight, *args, **kwargs):
        if weight is layer.sh_down:
            down_inputs.append(x)
        return x

    def fused_relu2(x, scale):
        assert fused, "fused ReLU2 ran outside its launch limit"
        assert scale is layer.sh_down_is
        return torch.full_like(x, 17)

    monkeypatch.setattr(module, "cublas_scaled_mm", project)
    monkeypatch.setattr(module, "relu2_static_fp8", fused_relu2)
    target = target_cls.__new__(target_cls)
    target.core = SimpleNamespace(
        dims=SimpleNamespace(
            q_width_r=4,
            d_inner_r=4,
            conv_r=4,
            heads_r=1,
            head_dim_ssm=4,
            gn_r=1,
            groups_r=1,
            ssm_state=4,
        ),
        _bound=SimpleNamespace(stochastic_rounding=False),
        max_norm_fp8_rows=0,
        max_shared_fp8_rows=limit,
        model_config=SimpleNamespace(mapping=SimpleNamespace(tp_rank=0)),
        side_stream=stream,
        dp_group=None,
        dp_process_group=None,
        compact_moe=True,
        moe_token_cap=4,
        moe_output_norm=lambda out, shared, residual, *_: (shared, residual),
    )
    target._eps, target._norm0 = 1e-5, torch.ones(4)
    target._layers = [(layer, None)]
    if module is breakable:
        target.begin_step(md, spec)
    else:
        target._contract_pending = False
    x = torch.tensor([[-1.0, 0.0, 1.0, 2.0]]).repeat(rows, 1)
    target.forward(md, inputs_embeds=x, spec_metadata=spec)
    assert len(down_inputs) == 1
    expected = torch.full_like(x, 17) if fused else x.relu().square()
    torch.testing.assert_close(down_inputs[0], expected)
