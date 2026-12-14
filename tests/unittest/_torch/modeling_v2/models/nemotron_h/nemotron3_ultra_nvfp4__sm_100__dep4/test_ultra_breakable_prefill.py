# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Ultra recurrent kernels under changing breakable-graph batch metadata.

The graph is captured once on a full fresh context, then replays shorter carried,
mixed, generation-only and idle steps. Identical restored pools and explicit SR5
seeds permit bitwise comparisons of output, convolution state and FP16 SSM state.
This is a component gate; the four-rank model/accuracy gates remain separate.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
    breakable,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.breakable import (
    BreakablePrefillTarget,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.layers import (
    _Bound,
    _Mamba,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.cake_ssd_fp32 import CakeSsdRunners
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner

HEADS, HEAD_DIM, GROUPS, STATE_DIM = 256, 64, 8, 128
INNER = HEADS * HEAD_DIM
GROUP_WIDTH = GROUPS * STATE_DIM
CONV = INNER + 2 * GROUP_WIDTH
PROJECTED = INNER + CONV + HEADS
BUCKET, SLOTS = 256, 6


def _random(shape, generator, dtype=torch.bfloat16, scale=0.1):
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator) * scale


def _target(generator):
    dims = SimpleNamespace(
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
    bound = _Bound(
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
    target.core = SimpleNamespace(
        dims=dims, _bound=bound, ssm_init_fusion=True, cake_ssd=True, cake_runners=CakeSsdRunners()
    )
    target._layers = [(_Mamba(**values), None)]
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
    )


class _Body(nn.Module):
    def __init__(self, target, inputs, seeds):
        super().__init__()
        self.target, self.inputs, self.seeds = target, inputs, seeds

    def forward(self):
        # Projection-shaped copy is a captured segment. The generation convolution
        # updates its xBC columns in place, so every call needs fresh projected rows.
        projected = self.inputs * 1
        out = torch.full((BUCKET, HEADS, HEAD_DIM), torch.nan, device="cuda", dtype=torch.bfloat16)
        eager_on_graph(projected, out, self.seeds, 0, inner=self.target._mamba_core)
        return out.clone()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires GB200/SM100",
)
def test_ultra_breakable_mamba_refreshes_metadata_and_states():
    generator = torch.Generator(device="cuda").manual_seed(921744)
    target = _target(generator)
    inputs = _random((BUCKET, PROJECTED), generator)
    seeds = torch.tensor([717321, 827491], device="cuda", dtype=torch.int64)
    body = _Body(target, inputs, seeds)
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
    for _, lengths, slots, carried, gen_slots in cases:
        target.begin_step(_metadata(lengths, slots, carried, gen_slots), None)
        body()
    torch.cuda.synchronize()
    target.begin_step(_metadata((256,), (1,), (False,)), None)
    runner = BreakableCUDAGraphRunner(body)

    def engine_forward():
        return runner.capture_model_body(body) if runner.is_capturing else body()

    assert runner.capture(BUCKET, engine_forward)
    assert runner.has_graph(BUCKET)

    for index, (name, lengths, slots, carried, gen_slots) in enumerate(cases):
        target.begin_step(_metadata(lengths, slots, carried, gen_slots), None)
        inputs.copy_(_random(inputs.shape, generator))
        seeds.add_(index + 1)
        conv.copy_(initial_conv)
        ssm.copy_(initial_ssm)
        expected = body()
        expected_conv, expected_ssm = conv.clone(), ssm.clone()
        conv.copy_(initial_conv)
        ssm.copy_(initial_ssm)
        actual = runner.execute(BUCKET, body)
        torch.cuda.synchronize()
        for label, result, reference in (
            ("output", actual, expected),
            ("conv_state", conv, expected_conv),
            ("ssm_state", ssm, expected_ssm),
        ):
            torch.testing.assert_close(result, reference, rtol=0, atol=0, msg=f"{name}: {label}")
        active = sum(lengths) + len(gen_slots)
        assert torch.count_nonzero(actual[active:]).item() == 0, name
        print("ULTRA_BCG_MAMBA_STATE", name, "output_conv_ssm_exact", flush=True)
    runner.clear()


def test_attention_reuses_output_across_context_mixed_and_idle_steps(monkeypatch):
    target = BreakablePrefillTarget.__new__(BreakablePrefillTarget)
    target.core = SimpleNamespace(
        dims=SimpleNamespace(q_heads_r=64, kv_heads=2, head_dim=128),
        _bound=SimpleNamespace(pool_row={0: 0}),
        kv_unit_scale=None,
    )
    out = torch.full((8, 4), -1.0)
    qkv = torch.arange(32, dtype=out.dtype).view_as(out)

    def write_attention(q, output, **kwargs):
        assert torch.count_nonzero(output) == 0
        output.copy_(q)

    monkeypatch.setattr(breakable, "thop_attention", write_attention)
    monkeypatch.setattr(breakable, "attention_step_args", lambda md: {})
    for context, generation in [(8, 0), (3, 0), (2, 2), (0, 1), (0, 0)]:
        md = SimpleNamespace(
            num_contexts=int(context > 0),
            num_ctx_tokens=context,
            num_seqs=int(context > 0) + generation,
            num_tokens=context + generation,
            seq_lens=torch.tensor(
                ([context] if context else []) + [1] * generation, dtype=torch.int32
            ),
            max_seq_len=98304,
        )
        target.begin_step(md, None)
        target._attention_core(qkv, out, 0)
        active = context + generation
        torch.testing.assert_close(out[:active], qkv[:active])
        assert torch.count_nonzero(out[active:]) == 0
