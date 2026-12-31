# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's route into the Helix value exchange (``K31MLA._helix_value_exchange``, the generation
attention that hands it the output buffer), on a stand-in layer and one sm_103 GPU.

The CP 8 group is emulated on the device: the peers' push-only launches, then the layer's launch through the route.
The route's result must be the bits of the same launch made directly, a step it does not serve must launch, take
and record nothing, and what only one rank can see (a tensor's place in memory, its no-op rows) must never make it
leave an exchange its peers run.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (  # noqa: E402
    helix_value as hv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (  # noqa: E402
    PACKED_GATE_OUT,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

WORLD, HEADS, PADDED = 8, 96, 128
OWNED = HEADS // WORLD
LATENT, VALUE = hv.LATENT, hv.VALUE
BF = torch.bfloat16
ROWS = 6
route = modeling.K31MLA._helix_value_exchange


def _group(rows_max=48):
    need = hv.K31HelixValue.bytes_needed(rows_max, HEADS, WORLD)
    buffers = [torch.empty(need, dtype=torch.uint8, device="cuda") for _ in range(WORLD)]
    group = [
        hv.K31HelixValue(buffers, r, rows_max, HEADS, pdl=False, compile_all=False)
        for r in range(WORLD)
    ]
    for g in group:
        g.arm()
    return group


def _inputs(rows, seed):
    """The group's padded attention outputs in rank order, the bounds whose zeros are each rank's no-op rows, and
    the V weight of every head."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    partials = torch.randn(WORLD, rows, PADDED * LATENT, device="cuda", generator=gen).to(BF)
    stats = torch.empty(WORLD, rows, PADDED, 2, device="cuda")
    stats[..., 0] = torch.randn(WORLD, rows, PADDED, device="cuda", generator=gen) * 4.0
    stats[..., 1] = torch.rand(WORLD, rows, PADDED, device="cuda", generator=gen) * 29.5 + 0.5
    bounds = (torch.rand(WORLD, rows, device="cuda", generator=gen) >= 0.3).int()
    bounds[:, 0] = 0  # row 0: no rank contributes
    v_full = (torch.randn(HEADS, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(BF)
    return partials, stats, bounds, v_full


def _of(rank, partials, stats, bounds, v_full):
    return (
        partials[rank][:, : HEADS * LATENT],
        stats[rank][:, :HEADS],
        bounds[rank] == 0,
        v_full[rank * OWNED : (rank + 1) * OWNED],
    )


def _push_peers(group, case):
    for r in range(1, WORLD):
        partial, stat, mask, weight = _of(r, *case)
        group[r].run(partial, stat, mask, None, weight, do_merge=False)


def _metadata(bounds, num_contexts=0):
    """A step's metadata as the route reads it: the per-token bounds whose zeros are this rank's no-op rows."""
    return SimpleNamespace(
        num_contexts=num_contexts, helix_kv_bounds=bounds, _helix_spec_tokens_valid=True
    )


def _layer(group, v_full, rows=ROWS, *, gate=True, layer_idx=7):
    hidden = torch.zeros(rows, 64, dtype=BF, device="cuda")
    packed = torch.empty(rows, 40 + OWNED * VALUE, device="cuda").uniform_(-4, 4).to(BF)
    layer = SimpleNamespace(
        _k31_helix_value_rows=24,
        _k31_helix_value=group[0],
        _k31_helix_value_weight=None,
        _k31_output_gate_fused=None,
        mapping=SimpleNamespace(cp_rank=0),
        layer_idx=layer_idx,
        use_output_gate=gate,
        num_heads_tp=HEADS,
        num_heads_tp_cp=OWNED,
        num_heads_attn=PADDED,
        kv_lora_rank=LATENT,
        v_head_dim=VALUE,
        v_b_proj=v_full[:OWNED],
    )
    setattr(layer, PACKED_GATE_OUT, (hidden, packed[:, 40:]) if gate else None)
    return layer, hidden


def _output(rows=ROWS):
    return torch.empty(rows, OWNED * VALUE, dtype=BF, device="cuda")


def _untouched(layer, group, packed, state):
    """Nothing was launched or taken: the generic combine runs with the packed gate still pending, and the rank's
    slot rotation is where it was (``state``)."""
    assert getattr(layer, PACKED_GATE_OUT) is packed
    assert layer._k31_output_gate_fused is None
    torch.cuda.synchronize()
    assert torch.equal(group[0].state, state)
    assert group[0].armed()


@pytest.mark.parametrize("with_gate", [True, False])
def test_route_runs_the_exchange(with_gate):
    group = _group()
    case = _inputs(ROWS, 3)
    layer, hidden = _layer(group, case[3], gate=with_gate)
    gate = getattr(layer, PACKED_GATE_OUT)[1] if with_gate else None
    output = _output()

    _push_peers(group, case)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    if with_gate:
        # The kernel took the gate: the output gate passes this input's output through, once.
        assert getattr(layer, PACKED_GATE_OUT) is None
        assert layer._k31_output_gate_fused == hidden.data_ptr()
        assert modeling.K31GatedMLA._apply_output_gate(layer, hidden, output) is output
        assert layer._k31_output_gate_fused is None
    else:
        assert layer._k31_output_gate_fused is None

    _push_peers(group, case)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, gate, weight)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert group[0].armed()


def test_route_copies_what_only_this_rank_lays_out_differently():
    """Tensors the kernel cannot read where they lie (a partial or statistics at an odd offset, an output with a
    head axis) are copied: a rank must not leave an exchange its peers run."""
    group = _group()
    case = _inputs(ROWS, 13)
    layer, _ = _layer(group, case[3], gate=False)

    def shifted(tensor):
        flat = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="cuda")
        flat[1:] = tensor.reshape(-1)
        return flat[1:].view(tensor.shape)

    odd_partial, odd_stats = shifted(case[0][0]), shifted(case[1][0])
    assert odd_partial.data_ptr() % 16 and odd_stats.data_ptr() % 8
    # Every other row of a wider buffer, with the head axis the V projection's output view has.
    output = torch.empty(2 * ROWS, OWNED, VALUE, dtype=BF, device="cuda")[::2]
    assert not output.is_contiguous()

    _push_peers(group, case)
    assert route(layer, odd_partial, odd_stats, _metadata(case[2][0]), output)
    _push_peers(group, case)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight)
    torch.testing.assert_close(output.reshape(ROWS, -1), expect, rtol=0, atol=0)


def test_route_writes_an_output_at_an_odd_offset():
    """A contiguous output at an odd BF16 offset takes the result through an aligned temporary: the kernel stores
    four-byte words."""
    group = _group()
    case = _inputs(ROWS, 17)
    layer, _ = _layer(group, case[3], gate=False)
    flat = torch.full((ROWS * OWNED * VALUE + 1,), -7.0, dtype=BF, device="cuda")
    output = flat[1:].view(ROWS, OWNED * VALUE)
    assert output.is_contiguous() and output.data_ptr() % 4

    _push_peers(group, case)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    _push_peers(group, case)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)
    assert flat[0].item() == -7.0


def test_route_copies_a_noncontiguous_v_weight_and_a_replaced_one():
    """A V weight the kernel cannot read where it lies is copied once and reused; a replaced weight gets its own
    copy. Each result equals a direct launch with the contiguous weight of the same values."""
    group = _group()
    case = _inputs(ROWS, 19)
    layer, _ = _layer(group, case[3], gate=False)

    def strided(weight):
        wide = torch.zeros(*weight.shape[:-1], 2 * weight.shape[-1], dtype=BF, device="cuda")
        wide[..., ::2] = weight
        return wide[..., ::2]

    partial, stat, mask, _weight = _of(0, *case)
    for seed in (23, 29):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        weight = (torch.randn(OWNED, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(
            BF
        )
        layer.v_b_proj = strided(weight)
        assert not layer.v_b_proj.is_contiguous()
        for _ in range(2):
            output = _output()
            _push_peers(group, case)
            # The route takes the padded attention output (all 128 heads); ``partial`` and ``stat`` are its
            # 96-head views for the direct launch.
            assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
            assert layer._k31_helix_value_weight[0] is layer.v_b_proj
            _push_peers(group, case)
            expect = group[0].run(partial, stat, mask, None, weight)
            torch.testing.assert_close(output, expect, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case_name",
    [
        "off",
        "too_many_rows",
        "more_rows_than_a_launch_serves",
        "context_rows",
        "fp32_partial",
        "other_latent_width",
        "fp64_statistics",
        "breakable_cuda_graph",
    ],
)
def test_route_declines(case_name, monkeypatch):
    rows = 30 if case_name == "too_many_rows" else ROWS
    group = _group(rows_max=4 if case_name == "more_rows_than_a_launch_serves" else 48)
    case = _inputs(rows, 5)
    layer, _ = _layer(group, case[3], rows)
    partial, stat = case[0][0], case[1][0]
    metadata = _metadata(case[2][0])
    if case_name == "off":
        layer._k31_helix_value_rows = 0
    elif case_name == "context_rows":
        metadata.num_contexts = 1
    elif case_name == "fp32_partial":
        partial = partial.float()
    elif case_name == "other_latent_width":
        partial = partial[:, : PADDED * LATENT // 2]
    elif case_name == "fp64_statistics":
        stat = stat.double()
    elif case_name == "breakable_cuda_graph":
        monkeypatch.setattr(modeling, "is_in_breakable_cuda_graph", lambda: True)
    packed = getattr(layer, PACKED_GATE_OUT)
    state = group[0].state.clone()
    assert not route(layer, partial, stat, metadata, _output(rows))
    _untouched(layer, group, packed, state)


def test_route_sets_up_the_group_workspace_in_its_first_step(monkeypatch):
    group = _group()
    case = _inputs(ROWS, 11)
    layer, _ = _layer(group, case[3], gate=False)
    layer._k31_helix_value = None
    layer._k31_helix_value_rows = None
    asked = []

    def rows_of(*args):
        asked.append(("rows", *args))
        return 16

    def workspace_of(*args):
        asked.append(("workspace", *args))
        return group[0]

    monkeypatch.setattr(modeling, "helix_value_rows", rows_of)
    monkeypatch.setattr(modeling, "helix_value_workspace", workspace_of)
    # Not while a CUDA graph is captured: the setup is collective and compiles kernels.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    output = _output()
    assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    # The deployment's limit is asked once, with the target's constant.
    assert asked == [("rows", layer.mapping, HEADS, modeling._K31_HELIX_VALUE_MAX_ROWS)]
    assert layer._k31_helix_value_rows == 16 and layer._k31_helix_value is None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _push_peers(group, case)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    # The deployment's limit, not this step's rows: every rank asks for the same workspace.
    assert asked[1:] == [
        ("workspace", layer.mapping, HEADS, 16, modeling._K31_HELIX_VALUE_DEDICATED_PUSHERS)
    ]
    assert layer._k31_helix_value is group[0]
    _push_peers(group, case)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)


def test_route_serves_a_step_of_one_exchange():
    """A layer whose exchange is the only one of each step is served step after step: the slots rotate on the
    device, so two consecutive exchanges never share one."""
    group = _group()
    case = _inputs(ROWS, 4)
    layer, _ = _layer(group, case[3], gate=False)
    partial, stat, mask, weight = _of(0, *case)
    _push_peers(group, case)
    expect = group[0].run(partial, stat, mask, None, weight)
    for _ in range(4):
        output = _output()
        _push_peers(group, case)
        assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
        torch.testing.assert_close(output, expect, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert group[0].armed()


def test_route_keeps_the_generic_combine_after_a_failed_setup(monkeypatch):
    group = _group()
    case = _inputs(ROWS, 12)
    layer, _ = _layer(group, case[3])
    layer._k31_helix_value = None
    asked = []
    monkeypatch.setattr(modeling, "helix_value_workspace", lambda *args: asked.append(args))
    packed = getattr(layer, PACKED_GATE_OUT)
    state = group[0].state.clone()
    for _ in range(2):
        assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output())
    # Asked once; the layer is off from then on, on every rank.
    assert len(asked) == 1 and layer._k31_helix_value_rows == 0
    _untouched(layer, group, packed, state)


def test_route_fails_on_a_noop_mask_that_misses_rows():
    """Only this rank sees its no-op rows. A mask that does not cover the step's rows is an error, not a quiet no
    that would leave the peers' kernels waiting for this rank's partials."""
    group = _group()
    case = _inputs(ROWS, 5)
    layer, _ = _layer(group, case[3])
    packed = getattr(layer, PACKED_GATE_OUT)
    state = group[0].state.clone()
    metadata = _metadata(case[2][0][: ROWS - 1])
    with pytest.raises(ValueError, match="no-op mask"):
        route(layer, case[0][0], case[1][0], metadata, _output())
    _untouched(layer, group, packed, state)
    # A step every rank turns down (here: the deployment does not take the exchange) leaves the mask to the
    # generic combine.
    layer._k31_helix_value_rows = 0
    assert not route(layer, case[0][0], case[1][0], metadata, _output())


def test_route_keeps_the_gate_pending_when_the_launch_fails():
    group = _group()
    case = _inputs(ROWS, 6)
    layer, _ = _layer(group, case[3])
    packed = getattr(layer, PACKED_GATE_OUT)

    def no_launch(*args, **kwargs):
        raise RuntimeError("no launch")

    group[0].run = no_launch
    with pytest.raises(RuntimeError, match="no launch"):
        route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output())
    # The gate was not applied: it stays with the generic gate.
    assert getattr(layer, PACKED_GATE_OUT) is packed
    assert layer._k31_output_gate_fused is None


@pytest.mark.parametrize("served", [True, False])
def test_generation_attention_ends_in_the_value_buffer_of_a_served_step(monkeypatch, served):
    """``_attn_forward_gen`` hands a generation phase's output buffer to the route: a served step returns None with
    the values in the buffer, any other step the combined latent for the V projection; a phase without a value
    buffer never asks."""
    calls = []
    partial, stats, latent, metadata, buffer = object(), object(), object(), object(), object()
    monkeypatch.setattr(modeling, "helix_mla_partials", lambda mla, q, md, **kw: (partial, stats))
    monkeypatch.setattr(
        modeling, "helix_mla_combine", lambda mla, p, s, md: calls.append("combine") or latent
    )

    def exchange(p, s, md, out):
        assert (p, s, md, out) == (partial, stats, metadata, buffer)
        calls.append("exchange")
        return served

    layer = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: True), _helix_value_exchange=exchange
    )
    forward = modeling.K31MLA._attn_forward_gen
    assert forward(layer, object(), metadata) is latent
    assert calls == ["combine"]
    del calls[:]
    result = forward(layer, object(), metadata, value_out=buffer)
    if served:
        assert result is None and calls == ["exchange"]
    else:
        assert result is latent and calls == ["exchange", "combine"]
