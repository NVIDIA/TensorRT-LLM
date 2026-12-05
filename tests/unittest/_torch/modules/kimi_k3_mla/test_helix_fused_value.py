# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The fused Helix value exchange of Kimi K3 MLA generation steps (k31_helix_value) and its K3.1 route.

On one GPU the ranks of a group take turns on the device: every rank's push-only launch, then the launches that
merge. That checks the arithmetic, the cell layout and the re-arming; the publish protocol on real peers is
tests/unittest/_torch/multi_gpu/test_k31_helix_value_group.py."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention

LATENT, VALUE = 512, 128
BF = torch.bfloat16
KERNEL_MODULE = "tensorrt_llm._torch.kernels.blackwell.k31_helix_value"


def _kernel_runs(world=8, heads=96) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv
    except ImportError:
        return False
    return hv.can_run(torch.device("cuda", 0), world, heads, LATENT, VALUE)


needs_kernel = pytest.mark.skipif(
    not _kernel_runs(), reason="needs an SM100 / SM103 / SM107 GPU and the CuTe DSL"
)


def _group(world, heads, rows_max=48, dedicated_pushers=False):
    from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv

    need = hv.K31HelixValue.bytes_needed(rows_max, heads, world)
    buffers = [torch.empty(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    group = [
        hv.K31HelixValue(
            buffers,
            r,
            rows_max,
            heads,
            pdl=False,
            compile_all=False,
            dedicated_pushers=dedicated_pushers,
        )
        for r in range(world)
    ]
    for g in group:
        g.arm()
    return group


def _inputs(rows, world, heads, seed, with_zero):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    owned = heads // world
    partials, stats, zeros = [], [], []
    for r in range(world):
        p = torch.randn(rows, heads * LATENT, device="cuda", generator=gen).to(BF)
        s = torch.empty(rows, heads, 2, device="cuda")
        s[..., 0] = torch.randn(rows, heads, device="cuda", generator=gen) * 4.0
        s[..., 1] = torch.rand(rows, heads, device="cuda", generator=gen) * 29.5 + 0.5
        z = None
        if with_zero:
            z = torch.rand(rows, device="cuda", generator=gen) < 0.3
            z[0] = True  # row 0: no rank contributes
            # What an attention kernel leaves in a row with no key.
            p[z] = float("nan")
            s[z] = float("nan")
        partials.append(p)
        stats.append(s)
        zeros.append(z)
    v_full = (torch.randn(heads, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(BF)
    # The gate is a column slice of the wider packed projection output.
    wide = torch.empty(rows, owned * VALUE + 64, device="cuda").uniform_(-6, 6).to(BF)
    return partials, stats, zeros, v_full, wide[:, 32 : 32 + owned * VALUE]


def _assert_arrived(group, slot, rows):
    """Every cell the merges of ``rows`` rows of ``slot`` wait for has arrived (a merge would spin on a
    missing one): the statistics of every source, and all of a latent row or, for a source that sent the
    statistics of an empty row (a +0 sum), none of it."""
    from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv
    from tensorrt_llm._torch.kernels.blackwell.k3_lamport_ar import SENTINEL

    torch.cuda.synchronize()
    for g in group:
        cells = hv.SLOTS * g.rows_max * g.owned * g.world
        words = hv.LATENT_BYTES // 4
        shape = (hv.SLOTS, g.rows_max, g.owned, g.world)
        latent = g.words[: cells * words].view(*shape, words)[slot, :rows]
        stats = g.words[cells * words : cells * (words + 2)].view(*shape, 2)[slot, :rows]
        assert not (stats == SENTINEL).any(), f"rank {g.rank}: statistics missing"
        missing = (latent == SENTINEL).sum(-1)
        empty = stats[..., 1] == 0
        assert (missing[~empty] == 0).all(), f"rank {g.rank}: part of a latent row missing"
        assert (missing[empty] == words).all(), f"rank {g.rank}: latent row of an empty source"


def _exchange(group, partials, stats, zeros, v_full, gate, slot, check=True):
    """Every rank's value of its own heads: all pushes, then all merges."""
    world, owned = len(group), group[0].owned
    weights = [v_full[r * owned : (r + 1) * owned] for r in range(world)]
    for r in range(world):
        group[r].run(partials[r], stats[r], zeros[r], None, weights[r], slot, do_merge=False)
    if check:
        _assert_arrived(group, slot, partials[0].shape[0])
    return [
        group[r].run(partials[r], stats[r], zeros[r], gate, weights[r], slot, do_push=False)
        for r in range(world)
    ]


def _reference(partials, stats, zeros, v_full, owner, unusable=None):
    """The exact value of ``owner``'s heads in FP64: every rank's partial up-projected, then combined with the
    weights ``sum * exp(max - top) / total`` of the ranks that hold keys for the row (the formula of the
    generic path). ``unusable`` (bool ``[world, rows, heads]``) marks more entries that contribute nothing.
    A (row, head) no rank contributes to is zero here, as in the fused kernel."""
    world = len(partials)
    rows = partials[0].shape[0]
    heads = v_full.shape[0]
    owned = heads // world
    hs = slice(owner * owned, (owner + 1) * owned)
    mx = torch.stack([s[:, hs, 0] for s in stats]).double()
    sm = torch.stack([s[:, hs, 1] for s in stats]).double()
    valid = torch.ones_like(mx, dtype=torch.bool)
    if zeros[0] is not None:
        valid &= ~torch.stack(zeros)[:, :, None]
    if unusable is not None:
        valid &= ~unusable[:, :, hs]
    top = mx.masked_fill(~valid, float("-inf")).max(0).values
    part = torch.where(valid, sm * torch.exp(torch.where(valid, mx - top, 0.0)), 0.0)
    scale = part / part.sum(0).clamp_min(1e-300)
    out = torch.zeros(rows, owned, VALUE, dtype=torch.float64, device="cuda")
    for w in range(world):
        latent = partials[w].view(rows, heads, LATENT)[:, hs].double()
        latent = torch.where(valid[w][:, :, None], latent, 0.0)
        out += scale[w][:, :, None] * torch.einsum("mhl,hvl->mhv", latent, v_full[hs].double())
    return out.view(rows, owned * VALUE)


@needs_kernel
@pytest.mark.parametrize("world,heads", [(8, 96), (2, 4)])
@pytest.mark.parametrize("rows", [1, 6, 12, 17, 48])
@pytest.mark.parametrize("with_zero", [False, True])
def test_fused_value_matches_the_exact_combine(world, heads, rows, with_zero):
    from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv
    from tensorrt_llm._torch.modules.kimi_k3_mla.output_gate import sigmoid_gate_mul

    group = _group(world, heads)
    for it in range(3):
        partials, stats, zeros, v_full, gate = _inputs(
            rows, world, heads, 1000 * rows + 10 * it + world, with_zero
        )
        slot = hv.layer_slot(it)
        plain = _exchange(group, partials, stats, zeros, v_full, None, slot)
        gated = _exchange(group, partials, stats, zeros, v_full, gate, slot)
        torch.cuda.synchronize()
        for r in range(world):
            # Every cell this rank received is back to "not received".
            assert group[r].armed()
            expect = _reference(partials, stats, zeros, v_full, r)
            got = plain[r].double()
            assert torch.isfinite(got).all()
            # One BF16 rounding of the merged latent instead of one per rank's projection: the same value up to
            # BF16 rounding noise.
            assert (got - expect).norm() <= 0.01 * expect.norm() + 1e-6
            if with_zero:
                # A row no rank holds a key for comes out as zeros.
                assert torch.count_nonzero(plain[r][0]) == 0
            # The epilogue is sigmoid_gate_mul's arithmetic on the rounded projection.
            torch.testing.assert_close(
                gated[r], sigmoid_gate_mul(plain[r], gate, min_tokens=1), rtol=0, atol=0
            )


@needs_kernel
@pytest.mark.parametrize("rows", [1, 6, 17, 48])
@pytest.mark.parametrize("with_zero", [False, True])
@pytest.mark.parametrize("sms", [None, 1], ids=["grid_has_room", "one_layer_only"])
def test_fused_value_dedicated_pushers_change_the_roles_only(rows, with_zero, sms):
    """``dedicated_pushers`` gives the whole push to push-only CTAs: a launch that pushes and merges, as on
    real peers, gives the bits of the default roles and leaves its receive buffer re-armed. A launch whose
    grid has no SMs for a layer of CTAs more keeps the default roles."""
    world, heads = 8, 96
    owned = heads // world
    partials, stats, zeros, v_full, gate = _inputs(rows, world, heads, 31 + rows, with_zero)
    outs = {}
    for dedicated in (False, True):
        group = _group(world, heads, dedicated_pushers=dedicated)
        assert all(g.dedicated_pushers is dedicated for g in group)
        if sms is not None:
            group[0].sms = sms * owned
        outs[dedicated] = []
        for logits in (None, gate):
            # The peers' rows first: on one GPU a merge that waited for them would spin forever.
            for r in range(1, world):
                weight = v_full[r * owned : (r + 1) * owned]
                group[r].run(partials[r], stats[r], zeros[r], None, weight, 1, do_merge=False)
            outs[dedicated].append(
                group[0].run(partials[0], stats[0], zeros[0], logits, v_full[:owned], 1)
            )
            torch.cuda.synchronize()
            assert group[0].armed()
    for default, dedicated in zip(outs[False], outs[True]):
        assert torch.isfinite(default.float()).all()
        torch.testing.assert_close(dedicated, default, rtol=0, atol=0)


@needs_kernel
def test_fused_value_treats_unusable_statistics_as_empty():
    """A (row, head) whose statistics are not a positive finite sum and a finite maximum contributes nothing,
    whatever its partial holds."""
    world, heads, rows = 8, 96, 4
    group = _group(world, heads)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 7, False)
    unusable = torch.zeros(world, rows, heads, dtype=torch.bool, device="cuda")
    # Entries of rank 0's heads, in row 2.
    for (rank, head), (mx, sm) in {
        (1, 0): (0.5, 0.0),
        (2, 1): (0.5, float("nan")),
        (3, 2): (float("-inf"), 1.0),
        (4, 3): (float("nan"), 1.0),
        (5, 4): (0.5, -1.0),
        (6, 5): (float("inf"), 1.0),
        (7, 6): (0.5, float("inf")),
    }.items():
        stats[rank][2, head, 0], stats[rank][2, head, 1] = mx, sm
        partials[rank][2].view(heads, LATENT)[head] = float("nan")
        unusable[rank, 2, head] = True
    out = _exchange(group, partials, stats, zeros, v_full, None, 0)
    torch.cuda.synchronize()
    expect = _reference(partials, stats, zeros, v_full, 0, unusable)
    assert torch.isfinite(out[0].float()).all() and group[0].armed()
    assert (out[0].double() - expect).norm() <= 0.01 * expect.norm()


@needs_kernel
def test_fused_value_never_sends_the_not_received_word():
    """A -0 maximum and the BF16 pair (+0, -0) have the bits of the word that marks a cell as not received:
    they arrive as +0, so every merge sees its cells and the values are those of +0."""
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 9, False)
    for r in range(world):
        stats[r][1, :, 0] = -0.0
        pairs = partials[r].view(rows, heads, LATENT // 2, 2)
        # A whole latent row of every head, and scattered pairs of another row.
        pairs[2, :, :, 0], pairs[2, :, :, 1] = 0.0, -0.0
        pairs[3, :, ::7, 0], pairs[3, :, ::7, 1] = 0.0, -0.0
        partials[r][4] = -0.0
    out = _exchange(group, partials, stats, zeros, v_full, None, 1)
    torch.cuda.synchronize()
    for r in range(world):
        expect = _reference(partials, stats, zeros, v_full, r)
        assert group[r].armed()
        assert (out[r].double() - expect).norm() <= 0.01 * expect.norm()
        assert torch.count_nonzero(out[r][2]) == 0 and torch.count_nonzero(out[r][4]) == 0


@needs_kernel
def test_fused_value_replays_in_a_cuda_graph():
    """A captured step repeats its launches, slots included, on the inputs of the replayed step."""
    from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv

    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, zeros, v_full, gate = _inputs(rows, world, heads, 21, True)
    slots = [hv.layer_slot(i) for i in range(3)]

    def step(check):
        return [
            _exchange(group, partials, stats, zeros, v_full, gate, slot, check) for slot in slots
        ]

    step(True)  # compiles the kernels
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(False)
    for it in range(3):
        fresh = _inputs(rows, world, heads, 22 + it, True)
        for dst, src in zip(partials + stats + zeros, fresh[0] + fresh[1] + fresh[2]):
            dst.copy_(src)
        v_full.copy_(fresh[3])
        gate.copy_(fresh[4])
        graph.replay()
        torch.cuda.synchronize()
        assert all(g.armed() for g in group)
        replayed = [[out.clone() for out in outs] for outs in captured]
        for outs, expect in zip(replayed, step(True)):
            for r in range(world):
                torch.testing.assert_close(outs[r], expect[r], rtol=0, atol=0)


def test_layer_slots_differ_between_consecutive_exchanges():
    hv = pytest.importorskip(KERNEL_MODULE)

    for layers in range(2, 40):
        steps = [hv.layer_slot(i) for i in range(layers)] * 3
        assert all(0 <= s < hv.SLOTS for s in steps)
        assert all(a != b for a, b in zip(steps, steps[1:]))


def test_next_slot_follows_the_steps_of_its_callers():
    hv = pytest.importorskip(KERNEL_MODULE)

    def taken(positions):
        state = SimpleNamespace(last_slot=None, last_position=None)
        return [hv.K31HelixValue.next_slot(state, p) for p in positions], state

    # A stack of layers, step after step: the static sequence, the step boundary included.
    for layers in (2, 3, 24, 25):
        positions = [3 + 4 * i for i in range(layers)]
        slots, _ = taken(positions * 3)
        assert slots == [hv.layer_slot(i) for i in range(layers)] * 3
    # A step with one exchange: its second step would repeat the slot, so it is turned down, and nothing
    # is recorded for it.
    slots, state = taken([5, 5, 5])
    assert slots == [2, None, None]
    assert (state.last_slot, state.last_position) == (2, 5)
    # Eager exchanges at any positions: no two consecutive ones share a slot. (Under CUDA graphs a
    # workspace serves one stack of layers, see next_slot.)
    slots, _ = taken(([10, 20, 30] + [0, 1] * 2) * 3 + [10, 20, 30] + [0] * 3)
    used = [s for s in slots if s is not None]
    assert all(a != b for a, b in zip(used, used[1:]))


def _mapping(**changes):
    values = dict(tp_size=1, cp_size=8, enable_attention_dp=False, helix=True, nccl=False)
    values.update(changes)
    cp_config = {"use_nccl_for_alltoall": values["nccl"]}
    return SimpleNamespace(
        tp_size=values["tp_size"],
        cp_size=values["cp_size"],
        enable_attention_dp=values["enable_attention_dp"],
        cp_config=cp_config,
        has_cp_helix=lambda: values["helix"],
    )


def test_switch_is_off_by_default_and_limited_to_helix_tp1(monkeypatch):
    import tensorrt_llm._torch.kernels.blackwell as package
    from tensorrt_llm._torch.modules.kimi_k3_mla import helix_fused_value as module

    supported = _kernel_runs()
    # Off: the kernel module is not even loaded.
    monkeypatch.delenv("TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M", raising=False)
    monkeypatch.delitem(sys.modules, KERNEL_MODULE, raising=False)
    monkeypatch.delattr(package, "k31_helix_value", raising=False)
    assert module.helix_fused_value_rows(_mapping()) == 0
    monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M", "0")
    assert module.helix_fused_value_rows(_mapping()) == 0
    assert KERNEL_MODULE not in sys.modules

    # On, but the kernel cannot be loaded: the generic path, not an error.
    monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M", "12")
    with monkeypatch.context() as blocked:
        blocked.setitem(sys.modules, KERNEL_MODULE, None)
        assert module.helix_fused_value_rows(_mapping()) == 0
    assert module.helix_fused_value_rows(_mapping()) == (12 if supported else 0)
    for changes in (
        dict(helix=False),
        dict(tp_size=2),
        dict(cp_size=6),
        dict(enable_attention_dp=True),
        dict(nccl=True),
    ):
        assert module.helix_fused_value_rows(_mapping(**changes)) == 0
    if supported:
        from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv

        # The receive buffers hold MAX_ROWS rows.
        monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M", "100000")
        assert module.helix_fused_value_rows(_mapping()) == hv.MAX_ROWS
    for bad in ("many", "-1"):
        monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M", bad)
        with pytest.raises(ValueError):
            module.helix_fused_value_rows(_mapping())


def test_dedicated_pushers_are_off_by_default(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_k3_mla import helix_fused_value as module

    monkeypatch.delenv("TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS", raising=False)
    assert module._dedicated_pushers() is False
    monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS", "0")
    assert module._dedicated_pushers() is False
    monkeypatch.setenv("TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS", "1")
    assert module._dedicated_pushers() is True


def _attention(group, rows, v_full, *, gate=True, layer_idx=7):
    owned = group[0].owned
    hidden = torch.zeros(rows, 64, dtype=BF, device="cuda")
    packed = torch.empty(rows, 40 + owned * VALUE, device="cuda").uniform_(-4, 4).to(BF)
    return SimpleNamespace(
        _k31_helix_fused_rows=16,
        _helix_fused_value=group[0],
        _helix_fused_v_weight=v_full[:owned],
        _helix_fused_v_source=v_full,
        helix_v_b_proj_full=v_full,
        mapping=SimpleNamespace(cp_rank=0),
        layer_idx=layer_idx,
        use_output_gate=gate,
        dsa_packed_gate_out=(hidden, packed[:, 40:]) if gate else None,
        num_heads_tp=group[0].heads,
        num_heads_tp_cp=owned,
        kv_lora_rank=LATENT,
        v_head_dim=VALUE,
    ), hidden


def _push_peers(group, partials, stats, zeros, v_full, slot):
    owned = group[0].owned
    for r in range(1, len(group)):
        group[r].run(
            partials[r],
            stats[r],
            zeros[r],
            None,
            v_full[r * owned : (r + 1) * owned],
            slot,
            do_merge=False,
        )


@needs_kernel
@pytest.mark.parametrize("with_gate", [True, False])
def test_k31_route_runs_the_fused_exchange(with_gate):
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 3, True)
    attn, hidden = _attention(group, rows, v_full, gate=with_gate)
    gate = attn.dsa_packed_gate_out[1] if with_gate else None
    # The step's zero mask may cover more rows than the generation rows.
    mask = torch.cat([zeros[0], torch.ones(3, dtype=torch.bool, device="cuda")])

    # The first exchange of a step takes slot 2.
    _push_peers(group, partials, stats, zeros, v_full, 2)
    out = KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], mask, None)
    assert out is not None and tuple(out.shape) == (rows, group[0].owned * VALUE)
    assert (group[0].last_slot, group[0].last_position) == (2, attn.layer_idx)
    if with_gate:
        assert attn.dsa_packed_gate_out is None and attn._output_gate_fused
        # _apply_output_gate passes the gated output through once.
        assert KimiK3MLAAttention._apply_output_gate(attn, hidden, out) is out
        assert not attn._output_gate_fused
    else:
        assert not getattr(attn, "_output_gate_fused", False)

    _push_peers(group, partials, stats, zeros, v_full, 0)
    expect = group[0].run(partials[0], stats[0], zeros[0], gate, v_full[: group[0].owned], 0)
    torch.testing.assert_close(out, expect, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert group[0].armed()


@needs_kernel
def test_k31_route_copies_what_only_this_rank_lays_out_differently():
    """Tensors the kernel cannot read where they lie (a partial or statistics at an odd offset) are copied: a
    rank must not leave an exchange its peers run."""
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 13, False)
    attn, _ = _attention(group, rows, v_full, gate=False)

    def shifted(tensor):
        flat = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="cuda")
        flat[1:] = tensor.reshape(-1)
        return flat[1:].view(tensor.shape)

    odd_partial, odd_stats = shifted(partials[0]), shifted(stats[0])
    assert odd_partial.data_ptr() % 16 and odd_stats.data_ptr() % 8

    _push_peers(group, partials, stats, zeros, v_full, 2)
    out = KimiK3MLAAttention._helix_fused_value_override(attn, odd_partial, odd_stats, None, None)
    assert out is not None
    _push_peers(group, partials, stats, zeros, v_full, 0)
    expect = group[0].run(partials[0], stats[0], None, None, v_full[: group[0].owned], 0)
    torch.testing.assert_close(out, expect, rtol=0, atol=0)


@needs_kernel
@pytest.mark.parametrize(
    "case",
    [
        "off",
        "too_many_rows",
        "more_rows_than_a_launch_serves",
        "one_exchange_per_step",
        "fp32_partial",
        "other_latent_width",
        "fp64_statistics",
        "breakable_cuda_graph",
    ],
)
def test_k31_route_declines(case, monkeypatch):
    from tensorrt_llm._torch.modules.kimi_k3_mla import kimi_k3_mla_attention as module

    world, heads = 8, 96
    rows = 24 if case == "too_many_rows" else 6
    group = _group(world, heads, rows_max=4 if case == "more_rows_than_a_launch_serves" else 48)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 5, False)
    attn, _ = _attention(group, rows, v_full)
    partial, stat = partials[0], stats[0]
    if case == "off":
        attn._k31_helix_fused_rows = 0
    elif case == "one_exchange_per_step":
        # The layer's exchange of the last step was the group's last one.
        group[0].last_slot, group[0].last_position = 2, attn.layer_idx
    elif case == "fp32_partial":
        partial = partial.float()
    elif case == "other_latent_width":
        partial = partial[:, : heads * LATENT // 2]
    elif case == "fp64_statistics":
        stat = stat.double()
    elif case == "breakable_cuda_graph":
        monkeypatch.setattr(module, "is_in_breakable_cuda_graph", lambda: True)
    packed = attn.dsa_packed_gate_out
    recorded = (group[0].last_slot, group[0].last_position)
    assert KimiK3MLAAttention._helix_fused_value_override(attn, partial, stat, None, None) is None
    # Nothing was launched, taken or recorded: the generic path runs with the packed gate still pending.
    assert attn.dsa_packed_gate_out is packed
    assert not getattr(attn, "_output_gate_fused", False)
    assert (group[0].last_slot, group[0].last_position) == recorded
    torch.cuda.synchronize()
    assert group[0].armed()


@needs_kernel
def test_k31_route_sets_up_the_group_workspace_in_its_first_step(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_k3_mla import kimi_k3_mla_attention as module

    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 11, False)
    attn, _ = _attention(group, rows, v_full, gate=False)
    attn._helix_fused_value = attn._helix_fused_v_weight = attn._helix_fused_v_source = None
    asked = []

    def getter(*args):
        asked.append(args)
        return group[0]

    monkeypatch.setattr(module, "get_helix_fused_value", getter)
    # Not while a CUDA graph is captured: the setup is collective and compiles kernels.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
        is None
    )
    assert not asked and attn._k31_helix_fused_rows == 16 and attn._helix_fused_value is None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _push_peers(group, partials, stats, zeros, v_full, 2)
    out = KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
    # The limit of the switch, not this step's rows: every rank asks for the same workspace.
    assert asked == [(attn.mapping, 16, heads, LATENT, VALUE)]
    assert attn._helix_fused_value is group[0]
    _push_peers(group, partials, stats, zeros, v_full, 0)
    expect = group[0].run(partials[0], stats[0], None, None, v_full[: group[0].owned], 0)
    torch.testing.assert_close(out, expect, rtol=0, atol=0)


@needs_kernel
def test_k31_route_keeps_the_generic_path_after_a_failed_setup(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_k3_mla import kimi_k3_mla_attention as module

    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, _, v_full, _ = _inputs(rows, world, heads, 12, False)
    attn, _ = _attention(group, rows, v_full)
    attn._helix_fused_value = attn._helix_fused_v_weight = attn._helix_fused_v_source = None
    asked = []
    monkeypatch.setattr(module, "get_helix_fused_value", lambda *args: asked.append(args))
    packed = attn.dsa_packed_gate_out
    for _ in range(2):
        assert (
            KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
            is None
        )
    # Asked once; the layer is off from then on, on every rank.
    assert len(asked) == 1 and attn._k31_helix_fused_rows == 0
    assert attn.dsa_packed_gate_out is packed


@needs_kernel
def test_k31_route_fails_on_a_zero_mask_that_misses_rows():
    """Only this rank sees its zero mask. One that does not cover the step's rows is an error, not a quiet no
    that would leave the peers' kernels waiting for this rank's partials."""
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, _, v_full, _ = _inputs(rows, world, heads, 5, False)
    attn, _ = _attention(group, rows, v_full)
    packed = attn.dsa_packed_gate_out
    mask = torch.zeros(rows - 1, dtype=torch.bool, device="cuda")
    with pytest.raises(ValueError, match="zero-KV mask"):
        KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], mask, None)
    # Nothing was launched, taken or recorded.
    assert attn.dsa_packed_gate_out is packed
    assert not getattr(attn, "_output_gate_fused", False)
    assert (group[0].last_slot, group[0].last_position) == (None, None)
    torch.cuda.synchronize()
    assert group[0].armed()
    # A step every rank turns down (here: the switch is off) leaves the mask to the generic path.
    attn._k31_helix_fused_rows = 0
    assert (
        KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], mask, None)
        is None
    )


@needs_kernel
def test_k31_route_keeps_the_gate_pending_when_the_launch_fails():
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    partials, stats, _, v_full, _ = _inputs(rows, world, heads, 6, False)
    attn, _ = _attention(group, rows, v_full)
    packed = attn.dsa_packed_gate_out

    def no_launch(*args, **kwargs):
        raise RuntimeError("no launch")

    group[0].run = no_launch
    with pytest.raises(RuntimeError, match="no launch"):
        KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
    # The gate was not applied: it stays with the generic gate.
    assert attn.dsa_packed_gate_out is packed
    assert not getattr(attn, "_output_gate_fused", False)


@needs_kernel
def test_k31_route_follows_the_v_weight_the_module_holds():
    """The kernel reads this rank's heads of the full V weight the module holds now, like the generic path."""
    world, heads, rows = 8, 96, 6
    group = _group(world, heads)
    owned = group[0].owned
    partials, stats, zeros, v_full, _ = _inputs(rows, world, heads, 17, False)
    attn, _ = _attention(group, rows, v_full, gate=False)
    attn._helix_fused_v_weight = attn._helix_fused_v_source = None

    _push_peers(group, partials, stats, zeros, v_full, 2)
    first = KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
    taken = attn._helix_fused_v_weight
    assert attn._helix_fused_v_source is v_full and taken.data_ptr() == v_full.data_ptr()

    # The same full weight: the weight taken from it is used again.
    attn.layer_idx += 1
    _push_peers(group, partials, stats, zeros, v_full, 1)
    again = KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
    assert attn._helix_fused_v_weight is taken
    torch.testing.assert_close(again, first, rtol=0, atol=0)

    # Another full weight is bound (_bind_helix_v_up_weight): the next exchange reads that one.
    other = (torch.randn_like(v_full, dtype=torch.float32) / LATENT**0.5).to(BF)
    attn.helix_v_b_proj_full = other
    attn.layer_idx += 1
    _push_peers(group, partials, stats, zeros, other, 0)
    out = KimiK3MLAAttention._helix_fused_value_override(attn, partials[0], stats[0], None, None)
    assert attn._helix_fused_v_source is other
    _push_peers(group, partials, stats, zeros, other, 1)
    expect = group[0].run(partials[0], stats[0], None, None, other[:owned], 1)
    torch.testing.assert_close(out, expect, rtol=0, atol=0)
    assert not torch.equal(out, first)


def test_a_model_keeps_its_own_group_workspaces():
    """A group workspace serves the layers of one model: of the mapping object they share, not of its values."""
    import gc

    from tensorrt_llm._torch.modules.kimi_k3_mla import helix_fused_value as module

    class Held:  # equal by value, like Mapping
        def __eq__(self, other):
            return isinstance(other, Held)

        def __hash__(self):
            return 0

    model, other = Held(), Held()
    assert model == other
    workspaces = module._workspaces_of(model)
    assert module._workspaces_of(model) is workspaces
    assert module._workspaces_of(other) is not workspaces
    # What the model's first layer set up is what its other layers get. Nothing of it reaches the other model.
    workspace = object()
    workspaces[(96, LATENT, VALUE)] = workspace
    assert module.get_helix_fused_value(model, 16, 96, LATENT, VALUE) is workspace
    assert not module._workspaces_of(other)
    # It goes with its model.
    held = len(module._WORKSPACES)
    del model, workspaces
    gc.collect()
    module._workspaces_of(other)
    assert len(module._WORKSPACES) == held - 1
