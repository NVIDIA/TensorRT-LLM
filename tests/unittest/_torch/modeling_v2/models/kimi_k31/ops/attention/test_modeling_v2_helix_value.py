# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 Helix value exchange entry (``ops/attention/helix_value``) on one sm_103 GPU.

On one GPU the ranks of a group take turns on the device: the peers' push-only launches, then the owner's launch
through the entry (its own push and its merge), or every rank's push-only launch and then the merge-only ones. That
checks the arithmetic, the cell layout, the padded rows and the re-arming; the publish protocol on real peers is
``test_modeling_v2_helix_value_mnnvl.py``.
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the Helix value exchange is a CuTe DSL kernel", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (  # noqa: E402
    helix_value as hv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.sigmoid_gate_mul import (  # noqa: E402
    k31_sigmoid_gate_mul,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (  # noqa: E402
    helix_value as helix_value_module,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix_value import (  # noqa: E402
    helix_value_exchange,
    helix_value_rows,
    helix_value_workspace,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

LATENT, VALUE = hv.LATENT, hv.VALUE
BF = torch.bfloat16
CP8 = dict(world=8, heads=96, padded=128)


def _group(world, heads, rows_max=48, dedicated_pushers=False, pdl=False):
    """A CP group on one device: every rank's host object over plain local buffers, armed."""
    need = hv.K31HelixValue.bytes_needed(rows_max, heads, world)
    buffers = [torch.empty(need, dtype=torch.uint8, device="cuda") for _ in range(world)]
    group = [
        hv.K31HelixValue(
            buffers,
            r,
            rows_max,
            heads,
            pdl=pdl,
            compile_all=False,
            dedicated_pushers=dedicated_pushers,
        )
        for r in range(world)
    ]
    for g in group:
        g.arm()
    return group


def _inputs(spec, seed):
    """The group's attention outputs as the backend leaves them, in rank order: ``[W, rows, padded, 512]`` partials
    and ``[W, rows, padded, 2]`` statistics with NaN in the padding heads, NaN partials with finite statistics in the
    rows a rank holds no key for (only the mask drops them), the ``[W, rows]`` mask of those rows (None without
    ``noop``), the V weight of every head and gate logits that are a column slice of a wider projection output."""
    world, heads, padded, rows = spec["world"], spec["heads"], spec["padded"], spec["rows"]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    owned = heads // world
    partials = torch.randn(world, rows, padded, LATENT, device="cuda", generator=gen).to(BF)
    stats = torch.empty(world, rows, padded, 2, device="cuda")
    stats[..., 0] = torch.randn(world, rows, padded, device="cuda", generator=gen) * 4.0
    stats[..., 1] = torch.rand(world, rows, padded, device="cuda", generator=gen) * 29.5 + 0.5
    noop = None
    if spec.get("noop"):
        noop = torch.rand(world, rows, device="cuda", generator=gen) < 0.3
        noop[:, 0] = True  # row 0: no rank contributes
        # What an attention kernel leaves in a row with no key: garbage partials beside finite statistics.
        partials[noop] = float("nan")
    partials[:, :, heads:] = float("nan")
    stats[:, :, heads:] = float("nan")
    v_full = (torch.randn(heads, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(BF)
    wide = torch.empty(rows, owned * VALUE + 64, device="cuda").uniform_(-6, 6, generator=gen)
    return partials, stats, noop, v_full, wide.to(BF)[:, 32 : 32 + owned * VALUE]


def _of(rank, partials, stats, noop, v_full):
    """Rank ``rank``'s arguments of a launch: its partials and statistics in place (the real heads of the padded
    rows), its mask and the V weight of its heads."""
    world, rows, _, _ = partials.shape
    heads = v_full.shape[0]
    owned = heads // world
    return (
        partials[rank].view(rows, -1)[:, : heads * LATENT],
        stats[rank][:, :heads],
        None if noop is None else noop[rank],
        v_full[rank * owned : (rank + 1) * owned],
    )


def _push(group, case, skip=None):
    """The push-only launches of every rank but ``skip``: each starts an exchange in its rank's next slot."""
    for r in range(len(group)):
        if r != skip:
            partial, stat, mask, weight = _of(r, *case)
            group[r].run(partial, stat, mask, None, weight, do_merge=False)


def _merge(group, case, gate):
    """Every rank's value of its own heads from what the group pushed (merge-only launches, in the slot of each
    rank's last push)."""
    outs = []
    for r in range(len(group)):
        partial, stat, mask, weight = _of(r, *case)
        outs.append(group[r].run(partial, stat, mask, gate, weight, do_push=False))
    return outs


def _reference(case, gate, rank):
    partials, stats, noop, v_full = case
    heads = v_full.shape[0]
    return helix_value_exchange.reference(
        partials[:, :, :heads], stats[:, :, :heads], noop, gate, _of(rank, *case)[3], rank
    )


def _assert_close(out, expect, bound):
    """The kernel and the reference round at the same points and differ in the order of their FP32 sums only: a
    BF16 unit in the last place on some elements, far inside ``bound`` of the output's norm."""
    out, expect = out.double(), expect.double()
    assert torch.isfinite(out).all()
    assert (out - expect).norm() <= bound * expect.norm() + 1e-6


@pytest.mark.parametrize(
    "pdl, dedicated_pushers", [(False, False), (True, True)], ids=["plain", "pdl_dedicated"]
)
@pytest.mark.parametrize(
    "cell", helix_value_exchange.CELLS, ids=[c.why[:48] for c in helix_value_exchange.CELLS]
)
def test_certified_cells(cell, pdl, dedicated_pushers):
    spec = cell.spec
    world, heads, rows = spec["world"], spec["heads"], spec["rows"]
    owned = heads // world
    seed = zlib.crc32(cell.why.encode()) % 2**31
    for it, rank in enumerate((0, world // 2, world - 1)):
        # A group per owner: only the owner merges here, so what its peers pushed for each other stays in their
        # receive buffers.
        group = _group(world, heads, dedicated_pushers=dedicated_pushers, pdl=pdl)
        *case, gate = _inputs(spec, seed + it)
        outs = []
        for logits in (None, gate) if spec["gate"] else (None,):
            # The peers' rows first: on one GPU a merge that waited for them would spin forever.
            _push(group, case, skip=rank)
            partial, stat, mask, weight = _of(rank, *case)
            out = torch.empty(rows, owned * VALUE, dtype=BF, device="cuda")
            with validating(helix_value_exchange):
                got = helix_value_exchange(group[rank], partial, stat, mask, logits, weight, out)
            assert got is out
            torch.cuda.synchronize()
            # Every cell this rank received is back to "not received".
            assert group[rank].armed()
            outs.append(out)
        _assert_close(outs[0], _reference(case, None, rank), 0.01)
        if spec["noop"]:
            # A row no rank holds a key for comes out as zeros.
            assert torch.count_nonzero(outs[0][0]) == 0
        if spec["gate"]:
            # The epilogue is the output gate op's arithmetic on the rounded projection.
            torch.testing.assert_close(outs[1], k31_sigmoid_gate_mul(outs[0], gate), rtol=0, atol=0)
            _assert_close(outs[1], _reference(case, gate, rank), 0.02)


@pytest.mark.parametrize(
    "rows, noop, sms",
    [(rows, noop, None) for rows in (1, 6, 17, 48) for noop in (False, True)] + [(17, True, 1)],
    ids=lambda v: str(v),
)
def test_dedicated_pushers_change_the_roles_only(rows, noop, sms):
    """``dedicated_pushers`` gives the whole push to push-only CTAs: a launch that pushes and merges, as on real
    peers, gives the bits of the default roles and leaves its receive buffer re-armed. A launch whose grid has no
    SMs for a layer of CTAs more keeps the default roles."""
    spec = dict(CP8, rows=rows, noop=noop)
    owned = spec["heads"] // spec["world"]
    *case, gate = _inputs(spec, 31 + rows)
    outs = {}
    for dedicated in (False, True):
        group = _group(spec["world"], spec["heads"], dedicated_pushers=dedicated)
        assert all(g.dedicated_pushers is dedicated for g in group)
        if sms is not None:
            group[0].sms = sms * owned
        outs[dedicated] = []
        for logits in (None, gate):
            _push(group, case, skip=0)
            partial, stat, mask, weight = _of(0, *case)
            outs[dedicated].append(
                helix_value_exchange(group[0], partial, stat, mask, logits, weight)
            )
            torch.cuda.synchronize()
            assert group[0].armed()
    for default, dedicated in zip(outs[False], outs[True]):
        assert torch.isfinite(default.float()).all()
        torch.testing.assert_close(dedicated, default, rtol=0, atol=0)


def test_unusable_statistics_are_an_empty_source():
    """A (row, head) whose statistics are not a positive finite sum and a finite maximum contributes nothing,
    whatever its partial holds."""
    spec = dict(CP8, rows=4)
    group = _group(spec["world"], spec["heads"])
    *case, _ = _inputs(spec, 7)
    partials, stats = case[0], case[1]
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
        stats[rank, 2, head, 0], stats[rank, 2, head, 1] = mx, sm
        partials[rank, 2, head] = float("nan")
    _push(group, case)
    out = _merge(group, case, None)
    torch.cuda.synchronize()
    assert group[0].armed()
    _assert_close(out[0], _reference(case, None, 0), 0.01)


def test_the_not_received_word_is_never_sent():
    """A -0 maximum and the BF16 pair (+0, -0) have the bits of the word that marks a cell as not received: they
    arrive as +0, so every merge sees its cells and the values are those of +0."""
    spec = dict(CP8, rows=6)
    world, heads = spec["world"], spec["heads"]
    group = _group(world, heads)
    *case, _ = _inputs(spec, 9)
    partials, stats = case[0], case[1]
    stats[:, 1, :heads, 0] = -0.0
    pairs = partials.view(world, spec["rows"], spec["padded"], LATENT // 2, 2)
    # A whole latent row of every head, and scattered pairs of another row.
    pairs[:, 2, :heads, :, 0], pairs[:, 2, :heads, :, 1] = 0.0, -0.0
    pairs[:, 3, :heads, ::7, 0], pairs[:, 3, :heads, ::7, 1] = 0.0, -0.0
    partials[:, 4, :heads] = -0.0
    _push(group, case)
    out = _merge(group, case, None)
    torch.cuda.synchronize()
    for r in range(world):
        assert group[r].armed()
        _assert_close(out[r], _reference(case, None, r), 0.01)
        assert torch.count_nonzero(out[r][2]) == 0 and torch.count_nonzero(out[r][4]) == 0


def _assert_rotation(group, exchanges):
    """Every rank's rotation state: the slot of its last exchange, ``exchanges`` after arming, and no CTA count left
    behind. The ranks of a real group must agree on it, or their exchanges meet in different slots."""
    expect = torch.tensor([(hv.SLOTS - 1 + exchanges) % hv.SLOTS, 0], dtype=torch.int32)
    for g in group:
        torch.testing.assert_close(g.state.cpu(), expect, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows_per_exchange",
    [(6,), (6, 17, 1, 6)],
    ids=["one_exchange_per_step", "four_exchanges_of_alternating_rows"],
)
def test_exchange_replays_in_a_cuda_graph(rows_per_exchange):
    """A captured step repeats its launches on the inputs of the replayed step. The slots rotate on the device:
    replays and eager steps interleave, for more exchanges than there are slots, with one exchange per step or
    several of alternating row counts, and every rank's rotation state follows every launch."""
    world, heads = CP8["world"], CP8["heads"]
    group = _group(world, heads)
    specs = [dict(CP8, rows=rows, noop=True) for rows in rows_per_exchange]
    held = [_inputs(spec, 21 + i) for i, spec in enumerate(specs)]

    def step():
        outs = []
        for *case, gate in held:
            _push(group, case)
            outs.append(_merge(group, case, gate))
        return outs

    step()  # compiles the kernels
    torch.cuda.synchronize()
    exchanges = len(held)
    _assert_rotation(group, exchanges)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    # Capture launches nothing.
    _assert_rotation(group, exchanges)
    for it in range(3):
        for i, (spec, tensors) in enumerate(zip(specs, held)):
            for dst, src in zip(tensors, _inputs(spec, 22 + 10 * it + i)):
                dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        exchanges += len(held)
        _assert_rotation(group, exchanges)
        assert all(g.armed() for g in group)
        replayed = [[out.clone() for out in outs] for outs in captured]
        for outs, expect in zip(replayed, step()):
            for got, want in zip(outs, expect):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        exchanges += len(held)
    torch.cuda.synchronize()
    assert exchanges > hv.SLOTS
    _assert_rotation(group, exchanges)


def _mapping(**changes):
    values = dict(tp_size=1, cp_size=8, enable_attention_dp=False, helix=True, nccl=False)
    values.update(changes)
    return SimpleNamespace(
        tp_size=values["tp_size"],
        cp_size=values["cp_size"],
        enable_attention_dp=values["enable_attention_dp"],
        cp_config={"use_nccl_for_alltoall": values["nccl"]},
        has_cp_helix=lambda: values["helix"],
    )


def test_rows_are_limited_to_helix_tp1_over_mnnvl():
    assert helix_value_rows(_mapping(), 96, 24) == 24
    assert helix_value_rows(_mapping(), 96, 0) == 0
    # A workspace's receive buffers hold at most MAX_ROWS rows.
    assert helix_value_rows(_mapping(), 96, 100000) == hv.MAX_ROWS
    for changes in (
        dict(helix=False),
        dict(tp_size=2),
        dict(cp_size=6),
        dict(enable_attention_dp=True),
        dict(nccl=True),
    ):
        assert helix_value_rows(_mapping(**changes), 96, 24) == 0
    # Heads the group cannot share out evenly.
    assert helix_value_rows(_mapping(), 100, 24) == 0


def test_layer_stacks_of_a_cp_group_share_its_workspace():
    """A workspace belongs to a CP group, not to a mapping object: every mapping of the group (another layer stack,
    a copied mapping) gets the workspace that the first one set up, and another group or head count does not."""
    groups = ([0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6, 7])
    stack, copy, other = (SimpleNamespace(cp_group=ranks) for ranks in groups)
    key = helix_value_module._workspace_key(stack, 96)
    assert helix_value_module._workspace_key(copy, 96) == key
    assert helix_value_module._workspace_key(other, 96) != key
    assert helix_value_module._workspace_key(stack, 32) != key
    workspace = SimpleNamespace(rows_max=24)
    helix_value_module._WORKSPACES[key] = workspace
    try:
        assert helix_value_workspace(stack, 96, 24, True) is workspace
        # A stack that asks for more rows shares it too: it declines a step of more rows than the workspace serves.
        assert helix_value_workspace(copy, 96, 48, False) is workspace
    finally:
        del helix_value_module._WORKSPACES[key]
