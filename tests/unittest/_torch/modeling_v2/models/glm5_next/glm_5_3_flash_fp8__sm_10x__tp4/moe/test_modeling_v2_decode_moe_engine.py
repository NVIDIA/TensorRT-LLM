# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the glm5_next fp8 tp4 decode_moe_engine entry (the tcgen05 FP8 block-scale decode MoE engine)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.kernels.moe import (  # noqa: E501
    fp8_decode_engine as engine,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe import (  # noqa: E501
    decode_moe,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe_engine import (  # noqa: E501
    MAX_ROWS,
    new_workspace,
    precompile,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe_engine import (  # noqa: E501
    decode_moe_engine as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

SPEC = dict(e=288, h=4096, i=512)


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Both sides multiply the same e4m3 rows and weights exactly and keep the activations in FP32
    up to the single BF16 rounding of the output; they differ in the order of the FP32 sums over
    4096 and 512 products (MMA K blocks promoted in order against torch's matmul), ~1e-6 of the row
    scale, the reference's FP32 SiLU against the kernel's exp-based one, ~1e-7 relative, and, where
    those move an activation across an e4m3 rounding boundary, its other split into the two parts
    (the same value to ~2^-8 relative). 4 ulp element-wise and 2 ulp RMS admit rare one-ulp flips; a
    wrong expert, row, slot weight, scale block or clamp is off by an expert's contribution, many
    ulp."""
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _weights(g: torch.Generator, spec: dict):
    """One rank's experts at moe_tp4 shapes, with scales giving O(1) outputs (arbitrary FP32 block
    scales, not powers of two)."""
    e, h, i = spec["e"], spec["h"], spec["i"]

    def fp8(*shape):
        return (torch.randn(*shape, generator=g, device="cuda") * 0.25).to(torch.float8_e4m3fn)

    def scales(*shape, fan_in):
        return torch.rand(*shape, generator=g, device="cuda") * fan_in**-0.5 + 0.5 * fan_in**-0.5

    w31, s31 = fp8(e, 2 * i, h), scales(e, 2 * i // 128, h // 128, fan_in=h)
    w2, s2 = fp8(e, h, i), scales(e, h // 128, i // 128, fan_in=i)
    sw31, ss31 = fp8(2 * i, h), scales(2 * i // 128, h // 128, fan_in=h)
    sw2, ss2 = fp8(h, i), scales(h // 128, i // 128, fan_in=i)
    return w31, s31, w2, s2, sw31, ss31, sw2, ss2


def _workspace() -> torch.Tensor:
    return new_workspace(torch.device("cuda", torch.cuda.current_device()))


def _build(m: int, seed: int, routing: str = "independent"):
    """``m`` rows routed on their own logits (``independent``), on one shared permutation
    (``shared``: every row picks the same eight experts, each in segments of 32 rows), or on a
    permutation per request of four rows (``requests``). Logit gaps far above FP32 noise keep each
    top-8 unambiguous, so the reference's ``torch.topk`` and the kernel's tie rule pick the same
    experts; the per-row offset stays small enough that no row's sigmoid saturates."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    e = SPEC["e"]
    x = torch.randn(m, SPEC["h"], generator=g, device="cuda").to(torch.bfloat16)
    if routing == "independent":
        logits = torch.randn(m, e, generator=g, device="cuda") * 2.0
        bias = (torch.rand(e, generator=g, device="cuda") - 0.5) * 0.1
    elif routing == "shared":
        logits = torch.randperm(e, generator=g, device="cuda").float().repeat(m, 1) * 0.01
        logits += (torch.arange(m, device="cuda")[:, None] % 24) * 0.1
        bias = torch.zeros(e, device="cuda")
    else:
        requests = (m + 3) // 4
        perms = torch.stack(
            [torch.randperm(e, generator=g, device="cuda").float() for _ in range(requests)]
        )
        logits = perms.repeat_interleave(4, dim=0)[:m] * 0.01
        logits += (torch.arange(m, device="cuda")[:, None] % 24) * 0.1
        bias = torch.zeros(e, device="cuda")
    return (x, logits.contiguous(), bias, 2.5, 10.0, *_weights(g, SPEC))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = (*_build(cell.spec["m"], seed=zlib.crc32(cell.why.encode()) % 2**31), _workspace())
    _compare(op(*args), op.reference(*args))


@pytest.mark.parametrize("routing", ["shared", "requests"])
@pytest.mark.parametrize("m", [13, 40, MAX_ROWS])
def test_experts_of_several_segments(m: int, routing: str) -> None:
    """Experts chosen by more than 32 rows (all of them in ``shared`` past 32 rows) run in several
    segments, the last one short, as does the shared expert past 32 rows."""
    args = (*_build(m, seed=17 + m, routing=routing), _workspace())
    _compare(op(*args), op.reference(*args))


@pytest.mark.parametrize("m", [1, 4, 9])
def test_few_rows(m: int) -> None:
    """Row counts the dispatch gives other kernels still compute the entry's contract."""
    args = (*_build(m, seed=23 + m), _workspace())
    _compare(op(*args), op.reference(*args))


def test_quantizes_the_rows() -> None:
    """The reference on the unquantized rows (decode_moe's) is farther from the op than its own,
    by the rows' e4m3 rounding: the op does not skip the quantization it claims."""
    operands = _build(24, seed=29)
    args = (*operands, _workspace())
    out = op(*args)
    _compare(out, op.reference(*args))
    with pytest.raises(AssertionError):
        _compare(out, decode_moe.reference(*operands))


def test_clamp_is_applied() -> None:
    """A tiny SwiGLU limit makes the clamped and unclamped products disagree; the op must match
    the clamped reference."""
    args = [*_build(40, seed=7), _workspace()]
    args[4] = 0.05
    _compare(op(*args), op.reference(*args))


def test_deterministic() -> None:
    """Every call computes the same bits: the routing, the tables and every sum's order are fixed,
    whichever CTA takes a unit."""
    args = (*_build(MAX_ROWS, seed=41), _workspace())
    first = op(*args)
    for _ in range(3):
        assert torch.equal(op(*args), first)


def test_batch_invariant() -> None:
    """A row's output does not depend on the other rows: the first rows of a call, the same rows
    in a larger call, and the rows of a permuted call are bitwise equal."""
    x, logits, *rest = _build(MAX_ROWS, seed=43)
    workspace = _workspace()
    full = op(x, logits, *rest, workspace)
    for m in (9, 33, 64):
        part = op(x[:m].contiguous(), logits[:m].contiguous(), *rest, workspace)
        assert torch.equal(part, full[:m]), m
    perm = torch.randperm(MAX_ROWS, generator=torch.Generator().manual_seed(3)).cuda()
    permuted = op(x[perm].contiguous(), logits[perm].contiguous(), *rest, workspace)
    assert torch.equal(permuted, full[perm])

    # When every row picks the same eight experts, some CTAs start directly on FC2.
    # Equal scores must select the lowest ids in order across the local routing cutoff.
    tied = torch.zeros_like(logits[:10])
    bias = torch.zeros_like(rest[0])
    ordered = -torch.arange(bias.numel(), device=bias.device, dtype=bias.dtype)
    expected = op(x[:10], tied, ordered, *rest[1:], workspace, combine=False).clone()
    for m in (8, 9, 10):
        slots = op(x[:m], tied[:m], bias, *rest[1:], workspace, combine=False)
        assert torch.equal(slots, expected[:m]), m


@pytest.mark.parametrize("m", [8, 9, 33, MAX_ROWS])
def test_partials_sum_to_the_combine(m: int) -> None:
    """Without the combine the kernel returns each row's FP32 partials, which ``sum_slots`` (the fused
    boundary's sum: the shared slot, then the picks, rounded once) turns into the combined output bit for
    bit; calls of both kinds share one workspace."""
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm.mhc_ar_boundary import (  # noqa: E501
        sum_slots,
    )

    args = (*_build(m, seed=47 + m), _workspace())
    combined = op(*args)
    slots = op(*args, combine=False)
    assert slots.dtype == torch.float32 and slots.shape == (m, engine.SLOTS, SPEC["h"])
    assert torch.equal(sum_slots(slots), combined)
    assert torch.equal(op(*args), combined)


def test_workspace_carries_the_calls_state() -> None:
    """The call state lives in the workspace: two workspaces used in turn on one stream by calls of
    changing row counts, with decode_moe calls between them, keep every result right."""
    first, second = _workspace(), _workspace()
    small = _build(4, seed=44)
    for k, m in enumerate((9, MAX_ROWS, 5, 33, 64, 12)):
        operands = _build(m, seed=50 + k)
        args = (*operands, first if k % 3 else second)
        _compare(op(*args), op.reference(*args))
        decode_moe(*small)


def test_grid_leaves_the_object_collectives_sms(monkeypatch) -> None:
    """The launch keeps ``OBJECT_COLLECTIVE_SMS`` SMs out of its grid: the executor's NCCL object
    collectives can hold that many SMs while they wait for another rank, and every CTA of this grid
    must be resident at once."""
    spare = []
    launch = engine.launch

    def recording_launch(*args, **kwargs):
        spare.append(kwargs.get("spare_sms", 0))
        return launch(*args, **kwargs)

    monkeypatch.setattr(engine, "launch", recording_launch)
    args = (*_build(9, seed=61), _workspace())
    _compare(op(*args), op.reference(*args))
    assert spare == [engine.OBJECT_COLLECTIVE_SMS]


def test_rejects_operands_the_kernel_cannot_read() -> None:
    """The entry refuses, before the launch, operands the kernel would read with the wrong shape,
    dtype or alignment, more rows than it holds, and a workspace of the wrong size."""
    args = _build(5, seed=5)
    rows, hidden = args[0].shape
    workspace = _workspace()
    shifted = torch.empty(rows * hidden + 8, dtype=torch.bfloat16, device="cuda")
    bad = (
        (0, args[0][:, : hidden // 2].contiguous()),
        (0, shifted[1 : 1 + rows * hidden].view(rows, hidden)),
        (1, args[1].to(torch.bfloat16)),
        (5, args[5][:, :512]),
        (8, args[8].transpose(1, 2).contiguous()),
        (12, args[12].t()),
    )
    for index, tensor in bad:
        call = list(args)
        call[index] = tensor
        with pytest.raises(AssertionError):
            op(*call, workspace)
    many = MAX_ROWS + 1
    x = torch.zeros(many, hidden, dtype=torch.bfloat16, device="cuda")
    logits = torch.zeros(many, SPEC["e"], device="cuda")
    with pytest.raises(AssertionError, match=f"1 to {MAX_ROWS} rows"):
        op(x, logits, *args[2:], workspace)
    with pytest.raises(AssertionError):
        op(*args, workspace[:-128])


def test_cuda_graph_capture_and_replay() -> None:
    """Replay with new rows and router logits, after the four-row kernel ran on the same stream;
    the kernel was compiled before the capture."""
    precompile(MAX_ROWS, torch.device("cuda", torch.cuda.current_device()))
    args = (*_build(96, seed=31), _workspace())
    small = _build(4, seed=33)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(*args)
        decode_moe(*small)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(*args)
        small_out = decode_moe(*small)
        again = op(*args)
    fresh = _build(96, seed=32)
    args[0].copy_(fresh[0])
    args[1].copy_(fresh[1])
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    _compare(out, op.reference(*args))
    assert torch.equal(again, out)
    assert_within_ulp(small_out, decode_moe.reference(*small), element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize("engine", [True, False], ids=["with_engine", "without_engine"])
def test_moe_layer_takes_the_engine_from_eight_rows(engine: bool) -> None:
    """MoeLayer.partial (MTP rejection sampling) runs decode_moe up to seven rows and the engine
    from eight rows; without the engine's workspace decode_moe keeps up to eight rows."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers import (  # noqa: E501
        ffn,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.streams import (  # noqa: E501
        AuxStream,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm.mhc_ar_boundary import (  # noqa: E501
        sum_slots,
    )

    g = torch.Generator(device="cuda").manual_seed(83)
    w31, s31, w2, s2, sw31, ss31, sw2, ss2 = _weights(g, SPEC)
    e, h, i = SPEC["e"], SPEC["h"], SPEC["i"]
    router = (torch.randn(e, h, generator=g, device="cuda") * 0.03).to(torch.bfloat16)
    bias = (torch.rand(e, generator=g, device="cuda") - 0.5) * 0.1
    shared = ffn.GatedWeights(
        torch.cat([sw31[i:], sw31[:i]]).contiguous(),
        torch.cat([ss31[4:], ss31[:4]]).contiguous(),
        sw2,
        ss2,
    )
    weights = ffn.MoeWeights(router, bias, w31, s31, w2, s2, shared, (sw31, ss31, sw2, ss2))
    dims = SimpleNamespace(
        hidden=h,
        swiglu_limit=10.0,
        routed_scaling=2.5,
        num_experts=e,
        expert_ids=range(e),
        top_k=8,
        moe_intermediate_local=i,
        max_num_tokens=8192,
    )
    workspace = _workspace() if engine else None
    layer = ffn.MoeLayer(
        weights, dims, 3, AuxStream(), engine_workspace=workspace, use_rejection_sampling=True
    )
    for m in (4, 7, 8):
        x = torch.randn(m, h, generator=g, device="cuda").to(torch.bfloat16)
        args = (x, layer.router_logits(x), bias, 2.5, 10.0, w31, s31, w2, s2, sw31, ss31, sw2, ss2)
        if engine and m > 7:
            want = op(*args, workspace)
        else:
            want = decode_moe(*args)
        assert torch.equal(layer.partial(x), want), m
        # the unreduced partial: the engine's FP32 slots, decode_moe's BF16 partial
        unreduced = layer.partial(x, unreduced=True)
        assert unreduced.dtype == (torch.float32 if engine and m > 7 else torch.bfloat16), m
        assert torch.equal(sum_slots(unreduced), want), m
