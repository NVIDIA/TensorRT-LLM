# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the glm5_next fp8 tp4 decode_moe_wide entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4 import (  # noqa: E501
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe import (  # noqa: E501
    decode_moe,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe_wide import (  # noqa: E501
    MAX_ROWS,
    new_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.decode_moe_wide import (  # noqa: E501
    decode_moe_wide as op,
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
    4096 and 512 products (MMA tiles against torch's matmul), ~1e-6 of the row scale, plus the
    reference's FP32 SiLU against the kernel's exp-based one, ~1e-7 relative. 4 ulp element-wise
    and 2 ulp RMS admit rare one-ulp flips; a wrong expert, row, slot weight or clamp is off by the
    size of an expert's contribution, many ulp."""
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _weights(g: torch.Generator, spec: dict):
    """One rank's experts at moe_tp4 shapes, with scales giving O(1) outputs."""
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
    """``m`` rows routed on their own logits (``independent``: about as many distinct experts as
    the rows' picks allow, most on one row), on one shared permutation (``shared``: every row
    picks the same eight experts, each run in passes of four rows), or on a permutation per
    request of four rows (``requests``). Logit gaps far above FP32 noise keep each top-8
    unambiguous, so the reference's ``torch.topk`` and the kernel's tie rule pick the same experts;
    the per-row offset stays small enough that no row's sigmoid saturates (at 0.37 per row the top
    scores of rows past 23 round to equal FP32 values).
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    e = SPEC["e"]
    x = torch.randn(m, SPEC["h"], generator=g, device="cuda").to(torch.bfloat16)
    if routing == "independent":
        logits = torch.randn(m, e, generator=g, device="cuda") * 2.0
        bias = (torch.rand(e, generator=g, device="cuda") - 0.5) * 0.1
    elif routing == "shared":
        logits = torch.randperm(e, generator=g, device="cuda").float().repeat(m, 1) * 0.01
        logits += torch.arange(m, device="cuda")[:, None] * 0.1
        bias = torch.zeros(e, device="cuda")
    else:
        requests = (m + 3) // 4
        perms = torch.stack(
            [torch.randperm(e, generator=g, device="cuda").float() for _ in range(requests)]
        )
        logits = perms.repeat_interleave(4, dim=0)[:m] * 0.01
        logits += torch.arange(m, device="cuda")[:, None] * 0.1
        bias = torch.zeros(e, device="cuda")
    return (x, logits.contiguous(), bias, 2.5, 10.0, *_weights(g, SPEC))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = (*_build(cell.spec["m"], seed=zlib.crc32(cell.why.encode()) % 2**31), _workspace())
    _compare(op(*args), op.reference(*args))


@pytest.mark.parametrize("routing", ["shared", "requests"])
@pytest.mark.parametrize("m", [6, 13, MAX_ROWS])
def test_experts_of_several_passes(m: int, routing: str) -> None:
    """Experts chosen by more than four rows (all of them in ``shared``) run in several passes,
    the last one short, as does the shared expert past four rows."""
    args = (*_build(m, seed=17 + m, routing=routing), _workspace())
    _compare(op(*args), op.reference(*args))


@pytest.mark.parametrize("m", [1, 4])
def test_rows_the_four_row_kernel_also_takes(m: int) -> None:
    """At four rows or fewer the entry still computes its own contract (the quantized rows)."""
    args = (*_build(m, seed=23 + m), _workspace())
    _compare(op(*args), op.reference(*args))


def test_quantizes_the_rows() -> None:
    """The reference on the unquantized rows (decode_moe's) is farther from the op than its own,
    by the rows' e4m3 rounding: the op does not skip the quantization it claims."""
    operands = _build(8, seed=29)
    args = (*operands, _workspace())
    out = op(*args)
    own = op.reference(*args)
    plain = decode_moe.reference(*operands)
    _compare(out, own)
    with pytest.raises(AssertionError):
        _compare(out, plain)


def test_clamp_is_applied() -> None:
    """A tiny SwiGLU limit makes the clamped and unclamped products disagree; the op must match
    the clamped reference."""
    args = [*_build(12, seed=7), _workspace()]
    args[4] = 0.05
    _compare(op(*args), op.reference(*args))


def test_deterministic() -> None:
    """Every call computes the same bits: the routing, the schedule and every sum's order are fixed."""
    args = (*_build(MAX_ROWS, seed=41), _workspace())
    first = op(*args)
    for _ in range(3):
        assert torch.equal(op(*args), first)


def test_workspace_carries_the_calls_state() -> None:
    """The counters and call epochs live in the workspace: two workspaces used in turn on one
    stream, each by calls of changing row counts with decode_moe calls between them, keep every
    result right."""
    first, second = _workspace(), _workspace()
    small = _build(4, seed=43)
    for k, m in enumerate((9, MAX_ROWS, 5, 17, 32, 12)):
        operands = _build(m, seed=50 + k)
        args = (*operands, first if k % 3 else second)
        _compare(op(*args), op.reference(*args))
        decode_moe(*small)


def test_schema_and_fake(monkeypatch) -> None:
    """The kernel writes only ``out`` and ``workspace``, as the schema declares, and the fake
    agrees with the op."""
    args = _build(5, seed=3)
    out = torch.empty(args[0].shape, dtype=torch.bfloat16, device="cuda")
    op_args = (*args, out, _workspace(), False)
    # SchemaCheckMode compares every input with allclose, which has no float8 CUDA kernel: compare
    # the float8 weights as FP32 (the op itself still receives float8).
    allclose = torch.allclose

    def allclose_with_float8(actual, expected, *comparison_args, **comparison_kwargs):
        if actual.dtype == expected.dtype == torch.float8_e4m3fn:
            actual, expected = actual.float(), expected.float()
        return allclose(actual, expected, *comparison_args, **comparison_kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "allclose", allclose_with_float8)
        torch.library.opcheck(
            native_ops.decode_moe_wide.default, op_args, test_utils=("test_schema",)
        )
    torch.library.opcheck(
        native_ops.decode_moe_wide.default, op_args, test_utils=("test_faketensor",)
    )


def test_rejects_operands_the_kernel_cannot_read() -> None:
    """The binding refuses, before the launch, operands the kernel would read with the wrong shape,
    dtype or alignment, and more rows than it holds."""
    args = _build(5, seed=5)
    rows, hidden = args[0].shape
    out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    workspace = _workspace()
    shifted = torch.empty(rows * hidden + 8, dtype=torch.bfloat16, device="cuda")
    bad = (
        (0, "x", args[0][:, : hidden // 2].contiguous()),
        (0, "x", shifted[1 : 1 + rows * hidden].view(rows, hidden)),
        (1, "logits", args[1].to(torch.bfloat16)),
        (5, "w31", args[5][:, :512]),
        (8, "s2", args[8].transpose(1, 2).contiguous()),
        (12, "ss2", args[12].t()),
    )
    for index, name, tensor in bad:
        call = list(args)
        call[index] = tensor
        with pytest.raises(RuntimeError, match=f"decode_moe_wide: {name} must"):
            native_ops.decode_moe_wide(*call, out, workspace, False)
    many = MAX_ROWS + 1
    x = torch.zeros(many, hidden, dtype=torch.bfloat16, device="cuda")
    logits = torch.zeros(many, SPEC["e"], device="cuda")
    with pytest.raises(RuntimeError, match=f"1 to {MAX_ROWS} rows"):
        native_ops.decode_moe_wide(x, logits, *args[2:], torch.empty_like(x), workspace, False)
    # an activation the e4m3 parts cannot hold: limit^2 max(1, scaling) above 448
    call = list(args)
    call[4] = 14.0
    with pytest.raises(RuntimeError, match="limit"):
        native_ops.decode_moe_wide(*call, out, workspace, False)
    # a workspace of the wrong size or dtype, or off the 128-byte boundary its parts need
    nbytes = workspace.numel()
    padded = torch.zeros(nbytes + 128, dtype=torch.uint8, device="cuda")
    for bad_workspace in (workspace[:-128], workspace.view(torch.int32), padded[64 : 64 + nbytes]):
        with pytest.raises(RuntimeError, match="decode_moe_wide: workspace must"):
            native_ops.decode_moe_wide(*args, out, bad_workspace, False)


def test_cuda_graph_capture_and_replay() -> None:
    """Replay with new rows and router logits, after the four-row kernel ran on the same stream."""
    args = (*_build(MAX_ROWS, seed=31), _workspace())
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
    fresh = _build(MAX_ROWS, seed=32)
    args[0].copy_(fresh[0])
    args[1].copy_(fresh[1])
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    ref = op.reference(*args)
    _compare(out, ref)
    assert torch.equal(again, out)
    assert_within_ulp(small_out, decode_moe.reference(*small), element_ulp=4.0, rms_ulp=2.0)
