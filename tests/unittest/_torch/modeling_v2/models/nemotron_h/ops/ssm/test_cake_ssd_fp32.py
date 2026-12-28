# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cake SSD prefill tests with FP32 state.

True Ultra geometry, independent FP32 recurrence, partial packed sequences,
FP32 state-retention negative control and warmed side-stream CUDA graph.
The full prefill envelope uses the large test marker.
"""

import gc
import math
import weakref

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm import prefill
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm._cake_ssd_fp32_adapter import (
    GROUPS,
    HEAD_DIM,
    HEADS,
    MAX_TOKENS,
    STATE_DIM,
    CakeSsdRunners,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.cake_ssd_fp32 import (
    cake_ssd_fp32 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401 — fixture by name

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires SM100",
)


def _inputs(lengths, carried=False, strided=False, dt_fp32=False, dt_strided=False, heads=HEADS):
    groups = heads // (HEADS // GROUPS)
    tokens = sum(lengths)
    generator = torch.Generator(device="cuda").manual_seed(97000 + tokens)

    def random(shape, dtype=torch.bfloat16, scale=0.1):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator) * scale

    if strided:
        width = heads * HEAD_DIM + 2 * groups * STATE_DIM
        conv = random((tokens, width))
        x = conv[:, : heads * HEAD_DIM].reshape(1, tokens, heads, HEAD_DIM)
        b = conv[:, heads * HEAD_DIM : heads * HEAD_DIM + groups * STATE_DIM].reshape(
            1, tokens, groups, STATE_DIM
        )
        c = conv[:, -groups * STATE_DIM :].reshape(1, tokens, groups, STATE_DIM)
        assert not x.is_contiguous() and not b.is_contiguous() and not c.is_contiguous()
    else:
        x = random((1, tokens, heads, HEAD_DIM))
        b = random((1, tokens, groups, STATE_DIM))
        c = random((1, tokens, groups, STATE_DIM))
    initial = None
    if carried:
        initial = random((len(lengths), heads, HEAD_DIM, STATE_DIM), torch.float32, 0.05)
        if len(lengths) > 1:
            initial[1].zero_()
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    dt_dtype = torch.float32 if dt_fp32 else torch.bfloat16
    if dt_strided:
        stride = (2 * HEAD_DIM + 1) * heads + 2 * groups * STATE_DIM
        projection = torch.full((tokens, stride), math.nan, device="cuda", dtype=dt_dtype)
        dt = projection[:, -heads:].reshape(1, tokens, heads)
        dt.copy_(random((1, tokens, heads), dt_dtype))
        assert dt.stride(-2) == stride and not dt.is_contiguous()
    else:
        dt = random((1, tokens, heads), dt_dtype)
    return dict(
        runners=CakeSsdRunners(),
        x=x,
        dt=dt,
        A=-torch.linspace(0.25, 1.25, heads, device="cuda", dtype=torch.float32),
        B=b,
        C=c,
        D=torch.linspace(0.1, 0.3, heads, device="cuda", dtype=torch.bfloat16),
        dt_bias=torch.linspace(-4.0, -3.0, heads, device="cuda", dtype=torch.float32),
        initial_states=initial,
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32, device="cuda"),
        out=torch.empty((1, tokens, heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
    )


def _distribution(actual, expected):
    values, reference = actual.float().flatten(), expected.float().flatten()
    difference = values - reference
    rms = reference.square().mean().sqrt().clamp_min(1e-12)
    errors = difference.abs() / reference.abs().amax().clamp_min(1e-12)
    errors = errors[:: max(1, errors.numel() // (1 << 20))]
    return dict(
        relative_l2=(difference.square().mean().sqrt() / rms).item(),
        cosine=torch.nn.functional.cosine_similarity(values, reference, dim=0).item(),
        normalized_error_p99=torch.quantile(errors, 0.99).item(),
    )


def _compare(actual, expected):
    for name, value, reference in zip(("output", "final"), actual, expected):
        assert value.shape == reference.shape and value.dtype == reference.dtype
        assert torch.isfinite(value).all()
        metrics = _distribution(value, reference)
        print("CAKE_SSD_FP32_ERROR", name, metrics)
        # BF16 tensor-core operands and reordered FP32 recurrence terms can
        # differ from the sequential reference. State-I/O precision is gated
        # separately with a strict near-identity control, not this band.
        budget = 2 * 2**-8
        assert metrics["relative_l2"] <= budget, metrics
        assert metrics["cosine"] >= math.sqrt(1 - budget**2) - 2**-20, metrics
        assert metrics["normalized_error_p99"] <= budget, metrics


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, id=c.why, marks=pytest.mark.large if c.spec.get("large") else ())
        for c in op.CELLS
    ],
)
def test_ultra_cake_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _inputs(**{k: v for k, v in cell.spec.items() if k != "large"})
    initial = args["initial_states"]
    saved_initial = None if initial is None else initial.clone()
    expected = op.reference(**args)
    actual = op(**args)
    assert actual[0].data_ptr() == args["out"].data_ptr()
    assert actual[1].dtype == torch.float32
    _compare(actual, expected)
    if initial is not None:
        torch.testing.assert_close(initial, saved_initial, rtol=0, atol=0)


def test_fp32_state_identity_and_bf16_downgrade_control(certifying):  # noqa: F811
    certifying(op)
    args = _inputs((17,), carried=True)
    for key in ("x", "dt", "B", "C", "D"):
        args[key].zero_()
    args["dt_bias"].fill_(-100)
    args["initial_states"].fill_(1.00390625)
    actual = op(**args)
    expected = op.reference(**args)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], args["initial_states"], rtol=0, atol=0)
    wrong = op(
        **{
            **args,
            "initial_states": args["initial_states"].to(torch.bfloat16).float(),
            "out": torch.empty_like(args["out"]),
        }
    )
    separation = _distribution(wrong[1], expected[1])
    print("CAKE_SSD_FP32_NEGATIVE_BF16_STATE", separation)
    assert separation["relative_l2"] > 0.003, separation
    assert torch.count_nonzero(actual[0]).item() == 0


def test_split_continuation_uses_fp32_final(certifying):  # noqa: F811
    certifying(op)
    args = _inputs((49,), strided=True)
    full = op(**args)
    _compare(full, op.reference(**args))

    def part(begin, end, initial):
        return {
            **args,
            **{key: args[key][:, begin:end] for key in ("x", "dt", "B", "C")},
            "initial_states": initial,
            "cu_seqlens": torch.tensor([0, end - begin], device="cuda", dtype=torch.int32),
            "out": torch.empty_like(args["out"][:, begin:end]),
        }

    first = op(**part(0, 17, None))
    second = op(**part(17, 49, first[1]))
    _compare((torch.cat([first[0], second[0]], dim=1), second[1]), full)


def test_engine_release_does_not_retain_or_invalidate_another_engine():
    first, second = _inputs((7,)), _inputs((7,))
    device = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream().cuda_stream)
    op(**first)
    op(**second)
    torch.cuda.synchronize()
    release = weakref.ref(first["runners"].get(device, stream, False))
    del first
    gc.collect()
    assert release() is None
    second["x"].mul_(0.5)
    _compare(op(**second), op.reference(**second))


def test_cached_calls_keep_prior_final_states_and_read_new_values(certifying):  # noqa: F811
    certifying(op)
    args = _inputs((17,), carried=True, strided=True)
    first = op(**args)
    _compare(first, op.reference(**args))
    saved_final = first[1].clone()
    changed = _inputs((17,), carried=True, strided=True)
    changed["runners"] = args["runners"]
    changed["x"].mul_(-0.5)
    changed["initial_states"].mul_(0.25)
    second = op(**changed)
    _compare(second, op.reference(**changed))
    assert first[1].data_ptr() != second[1].data_ptr()
    torch.testing.assert_close(first[1], saved_final, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("lengths", "dt_strided", "dt_fp32"),
    [
        pytest.param((17, 3), False, False, id="small-ragged"),
        pytest.param((8193, 8191), True, True, id="16384-ragged-fp32-dt", marks=pytest.mark.large),
    ],
)
def test_warmed_side_stream_graph_reads_changed_values(
    lengths,
    dt_strided,
    dt_fp32,
    certifying,  # noqa: F811
):
    # Certification reads device metadata on the host. Only capture the kernel call.
    capture_call = op.__call__
    certifying(op)
    args = _inputs(lengths, carried=True, strided=True, dt_strided=dt_strided, dt_fp32=dt_fp32)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _compare(op(**args), op.reference(**args))
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = capture_call(**args)
    with torch.cuda.stream(side):
        args["x"].mul_(-0.5)
        args["B"].add_(0.0625)
        args["dt"].add_(0.03125)
        args["initial_states"].mul_(0.75)
        graph.replay()
    side.synchronize()
    _compare(captured, op.reference(**args))


def test_warm_call_has_no_tensor_value_host_reads(monkeypatch):
    args = _inputs((7,), carried=True)
    op(**args)

    def forbidden(*args, **kwargs):
        raise AssertionError("served Cake path performed a tensor-value host read")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu", "__bool__", "__int__", "__float__"):
            patch.setattr(torch.Tensor, name, forbidden)
        actual = op(**args)
    _compare(actual, op.reference(**args))


@pytest.mark.parametrize("invalid", ["D-fp32", "state-bf16", "output-stride", "geometry"])
def test_unsupported_metadata_raises(invalid):
    args = _inputs((3,), carried=True)
    if invalid == "D-fp32":
        args["D"] = args["D"].float()
    elif invalid == "state-bf16":
        args["initial_states"] = args["initial_states"].to(torch.bfloat16)
    elif invalid == "output-stride":
        args["out"] = torch.empty(1, 3, HEADS, HEAD_DIM * 2, device="cuda", dtype=torch.bfloat16)[
            ..., ::2
        ]
    else:
        args["x"] = args["x"][:, :, : HEADS // 2]
    with pytest.raises(ValueError):
        op(**args)


def test_context_above_envelope_raises_without_large_storage():
    args = _inputs((1,))
    # The first metadata guard must reject T=16385 before touching other inputs.
    args["x"] = args["x"].expand(1, MAX_TOKENS + 1, HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match=f"1 <= T <= {MAX_TOKENS}"):
        op(**args)


@pytest.mark.parametrize("offsets", [(0, 3, 7), (1, 4, 8), (0, 8, 8), (0, 2, 9)])
def test_cumulative_lengths_cover_every_token(offsets):
    args = _inputs((4, 4), carried=True)
    args["cu_seqlens"] = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    with pytest.raises(AssertionError):
        op.is_valid(**args)


def test_prefill_falls_back_above_cake_limit(monkeypatch):
    from types import SimpleNamespace

    metadata = SimpleNamespace(chunk_size=128, seq_idx=None, chunk_indices=None, chunk_offsets=None)
    monkeypatch.setattr(prefill, "mamba_chunk_scan_combined", lambda *args: "triton")
    monkeypatch.setattr(prefill, "cake_ssd_fp32", lambda *args, **kw: (None, "cake"))
    for tokens, backend in [(16384, "cake"), (16385, "triton")]:
        x = torch.empty((1, tokens, 256, 64), device="meta")
        result = prefill.prefill_scan(
            x,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            metadata,
            cake_d=torch.empty(256, device="meta"),
            runners=CakeSsdRunners(),
        )
        assert result == backend
