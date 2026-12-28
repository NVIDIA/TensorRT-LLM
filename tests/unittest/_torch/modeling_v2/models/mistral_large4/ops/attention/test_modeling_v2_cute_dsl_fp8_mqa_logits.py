# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU test for the cute_dsl_fp8_mqa_logits prefill scorer."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_mqa_logits import (  # noqa: E501
    build,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_mqa_logits as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires a GB300/SM103 or VR200/SM107 device",
)

_ULPS = 8


@pytest.fixture(scope="module")
def compiled():
    return build(torch.cuda.current_device())


def _inputs(spec, seed: int):
    m, n = spec["m"], spec["n"]
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(m, 32, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn(n, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    scale = torch.rand(n, device="cuda", generator=generator) + 0.01
    weight = torch.randn(m, 64, device="cuda", generator=generator)[:, ::2]
    rows = torch.arange(m, device="cuda", dtype=torch.int32)
    if spec.get("causal"):
        start = torch.zeros(m, device="cuda", dtype=torch.int32)
        end = n - m + rows + 1
    elif spec.get("packed"):
        m1, n1 = 401, 15000
        start = torch.where(rows < m1, 0, n1).to(torch.int32)
        end = torch.where(rows < m1, n1 - m1 + rows + 1, n - (m - 1) + rows).to(torch.int32)
    else:
        start = rows % max(n // 2, 1)
        end = (start + rows * 71 + 1).clamp(max=n + 17)
        if m > 1:
            end[0] = start[0]
    if spec.get("strided"):

        def strided_view(tensor: torch.Tensor) -> torch.Tensor:
            storage = torch.zeros(tensor.numel() * 2, dtype=tensor.dtype, device=tensor.device)
            storage[::2].copy_(tensor)
            return storage[::2]

        scale, start, end = (strided_view(tensor) for tensor in (scale, start, end))
    return q, (k, scale), weight, start, end


def _magnitude(q, kv, weight) -> torch.Tensor:
    k, scale = kv
    magnitude = torch.zeros(q.shape[0], k.shape[0], device="cuda")
    with true_fp32_matmul():
        for head in range(32):
            magnitude += (q[:, head].float().abs() @ k.float().abs().t()) * weight[
                :, head : head + 1
            ].abs()
    return magnitude * scale[None, :]


@pytest.mark.parametrize("cell", op.CELLS, ids=[cell.why[:48] for cell in op.CELLS])
def test_certified_cells(cell, compiled, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _inputs(cell.spec, cell.seed_base())
    actual = op(*args, compiled=compiled)
    assert actual.shape == (args[0].shape[0], args[1][0].shape[0])
    assert actual.stride(0) % 4 == 0
    reference = op.reference(*args)
    torch.testing.assert_close(torch.isneginf(actual), torch.isneginf(reference))
    live = torch.isfinite(reference)
    assert bool(torch.isfinite(actual[live]).all())
    error = (actual[live].double() - reference[live].double()).abs()
    magnitude = _magnitude(args[0], args[1], args[2])[live].double()
    assert float((error / magnitude.clamp_min(1e-30)).max()) <= _ULPS * 2**-23
    relative_rms = error.square().sum().sqrt() / reference[
        live
    ].double().square().sum().sqrt().clamp_min(1e-30)
    assert float(relative_rms) <= _ULPS * 2**-23


def test_empty_calls_and_guard(compiled) -> None:
    """Empty rows/keys return an empty view; invalid dtypes/shapes are refused."""
    q0 = torch.zeros(0, 32, 128, device="cuda", dtype=torch.float8_e4m3fn)
    k5 = torch.zeros(5, 128, device="cuda", dtype=torch.float8_e4m3fn)
    w0 = torch.zeros(0, device="cuda", dtype=torch.int32)
    out = op(
        q0, (k5, torch.ones(5, device="cuda")), torch.zeros(0, 32, device="cuda"), w0, w0,
        compiled=compiled,
    )  # fmt: skip
    assert out.shape == (0, 5)

    q3 = torch.zeros(3, 32, 128, device="cuda", dtype=torch.float8_e4m3fn)
    k0 = torch.zeros(0, 128, device="cuda", dtype=torch.float8_e4m3fn)
    w3 = torch.zeros(3, device="cuda", dtype=torch.int32)
    out = op(
        q3, (k0, torch.ones(0, device="cuda")), torch.zeros(3, 32, device="cuda"), w3, w3,
        compiled=compiled,
    )  # fmt: skip
    assert out.shape == (3, 0)

    q, kv, weight, start, end = _inputs(dict(m=4, n=128), 9)
    with validating(op):
        with pytest.raises(ValueError, match="float8_e4m3fn"):
            op(q.bfloat16(), kv, weight, start, end, compiled=compiled)
        with pytest.raises(ValueError, match=r"\[rows, 32, 128\]"):
            op(q[:, :16].contiguous(), kv, weight, start, end, compiled=compiled)


def test_consecutive_single_block_items_async(compiled) -> None:
    """Consecutive 1-key-block items per CTA keep q_pipeline parity aligned across async launches."""
    sm_count = compiled.sm_count
    counts = [3, 1, 1, 1, 1, 1, 5, 5]
    num_q_blocks = sm_count * len(counts)
    rows = num_q_blocks * 4
    keys = 128 * 8
    generator = torch.Generator(device="cuda").manual_seed(103)
    q = torch.randn(rows, 32, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn(keys, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    scale = torch.rand(keys, device="cuda", generator=generator) + 0.01
    weight = torch.randn(rows, 32, device="cuda", generator=generator)
    start = torch.zeros(rows, device="cuda", dtype=torch.int32)
    end = torch.empty(rows, device="cuda", dtype=torch.int32)
    for idx, count in enumerate(counts):
        lo_qb = idx * sm_count
        hi_qb = (idx + 1) * sm_count
        end[lo_qb * 4 : hi_qb * 4] = count * 128
    reference = op.reference(q, (k, scale), weight, start, end)
    live = torch.isfinite(reference)
    magnitude = _magnitude(q, (k, scale), weight)[live].double()
    ref_norm = reference[live].double().square().sum().sqrt().clamp_min(1e-30)
    last = None
    for _ in range(1000):
        last = op(q, (k, scale), weight, start, end, compiled=compiled)
    torch.cuda.synchronize()
    assert last is not None
    torch.testing.assert_close(torch.isneginf(last), torch.isneginf(reference))
    assert bool(torch.isfinite(last[live]).all())
    error = (last[live].double() - reference[live].double()).abs()
    assert float((error / magnitude.clamp_min(1e-30)).max()) <= _ULPS * 2**-23
    assert float(error.square().sum().sqrt() / ref_norm) <= _ULPS * 2**-23
