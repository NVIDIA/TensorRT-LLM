# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra EP4 CuTe DSL Relu2 correctness, layout controls and graph cache reset.

The SM100 fixture covers non-gated activation and EP windows with complete
Ultra local expert matrices and JIT-compiles both GEMMs.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
    weights as loader,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.cute_dsl_nvfp4_moe_relu2 import (
    cute_dsl_nvfp4_moe_relu2 as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying  # noqa: E402,F401 — fixture by name

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires SM100",
)

HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, EXPERTS, TOP_K = 2048, 5120, 128, 512, 22
DEVICE = "cuda"


@pytest.fixture(scope="module")
def experts():
    generator = torch.Generator(device=DEVICE).manual_seed(12345)
    core = SimpleNamespace(moe_backend="CUTEDSL")
    up = torch.randint(
        0,
        256,
        (LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 2),
        dtype=torch.uint8,
        device=DEVICE,
        generator=generator,
    )
    down = torch.randint(
        0,
        256,
        (LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2),
        dtype=torch.uint8,
        device=DEVICE,
        generator=generator,
    )

    def scales(rows, cols):
        exponents = torch.randint(
            -3, 0, (LOCAL_EXPERTS, rows, cols), device=DEVICE, generator=generator
        )
        linear = torch.exp2(exponents.float()).to(torch.float8_e4m3fn)
        prepared = torch.stack([loader._expert_s(sf, core) for sf in linear])
        expected_first = torch.ops.trtllm.block_scale_interleave(linear[0].view(torch.uint8))
        assert torch.equal(prepared[0].flatten(), expected_first.flatten())
        dst = torch.arange(rows, device=DEVICE)
        src = dst // 32 * 32 + dst % 8 * 4 + dst % 32 // 8
        expected_gen = torch.ops.trtllm.block_scale_interleave(linear[0].view(torch.uint8)[src])
        gen = loader._expert_s(linear[0], SimpleNamespace(moe_backend="TRTLLM"))
        assert torch.equal(gen.flatten(), expected_gen.flatten())
        return prepared

    prepared_up = torch.stack([loader._expert_w(weight, core) for weight in up])
    prepared_down = torch.stack([loader._expert_w(weight, core) for weight in down])
    assert torch.equal(prepared_up, up), "CuteDSL FC1 must preserve checkpoint row order"
    assert torch.equal(prepared_down, down), "CuteDSL FC2 must preserve checkpoint row order"

    index = torch.arange(LOCAL_EXPERTS, device=DEVICE)
    yield dict(
        fc1_w=prepared_up,
        fc1_s=scales(INTERMEDIATE, HIDDEN // 16),
        fc1_alpha=(torch.exp2((index % 3).float()) / (137.0 * 128)).contiguous(),
        fc2_w=prepared_down,
        fc2_s=scales(HIDDEN, INTERMEDIATE // 16),
        fc2_alpha=(torch.exp2(((index + 1) % 3).float()) / (137.0 * 64)).contiguous(),
        fc2_global_scale=torch.tensor([137.0], dtype=torch.float32, device=DEVICE),
    )


def _arguments(experts, tokens, offset):
    generator = torch.Generator(device=DEVICE).manual_seed(9000 + tokens + offset)
    values = torch.randn(tokens, HIDDEN, device=DEVICE, dtype=torch.bfloat16, generator=generator)
    packed, sf = fp4_quantize(
        values,
        torch.tensor([137.0], dtype=torch.float32, device=DEVICE),
        16,
        False,
        False,
    )
    scores = torch.rand(tokens, EXPERTS, device=DEVICE, generator=generator)
    scores[:, offset : offset + 4] += 2
    if tokens > 1:
        scores[-1, offset : offset + LOCAL_EXPERTS] = -3
    selected, indices = scores.topk(TOP_K, dim=-1)
    return dict(
        hidden_states=packed,
        hidden_states_scale=sf.reshape(tokens, HIDDEN // 16),
        topk_ids=indices.to(torch.int32),
        topk_weights=selected.softmax(-1).contiguous(),
        local_expert_offset=offset,
        **experts,
    )


def _distribution(out, reference):
    actual, expected = out.float(), reference.float()
    difference = actual - expected
    rms = expected.square().mean().sqrt().clamp_min(1e-20)
    relative_l2 = (difference.square().mean().sqrt() / rms).item()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    row_scale = expected.abs().amax(-1, keepdim=True).clamp_min(1e-20)
    p99 = torch.quantile((difference.abs() / row_scale).flatten(), 0.99).item()
    return dict(relative_l2=relative_l2, cosine=cosine.item(), normalized_error_p99=p99)


def _compare(out, reference):
    assert out.shape == reference.shape and out.dtype == reference.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all())
    metrics = _distribution(out, reference)
    print("CUTEDSL_ULTRA_ERROR", metrics)
    # The shared NVFP4 two-GEMM tests use a two-BF16-ulp relative RMS budget
    # for FC1's intermediate quantization ties and reordered FP32 reductions.
    # Wrong-layout and wrong-alpha controls below must be separated from it.
    assert metrics["relative_l2"] <= 2 * 2**-8, metrics
    assert metrics["cosine"] >= math.sqrt(1 - (2 * 2**-8) ** 2), metrics
    assert metrics["normalized_error_p99"] <= 16 * 2**-8, metrics


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, id=c.why, marks=pytest.mark.large if c.spec.get("large") else ())
        for c in op.CELLS
    ],
)
def test_ultra_cells(cell, certifying, experts):  # noqa: F811
    certifying(op)
    args = _arguments(experts, cell.spec["tokens"], cell.spec["offset"])
    if cell.spec.get("flat_scales"):
        args["hidden_states_scale"] = args["hidden_states_scale"].flatten()
    result = op(**args)
    with true_fp32_matmul():
        expected = op.reference(**args)
    _compare(result, expected)
    if cell.spec["tokens"] > 1:
        assert torch.count_nonzero(result[-1]).item() == 0, "remote-only token must contribute zero"


def test_wrong_layout_and_alpha_controls(experts):
    args = _arguments(experts, 40, 384)
    with true_fp32_matmul():
        expected = op.reference(**args)
    _compare(op(**args), expected)

    bad_alpha = op(**{**args, "fc1_alpha": args["fc1_alpha"] * 0.5})
    alpha_error = _distribution(bad_alpha, expected)
    assert alpha_error["relative_l2"] > 0.1, alpha_error

    rows = torch.arange(INTERMEDIATE, device=DEVICE).reshape(-1, 32)
    permutation = rows[:, torch.arange(32, device=DEVICE).reshape(8, 4).t().reshape(-1)].flatten()
    shuffled = op(**{**args, "fc1_w": args["fc1_w"].index_select(1, permutation)})
    layout_error = _distribution(shuffled, expected)
    assert layout_error["relative_l2"] > 0.1, layout_error
    print("CUTEDSL_ULTRA_NEGATIVE", dict(alpha=alpha_error, row_shuffle=layout_error))


def test_graph_replay_clears_remote_only_rows(experts):
    args = _arguments(experts, 240, 384)
    with true_fp32_matmul():
        expected = op.reference(**args)
    _compare(op(**args), expected)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(**args)
    original_ids = args["topk_ids"].clone()
    args["topk_ids"].copy_(
        torch.arange(TOP_K, device=DEVICE, dtype=torch.int32).expand_as(original_ids)
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(captured).item() == 0, "old local rows survived graph replay"
    args["topk_ids"].copy_(original_ids)
    graph.replay()
    torch.cuda.synchronize()
    _compare(captured, expected)


def test_graph_replay_into_zeroed_slice_with_padding(experts):
    tokens = 17
    args = _arguments(experts, tokens, 0)
    ids = args["topk_ids"]
    original_ids = ids.clone()
    storage = torch.full((tokens + 2, HIDDEN), 123, dtype=torch.bfloat16, device=DEVICE)
    out = storage[1:-1]
    with true_fp32_matmul():
        expected = op.reference(**args, out=torch.zeros_like(out))
    _compare(op(**args, out=out.zero_()), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(**args, out=out.zero_())
    assert captured is out

    # The same bucket can carry a shorter batch, an idle rank, then a full batch.
    for active in (7, 0, tokens):
        ids.copy_(original_ids)
        ids[active:].fill_(-1)
        op.is_valid(**args)
        graph.replay()
        if active:
            _compare(out[:active], expected[:active])
        assert torch.count_nonzero(out[active:]).item() == 0
        assert (storage[0] == 123).all() and (storage[-1] == 123).all()


def test_rejects_partial_padding_and_invalid_output(experts):
    args = _arguments(experts, 2, 0)
    out = torch.zeros(2, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    args["topk_ids"][0, 0] = -1
    with pytest.raises(ValueError, match="expert IDs"):
        op.is_valid(**args, out=out)
    args["topk_ids"][0].fill_(-1)
    op.is_valid(**args, out=out)
    with pytest.raises(ValueError, match="output slice"):
        op.is_valid(**args, out=out[:1])
    with pytest.raises(ValueError, match="zeroed"):
        op.is_valid(**args, out=out.fill_(1))
