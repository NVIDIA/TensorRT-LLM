# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_head_gemm entry of the glm5_next FP8 target: the MTP draft passes'
projection over the FP8 copy of the LM head shard (``draft_lm_head_dtype: mxfp8``).

The copy comes from ``quantize_head_into`` on a BF16 head, as at load and refit. Every tactic
compiles once (about 0.3 s each), so the row-count test drives each tactic at both ends.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm.fp8_head_gemm import (  # noqa: E501
    _TACTICS,
    GLM_HEAD,
    MAX_ROWS,
    tactic,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm.fp8_head_gemm import (  # noqa: E501
    fp8_head_gemm as op,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.quantization.fp8_head import (  # noqa: E501
    empty_head_copy,
    quantize_head_into,
    scale_bytes,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Kernel and reference multiply the same E4M3 codes with the same power-of-two scales, products
    exact in FP32, and differ only in the order of the FP32 sums, a few FP32 ulp of a row's scale:
    at most rare one-ulp flips of the single BF16 rounding. A misread scale byte doubles or halves a
    128-column block's contribution, a wrong tile or K block is off by a whole block: many ulp."""
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _head(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A BF16 head at the checkpoint's scale (rows ~ N(0, 0.02)) and its FP8 copy."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = (0.02 * torch.randn(n, k, generator=g, device="cuda")).to(torch.bfloat16)
    codes, scales = empty_head_copy(n, k, weight.device)
    quantize_head_into(weight, codes, scales)
    return weight, codes, scales


def _rows(m: int, k: int, seed: int) -> torch.Tensor:
    """Rows like the MTP layer's head-normed output: unit RMS times a gain around 1.7."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda")
    return (1.7 * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    s = cell.spec
    _, codes, scales = _head(s["n"], s["k"], seed=cell.seed_base() % 2**31)
    x = _rows(s["m"], s["k"], seed=cell.seed_base() % 2**31 + 1)
    _compare(op(x, codes, scales), op.reference(x, codes, scales))


def test_every_tactic_at_both_ends() -> None:
    """Each tactic serves the row counts of its token tile, from one past the previous tile to the
    tile itself, and computes the product at both."""
    n, k = GLM_HEAD["n"], GLM_HEAD["k"]
    _, codes, scales = _head(n, k, seed=7)
    edges = sorted(_TACTICS)
    for lo, hi in zip([0] + edges[:-1], edges):
        for m in sorted({lo + 1, hi}):
            assert tactic(m) is _TACTICS[hi]
            x = _rows(m, k, seed=m)
            with validating(op):
                out = op(x, codes, scales)
            _compare(out, op.reference(x, codes, scales))
    assert edges[-1] == MAX_ROWS


def test_quantization_on_the_gpu_matches_the_host() -> None:
    """The copy built on the GPU at load is the host algorithm's, byte for byte."""
    weight, codes, scales = _head(208, 640, seed=3)
    host = empty_head_copy(208, 640, torch.device("cpu"))
    quantize_head_into(weight.cpu(), *host)
    assert torch.equal(codes.cpu().view(torch.uint8), host[0].view(torch.uint8))
    assert torch.equal(scale_bytes(scales).cpu(), scale_bytes(host[1]))


def test_logits_stay_close_to_the_bf16_head() -> None:
    """The copy changes the draft logits by the rounding of weights and rows to E4M3: a few
    hundredths of logits whose spread is about 2, and no change to the greedy draft of a row with a
    clear maximum."""
    n, k = GLM_HEAD["n"], GLM_HEAD["k"]
    weight, codes, scales = _head(n, k, seed=11)
    x = _rows(16, k, seed=12)
    # Rows aligned with a vocabulary row: a clear maximum at that row.
    ids = torch.arange(16, device="cuda") * 2417
    peaked = weight[ids].float() * torch.rsqrt(weight[ids].float().pow(2).mean(-1, keepdim=True))
    x = torch.cat([x, (1.7 * peaked).to(torch.bfloat16)])
    with true_fp32_matmul():
        exact = x.float() @ weight.float().t()
    out = op(x, codes, scales).float()
    error = (out - exact).pow(2).mean().sqrt() / exact.std()
    assert error < 0.06, f"relative RMS {error:.4f}"
    assert torch.equal(out[16:].argmax(-1), exact[16:].argmax(-1))


def test_is_valid_rejects_scales_that_differ_within_a_block() -> None:
    _, codes, scales = _head(256, 512, seed=5)
    x = _rows(3, 512, seed=6)
    with validating(op):
        op(x, codes, scales)
    words = scales.clone(memory_format=torch.contiguous_format)
    words[1, 0] += 1  # row 1's first K block: another exponent than row 0's
    skewed = torch.empty_like(words.t()).t()
    skewed.copy_(words)
    with validating(op), pytest.raises(AssertionError, match="within a 128-row block"):
        op(x, codes, skewed)
    with validating(op), pytest.raises(ValueError):
        op(_rows(3, 1024, seed=6)[:, ::2], codes, scales)


def test_cuda_graph_replay_reads_new_rows_and_a_refit_copy() -> None:
    """Draft passes run inside decode CUDA graphs, and refit writes the copy in place: a replay
    reads new rows and the new weights, on both kernels (up to 32 rows and above)."""
    n, k = GLM_HEAD["n"], GLM_HEAD["k"]
    _, codes, scales = _head(n, k, seed=21)
    for m in (4, 40):
        x = _rows(m, k, seed=22)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            op(x, codes, scales)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(x, codes, scales)
        x.copy_(_rows(m, k, seed=23 + m))
        new_weight, *_ = _head(n, k, seed=24 + m)
        quantize_head_into(new_weight, codes, scales)
        graph.replay()
        torch.cuda.synchronize()
        _compare(out, op.reference(x, codes, scales))
        graph.reset()


def test_precompile_covers_the_row_counts() -> None:
    _, codes, scales = _head(GLM_HEAD["n"], GLM_HEAD["k"], seed=31)
    assert op.precompile(codes, scales, 96) == 5
    assert op.precompile(codes, scales, 1) == 1
    assert op.precompile(codes, scales, 1000) == len(_TACTICS)
