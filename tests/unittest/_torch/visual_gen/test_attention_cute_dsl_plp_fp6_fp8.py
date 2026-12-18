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
"""FP6 and FP8 PLP attention: the CuTe DSL kernels against FP64 attention on the same BF16
operands."""

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp.plp_fp6_fp8 import (
    cute_dsl_fmha_plp_fp6_fwd,
    cute_dsl_fmha_plp_fp8_fwd,
)

LAUNCHERS = {"fp6": cute_dsl_fmha_plp_fp6_fwd, "fp8": cute_dsl_fmha_plp_fp8_fwd}


def _require_blackwell() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The FP6 and FP8 PLP attention kernels require a Blackwell GPU.")


def _inputs(kind: str, batch: int, queries: int, keys: int, heads_q: int, heads_k: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    q = randn(batch, queries, heads_q, 128)
    k = randn(batch, keys, heads_k, 128)
    v = randn(batch, keys, heads_k, 128)
    if kind == "peaked":
        q = q * 3
    elif kind == "outliers":
        for x in (q, k, v):
            x[randn(*x.shape) > 2.5] *= 30
    elif kind == "dynamic_range":
        q = q * (2 * randn(batch, queries, heads_q, 1)).exp()
        k = k * (1.5 * randn(batch, keys, heads_k, 1)).exp()
        v = v * (3 * randn(batch, 1, heads_k, 128)).exp() * (2 * randn(batch, keys, 1, 1)).exp()
    elif kind == "zero_rows":
        q[:, ::3] = 0
        k[:, 1::4] = 0
        v[:, ::5] = 0
        v[..., 7] = 0
        q[..., :16] = 0
    elif kind == "offset":
        q = q + 2 * randn(batch, 1, heads_q, 128)
        k = k + 2 * randn(batch, 1, heads_k, 128)
    elif kind != "gaussian":
        raise ValueError(kind)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """FP64 attention of the BF16 operands, [B, S_q, H, D]."""
    group = q.shape[2] // k.shape[2]
    keys = k.double().transpose(1, 2).repeat_interleave(group, 1)
    values = v.double().transpose(1, 2).repeat_interleave(group, 1)
    scores = q.double().transpose(1, 2) @ keys.transpose(-1, -2) / math.sqrt(q.shape[-1])
    return (scores.softmax(-1) @ values).transpose(1, 2)


def compare(kind: str, shape: tuple[int, int, int, int, int], qk_dtype: str, seed: int = 5) -> dict:
    """Errors of one kernel against FP64 attention: relative L2 of the whole output and of its
    worst row, and whether every output value is finite."""
    q, k, v = _inputs(kind, *shape, seed=seed)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    LAUNCHERS[qk_dtype](q, k, v, out)
    torch.cuda.synchronize()
    want = _reference(q, k, v)
    got = out.double()
    rows = (got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-20)
    return dict(
        total=((got - want).norm() / want.norm().clamp_min(1e-20)).item(),
        worst=rows.max().item(),
        finite=bool(torch.isfinite(got).all()),
    )


SHAPES = [
    # batch, queries, keys, query heads, KV heads
    (1, 128, 128, 1, 1),
    (1, 256, 256, 1, 1),
    (1, 1, 1, 1, 1),
    (1, 33, 3, 2, 1),
    (1, 300, 200, 1, 1),
    (2, 130, 257, 4, 2),
    (1, 77, 640, 2, 2),
    (3, 257, 129, 6, 2),
    (1, 512, 1024, 4, 1),
    (2, 384, 16, 3, 3),
    (1, 2048, 4000, 16, 2),
    (1, 1100, 200, 64, 8),
]
# Largest relative L2 error of the whole output against FP64 attention, per kernel.
ERROR_BOUNDS = {
    "gaussian": {"fp8": 0.1, "fp6": 0.1},
    "peaked": {"fp8": 0.11, "fp6": 0.11},
    "outliers": {"fp8": 0.14, "fp6": 0.14},
    "dynamic_range": {"fp8": 0.11, "fp6": 0.3},
    "zero_rows": {"fp8": 0.09, "fp6": 0.09},
    "offset": {"fp8": 0.1, "fp6": 0.12},
}
# Query counts up to one row past the 32 rows of one output store box.
FEW_QUERIES = list(range(2, 34))
KERNELS = ["fp8", "fp6"]


def _assert_close(kind: str, shape, qk_dtype: str) -> None:
    stats = compare(kind, shape, qk_dtype)
    assert stats["finite"], stats
    assert stats["total"] <= ERROR_BOUNDS[kind][qk_dtype], stats


@pytest.mark.parametrize("qk_dtype", KERNELS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_kernel_matches_fp64_shapes(shape, qk_dtype) -> None:
    _require_blackwell()
    _assert_close("gaussian", shape, qk_dtype)


@pytest.mark.parametrize("qk_dtype", KERNELS)
@pytest.mark.parametrize("queries", FEW_QUERIES)
def test_kernel_matches_fp64_few_queries(queries, qk_dtype) -> None:
    _require_blackwell()
    _assert_close("gaussian", (1, queries, 64, 2, 1), qk_dtype)


@pytest.mark.parametrize("qk_dtype", KERNELS)
@pytest.mark.parametrize("queries", FEW_QUERIES)
def test_few_queries_repeat_bit_identical(queries, qk_dtype) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, queries, 64, 2, 1, seed=5)
    outputs = []
    for _ in range(4):
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
        LAUNCHERS[qk_dtype](q, k, v, out)
        torch.cuda.synchronize()
        outputs.append(out)
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])


@pytest.mark.parametrize("qk_dtype", KERNELS)
@pytest.mark.parametrize("kind", [kind for kind in ERROR_BOUNDS if kind != "gaussian"])
def test_kernel_matches_fp64_inputs(kind, qk_dtype) -> None:
    _require_blackwell()
    _assert_close(kind, (2, 200, 330, 4, 2), qk_dtype)


@pytest.mark.parametrize("qk_dtype", KERNELS)
def test_batch_entries_are_independent(qk_dtype) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 3, 257, 129, 6, 2, seed=11)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    LAUNCHERS[qk_dtype](q, k, v, out)
    for b in range(q.shape[0]):
        single = torch.empty(q[b : b + 1].shape, dtype=torch.bfloat16, device=q.device)
        LAUNCHERS[qk_dtype](q[b : b + 1], k[b : b + 1], v[b : b + 1], single)
        torch.cuda.synchronize()
        assert torch.equal(single[0], out[b])


@pytest.mark.parametrize("qk_dtype", KERNELS)
def test_runs_inside_a_compiled_function(qk_dtype) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 300, 200, 4, 2, seed=3)
    launcher = LAUNCHERS[qk_dtype]

    def attend(q, k, v):
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        launcher(q, k, v, out)
        return out

    expected = attend(q, k, v)
    torch.cuda.synchronize()
    compiled = torch.compile(attend)(q, k, v)
    torch.cuda.synchronize()
    assert torch.equal(compiled, expected)


def test_rejects_operands_it_would_have_to_copy() -> None:
    """The two launchers share these checks."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 64, 64, 4, 2, seed=3)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    launcher = cute_dsl_fmha_plp_fp8_fwd
    with pytest.raises(ValueError, match="contiguous BF16"):
        launcher(q[:, ::2], k, v, out[:, ::2])
    with pytest.raises(ValueError, match="contiguous BF16"):
        launcher(q.float(), k, v, out)
    with pytest.raises(ValueError, match="K/V heads"):
        launcher(q[:, :, :3].contiguous(), k, v, out[:, :, :3].contiguous())
