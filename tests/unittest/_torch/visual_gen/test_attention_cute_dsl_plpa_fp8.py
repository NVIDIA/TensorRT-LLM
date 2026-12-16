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
"""FP8 PLPA attention, short and long kernel: the CuTe DSL kernels against FP64 attention on the
same BF16 operands, and the choice between the two kernels."""

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plpa import fp8 as plpa_fp8
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plpa.fp8 import (
    cute_dsl_fmha_plpa_fp8_fwd,
)


def _require_blackwell() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The FP8 PLPA attention kernels require a Blackwell GPU.")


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


def compare(kind: str, shape: tuple[int, int, int, int, int], long: bool, seed: int = 5) -> dict:
    """Errors of one kernel against FP64 attention: relative L2 of the whole output and of its
    worst row, and whether every output value is finite."""
    q, k, v = _inputs(kind, *shape, seed=seed)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    cute_dsl_fmha_plpa_fp8_fwd(q, k, v, out, long=long)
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
# Largest relative L2 error of the whole output against FP64 attention, (short, long) kernel.
ERROR_BOUNDS = {
    "gaussian": (0.1, 0.1),
    "peaked": (0.11, 0.11),
    "outliers": (0.14, 0.14),
    "dynamic_range": (0.11, 0.3),
    "zero_rows": (0.09, 0.09),
    "offset": (0.1, 0.12),
}
# Query counts up to one row past the 32 rows of one output store box.
FEW_QUERIES = list(range(2, 34))
KERNELS = [False, True]


def _kernel_id(long: bool) -> str:
    return "long" if long else "short"


def _assert_close(kind: str, shape, long: bool) -> None:
    stats = compare(kind, shape, long)
    assert stats["finite"], stats
    assert stats["total"] <= ERROR_BOUNDS[kind][long], stats


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_kernel_matches_fp64_shapes(shape, long) -> None:
    _require_blackwell()
    _assert_close("gaussian", shape, long)


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
@pytest.mark.parametrize("queries", FEW_QUERIES)
def test_kernel_matches_fp64_few_queries(queries, long) -> None:
    _require_blackwell()
    _assert_close("gaussian", (1, queries, 64, 2, 1), long)


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
@pytest.mark.parametrize("queries", FEW_QUERIES)
def test_few_queries_repeat_bit_identical(queries, long) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, queries, 64, 2, 1, seed=5)
    outputs = []
    for _ in range(4):
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
        cute_dsl_fmha_plpa_fp8_fwd(q, k, v, out, long=long)
        torch.cuda.synchronize()
        outputs.append(out)
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
@pytest.mark.parametrize("kind", [kind for kind in ERROR_BOUNDS if kind != "gaussian"])
def test_kernel_matches_fp64_inputs(kind, long) -> None:
    _require_blackwell()
    _assert_close(kind, (2, 200, 330, 4, 2), long)


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
def test_batch_entries_are_independent(long) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 3, 257, 129, 6, 2, seed=11)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    cute_dsl_fmha_plpa_fp8_fwd(q, k, v, out, long=long)
    for b in range(q.shape[0]):
        single = torch.empty(q[b : b + 1].shape, dtype=torch.bfloat16, device=q.device)
        cute_dsl_fmha_plpa_fp8_fwd(q[b : b + 1], k[b : b + 1], v[b : b + 1], single, long=long)
        torch.cuda.synchronize()
        assert torch.equal(single[0], out[b])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch, min_work",
    [
        ("sm_103a", plpa_fp8.LONG_MIN_WORK_SM103),
        ("sm_100a", plpa_fp8.LONG_MIN_WORK),
        ("sm_107a", plpa_fp8.LONG_MIN_WORK),
    ],
)
def test_long_kernel_starts_at_the_work_of_the_architecture(monkeypatch, arch, min_work) -> None:
    """The work from which the long kernel runs follows the GPU architecture, which is read
    once per device."""
    queried = []

    def gpu_arch(device):
        queried.append(device)
        return arch

    monkeypatch.setattr(plpa_fp8, "_get_gpu_arch", gpu_arch)
    monkeypatch.setattr(plpa_fp8, "_LONG_MIN_WORK", {})
    device = torch.device("cuda", 0)
    assert plpa_fp8._long_min_work(device) == min_work
    assert plpa_fp8._long_min_work(device) == min_work
    assert queried == [device]


@pytest.mark.parametrize("long", KERNELS, ids=_kernel_id)
def test_unnamed_kernel_follows_the_work(long, monkeypatch) -> None:
    """A call that names no kernel runs the long one when the work of a batch entry (query
    heads x queries x keys) reaches the start of the long kernel on its GPU, and the short one
    below that."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", 3, 257, 129, 6, 2, seed=11)
    work = q.shape[2] * q.shape[1] * k.shape[1]
    monkeypatch.setattr(plpa_fp8, "_LONG_MIN_WORK", {q.device: work if long else work + 1})
    picked = []
    kernel = plpa_fp8._kernel

    def recording(long):
        picked.append(long)
        return kernel(long)

    monkeypatch.setattr(plpa_fp8, "_kernel", recording)
    outputs = []
    for named in (None, long):
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        cute_dsl_fmha_plpa_fp8_fwd(q, k, v, out, long=named)
        torch.cuda.synchronize()
        outputs.append(out)
    assert picked == [long, long]
    assert torch.equal(outputs[0], outputs[1])


def test_runs_inside_a_compiled_function() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 300, 200, 4, 2, seed=3)

    def attend(q, k, v):
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        cute_dsl_fmha_plpa_fp8_fwd(q, k, v, out, False)
        return out

    expected = attend(q, k, v)
    torch.cuda.synchronize()
    compiled = torch.compile(attend)(q, k, v)
    torch.cuda.synchronize()
    assert torch.equal(compiled, expected)


def test_rejects_operands_it_would_have_to_copy() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 64, 64, 4, 2, seed=3)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    with pytest.raises(ValueError, match="contiguous BF16"):
        cute_dsl_fmha_plpa_fp8_fwd(q[:, ::2], k, v, out[:, ::2], False)
    with pytest.raises(ValueError, match="contiguous BF16"):
        cute_dsl_fmha_plpa_fp8_fwd(q.float(), k, v, out, False)
    with pytest.raises(ValueError, match="K/V heads"):
        cute_dsl_fmha_plpa_fp8_fwd(
            q[:, :, :3].contiguous(), k, v, out[:, :, :3].contiguous(), False
        )
