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
"""Correctness tests for the fused throwaway Top-K used by the DSA prefill indexer.

GPU tests compare ``ThrowawayPrefillTopK.run_chunk`` with a PyTorch reference for token-scaled
FP8 and packed MXFP4 inputs. Exact Top-K implementations may pick different indices among tied
scores, so a selection is valid when it has the right size, lies inside the causal window, has no
duplicates and every selected score is at least the k-th largest reference score (scores are
rounded to the logits storage dtype first). The dispatch tests run on CPU with a fake runner.

``THROWAWAY_TOPK_TEST_LARGE=1`` adds the 64K/128K-key shapes, which need minutes of JIT time.
"""

import gc
import itertools
import os
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_module
from tensorrt_llm._torch.attention.backends.sparse.dsa import (
    throwaway_topk as throwaway_topk_module,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
    Indexer,
    IndexerPrefillChunkMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.throwaway_topk import (
    THROWAWAY_LOGITS_DTYPE_ENV,
    THROWAWAY_MAX_CHUNK_ENV,
    THROWAWAY_MIN_CONTEXT_ENV,
    ThrowawayPrefillTopK,
    get_throwaway_prefill_topk,
    throwaway_topk_logits_dtype,
    throwaway_topk_max_chunk,
    throwaway_topk_min_context,
    throwaway_topk_supported,
    validate_throwaway_topk_env,
)
from tensorrt_llm._utils import get_sm_version

HEAD_DIM = 128
# Score tensor budget (elements) of one reference block: rows_per_block * heads * keys.
REF_BLOCK_ELEMS = 1 << 27
MAX_REF_ROWS = 256
# Relative slack on the k-th largest score: ~1 ulp of the logits storage dtype.
SCORE_SLACK = {torch.float32: 1e-3, torch.bfloat16: 8e-3, torch.float16: 2e-3}
# E2M1 code 0b0010 is +1.0; two of them per byte.
FP4_ONE_BYTE = 0x22
UE8M0_ONE = 127
LARGE = os.environ.get("THROWAWAY_TOPK_TEST_LARGE", "0") == "1"

skip_not_sm100 = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason=f"throwaway Top-K supports SM 100/103 only, got SM {get_sm_version()}",
)

# name: (num_heads, top_k, compress_ratio) pairs that have a kernel policy
CONFIGS = {
    "ds_v32": (64, 2048, 1),
    "glm_5_3": (32, 2048, 1),
    "glm_5_3_flash": (32, 512, 1),
    "dsv4_flash": (64, 512, 4),
    "dsv4_pro": (64, 1024, 4),
    # Qwen3.8-Flash-Next: FP8, fixed weights 128 ** -0.5 and unit key scales (kernel contract)
    "qwen": (4, 512, 4),
}
QWEN_MODEL_CONFIG = "Qwen3.8-Flash-Next"
FP8_DISTRIBUTIONS = ["all_equal", "all_zero", "few_high", "monotonic", "heavy_tail"]
FP4_DISTRIBUTIONS = ["all_equal", "heavy_tail"]

_RUNNERS = {}


def _runner(
    config,
    max_context_length,
    max_chunk=None,
    monkeypatch=None,
    logits_dtype=torch.float32,
    qkv="fp8",
):
    """Runners JIT-compile on first use, so reuse them across tests."""
    key = (config, max_context_length, max_chunk, logits_dtype, qkv)
    if key not in _RUNNERS:
        heads, top_k, ratio = CONFIGS[config]
        if max_chunk is not None:
            monkeypatch.setenv(THROWAWAY_MAX_CHUNK_ENV, str(max_chunk))
        _RUNNERS[key] = ThrowawayPrefillTopK(
            n_heads=heads,
            index_topk=top_k,
            compress_ratio=ratio,
            max_context_length=max_context_length,
            device=torch.device("cuda"),
            logits_dtype=logits_dtype,
            qkv_dtype=qkv,
            model_config=QWEN_MODEL_CONFIG if config == "qwen" else None,
        )
    return _RUNNERS[key]


@dataclass
class Inputs:
    q: torch.Tensor
    k: torch.Tensor
    k_scale: torch.Tensor
    weights: torch.Tensor
    q_scale: Optional[torch.Tensor]
    qkv: str

    def reference_operands(self, rows):
        """Dequantized (q rows, all keys, per-key scale or None) in FP32."""
        if self.qkv == "fp8":
            return self.q[rows].float(), self.k.float(), self.k_scale
        if not hasattr(self, "_k_decoded"):
            self._k_decoded = Indexer._decode_mxfp4(self.k, self.k_scale)
        return Indexer._decode_mxfp4(self.q[rows], self.q_scale[rows]), self._k_decoded, None


def _fp8(x):
    return x.to(torch.float8_e4m3fn)


def _make_inputs(config, num_q, kv_prefix, seed, qkv="fp8", dist="random"):
    heads, _, ratio = CONFIGS[config]
    num_k = (kv_prefix + num_q) // ratio
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    def rand(*shape):
        return torch.rand(*shape, device="cuda", generator=gen)

    weights = rand(num_q, heads)
    if qkv == "mxfp4":
        half = HEAD_DIM // 2

        def packed(*shape):
            return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)

        q = packed(num_q, heads, half)
        k = packed(num_k, half)
        # UE8M0 exponent bytes near 127 keep the dot products well inside FP32 range.
        q_scale_bytes = torch.randint(
            125, 130, (num_q, heads, 4), dtype=torch.uint8, device="cuda", generator=gen
        )
        k_scale = torch.randint(
            125, 130, (num_k, 4), dtype=torch.uint8, device="cuda", generator=gen
        )
        if dist == "all_equal":
            q.fill_(FP4_ONE_BYTE)
            k.fill_(FP4_ONE_BYTE)
            q_scale_bytes.fill_(UE8M0_ONE)
            k_scale.fill_(UE8M0_ONE)
            weights.fill_(1.0)
        elif dist == "heavy_tail":
            q_scale_bytes = torch.randint(
                110, 141, (num_q, heads, 4), dtype=torch.uint8, device="cuda", generator=gen
            )
            k_scale = torch.randint(
                110, 141, (num_k, 4), dtype=torch.uint8, device="cuda", generator=gen
            )
        elif dist != "random":
            raise ValueError(f"unsupported MXFP4 distribution {dist}")
        q_scale = q_scale_bytes.view(torch.int32).reshape(num_q, heads)
        return Inputs(q, k, k_scale, weights, q_scale, qkv)

    k_scale = rand(num_k) * 0.5 + 0.5
    if config == "qwen":
        if dist != "random":
            raise ValueError("the Qwen contract fixes the weights; only 'random' data is defined")
        weights.fill_(HEAD_DIM**-0.5)
        k_scale.fill_(1.0)
    if dist == "random":
        q, k = _fp8(randn(num_q, heads, HEAD_DIM)), _fp8(randn(num_k, HEAD_DIM))
    elif dist == "all_equal":  # every valid key has the same score
        q = _fp8(torch.ones(num_q, heads, HEAD_DIM, device="cuda"))
        k = _fp8(torch.ones(num_k, HEAD_DIM, device="cuda"))
        k_scale.fill_(1.0)
        weights.fill_(1.0)
    elif dist == "all_zero":  # negative dot products: ReLU zeroes every score
        q = _fp8(torch.ones(num_q, heads, HEAD_DIM, device="cuda"))
        k = _fp8(-torch.ones(num_k, HEAD_DIM, device="cuda"))
        k_scale.fill_(1.0)
    else:  # positive dot products with a controlled per-key magnitude
        q = _fp8(randn(num_q, heads, HEAD_DIM).abs())
        k = _fp8(randn(num_k, HEAD_DIM).abs())
        if dist == "few_high":  # a handful of keys far above everything else
            k_scale = torch.full((num_k,), 1e-3, device="cuda")
            high = torch.randperm(num_k, device="cuda", generator=gen)[:16]
            k_scale[high] = 1.0
        elif dist == "monotonic":  # scores grow with the key position
            k_scale = torch.linspace(0.1, 1.0, num_k, device="cuda")
        elif dist == "heavy_tail":  # log-normal key magnitudes
            k_scale = torch.exp((randn(num_k) * 2).clamp(-8, 8))
        else:
            raise ValueError(f"unknown distribution {dist}")
    return Inputs(q, k, k_scale, weights, None, qkv)


def _causal_ends(num_q, kv_prefix, ratio):
    return (kv_prefix + torch.arange(1, num_q + 1, device="cuda")) // ratio


def _reference_logits(inputs, ends, rows, starts=None):
    """logits[i, j] = sum_h w[i, h] * relu(q[i, h] . k[j] * scale[j]); -inf outside [start, end)."""
    q, k, scale = inputs.reference_operands(rows)
    dots = torch.einsum("qhd,kd->qhk", q, k)
    if scale is not None:
        dots = dots * scale[None, None, :]
    logits = (dots.relu() * inputs.weights[rows][:, :, None]).sum(1)
    cols = torch.arange(k.shape[0], device=k.device)[None, :]
    outside = cols >= ends[rows][:, None]
    if starts is not None:
        outside = outside | (cols < starts[rows][:, None])
    return logits.masked_fill(outside, float("-inf"))


def _sample_rows(counts, top_k):
    """Rows checked against the reference: all if few, else an even spread plus the rows around
    the top_k boundary (where the valid-key count crosses top_k)."""
    num_q = counts.shape[0]
    if num_q <= MAX_REF_ROWS:
        return torch.arange(num_q, device="cuda")
    spread = torch.linspace(0, num_q - 1, MAX_REF_ROWS - 16, device="cuda").long()
    near = (counts - top_k).abs() <= 2
    boundary = near.nonzero().flatten()[:16]
    return torch.unique(torch.cat((spread, boundary)))


def _assert_valid_topk(out, inputs, ends, top_k, context, logits_dtype=torch.float32, starts=None):
    """Counts, window, padding and duplicates on every row; the score check on sampled rows."""
    sel = out.long()
    valid = sel >= 0
    window = (ends - starts).clamp(min=0) if starts is not None else ends
    expected = window.clamp(max=top_k)
    assert torch.equal(valid.sum(1), expected), (
        f"{context}: selected counts {valid.sum(1).tolist()[:8]} != {expected.tolist()[:8]}"
    )
    assert bool(((sel == -1) | valid).all()), f"{context}: padding is not -1"
    in_window = sel < ends[:, None]
    if starts is not None:
        in_window = in_window & (sel >= starts[:, None])
    assert bool((in_window | ~valid).all()), f"{context}: index outside the window"
    ordered = sel.masked_fill(~valid, -1).sort(dim=1).values
    assert not bool(((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()), (
        f"{context}: duplicate indices"
    )

    rows_all = _sample_rows(window, top_k)
    num_keys = inputs.k.shape[0]
    heads = inputs.weights.shape[1]
    block = max(1, min(64, REF_BLOCK_ELEMS // (heads * num_keys)))
    for begin in range(0, rows_all.numel(), block):
        rows = rows_all[begin : begin + block]
        long_rows = window[rows] > top_k
        if not bool(long_rows.any()):
            continue  # all valid keys are selected; the checks above already prove it
        ref = _reference_logits(inputs, ends, rows, starts=starts)
        if logits_dtype != torch.float32:
            ref = ref.to(logits_dtype).float()
        kth = ref.topk(top_k, dim=1).values[:, -1]
        picked = ref.gather(1, sel[rows].clamp(min=0))
        slack = SCORE_SLACK[logits_dtype] * kth.abs().clamp(min=1.0)
        bad = valid[rows] & long_rows[:, None] & (picked < (kth - slack)[:, None])
        assert not bool(bad.any()), (
            f"{context}: selected a score below the k-th largest (rows {rows[:4].tolist()})"
        )


def _run(runner, inputs, kv_prefix, top_k, plan_cache=None):
    out = torch.full((inputs.q.shape[0], top_k), -2, dtype=torch.int32, device="cuda")
    runner.run_chunk(
        inputs.q,
        inputs.weights,
        inputs.k,
        inputs.k_scale,
        out,
        kv_prefix_len=kv_prefix,
        plan_cache={} if plan_cache is None else plan_cache,
        q_scale=inputs.q_scale,
    )
    return out


def _check(
    config,
    num_q,
    kv_prefix,
    *,
    seed=0,
    qkv="fp8",
    dist="random",
    logits_dtype=torch.float32,
    max_context_length=16384,
    runner=None,
    plan_cache=None,
):
    _, top_k, ratio = CONFIGS[config]
    runner = runner or _runner(config, max_context_length, logits_dtype=logits_dtype, qkv=qkv)
    inputs = _make_inputs(config, num_q, kv_prefix, seed, qkv, dist)
    out = _run(runner, inputs, kv_prefix, top_k, plan_cache)
    ends = _causal_ends(num_q, kv_prefix, ratio)
    context = f"{config} {qkv} {dist} q={num_q} prefix={kv_prefix} {logits_dtype}"
    _assert_valid_topk(out, inputs, ends, top_k, context, logits_dtype)


def _boundary_cases(config):
    """(num_q, prefix) whose rows' valid-key counts sit around top_k, incl. unaligned prefixes."""
    _, top_k, ratio = CONFIGS[config]
    base = top_k * ratio
    cases = [(8, base - 4 + shift) for shift in range(ratio if ratio > 1 else 1)]
    cases += [(3, base - 1), (3, base - 2), (6, base + ratio - 3)]
    return cases


# ---------------------------------------------------------------------------------------------
# GPU: negative controls -- the checker above must reject wrong selections
# ---------------------------------------------------------------------------------------------


def _reference_selection(inputs, ends, top_k):
    """An exact selection computed with torch.topk, -1 padded."""
    num_q = inputs.q.shape[0]
    out = torch.full((num_q, top_k), -1, dtype=torch.int32, device="cuda")
    for begin in range(0, num_q, 16):
        rows = torch.arange(begin, min(begin + 16, num_q), device="cuda")
        ref = _reference_logits(inputs, ends, rows)
        indices = ref.topk(top_k, dim=1).indices
        keep = ref.gather(1, indices) > float("-inf")
        out[rows] = torch.where(keep, indices, torch.full_like(indices, -1)).int()
    return out


@skip_not_sm100
@pytest.mark.parametrize(
    "qkv,corruption",
    [
        ("fp8", "worst_key"),
        ("fp8", "duplicate"),
        ("fp8", "outside_window"),
        ("fp8", "short_count"),
        ("fp8", "stale_padding"),
        ("mxfp4", "worst_key"),  # the only check that reads the dequantized MXFP4 reference
    ],
)
def test_checker_rejects_corrupted_selection(qkv, corruption):
    num_q, kv_prefix, top_k = 64, 4096, 2048
    inputs = _make_inputs("ds_v32", num_q, kv_prefix, seed=21, qkv=qkv)
    ends = _causal_ends(num_q, kv_prefix, 1)
    out = _reference_selection(inputs, ends, top_k)
    _assert_valid_topk(out, inputs, ends, top_k, "control")  # the untouched selection passes
    row = 5
    if corruption == "worst_key":
        ref = _reference_logits(inputs, ends, torch.tensor([row], device="cuda"))[0]
        worst = ref.masked_fill(ref == float("-inf"), float("inf")).argmin()
        assert not bool((out[row] == worst).any())
        out[row, 0] = worst
    elif corruption == "duplicate":
        out[row, 1] = out[row, 0]
    elif corruption == "outside_window":
        out[row, 0] = int(ends[row])
    elif corruption == "short_count":
        out[row, 0] = -1
    else:
        out[row, 0] = -2
    with pytest.raises(AssertionError):
        _assert_valid_topk(out, inputs, ends, top_k, corruption)


# ---------------------------------------------------------------------------------------------
# GPU: reference comparison
# ---------------------------------------------------------------------------------------------

SMALL_SHAPES = [
    (128, 0),  # first chunk: fewer valid keys than top_k for every row
    (256, 4096),  # crosses top_k inside the chunk
    (300, 5000),  # sizes that are not tile multiples
    (2048, 6144),  # many query rows
]


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
@pytest.mark.parametrize("num_q,kv_prefix", SMALL_SHAPES)
def test_matches_reference_ds_v32(qkv, num_q, kv_prefix):
    _check("ds_v32", num_q, kv_prefix, qkv=qkv, seed=1)


@skip_not_sm100
@pytest.mark.parametrize(
    "config,qkv",
    [
        ("glm_5_3", "fp8"),
        ("glm_5_3", "mxfp4"),
        ("dsv4_flash", "fp8"),
        ("dsv4_flash", "mxfp4"),
        ("dsv4_pro", "mxfp4"),
    ],
)
@pytest.mark.parametrize("num_q,kv_prefix", [(256, 4096), (1024, 4096)])
def test_matches_reference_other_configs(config, qkv, num_q, kv_prefix):
    _check(config, num_q, kv_prefix, qkv=qkv, seed=2)


@skip_not_sm100
def test_glm_short_context_uses_fp8_fulltile_filter(monkeypatch):
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill import (
        fp8_glmfull_fulltile_filter,
        safe_filter_compile,
    )

    compiled_kernels = []
    compile_kernel = safe_filter_compile.cute.compile

    def record_compile(kernel, *args, **kwargs):
        compiled_kernels.append(kernel)
        return compile_kernel(kernel, *args, **kwargs)

    safe_filter_compile.compile_filter.cache_clear()
    monkeypatch.setattr(safe_filter_compile.cute, "compile", record_compile)
    runner = ThrowawayPrefillTopK(
        n_heads=32,
        index_topk=2048,
        compress_ratio=1,
        max_context_length=24576,
        device=torch.device("cuda"),
        qkv_dtype="fp8",
    )
    _check("glm_5_3", 256, 4096, seed=23, runner=runner)
    assert any(
        isinstance(kernel, fp8_glmfull_fulltile_filter.FP8PrefillMQALogitsKernel)
        for kernel in compiled_kernels
    )


@skip_not_sm100
def test_mxfp4_uses_queue_recovery_kernel(monkeypatch):
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill import (
        fp4_queue_recovery,
        queue_recovery_compile,
    )

    compiled_kernels = []
    compile_kernel = queue_recovery_compile.cute.compile

    def record_compile(kernel, *args, **kwargs):
        compiled_kernels.append(kernel)
        return compile_kernel(kernel, *args, **kwargs)

    queue_recovery_compile._compile_gemm.cache_clear()
    monkeypatch.setattr(queue_recovery_compile.cute, "compile", record_compile)
    runner = ThrowawayPrefillTopK(
        n_heads=64,
        index_topk=2048,
        compress_ratio=1,
        max_context_length=16384,
        device=torch.device("cuda"),
        qkv_dtype="mxfp4",
    )
    _check("ds_v32", 256, 4096, qkv="mxfp4", seed=24, runner=runner)
    assert any(
        isinstance(kernel, fp4_queue_recovery.FP4PrefillMQALogitsKernel)
        for kernel in compiled_kernels
    )


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
@pytest.mark.parametrize("config", ["ds_v32", "glm_5_3", "dsv4_flash", "dsv4_pro"])
def test_top_k_boundary(config, qkv):
    """Valid-key counts equal to, just below and just above top_k, with unaligned prefixes."""
    for num_q, prefix in _boundary_cases(config):
        _check(config, num_q, prefix, qkv=qkv, seed=3, max_context_length=32768)


# The DSA indexer does not run the H4 kernels (see _VALIDATED_GEOMETRIES); these keep the
# vendored Qwen path (FP8, fixed-weight contract) from breaking unnoticed.
@skip_not_sm100
def test_matches_reference_qwen():
    """H4 / top_k 512 / ratio 4 with the fixed-weight Qwen contract (FP8)."""
    _check("qwen", 300, 5000, seed=14)


@skip_not_sm100
def test_qwen_top_k_boundary():
    for num_q, prefix in _boundary_cases("qwen"):
        _check("qwen", num_q, prefix, seed=15, max_context_length=32768)


@skip_not_sm100
def test_qwen_packed_filter_direct_matches_reference():
    """The direct H4 Qwen API selects valid indices across the K512 boundary."""
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import ThrowawayTopK

    num_q, kv_prefix, top_k = 8, 2040, 512
    inputs = _make_inputs("qwen", num_q, kv_prefix, seed=16)
    starts = torch.zeros((num_q,), dtype=torch.int32, device="cuda")
    ends = _causal_ends(num_q, kv_prefix, CONFIGS["qwen"][2]).int()
    op = ThrowawayTopK(
        inputs.q,
        inputs.k,
        inputs.weights,
        starts,
        ends,
        k_scale=inputs.k_scale,
        top_k=top_k,
        logits_dtype=torch.float32,
        model_config=QWEN_MODEL_CONFIG,
        math_mode="relu_fast",
        compression_ratio=CONFIGS["qwen"][2],
    )

    out = op.run()
    torch.cuda.synchronize()

    _assert_valid_topk(
        out,
        inputs,
        ends,
        top_k,
        "direct Qwen H4 FP8 packed filter",
        starts=starts,
    )


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
@pytest.mark.parametrize("num_q,kv_prefix", [(1, 0), (1, 5000), (3, 100), (7, 9000)])
def test_tiny_query_counts(qkv, num_q, kv_prefix):
    _check("ds_v32", num_q, kv_prefix, qkv=qkv, seed=4)


@skip_not_sm100
@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "config,qkv",
    [
        ("ds_v32", "fp8"),
        ("ds_v32", "mxfp4"),
        ("glm_5_3", "fp8"),
        ("glm_5_3", "mxfp4"),
        ("dsv4_flash", "mxfp4"),
        ("dsv4_pro", "mxfp4"),
    ],
)
def test_low_precision_logits(config, logits_dtype, qkv):
    """Selecting over BF16 / FP16 stored scores must still be an exact top-k of those scores."""
    runner = _runner(config, 16384, logits_dtype=logits_dtype, qkv=qkv)
    assert runner.logits_dtype == logits_dtype
    _check(config, 256, 4096, qkv=qkv, seed=5, logits_dtype=logits_dtype, runner=runner)


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
def test_bf16_weights_are_accepted(qkv):
    runner = _runner("ds_v32", 16384, qkv=qkv)
    num_q, kv_prefix = 128, 2048
    inputs = _make_inputs("ds_v32", num_q, kv_prefix, 7, qkv)
    inputs.weights = inputs.weights.bfloat16()
    out = _run(runner, inputs, kv_prefix, 2048)
    inputs.weights = inputs.weights.float()
    _assert_valid_topk(out, inputs, _causal_ends(num_q, kv_prefix, 1), 2048, f"bf16 weights {qkv}")


# ---------------------------------------------------------------------------------------------
# GPU: score distributions that stress the selection paths
# ---------------------------------------------------------------------------------------------


@skip_not_sm100
@pytest.mark.parametrize("dist", FP8_DISTRIBUTIONS)
@pytest.mark.parametrize("config,num_q,kv_prefix", [("ds_v32", 256, 12288), ("glm_5_3", 128, 6000)])
def test_distributions_fp8(config, dist, num_q, kv_prefix):
    _check(config, num_q, kv_prefix, qkv="fp8", dist=dist, seed=8)


@skip_not_sm100
@pytest.mark.parametrize("dist", FP4_DISTRIBUTIONS)
@pytest.mark.parametrize(
    "config,num_q,kv_prefix", [("ds_v32", 256, 12288), ("dsv4_flash", 256, 8192)]
)
def test_distributions_mxfp4(config, dist, num_q, kv_prefix):
    _check(config, num_q, kv_prefix, qkv="mxfp4", dist=dist, seed=9)


# ---------------------------------------------------------------------------------------------
# GPU: tiling, plan reuse and chunk interleaving
# ---------------------------------------------------------------------------------------------


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
def test_query_tiling_matches_reference(monkeypatch, qkv):
    """A chunk larger than max_chunk_size is processed in tiles with shifted K prefixes."""
    runner = _runner("ds_v32", 16384, max_chunk=256, monkeypatch=monkeypatch, qkv=qkv)
    _check("ds_v32", 700, 3000, qkv=qkv, seed=3, runner=runner)


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
def test_plan_is_issued_once_per_chunk_and_reissued_when_the_chunk_changes(monkeypatch, qkv):
    """Layers of one chunk share a plan; a different chunk (or returning to one) needs a new
    plan, and every layer's result stays correct either way."""
    runner = _runner("ds_v32", 16384, qkv=qkv)
    planned = []
    real_plan = runner._wrapper.plan
    real_plan_fast = runner._wrapper.plan_single_fast

    def spy(*args, **kwargs):
        planned.append(kwargs.get("num_query_rows"))
        return real_plan(*args, **kwargs)

    def spy_fast(num_q, kv_len):
        planned.append(num_q)
        return real_plan_fast(num_q, kv_len)

    monkeypatch.setattr(runner._wrapper, "plan", spy)
    monkeypatch.setattr(runner._wrapper, "plan_single_fast", spy_fast)
    runner._planned_key = None
    chunks = {"a": (256, 4096), "b": (192, 6000)}
    caches = {"a": {}, "b": {}}
    for step, which in enumerate(["a", "a", "a", "b", "b", "a"]):
        num_q, kv_prefix = chunks[which]
        _check(
            "ds_v32",
            num_q,
            kv_prefix,
            qkv=qkv,
            seed=200 + step,
            runner=runner,
            plan_cache=caches[which],
        )
    assert planned == [256, 192, 256], planned


@skip_not_sm100
@pytest.mark.parametrize("qkv", ["fp8", "mxfp4"])
def test_wrapper_rejects_inputs_that_alias_its_staging_buffers(qkv):
    """The staging copies must refuse a source overlapping a staging buffer, except the
    buffer itself (no copy needed). Guards the cached owner-range alias check."""
    runner = _runner("ds_v32", 16384, qkv=qkv)
    num_q, kv_prefix = 64, 4096
    _check("ds_v32", num_q, kv_prefix, qkv=qkv, seed=30, runner=runner)  # plans num_q rows
    state = runner._wrapper._capacity_plan._state
    inputs = _make_inputs("ds_v32", num_q, kv_prefix, 30, qkv)
    q_scale = None if qkv == "fp8" else inputs.q_scale.contiguous()

    def run(q):
        runner._wrapper.run(
            q,
            inputs.weights,
            runner._k_stage,
            k_scale=runner._k_scale_stage,
            q_scale=q_scale,
        )

    run(state.q[:num_q])  # the staging buffer itself: allowed
    with pytest.raises(ValueError, match="cross-alias"):
        run(state.q[1 : num_q + 1])  # overlaps the staging buffer at an offset


@skip_not_sm100
@pytest.mark.parametrize("qkv,num_keys", [("fp8", 10112), ("mxfp4", 10240)])
def test_key_storage_is_padded_to_whole_tiles(qkv, num_keys):
    """A max length that is not a tile multiple rounds the K storage up (FP8 128, MXFP4 256)."""
    runner = ThrowawayPrefillTopK(
        n_heads=64,
        index_topk=2048,
        compress_ratio=1,
        max_context_length=10000,
        device=torch.device("cuda"),
        qkv_dtype=qkv,
    )
    assert runner.num_keys == num_keys
    assert runner.can_run(10000) and not runner.can_run(num_keys + 1)
    _check("ds_v32", 256, 8700, qkv=qkv, seed=11, runner=runner)
    if qkv == "mxfp4":
        hint_runner = ThrowawayPrefillTopK(
            n_heads=64,
            index_topk=512,
            compress_ratio=1,
            max_context_length=1024,
            device=torch.device("cuda"),
            qkv_dtype="mxfp4",
            num_keys=1025,
        )
        assert hint_runner.num_keys == 1280
        assert hint_runner.can_run(1025) and not hint_runner.can_run(1281)
        # Verify a chunk exceeding the original max_context_length runs and scores accurately.
        gen = torch.Generator(device="cuda").manual_seed(12)
        q_h = torch.randint(
            0, 256, (16, 64, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        qs_h = (
            torch.randint(125, 130, (16, 64, 4), dtype=torch.uint8, device="cuda", generator=gen)
            .view(torch.int32)
            .reshape(16, 64)
        )
        w_h = torch.rand((16, 64), dtype=torch.float32, device="cuda", generator=gen)
        k_h = torch.randint(
            0, 256, (1025, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        ks_h = torch.randint(125, 130, (1025, 4), dtype=torch.uint8, device="cuda", generator=gen)
        out_h = torch.full((16, 512), -2, dtype=torch.int32, device="cuda")
        assert hint_runner.run_chunk(
            q_h, w_h, k_h, ks_h, out_h, kv_prefix_len=1009, plan_cache={}, q_scale=qs_h
        )
        torch.cuda.synchronize()
        _assert_valid_topk(
            out_h,
            Inputs(q_h, k_h, ks_h, w_h, qs_h, "mxfp4"),
            _causal_ends(16, 1009, 1),
            512,
            "num_keys hint expanded chunk",
        )
        with pytest.raises(ValueError, match="num_keys"):
            ThrowawayPrefillTopK(
                n_heads=64,
                index_topk=512,
                compress_ratio=1,
                max_context_length=1024,
                device=torch.device("cuda"),
                qkv_dtype="mxfp4",
                num_keys=(1 << 20) + 1,
            )


# ---------------------------------------------------------------------------------------------
# GPU: Q = 4096 / 8192 with large K (reference rows are sampled)
# ---------------------------------------------------------------------------------------------

LARGE_SHAPES = [(8192, 0), (4096, 28672)]
if LARGE:
    LARGE_SHAPES += [(8192, 57344), (8192, 122880)]


@skip_not_sm100
@pytest.mark.parametrize("num_q,kv_prefix", LARGE_SHAPES)
@pytest.mark.parametrize(
    "config,qkv", [("ds_v32", "fp8"), ("glm_5_3", "fp8"), ("dsv4_flash", "mxfp4")]
)
def test_large_shapes(config, qkv, num_q, kv_prefix):
    _check(config, num_q, kv_prefix, qkv=qkv, seed=12, max_context_length=131072)


# Kernel variants are chosen from the runner capacity (max length // compress ratio), so each
# model is also checked at its own maximum length, with the query rows at the end of the window.
PRODUCTION_LENGTHS = [
    ("ds_v32", "fp8", 163840),
    ("ds_v32", "mxfp4", 163840),
    ("glm_5_3", "fp8", 202752),
    ("glm_5_3", "mxfp4", 202752),
    ("dsv4_flash", "mxfp4", 1048576),
    ("dsv4_pro", "mxfp4", 1048576),
]


@skip_not_sm100
@pytest.mark.parametrize("num_q", [1024, 8192] if LARGE else [1024])
@pytest.mark.parametrize("config,qkv,max_context_length", PRODUCTION_LENGTHS)
def test_production_max_lengths(config, qkv, max_context_length, num_q):
    _check(
        config,
        num_q,
        max_context_length - num_q,
        qkv=qkv,
        seed=18,
        max_context_length=max_context_length,
    )


@skip_not_sm100
def test_large_shape_bf16_logits():
    _check(
        "ds_v32",
        8192,
        24576,
        seed=13,
        logits_dtype=torch.bfloat16,
        max_context_length=131072,
    )


@skip_not_sm100
def test_workspace_oom_disables_the_runner(monkeypatch):
    """Running out of memory while building the kernel workspace falls back instead of failing."""
    runner = ThrowawayPrefillTopK(
        n_heads=64,
        index_topk=2048,
        compress_ratio=1,
        max_context_length=16384,
        device=torch.device("cuda"),
    )
    calls = []

    def prepare_pool(*args, **kwargs):
        calls.append(args)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(runner._wrapper, "prepare_pool", prepare_pool)
    inputs = _make_inputs("ds_v32", 64, 4096, seed=19)
    out = torch.full((64, 2048), -2, dtype=torch.int32, device="cuda")
    for _ in range(2):
        handled = runner.run_chunk(
            inputs.q,
            inputs.weights,
            inputs.k,
            inputs.k_scale,
            out,
            kv_prefix_len=4096,
            plan_cache={},
        )
        assert handled is False
    assert len(calls) == 1  # disabled after the first failure
    assert bool((out == -2).all())  # nothing written
    assert runner._k_stage is None  # buffers released


@skip_not_sm100
@pytest.mark.parametrize("config,qkv", [("ds_v32", "fp8"), ("dsv4_flash", "mxfp4")])
def test_warmup_builds_the_kernels_before_the_first_chunk(monkeypatch, config, qkv):
    """warmup() compiles the kernels and allocates the workspace, so the first real chunk does
    neither, and its selection is still exact."""
    heads, top_k, ratio = CONFIGS[config]
    runner = ThrowawayPrefillTopK(
        n_heads=heads,
        index_topk=top_k,
        compress_ratio=ratio,
        max_context_length=65536,
        device=torch.device("cuda"),
        qkv_dtype=qkv,
    )
    assert runner.warmup()
    assert runner.warmup()  # already warm: no second build

    def prepare_pool(*args, **kwargs):
        pytest.fail("the first chunk after warmup must not build the kernels")

    monkeypatch.setattr(runner._wrapper, "prepare_pool", prepare_pool)
    _check(config, 256, 12288, qkv=qkv, seed=41, runner=runner)


@skip_not_sm100
def test_h32_mxfp4_short_recovery_matches_reference():
    """GLM-5.3-Flash short-context recovery selects valid exact Top-K indices."""
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import ThrowawayTopK

    num_q, kv_prefix, top_k = 8, 4088, 512
    inputs = _make_inputs("glm_5_3_flash", num_q, kv_prefix, seed=50, qkv="mxfp4")
    starts = torch.zeros((num_q,), dtype=torch.int32, device="cuda")
    ends = _causal_ends(num_q, kv_prefix, 1).int()
    op = ThrowawayTopK(
        inputs.q,
        inputs.k,
        inputs.weights,
        starts,
        ends,
        k_scale=inputs.k_scale,
        q_scale=inputs.q_scale,
        top_k=top_k,
        logits_dtype=torch.float32,
        model_config="GLM-5.3-Flash",
        math_mode="relu_fast",
    )

    out = op.run()
    torch.cuda.synchronize()

    _assert_valid_topk(
        out,
        inputs,
        ends,
        top_k,
        "GLM-5.3-Flash H32 MXFP4 short recovery",
        starts=starts,
    )


@skip_not_sm100
@pytest.mark.timeout(120)
def test_h32_varying_starts_and_mixed_start_pair():
    """H32 MXFP4 varying starts (including all-nonzero starts crossing 32K, trailing-row ends
    below block max end, and >8*num_sms rows for persistent next-block loops) avoid K1 mbarrier
    deadlock and select exact global indices within each row's [start, end) interval."""
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import ThrowawayTopK

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    num_blocks = max(160, num_sms + 16)
    num_q, num_k, heads, top_k = num_blocks * 8, 65536, 32, 512
    gen = torch.Generator(device="cuda").manual_seed(51)
    q = torch.randint(
        0, 256, (num_q, heads, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    k = torch.randint(
        0, 256, (num_k, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    q_scale = (
        torch.randint(125, 130, (num_q, heads, 4), dtype=torch.uint8, device="cuda", generator=gen)
        .view(torch.int32)
        .reshape(num_q, heads)
    )
    k_scale = torch.randint(125, 130, (num_k, 4), dtype=torch.uint8, device="cuda", generator=gen)
    weights = torch.rand((num_q, heads), dtype=torch.float32, device="cuda", generator=gen)

    # Alternate block patterns so persistent K1 CTAs traverse multiple distinct Q-blocks:
    # - Pattern A: all starts > 0 straddling the 32K threshold (hi - lo < ends[last])
    # - Pattern B: padded trailing rows below the block's largest end (ends[last] < max(ends))
    # - Pattern C: mixed start-0 / nonzero-start within the same 2-row pair
    pat_s = [
        [20000, 36000, 24000, 38000, 35000, 22000, 30000, 40000],
        [16000, 16000, 16000, 16000, 28000, 28000, 28000, 28000],
        [0, 36000, 12000, 36000, 35000, 0, 20000, 40000],
    ]
    pat_e = [
        [65000] * 8,
        [60000, 60000, 60000, 60000, 28000, 28000, 28000, 28000],
        [65000] * 8,
    ]
    starts_list: list[int] = []
    ends_list: list[int] = []
    for b in range(num_blocks):
        starts_list.extend(pat_s[b % 3])
        ends_list.extend(pat_e[b % 3])
    starts = torch.tensor(starts_list, dtype=torch.int32, device="cuda")
    ends = torch.tensor(ends_list, dtype=torch.int32, device="cuda")
    op = ThrowawayTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        logits_dtype=torch.float32,
        math_mode="relu_fast",
    )
    out = op.run()
    torch.cuda.synchronize()
    _assert_valid_topk(
        out,
        Inputs(q, k, k_scale, weights, q_scale, "mxfp4"),
        ends,
        top_k,
        "h32 varying starts & persistent multi-block",
        starts=starts,
    )


@skip_not_sm100
def test_run_dynamic_boundary_shapes():
    """run_dynamic handles m_act=0, n_act=0, unaligned M (1/3/7), n_act<256, and sub-grid sizes."""
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import ThrowawayTopK

    alloc_m, alloc_n, heads, top_k = 64, 65536, 32, 512
    gen = torch.Generator(device="cuda").manual_seed(52)
    q = torch.randint(
        0, 256, (alloc_m, heads, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    k = torch.randint(
        0, 256, (alloc_n, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    q_scale = (
        torch.randint(
            125, 130, (alloc_m, heads, 4), dtype=torch.uint8, device="cuda", generator=gen
        )
        .view(torch.int32)
        .reshape(alloc_m, heads)
    )
    k_scale = torch.randint(125, 130, (alloc_n, 4), dtype=torch.uint8, device="cuda", generator=gen)
    weights = torch.rand((alloc_m, heads), dtype=torch.float32, device="cuda", generator=gen)
    starts = torch.zeros((alloc_m,), dtype=torch.int32, device="cuda")
    ends = torch.full((alloc_m,), 4096, dtype=torch.int32, device="cuda")

    op = ThrowawayTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        logits_dtype=torch.float32,
        math_mode="relu_fast",
    )
    # Zero-extent and sub-tile boundary calls must respect the bounds contract and outputs.
    assert op.run_dynamic(0, 4096) is op.output

    starts.fill_(0)
    ends.fill_(0)
    op.output.fill_(-2)
    out_zero_n = op.run_dynamic(3, 0)[:3].clone()
    torch.cuda.synchronize()
    _assert_valid_topk(
        out_zero_n,
        Inputs(q[:3], k[:256], k_scale[:256], weights[:3], q_scale[:3], "mxfp4"),
        ends[:3],
        top_k,
        "run_dynamic m_act=3 n_act=0",
    )

    starts.fill_(100)
    starts[:1] = 0
    ends.fill_(100)
    out_small_n = op.run_dynamic(1, 128)[:1].clone()
    torch.cuda.synchronize()
    _assert_valid_topk(
        out_small_n,
        Inputs(q[:1], k[:128], k_scale[:128], weights[:1], q_scale[:1], "mxfp4"),
        ends[:1],
        top_k,
        "run_dynamic m_act=1 n_act=128",
    )

    for m_act in (1, 3, 7, 16):
        last_end = 2048 + m_act - 1
        starts.fill_(last_end)
        starts[:m_act] = 0
        ends.fill_(last_end)
        ends[:m_act] = torch.arange(2048, 2048 + m_act, dtype=torch.int32, device="cuda")
        out = op.run_dynamic(m_act, 4096)[:m_act].clone()
        torch.cuda.synchronize()
        _assert_valid_topk(
            out,
            Inputs(q[:m_act], k[:4096], k_scale[:4096], weights[:m_act], q_scale[:m_act], "mxfp4"),
            ends[:m_act],
            top_k,
            f"run_dynamic m_act={m_act}",
        )


@skip_not_sm100
def test_run_batch_mxfp4_and_alias_guard(monkeypatch):
    """Batched MXFP4 H32 (cr=2) handles mixed short/long unaligned requests in both packed
    and pre-aligned K modes, and run_chunk guards overlapping non-zero-offset K slices."""
    heads, top_k, cr = 32, 512, 2
    runner = ThrowawayPrefillTopK(
        n_heads=heads,
        index_topk=top_k,
        compress_ratio=cr,
        max_context_length=65536,
        device=torch.device("cuda"),
        qkv_dtype="mxfp4",
    )
    # 3 requests: short (vis <= top_k), medium unaligned (pr=5), long unaligned (pr=11)
    req_specs = [
        (200, 3, 256),  # qs=200, pr=3, pw=256 (vis <= 512 -> K3 short path)
        (2048, 5, 1200),  # qs=2048, pr=5, pw=1200 (vis > 512, unaligned pr=5)
        (8192, 11, 4200),  # qs=8192, pr=11, pw=4200 (vis > 512, unaligned pr=11)
    ]
    gen = torch.Generator(device="cuda").manual_seed(53)
    total_q = sum(pr for _, pr, _ in req_specs)
    q = torch.randint(
        0, 256, (total_q, heads, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    q_scale = (
        torch.randint(
            125, 130, (total_q, heads, 4), dtype=torch.uint8, device="cuda", generator=gen
        )
        .view(torch.int32)
        .reshape(total_q, heads)
    )
    weights = torch.rand((total_q, heads), dtype=torch.float32, device="cuda", generator=gen)

    # Non-prealigned packed K source
    pieces_packed = []
    k_parts, ks_parts = [], []
    k_off = 0
    for qs, pr, pw in req_specs:
        k_parts.append(
            torch.randint(
                0, 256, (pw, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
            )
        )
        ks_parts.append(
            torch.randint(125, 130, (pw, 4), dtype=torch.uint8, device="cuda", generator=gen)
        )
        pieces_packed.append((qs, pr, pw, k_off))
        k_off += pw
    k_cat = torch.cat(k_parts, dim=0)
    ks_cat = torch.cat(ks_parts, dim=0)

    out_packed = torch.full((total_q, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q,
        weights,
        k_cat,
        ks_cat.reshape(-1, 2, 2),
        out_packed,
        pieces_with_koff=pieces_packed,
        q_scale=q_scale,
    )

    # Pre-aligned K directly inside runner._k_stage
    pieces_prealigned = []
    stage_off = 0
    for (qs, pr, pw), kp, ksp in zip(req_specs, k_parts, ks_parts):
        runner._k_stage[stage_off : stage_off + pw].copy_(kp)
        runner._k_scale_stage[stage_off : stage_off + pw].copy_(ksp)
        pieces_prealigned.append((qs, pr, pw, stage_off))
        stage_off += ((pw + 255) // 256) * 256

    # Plant a stale invalid UE8M0 byte in the gap [1456, 1536) between piece 1 and piece 2:
    # multi-range prealigned validation must skip inter-piece gaps.
    runner._k_scale_stage[1500, 0] = 200
    out_pre = torch.full((total_q, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q,
        weights,
        runner._k_stage,
        runner._k_scale_stage,
        out_pre,
        pieces_with_koff=pieces_prealigned,
        q_scale=q_scale,
    )
    torch.cuda.synchronize()

    q_cursor = 0
    for idx, ((qs, pr, pw), kp, ksp) in enumerate(zip(req_specs, k_parts, ks_parts)):
        ends = ((qs + torch.arange(1, pr + 1, device="cuda")) // cr).clamp(max=pw)
        req_inputs = Inputs(
            q[q_cursor : q_cursor + pr],
            kp,
            ksp,
            weights[q_cursor : q_cursor + pr],
            q_scale[q_cursor : q_cursor + pr],
            "mxfp4",
        )
        _assert_valid_topk(
            out_packed[q_cursor : q_cursor + pr],
            req_inputs,
            ends,
            top_k,
            f"run_batch packed req={idx}",
        )
        _assert_valid_topk(
            out_pre[q_cursor : q_cursor + pr],
            req_inputs,
            ends,
            top_k,
            f"run_batch prealigned req={idx}",
        )
        q_cursor += pr

    # Multi-range prealigned path must still reject an invalid scale beyond the first 1024-key tile.
    bad_live_key = 1536 + 2049
    saved_scale_byte = int(runner._k_scale_stage[bad_live_key, 0].item())
    runner._k_scale_stage[bad_live_key, 0] = 200
    out_pre_bad = torch.full((total_q, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q,
        weights,
        runner._k_stage,
        runner._k_scale_stage,
        out_pre_bad,
        pieces_with_koff=pieces_prealigned,
        q_scale=q_scale,
    )
    torch.cuda.synchronize()
    assert bool((out_pre_bad == -1).all())
    assert int(runner._wrapper.repair_error.item()) & 16 != 0
    runner._k_scale_stage[bad_live_key, 0] = saved_scale_byte

    # Overlapping non-zero-offset slice of _k_stage must not raise self-copy RuntimeError.
    alias_k = runner._k_stage[256 : 256 + 1200]
    alias_ks = runner._k_scale_stage[256 : 256 + 1200]
    out_alias = torch.full((5, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_chunk(
        q[3:8],
        weights[3:8],
        alias_k,
        alias_ks,
        out_alias,
        kv_prefix_len=2048,
        plan_cache={},
        q_scale=q_scale[3:8],
    )
    torch.cuda.synchronize()
    ends_alias = ((2048 + torch.arange(1, 6, device="cuda")) // cr).clamp(max=1200)
    _assert_valid_topk(
        out_alias,
        Inputs(q[3:8], k_parts[1], ks_parts[1], weights[3:8], q_scale[3:8], "mxfp4"),
        ends_alias,
        top_k,
        "run_chunk overlapping self-copy",
    )

    # Single 8-row-aligned request at k_off=0 exercises direct_out=True and fail-closed clamp.
    q_dir = torch.randint(
        0, 256, (16, heads, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    qs_dir = (
        torch.randint(125, 130, (16, heads, 4), dtype=torch.uint8, device="cuda", generator=gen)
        .view(torch.int32)
        .reshape(16, heads)
    )
    w_dir = torch.rand((16, heads), dtype=torch.float32, device="cuda", generator=gen)
    k_dir = k_parts[2]
    ks_dir = ks_parts[2].clone()
    out_dir = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_dir,
        w_dir,
        k_dir,
        ks_dir,
        out_dir,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        q_scale=qs_dir,
    )
    torch.cuda.synchronize()
    ends_dir = ((8192 + torch.arange(1, 17, device="cuda")) // cr).clamp(max=4200)
    _assert_valid_topk(
        out_dir,
        Inputs(q_dir, k_dir, ks_dir, w_dir, qs_dir, "mxfp4"),
        ends_dir,
        top_k,
        "run_batch direct_out",
    )

    # UE8M0 scale byte > 159 triggers fail-closed clamp (all -1 + repair_error bit 16).
    ks_bad = ks_dir.clone()
    ks_bad[0, 0] = 200
    out_bad = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_dir,
        w_dir,
        k_dir,
        ks_bad,
        out_bad,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        q_scale=qs_dir,
    )
    torch.cuda.synchronize()
    assert bool((out_bad == -1).all())
    assert int(runner._wrapper.repair_error.item()) & 16 != 0

    # Verify plan_cache reuse, q_scale/weight fail-closed, and wrapper-buffer alias rejection.
    batch_cache: dict = {}
    out_cached = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_dir,
        w_dir,
        k_dir,
        ks_dir,
        out_cached,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        plan_cache=batch_cache,
        q_scale=qs_dir,
    )
    assert len(batch_cache) == 1
    out_cached.fill_(-2)
    assert runner.run_batch(
        q_dir,
        w_dir,
        k_dir,
        ks_dir,
        out_cached,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        plan_cache=batch_cache,
        q_scale=qs_dir,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_cached.sort(dim=1).values, out_dir.sort(dim=1).values)

    qs_bad = qs_dir.clone()
    qs_bad.view(torch.uint8).reshape(16, heads, 4)[0, 0, 0] = 200
    out_qbad = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_dir,
        w_dir,
        k_dir,
        ks_dir,
        out_qbad,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        q_scale=qs_bad,
    )
    torch.cuda.synchronize()
    assert bool((out_qbad == -1).all())
    assert int(runner._wrapper.repair_error.item()) & 16 != 0

    w_nan = w_dir.clone()
    w_nan[0, 0] = float("nan")
    out_wbad = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_dir,
        w_nan,
        k_dir,
        ks_dir,
        out_wbad,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        q_scale=qs_dir,
    )
    torch.cuda.synchronize()
    assert bool((out_wbad == -1).all())
    assert int(runner._wrapper.repair_error.item()) & 16 != 0

    with pytest.raises(ValueError, match="must not overlap"):
        runner.run_batch(
            q_dir,
            w_dir,
            k_dir,
            ks_dir,
            runner._wrapper._capacity_plan._selected[:16],
            pieces_with_koff=[(8192, 16, 4200, 0)],
            q_scale=qs_dir,
        )
    # Inputs aliasing wrapper packing destinations (e.g. input_buffers()["weights"]) are rejected.
    with pytest.raises(ValueError, match="must not overlap"):
        runner.run_batch(
            q_dir[:8],
            runner._wrapper.input_buffers()["weights"][:8],
            k_dir,
            ks_dir,
            out_dir[:8],
            pieces_with_koff=[(8192, 4, 4200, 0), (8192, 4, 4200, 0)],
            q_scale=qs_dir[:8],
        )

    # Contiguous offset-1 uint8 Q and K views are aligned before int32 reinterpretation.
    q_u_buf = torch.empty(q_dir.numel() + 1, dtype=torch.uint8, device="cuda")
    q_unaligned = q_u_buf[1:].view_as(q_dir)
    q_unaligned.copy_(q_dir)
    k_u_buf = torch.empty(k_dir.numel() + 1, dtype=torch.uint8, device="cuda")
    k_unaligned = k_u_buf[1:].view_as(k_dir)
    k_unaligned.copy_(k_dir)
    assert (q_unaligned.data_ptr() & 3) == 1 and (k_unaligned.data_ptr() & 3) == 1
    out_unaligned = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert runner.run_batch(
        q_unaligned,
        w_dir,
        k_unaligned,
        ks_dir,
        out_unaligned,
        pieces_with_koff=[(8192, 16, 4200, 0)],
        q_scale=qs_dir,
    )
    torch.cuda.synchronize()
    _assert_valid_topk(
        out_unaligned,
        Inputs(q_dir, k_dir, ks_dir, w_dir, qs_dir, "mxfp4"),
        ends_dir,
        top_k,
        "run_batch unaligned offset-1 Q/K",
    )

    # plan() invalidates _planned_num_keys so run_fast() scores the full device-planned K range.
    k_h2 = torch.randint(
        0, 256, (8192, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    ks_h2 = torch.randint(125, 130, (8192, 4), dtype=torch.uint8, device="cuda", generator=gen)
    runner._k_stage[:8192].copy_(k_h2)
    runner._k_scale_stage[:8192].copy_(ks_h2)
    runner._wrapper.plan_single_fast(8, 2048)  # _planned_num_keys = 1024
    runner._wrapper.plan(
        torch.tensor([0, 8], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 16384], dtype=torch.int32, device="cuda"),
        num_query_rows=8,
    )
    out_h2 = runner._wrapper.run_fast(
        q_dir[:8],
        w_dir[:8],
        runner._k_stage,
        k_scale=runner._k_scale_stage,
        q_scale=qs_dir[:8],
    ).clone()
    torch.cuda.synchronize()
    ends_h2 = _causal_ends(8, 16384 - 8, cr)
    assert bool((out_h2 > 1024).any()), "plan() failed to clear stale _planned_num_keys"
    _assert_valid_topk(
        out_h2,
        Inputs(q_dir[:8], k_h2, ks_h2, w_dir[:8], qs_dir[:8], "mxfp4"),
        ends_h2,
        top_k,
        "plan() after plan_single_fast invalidates _planned_num_keys",
    )

    # Host-side bounds, element-width, and output-overlap validation reject unsafe inputs.
    with pytest.raises(ValueError, match="exceed k/k_scale"):
        runner.run_batch(
            q_dir,
            w_dir,
            k_dir,
            ks_dir,
            out_dir,
            pieces_with_koff=[(8192, 16, 4200, 100)],
            q_scale=qs_dir,
        )
    with pytest.raises(ValueError, match="one-byte"):
        runner.run_batch(
            q_dir,
            w_dir,
            k_dir.to(torch.int16),
            ks_dir,
            out_dir,
            pieces_with_koff=[(8192, 16, 4200, 0)],
            q_scale=qs_dir,
        )
    with pytest.raises(ValueError, match="must not overlap"):
        runner.run_batch(
            q_dir,
            w_dir,
            k_dir,
            ks_dir,
            q_dir.view(torch.int32).reshape(16, top_k),
            pieces_with_koff=[(8192, 16, 4200, 0)],
            q_scale=qs_dir,
        )

    # Fresh runner: first-use prealigned run_batch preserves staged keys, ignores stale
    # invalid scales in gaps, rejects live invalid scales, and normalizes non-contiguous weights.
    monkeypatch.setenv("TRTLLM_THROWAWAY_TOPK_MAX_CHUNK", "8")
    fresh = ThrowawayPrefillTopK(
        n_heads=heads,
        index_topk=top_k,
        compress_ratio=cr,
        max_context_length=16384,
        device=torch.device("cuda"),
        qkv_dtype="mxfp4",
    )
    assert fresh.max_chunk_size == 8
    fresh._k_stage.zero_()
    fresh._k_scale_stage.zero_()
    # Plant a stale invalid UE8M0 byte in the gap before k_off=512.
    fresh._k_scale_stage[300, 0] = 200
    k_live = k_parts[1]
    ks_live = ks_parts[1]
    fresh._k_stage[512 : 512 + 1200].copy_(k_live)
    fresh._k_scale_stage[512 : 512 + 1200].copy_(ks_live)
    # 9-row piece on max_chunk_size=8 crosses the subplan boundary (8 + 1) with sliced FP32 weights.
    w_wide = torch.rand((9, heads * 2), dtype=torch.float32, device="cuda", generator=gen)
    w_strided = w_wide[:, :heads]
    assert not w_strided.is_contiguous()
    q_split = q[:9]
    qs_split = q_scale[:9]
    out_split = torch.full((9, top_k), -2, dtype=torch.int32, device="cuda")
    assert fresh.run_batch(
        q_split,
        w_strided,
        fresh._k_stage,
        fresh._k_scale_stage,
        out_split,
        pieces_with_koff=[(2048, 9, 1200, 512)],
        q_scale=qs_split,
    )
    torch.cuda.synchronize()
    ends_split = ((2048 + torch.arange(1, 10, device="cuda")) // cr).clamp(max=1200)
    _assert_valid_topk(
        out_split,
        Inputs(q_split, k_live, ks_live, w_strided.contiguous(), qs_split, "mxfp4"),
        ends_split,
        top_k,
        "fresh prealigned + gap stale scale + subplan split + strided weights",
    )

    # An invalid scale inside the live prealigned range still triggers fail-closed clamp.
    fresh._k_scale_stage[512 + 5, 0] = 200
    out_split_bad = torch.full((9, top_k), -2, dtype=torch.int32, device="cuda")
    assert fresh.run_batch(
        q_split,
        w_strided,
        fresh._k_stage,
        fresh._k_scale_stage,
        out_split_bad,
        pieces_with_koff=[(2048, 9, 1200, 512)],
        q_scale=qs_split,
    )
    torch.cuda.synchronize()
    assert bool((out_split_bad == -1).all())
    assert int(fresh._wrapper.repair_error.item()) & 16 != 0

    # Two subplans where only the first has an invalid scale: bit 16 must survive the second.
    fresh._k_stage[2048 : 2048 + 1200].copy_(k_live)
    fresh._k_scale_stage[2048 : 2048 + 1200].copy_(ks_live)
    q_two = q[:16]
    qs_two = q_scale[:16]
    w_two = weights[:16]
    out_two = torch.full((16, top_k), -2, dtype=torch.int32, device="cuda")
    assert fresh.run_batch(
        q_two,
        w_two,
        fresh._k_stage,
        fresh._k_scale_stage,
        out_two,
        pieces_with_koff=[(2048, 8, 1200, 512), (2048, 8, 1200, 2048)],
        q_scale=qs_two,
        lpt_sort=False,
    )
    torch.cuda.synchronize()
    assert bool((out_two[:8] == -1).all())
    assert int(fresh._wrapper.repair_error.item()) & 16 != 0
    ends_valid_sub = ((2048 + torch.arange(1, 9, device="cuda")) // cr).clamp(max=1200)
    _assert_valid_topk(
        out_two[8:],
        Inputs(q_two[8:], k_live, ks_live, w_two[8:], qs_two[8:], "mxfp4"),
        ends_valid_sub,
        top_k,
        "second valid subplan preserves earlier repair_error bit 16",
    )

    # Validated H64 MXFP4 geometry (dsv4_flash: H=64, top_k=512, cr=4) supports run_batch.
    monkeypatch.setenv("TRTLLM_THROWAWAY_TOPK_MAX_CHUNK", "64")
    h64_runner = ThrowawayPrefillTopK(
        n_heads=64,
        index_topk=512,
        compress_ratio=4,
        max_context_length=32768,
        device=torch.device("cuda"),
        qkv_dtype="mxfp4",
    )
    q64 = torch.randint(
        0, 256, (10, 64, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    qs64 = (
        torch.randint(125, 130, (10, 64, 4), dtype=torch.uint8, device="cuda", generator=gen)
        .view(torch.int32)
        .reshape(10, 64)
    )
    w64 = torch.rand((10, 64), dtype=torch.float32, device="cuda", generator=gen)
    out64 = torch.full((10, 512), -2, dtype=torch.int32, device="cuda")
    assert h64_runner.run_batch(
        q64,
        w64,
        k_live,
        ks_live,
        out64,
        pieces_with_koff=[(4096, 4, 1200, 0), (4096, 6, 1200, 0)],
        q_scale=qs64,
    )
    torch.cuda.synchronize()
    ends64 = torch.cat(
        [
            ((4096 + torch.arange(1, 5, device="cuda")) // 4).clamp(max=1200),
            ((4096 + torch.arange(1, 7, device="cuda")) // 4).clamp(max=1200),
        ]
    )
    _assert_valid_topk(
        out64,
        Inputs(q64, k_live, ks_live, w64, qs64, "mxfp4"),
        ends64,
        512,
        "run_batch H64 dsv4_flash shared (k_off, pw)",
    )

    # Runner with max_chunk_size < 8 cleanly declines run_batch before warmup.
    monkeypatch.setenv("TRTLLM_THROWAWAY_TOPK_MAX_CHUNK", "4")
    tiny = ThrowawayPrefillTopK(
        n_heads=64,
        index_topk=top_k,
        compress_ratio=1,
        max_context_length=4096,
        device=torch.device("cuda"),
        qkv_dtype="mxfp4",
    )
    assert tiny.max_chunk_size == 4
    assert not tiny.run_batch(
        q[:1].repeat(1, 2, 1),
        weights[:1].repeat(1, 2),
        k_live,
        ks_live,
        torch.empty((1, top_k), dtype=torch.int32, device="cuda"),
        pieces_with_koff=[(2048, 1, 1200, 0)],
        q_scale=q_scale[:1].repeat(1, 2),
    )


@skip_not_sm100
def test_h32_mxfp4_large_k_prepared_sf():
    """H32 MXFP4 K512 covers the extended glm_prepare_sf range (>=256*top_k) and enforces 1M cap."""
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import ThrowawayTopK
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill.api import MAX_KEYS

    num_q, num_k, heads, top_k = 8, 262144, 32, 512
    gen = torch.Generator(device="cuda").manual_seed(54)
    q = torch.randint(
        0, 256, (num_q, heads, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    k = torch.randint(
        0, 256, (num_k, HEAD_DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    q_scale = (
        torch.randint(125, 130, (num_q, heads, 4), dtype=torch.uint8, device="cuda", generator=gen)
        .view(torch.int32)
        .reshape(num_q, heads)
    )
    k_scale = torch.randint(125, 130, (num_k, 4), dtype=torch.uint8, device="cuda", generator=gen)
    weights = torch.rand((num_q, heads), dtype=torch.float32, device="cuda", generator=gen)
    starts = torch.zeros((num_q,), dtype=torch.int32, device="cuda")
    ends = torch.arange(num_k - num_q + 1, num_k + 1, dtype=torch.int32, device="cuda")

    op = ThrowawayTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        logits_dtype=torch.float32,
        math_mode="relu_fast",
    )
    out = op.run()
    torch.cuda.synchronize()
    _assert_valid_topk(
        out,
        Inputs(q, k, k_scale, weights, q_scale, "mxfp4"),
        ends,
        top_k,
        "h32 mxfp4 256K keys prepared_sf",
    )
    with pytest.raises(ValueError, match=str(MAX_KEYS)):
        ThrowawayTopK(
            q,
            torch.empty((MAX_KEYS + 1, HEAD_DIM // 2), dtype=torch.uint8, device="cuda"),
            weights,
            starts,
            ends,
            k_scale=torch.empty((MAX_KEYS + 1, 4), dtype=torch.uint8, device="cuda"),
            q_scale=q_scale,
            top_k=top_k,
            logits_dtype=torch.float32,
            math_mode="relu_fast",
        )


# ---------------------------------------------------------------------------------------------
# Dispatch (CPU only): Indexer._run_throwaway_chunk with a fake runner.
# ---------------------------------------------------------------------------------------------


class _FakeRunner:
    num_keys = 16
    compress_ratio = 1

    def __init__(self, can_run=True, ran=True):
        self._can_run = can_run
        self._ran = ran
        self.calls = []

    def can_run(self, num_k_rows):
        return self._can_run

    def run_chunk(self, q, weights, k, k_scale, out, *, kv_prefix_len, plan_cache, q_scale=None):
        self.calls.append((q, weights, k, k_scale, out, kv_prefix_len, plan_cache, q_scale))
        return self._ran


def _fake_indexer(runner, enabled=True, failed=False, min_context=0):
    return SimpleNamespace(
        _use_throwaway_topk=enabled,
        _throwaway_topk_failed=failed,
        _throwaway_topk_min_context=min_context,
        _throwaway_topk=runner,
        n_heads=4,
        index_topk=8,
    )


def _chunk(kv_prefix_len, token_start=3):
    return IndexerPrefillChunkMetadata(
        cu_seqlen_ks=None,
        cu_seqlen_ke=None,
        token_start=token_start,
        token_end=token_start + 10,
        k_token_start=0,
        k_token_end=20,
        kv_prefix_len=kv_prefix_len,
    )


def _call(indexer, chunk, q_begin=0, q_end=10, q_scale=None, compress_ratios=(1,)):
    q = torch.arange(32 * 4 * 2, dtype=torch.float32).reshape(32, 4, 2)
    weights = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    k = torch.zeros(20, 2)
    k_scale = torch.ones(20)
    out = torch.zeros(32, 8, dtype=torch.int32)
    metadata = SimpleNamespace(compress_ratios=list(compress_ratios))
    handled = Indexer._run_throwaway_chunk(
        indexer, metadata, chunk, q, weights, k, k_scale, q_begin, q_end, out, q_scale=q_scale
    )
    return handled, q, weights, out


@pytest.mark.parametrize(
    "indexer_kwargs,kv_prefix_len",
    [
        ({"enabled": False}, 5),  # not opted in
        ({"failed": True}, 5),  # creation failed earlier
        ({}, None),  # multi-request chunk
    ],
)
def test_dispatch_falls_back(indexer_kwargs, kv_prefix_len):
    runner = _FakeRunner()
    handled, *_ = _call(_fake_indexer(runner, **indexer_kwargs), _chunk(kv_prefix_len))
    assert handled is False
    assert runner.calls == []


def test_dispatch_falls_back_when_the_runner_fails(monkeypatch):
    keys = []
    monkeypatch.setattr(indexer_module.logger, "info_once", lambda *msg, key: keys.append(key))
    runner = _FakeRunner(ran=False)
    handled, *_ = _call(_fake_indexer(runner), _chunk(5))
    assert handled is False
    assert len(runner.calls) == 1
    assert keys == []  # not reported as fused


def test_dispatch_falls_back_when_keys_do_not_fit():
    runner = _FakeRunner(can_run=False)
    handled, *_ = _call(_fake_indexer(runner), _chunk(5))
    assert handled is False
    assert runner.calls == []


@pytest.mark.parametrize(
    "kv_prefix_len,q_end,handled",
    [
        (93, 7, True),  # context of the last row == min_context
        (92, 7, False),  # one token short
        (0, 10, False),  # first chunk of a short request
    ],
)
def test_dispatch_routes_short_context_to_unfused_path(kv_prefix_len, q_end, handled):
    runner = _FakeRunner()
    result, *_ = _call(
        _fake_indexer(runner, min_context=100), _chunk(kv_prefix_len), q_begin=2, q_end=q_end
    )
    assert result is handled
    assert len(runner.calls) == int(handled)


class _WarmableRunner:
    def __init__(self, ready=True):
        self._ready = ready
        self.warmups = 0

    def warmup(self):
        self.warmups += 1
        return self._ready


@pytest.mark.parametrize(
    "enabled,failed,ready,expected,warmups",
    [
        (True, False, True, True, 1),
        (True, False, False, False, 1),  # the workspace did not fit
        (False, False, True, False, 0),  # not opted in
        (True, True, True, False, 0),  # creation failed earlier
    ],
)
def test_prewarm_builds_the_shared_runner_and_warms_it(
    monkeypatch, enabled, failed, ready, expected, warmups
):
    runner = _WarmableRunner(ready=ready)
    built = []

    def get_runner(**kwargs):
        built.append(kwargs)
        return runner

    monkeypatch.setattr(indexer_module, "get_throwaway_prefill_topk", get_runner)
    indexer = _fake_indexer(None, enabled=enabled, failed=failed)
    indexer.compress_ratio = 4
    indexer.use_fp4 = True
    indexer._build_throwaway_topk = Indexer._build_throwaway_topk.__get__(indexer)
    assert Indexer.prewarm_throwaway_topk(indexer, 1 << 20, torch.device("cuda", 0)) is expected
    assert runner.warmups == warmups
    if warmups:
        assert built[0]["compress_ratio"] == 4
        assert built[0]["max_context_length"] == 1 << 20
        assert built[0]["qkv_dtype"] == "mxfp4"
        assert built[0]["device"] == torch.device("cuda", 0)
        assert indexer._throwaway_topk is runner  # the forward reuses the warmed runner


def test_dispatch_rejects_a_runner_built_for_another_compress_ratio():
    runner = _FakeRunner()
    with pytest.raises(RuntimeError, match="compress_ratio"):
        _call(_fake_indexer(runner), _chunk(5), compress_ratios=(4,))
    assert runner.calls == []


def test_tuning_env_is_validated_up_front(monkeypatch):
    for name in (THROWAWAY_MAX_CHUNK_ENV, THROWAWAY_LOGITS_DTYPE_ENV, THROWAWAY_MIN_CONTEXT_ENV):
        monkeypatch.delenv(name, raising=False)
    validate_throwaway_topk_env()
    assert throwaway_topk_max_chunk() == 8192
    assert throwaway_topk_logits_dtype() == torch.float32
    monkeypatch.setenv(THROWAWAY_MAX_CHUNK_ENV, "4096")
    monkeypatch.setenv(THROWAWAY_LOGITS_DTYPE_ENV, "bf16")
    assert throwaway_topk_max_chunk() == 4096
    assert throwaway_topk_logits_dtype() == torch.bfloat16
    for name, bad in (
        (THROWAWAY_MAX_CHUNK_ENV, "0"),
        (THROWAWAY_MAX_CHUNK_ENV, "8K"),
        (THROWAWAY_LOGITS_DTYPE_ENV, "fp8"),
        (THROWAWAY_MIN_CONTEXT_ENV, "-1"),
    ):
        with monkeypatch.context() as m:
            m.setenv(name, bad)
            with pytest.raises(ValueError, match=name):
                validate_throwaway_topk_env()


def test_supported_heads_match_validated_geometries(monkeypatch):
    monkeypatch.setattr(throwaway_topk_module, "IS_CUTLASS_DSL_AVAILABLE", True)
    assert throwaway_topk_supported(64, HEAD_DIM)
    assert throwaway_topk_supported(32, HEAD_DIM)
    # The H4 kernels are validated only under the Qwen fixed-weight contract.
    assert not throwaway_topk_supported(4, HEAD_DIM)
    assert not throwaway_topk_supported(64, 64)


def test_min_context_env(monkeypatch):
    monkeypatch.delenv(THROWAWAY_MIN_CONTEXT_ENV, raising=False)
    assert throwaway_topk_min_context() == 65536
    monkeypatch.setenv(THROWAWAY_MIN_CONTEXT_ENV, "0")
    assert throwaway_topk_min_context() == 0
    for bad in ("-1", "64K"):
        monkeypatch.setenv(THROWAWAY_MIN_CONTEXT_ENV, bad)
        with pytest.raises(ValueError, match=THROWAWAY_MIN_CONTEXT_ENV):
            throwaway_topk_min_context()


_RUNNER_ARGS = dict(
    n_heads=64,
    index_topk=2048,
    compress_ratio=1,
    max_context_length=8192,
    device=torch.device("cuda", 0),
)


def _fresh_runner_cache(monkeypatch):
    monkeypatch.setattr(throwaway_topk_module, "_RUNNERS", weakref.WeakValueDictionary())
    monkeypatch.setattr(throwaway_topk_module, "_FAILED", set())


def test_runner_is_shared_per_configuration(monkeypatch):
    built = []

    class _Runner:
        def __init__(self, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(throwaway_topk_module, "ThrowawayPrefillTopK", _Runner)
    _fresh_runner_cache(monkeypatch)
    first = get_throwaway_prefill_topk(**_RUNNER_ARGS)
    assert get_throwaway_prefill_topk(**_RUNNER_ARGS) is first  # every layer gets one runner
    other = get_throwaway_prefill_topk(**{**_RUNNER_ARGS, "qkv_dtype": "mxfp4"})
    assert other is not first
    assert len(built) == 2


def test_runner_is_released_with_the_model(monkeypatch):
    """The cache does not keep a runner (and its GPU buffers) alive once no layer holds it."""
    built = []

    class _Runner:
        def __init__(self, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(throwaway_topk_module, "ThrowawayPrefillTopK", _Runner)
    _fresh_runner_cache(monkeypatch)
    runner = get_throwaway_prefill_topk(**_RUNNER_ARGS)
    released = weakref.ref(runner)
    del runner  # the model and its indexers are gone
    gc.collect()
    assert released() is None
    assert get_throwaway_prefill_topk(**_RUNNER_ARGS) is not None  # a new model builds anew
    assert len(built) == 2


@pytest.mark.parametrize(
    "geometry",
    [
        dict(n_heads=4, index_topk=512, compress_ratio=4),  # needs the Qwen weight contract
        dict(n_heads=32, index_topk=512, compress_ratio=4),  # GLM-5.3-Flash, not validated
        dict(n_heads=64, index_topk=2048, compress_ratio=4),
    ],
)
def test_runner_rejects_unvalidated_geometries(monkeypatch, geometry):
    built, warnings = [], []
    monkeypatch.setattr(
        throwaway_topk_module, "ThrowawayPrefillTopK", lambda **kwargs: built.append(kwargs)
    )
    _fresh_runner_cache(monkeypatch)
    monkeypatch.setattr(throwaway_topk_module.logger, "warning", warnings.append)
    args = {**_RUNNER_ARGS, **geometry}
    assert get_throwaway_prefill_topk(**args) is None
    assert get_throwaway_prefill_topk(**args) is None
    assert built == []
    assert len(warnings) == 1


def test_runner_build_failure_is_cached(monkeypatch):
    built, warnings = [], []

    class _Unsupported:
        def __init__(self, **kwargs):
            built.append(kwargs)
            raise ValueError("unsupported geometry")

    monkeypatch.setattr(throwaway_topk_module, "ThrowawayPrefillTopK", _Unsupported)
    _fresh_runner_cache(monkeypatch)
    monkeypatch.setattr(throwaway_topk_module.logger, "warning", warnings.append)
    assert get_throwaway_prefill_topk(**_RUNNER_ARGS) is None
    assert get_throwaway_prefill_topk(**_RUNNER_ARGS) is None
    assert len(built) == 1
    assert len(warnings) == 1


def _chunk_metadata(cached, new_tokens, compress_ratio):
    """Host-side fields of the attention metadata that prepare_one_prefill_chunk reads."""

    def indptr(values):
        return torch.tensor([0] + list(itertools.accumulate(values)), dtype=torch.int32)

    return SimpleNamespace(
        cu_seqlen_ks=torch.zeros(1, dtype=torch.int32),
        compress_ratios=[compress_ratio],
        host_ctx_cached_token_indptr=indptr(cached),
        host_ctx_kv_indptr=indptr([c + n for c, n in zip(cached, new_tokens)]),
    )


def test_prepare_one_prefill_chunk_sets_kv_prefix_len():
    """kv_prefix_len counts original (uncompressed) tokens, cached ones included, and matches the
    compressed causal window the unfused path derives from cu_seqlen_ke."""
    ratio, cached, new_tokens = 4, [37, 1000], [50, 300]
    metadata = _chunk_metadata(cached, new_tokens, ratio)
    # Q block [120, 250) of request 1, whose tokens start at 50 in the batch.
    chunk = Indexer.prepare_one_prefill_chunk(metadata, [(1, 120, 250, 50)])
    assert chunk.kv_prefix_len == 1000 + 120
    rows = torch.arange(250 - 120)
    assert torch.equal(chunk.cu_seqlen_ke.cpu(), ((chunk.kv_prefix_len + rows + 1) // ratio).int())
    assert chunk.k_token_end - chunk.k_token_start == (1000 + 250) // ratio
    # Several whole requests in one chunk: not eligible for the fused path.
    multi = Indexer.prepare_one_prefill_chunk(metadata, [(0, 0, 50, 0), (1, 0, 300, 50)])
    assert multi.kv_prefix_len is None


def test_dispatch_slices_rows_and_shifts_prefix():
    runner = _FakeRunner()
    chunk = _chunk(kv_prefix_len=100, token_start=3)
    handled, q, weights, out = _call(_fake_indexer(runner), chunk, q_begin=2, q_end=7)
    assert handled is True
    assert len(runner.calls) == 1
    q_arg, w_arg, _, _, out_arg, prefix, plan_cache, q_scale_arg = runner.calls[0]
    # chunk rows start at token_start=3, local rows [2, 7) -> global rows [5, 10)
    assert torch.equal(q_arg, q[5:10])
    assert torch.equal(w_arg, weights[5:10])
    assert out_arg.data_ptr() == out[5:10].data_ptr()
    assert prefix == 100 + 2
    assert plan_cache is chunk.throwaway_plans
    assert q_scale_arg is None


def test_dispatch_logs_each_outcome_once(monkeypatch):
    keys = []
    monkeypatch.setattr(indexer_module.logger, "info_once", lambda *msg, key: keys.append(key))
    _call(_fake_indexer(_FakeRunner(), enabled=False), _chunk(5))  # not opted in: silent
    assert keys == []
    _call(_fake_indexer(_FakeRunner()), _chunk(None))
    _call(_fake_indexer(_FakeRunner(), min_context=100), _chunk(5))
    _call(_fake_indexer(_FakeRunner(can_run=False)), _chunk(5))
    _call(_fake_indexer(_FakeRunner()), _chunk(5))
    assert keys == [
        "throwaway_topk_multi_request",
        "throwaway_topk_short_context",
        "throwaway_topk_too_many_keys",
        "throwaway_topk_fused",
    ]


def test_dispatch_slices_fp4_query_scales_with_the_rows():
    runner = _FakeRunner()
    q_scale = torch.arange(32 * 4, dtype=torch.int32).reshape(32, 4)
    handled, *_ = _call(
        _fake_indexer(runner), _chunk(kv_prefix_len=0, token_start=3), 2, 7, q_scale=q_scale
    )
    assert handled is True
    assert torch.equal(runner.calls[0][7], q_scale[5:10])
