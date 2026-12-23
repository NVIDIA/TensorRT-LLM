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
# ruff: noqa: E501
"""rs_fast's top-k grid descent (``rsf/rsx_b1.cu`` ``topkHistKernel`` / ``topkDescendKernel``, lever
``rs_fast_top_k_grid``).

In a filtered verify, rows with top_k alone (no min_p, top_p 1) find their top-k threshold with the count descent
spread over many CTAs per row, instead of ``fusedSamplingBody``'s ``findThreshold(byCount)`` on one CTA per row.

* The algorithm, emulated in Python on weight bit patterns: the many-slice first digit, the gather of the weights at
  or above the chosen first digit (or the row when they do not fit), the remaining digits and ``fmaxf(0, t)`` give the
  single-CTA descent's threshold exactly (ties, flat and all-equal rows, NaN weights, k = 1 and k = V - 1), and the
  kept partials written from the gathered kept weights equal the kept fold's (virtual thread t: vectors t + n vt, in
  id order) bit for bit.
* The source: the op's schema and default, which rows take the path, that unfiltered calls launch nothing new, that
  the other filtered rows keep ``strictFilterKernel``, and that ``keptFoldKernel`` skips only rows whose partials were
  written; ``target_head`` passes the lever setting and keeps its counters behind the diagnostics switch.

No torch and no GPU.
"""

import ast
import math
import random
import re
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_SAMPLER = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep/kernels/split_sampler"
)
_B1 = _SAMPLER / "rsf/rsx_b1.cu"
_TARGET_HEAD = _SAMPLER / "target_head.py"

BITS, BUCKETS, PASSES = 8, 256, 4


def _bits(w: float) -> int:
    return struct.unpack("<I", struct.pack("<f", w))[0]


def _float(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _decide(counts, count_hi, k):
    """findThreshold's per-digit count decision: (fired, chosen, count above, chosen bucket's count)."""
    suffix = [0] * (BUCKETS + 1)
    for b in range(BUCKETS - 1, -1, -1):
        suffix[b] = suffix[b + 1] + counts[b]
    chosen = max((b for b in range(BUCKETS) if count_hi + suffix[b] >= k), default=-1)
    fired = chosen >= 0
    b = max(chosen, 0)
    return fired, b, count_hi + suffix[b + 1], counts[b]


def stock_threshold(bits, k):
    """findThreshold(byCount, k, floor 0) on one CTA: the four digits over the row's weight bit patterns."""
    prefix = mask = count_hi = 0
    for p in range(PASSES):
        shift = 32 - BITS * (p + 1)
        counts = [0] * BUCKETS
        for x in bits:
            if (x & mask) == prefix:
                counts[(x >> shift) & 0xFF] += 1
        fired, b, count_hi, _ = _decide(counts, count_hi, k)
        if p == 0 and not fired:
            return 0.0
        prefix |= b << shift
        mask |= 0xFF << shift
    return _fmaxf0(_float(prefix))


def _fmaxf0(t):
    return 0.0 if math.isnan(t) else max(0.0, t)


def grid_threshold(bits, k, chunks, cap):
    """The grid descent: per-slice first-digit counts summed, the decision, the gather (digit >= chosen) when it fits,
    then digits 2..4 on the gather (or the row). Returns (threshold, gathered ids or None)."""
    n = len(bits)
    per = (n + chunks - 1) // chunks
    counts = [0] * BUCKETS
    for c in range(chunks):
        for x in bits[c * per : (c + 1) * per]:
            counts[x >> 24] += 1
    fired, b0, count_hi, bucket = _decide(counts, 0, k)
    if not fired:
        return 0.0, None
    need = count_hi + bucket
    fits = need <= cap
    gathered = [i for i in range(n) if (bits[i] >> 24) >= b0] if fits else None
    if fits:
        assert len(gathered) == need
    src = [bits[i] for i in gathered] if fits else bits
    prefix, mask = b0 << 24, 0xFF << 24
    for p in range(1, PASSES):
        shift = 32 - BITS * (p + 1)
        cnt = [0] * BUCKETS
        for x in src:
            if (x & mask) == prefix:
                cnt[(x >> shift) & 0xFF] += 1
        _, b, count_hi, _ = _decide(cnt, count_hi, k)
        prefix |= b << shift
        mask |= 0xFF << shift
    return _fmaxf0(_float(prefix)), gathered


def _row(kind, n, rng):
    if kind == "peaked":
        w = [math.exp(-rng.expovariate(0.05)) for _ in range(n)]
        w[rng.randrange(n)] = 1.0
    elif kind == "flat":
        w = [math.exp(-rng.random() * 0.5) for _ in range(n)]
    elif kind == "ties":
        levels = [1.0, 0.5, 0.25, 2.0**-20, 0.0]
        w = [rng.choice(levels) for _ in range(n)]
    elif kind == "equal":
        w = [1.0] * n
    elif kind == "nan":
        w = [math.exp(-rng.random() * 20) for _ in range(n)]
        for i in rng.sample(range(n), 5):
            w[i] = float("nan")
    else:
        raise ValueError(kind)
    return [_bits(float(np.float32(x))) for x in w]


@pytest.mark.parametrize("kind", ["peaked", "flat", "ties", "equal", "nan"])
@pytest.mark.parametrize("k", [1, 2, 64, 1000, 4095])
@pytest.mark.parametrize("cap", [64, 65536])
def test_grid_descent_is_the_single_cta_descent(kind, k, cap):
    rng = random.Random(hash((kind, k, cap)) & 0xFFFF)
    n = 4096
    bits = _row(kind, n, rng)
    want = stock_threshold(bits, k)
    for chunks in (1, 3, 16):
        got, _ = grid_threshold(bits, k, chunks, cap)
        assert _bits(got) == _bits(want), (kind, k, cap, chunks)


def _kept_fold(w, threshold, vt):
    """keptFoldKernel's virtual thread t: vectors v = t, t + vt, ... (elements 4v .. 4v + 3), w >= threshold added."""
    out = np.zeros(vt, dtype=np.float32)
    vecs = len(w) // 4
    for t in range(vt):
        acc = np.float32(0.0)
        for v in range(t, vecs, vt):
            for j in range(4):
                x = w[4 * v + j]
                if x >= threshold:
                    acc = np.float32(acc + x)
        out[t] = acc
    return out


def _kept_from_gather(w, gathered, threshold, vt):
    """topkDescendKernel: the gathered weights with w >= threshold, sorted by id, each added by its owner
    ((id >> 2) & (vt - 1)) in that order."""
    kept = sorted(i for i in gathered if w[i] >= threshold)
    out = np.zeros(vt, dtype=np.float32)
    for t in range(vt):
        acc = np.float32(0.0)
        for i in kept:
            if ((i >> 2) & (vt - 1)) == t:
                acc = np.float32(acc + w[i])
        out[t] = acc
    return out


@pytest.mark.parametrize("kind", ["peaked", "flat", "ties", "nan"])
@pytest.mark.parametrize("k", [1, 64, 300])
@pytest.mark.parametrize("vt", [64, 128])
def test_kept_partials_from_the_gather_are_the_kept_fold(kind, k, vt):
    rng = random.Random(hash((kind, k, vt, "kept")) & 0xFFFF)
    n = 8192
    bits = _row(kind, n, rng)
    w = np.array([_float(b) for b in bits], dtype=np.float32)
    threshold, gathered = grid_threshold(bits, k, 8, 65536)
    assert gathered is not None
    threshold = np.float32(threshold)
    if not threshold > 0:
        return  # the body takes keptMass = totalMass: no partials are written
    a = _kept_fold(w, threshold, vt)
    b = _kept_from_gather(w, gathered, threshold, vt)
    assert a.view(np.uint32).tolist() == b.view(np.uint32).tolist()


# ---- source ------------------------------------------------------------------------------------------------------------
def _src():
    return _B1.read_text()


def _body(src, signature):
    start = src.index(signature)
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i : j + 1]
    raise AssertionError(signature)


def test_the_op_schema_defaults_to_the_grid_descent():
    src = _src()
    assert '"bool strict, bool filtered, bool fast_top_k=True) -> Tensor"' in src
    f = _body(src, "at::Tensor b1RowParamsF(")
    unfiltered, filtered = f.split("return", 2)[1:]
    assert (
        "nullptr, familyRows, strict);" in unfiltered
    )  # unfiltered: no top-k inputs, no grid descent
    assert "fastTopK" in filtered


def test_only_top_k_alone_rows_take_the_grid_descent():
    body = _body(_src(), "__device__ __forceinline__ bool rowFastTopK(")
    assert "a.topKs == nullptr || !a.fastTopK" in body
    assert "k > 0 && k < a.V && !(minPOf(a, r) > 0.0f) && !needTopP(a, r)" in body
    strict_filter = _body(_src(), "__launch_bounds__(BLOCK) strictFilterKernel(")
    assert "if (!rowFiltered(a, r) || rowFastTopK(a, r))" in strict_filter


def test_the_grid_kernels_launch_only_in_filtered_calls():
    run = _body(_src(), "at::Tensor b1Run(")
    launches = [m.start() for m in re.finditer(r"rsxLaunch\(topk(Hist|Descend)Kernel", run)]
    assert len(launches) == 2
    guard = run.rindex("if (fastTopK)", 0, min(launches))
    outer = run.rindex("if (a.topKs != nullptr)", 0, guard)
    assert run.rindex("if (strict)", 0, outer) < outer < guard < min(launches)
    assert "bool const fastTopK = a.topKs != nullptr && a.fastTopK != 0;" in run
    # The grid buffers exist only for those calls: unfiltered calls allocate and launch what they did.
    alloc = run.index("cidx = at::empty(")
    assert run.rindex("if (fastTopK)", 0, alloc) < alloc


def test_the_kept_fold_skips_only_rows_with_written_partials():
    fold = _body(_src(), "__global__ void keptFoldKernel(")
    assert "if (a.kdesc != nullptr && a.kdesc[r * 8 + 6] == 1u)" in fold
    desc = _body(_src(), "topkDescendKernel(B1Args a, int chunks)")
    assert "kd[6] = wrote ? 1u : 0u;" in desc
    assert "fmaxf(0.0f, __uint_as_float(prefix))" in desc
    init = _body(_src(), "__global__ void initDescKernel(")
    assert (
        "a.kdesc[r * 8 + threadIdx.x] = 0u;" in init
        and "a.kcount[r * fs::kRadixBuckets + b] = 0;" in init
    )


def test_target_head_passes_the_lever_setting_and_guards_its_counters():
    src = _TARGET_HEAD.read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_rsf_target")
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.ops.rsx_b1.row_params_f"
    ]
    assert len(calls) == 1 and ast.unparse(calls[0].args[-1]) == "_rsf_settings.FAST_TOP_K"
    assert len(calls[0].args) == 9
    # Every counter update sits under `if _rsf_diag_on():` (no added launches with diagnostics off).
    for node in ast.walk(fn):
        if isinstance(node, ast.AugAssign) and ast.unparse(node.target).startswith("c["):
            parents = [
                p
                for p in ast.walk(fn)
                if isinstance(p, ast.If)
                and ast.unparse(p.test) == "_rsf_diag_on()"
                and any(node is q for q in ast.walk(p))
            ]
            assert parents, ast.unparse(node)
    assert "from . import rs_fast_settings as _rsf_settings" in src
