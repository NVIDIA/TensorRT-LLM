# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exactness tests for the standalone self-sampling GVR top-K decode kernels
(`gvr_topk_decode_self_sampling[_host].py`).

Contract under test (see the host module docstring): batch-uniform host-int
``n_valid`` in compressed index space, fp32 logits with a 64-element-multiple
row stride, output = exact (tie-interchangeable) top-K indices of
``logits[:, :n_valid]`` per row.
The production ``run_varlen`` entry additionally accepts native 16-bit logits (BF16 and
FP16 on every family and the near-K complement specialization) and per-request device KV
lengths, including CUDA graph replay; ``run_prefill`` accepts them for the prefill window mode.

Checks per case:
  - tie-aware exactness: the multiset of gathered output values equals the
    ``torch.topk`` value multiset bitwise (signed zeros normalized);
  - output indices are unique and within ``[0, n_valid)``;
  - padding immunity: the padded tail ``[n_valid, npad)`` is filled with huge
    values — any kernel read past ``n_valid`` fails the value comparison.
"""

import itertools

import pytest
import torch
from utils.util import getSMVersion

import tensorrt_llm  # noqa: F401
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not torch.cuda.is_available():
    pytest.skip("CUDA is required for gvr_selfsampling_topk tests", allow_module_level=True)

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("cutlass DSL is required for gvr_selfsampling_topk tests", allow_module_level=True)

from tensorrt_llm._torch.kernels.blackwell.top_k import (
    gvr_topk_decode_self_sampling_host as ss_host,
)

if getSMVersion() not in ss_host.SUPPORTED_SM_VERSIONS:
    pytest.skip(
        "self-sampling GVR kernels target Hopper, datacenter Blackwell and Rubin "
        "(sm_90/100/103/107); consumer "
        "Blackwell (sm_120/121) lacks thread-block clusters",
        allow_module_level=True,
    )

_DEV = "cuda"


def _varlen_cache_key(*parts: int) -> tuple[int, ...]:
    device = torch.cuda.current_device()
    return (*parts, ss_host._device_profile_key(device))


def _device_wave() -> int:
    return ss_host._device_prefill_wave_sms(torch.cuda.current_device())


def _prefill_key(*parts, **kwargs) -> tuple:
    """Prefill launcher cache key on the current device (its wave budget)."""
    return ss_host._prefill_cache_key(*parts, wave=_device_wave(), **kwargs)


# ---------------------------------------------------------------------------
# Pre-merge selection
#
# Pre-merge CI runs the cases these cells select; tests/unittest/conftest.py
# marks every other case post_merge, and Post-Merge stages run those.
# Production passes fp32 scores with K in {512, 1024, 2048}: the fp32 grids
# keep each K, the gate and routing edges, the MTP and deterministic variants
# and every data pattern, rotated over the shapes instead of crossed with
# them. The 16-bit score paths have no production caller and keep a smoke
# cell per family.
# ---------------------------------------------------------------------------
_F32, _BF16, _F16 = torch.float32, torch.bfloat16, torch.float16


def _fp32_and(*cells):
    """Select every fp32 case of a test, plus the cases matching one of ``cells``."""
    return [dict(dtype=_F32), *cells]


PRE_MERGE_CELLS = {
    "test_selfsampling_topk_exactness": [
        dict(top_k=512, n_valid=4099, batch_size=1),
        dict(top_k=512, n_valid=65536, batch_size=4),
        dict(top_k=512, n_valid=262143, batch_size=1),
        dict(top_k=1024, n_valid=16387, batch_size=4),
        dict(top_k=1024, n_valid=131072, batch_size=1),
        dict(top_k=2048, n_valid=4111, batch_size=4),
        dict(top_k=2048, n_valid=131075, batch_size=1),
        dict(top_k=2048, n_valid=131076, batch_size=4),
        dict(top_k=2048, n_valid=262144, batch_size=1),
    ],
    "test_selfsampling_regclus_sampling_rescue": [
        dict(k=512, b=1, n=16399, pattern="hidden_peak", deterministic=False),
        dict(k=512, b=8, n=131071, pattern="ties", deterministic=True),
        dict(k=1024, b=4, n=65551, pattern="outlier", deterministic=False),
        dict(k=1024, b=16, n=32771, pattern="infinities", deterministic=True),
        dict(k=2048, b=8, n=131071, pattern="equal", deterministic=True),
        dict(k=2048, b=1, n=16399, pattern="infinities", deterministic=False),
    ],
    "test_selfsampling_regclus_rescue_candidate_limit": [
        dict(k=512, candidates=16384, tied=False, deterministic=False),
        dict(k=512, candidates=16385, tied=True, deterministic=True),
        dict(k=1024, candidates=16384, tied=True, deterministic=False),
        dict(k=1024, candidates=16385, tied=False, deterministic=True),
        dict(k=2048, candidates=16384, tied=False, deterministic=True),
        dict(k=2048, candidates=16385, tied=True, deterministic=False),
    ],
    "test_selfsampling_regclus_rescue_mtp_short_rows": [
        dict(k=512, compress_ratio=1, deterministic=False),
        dict(k=512, compress_ratio=4, deterministic=True),
        dict(k=1024, compress_ratio=4, deterministic=False),
        dict(k=1024, compress_ratio=1, deterministic=True),
        dict(k=2048, compress_ratio=1, deterministic=True),
        dict(k=2048, compress_ratio=4, deterministic=False),
    ],
    # Prefill: every fp32 case of the smaller grids, data patterns rotated over the larger ones
    "test_prefill_causal_ramp": _fp32_and(dict(dtype=_BF16, top_k=2048)),
    "test_prefill_packed_misaligned_ks": _fp32_and(
        dict(dtype=_BF16, lead=7, top_k=2048), dict(dtype=_F16, lead=1, top_k=512)
    ),
    "test_prefill_short_rows": _fp32_and(dict(dtype=_BF16, rows=300, top_k=1024)),
    "test_prefill_ties_degenerate": [
        dict(dtype=_F32, dist="equal", rows=16, top_k=512),
        dict(dtype=_F32, dist="equal", rows=300, top_k=1024),
        dict(dtype=_F32, dist="twoval", rows=16, top_k=1024),
        dict(dtype=_F32, dist="twoval", rows=300, top_k=512),
        dict(dtype=_F32, dist="subnormal", rows=16, top_k=512),
        dict(dtype=_F32, dist="subnormal", rows=300, top_k=1024),
        dict(dtype=_F32, dist="zero_band", rows=16, top_k=1024),
        dict(dtype=_F32, dist="zero_band", rows=300, top_k=512),
        dict(dtype=_F16, dist="subnormal", rows=300, top_k=1024),
        dict(dtype=_BF16, dist="zero_band", rows=16, top_k=512),
    ],
    "test_prefill_neginf_tie_class": [
        dict(dtype=_F32, lead=1, rows=5, top_k=512),
        dict(dtype=_F32, lead=1, rows=300, top_k=1024),
        dict(dtype=_F32, lead=2, rows=5, top_k=1024),
        dict(dtype=_F32, lead=2, rows=300, top_k=512),
        dict(dtype=_F32, lead=3, rows=5, top_k=512),
        dict(dtype=_F32, lead=3, rows=300, top_k=1024),
        dict(dtype=_BF16, lead=7, rows=300, top_k=1024),
        dict(dtype=_F16, lead=5, rows=5, top_k=512),
    ],
    "test_prefill_tie_heavy_chunk": _fp32_and(dict(dtype=_BF16, rows=300, top_k=2048)),
    "test_prefill_deepgemm_single_row_odd_width": _fp32_and(dict(dtype=_BF16, top_k=2048)),
    "test_prefill_16bit_slab_tail_on_another_tier": [dict(dtype=_BF16)],
    "test_prefill_warmup_idempotent_and_no_rejit": _fp32_and(dict(dtype=_BF16)),
    "test_prefill_16bit_tier2_staging_follows_row_stride": [dict(dtype=_BF16)],
    "test_prefill_capture_no_host_sync": _fp32_and(dict(dtype=_BF16, rows=None)),
    "test_prefill_small_envelope_tier0_uses_sampled_plan": _fp32_and(dict(dtype=_BF16)),
    "test_selfsampling_topk_varlen_ready_matches_launcher_cache": _fp32_and(dict(dtype=_BF16)),
    # 16-bit decode families: one smoke cell per family and dtype path
    "test_selfsampling_topk_varlen_16bit_exactness": [
        dict(dtype=_BF16, rows=1, ncols=65536, top_k=2048),
        dict(dtype=_F16, rows=4, ncols=32768, top_k=512),
    ],
    "test_selfsampling_topk_varlen_16bit_edge_patterns": [
        dict(dtype=_F16, pattern="fp16max", rows=128, ncols=65536),
        dict(dtype=_BF16, pattern="subnormal", family="clus"),
    ],
    "test_selfsampling_topk_varlen_fp16_main_clus_smoke": [dict(family="clus")],
    "test_selfsampling_topk_varlen_fp16_reg_exactness": [dict(pattern="max65504", ncols=4099)],
    "test_selfsampling_topk_varlen_fp16_dense_window_exactness": [dict(rows=128, ncols=65536)],
    "test_selfsampling_topk_varlen_16bit_near_k_rows": [dict(dtype=_BF16, rows=64, ncols=32783)],
    "test_selfsampling_topk_varlen_fp16_regclus_exactness": [
        dict(pattern="subnormal", rows=1, ncols=65536)
    ],
    "test_selfsampling_topk_varlen_16bit_complement": [dict(extra=1, top_k=2048, dtype=_F16)],
    "test_selfsampling_topk_varlen_16bit_complement_patterns": [
        dict(dtype=_F16, pattern="infinities", rows=64),
        dict(dtype=_BF16, pattern="zero_kth_neg", rows=8, top_k=2048),
    ],
    "test_selfsampling_topk_varlen_16bit_reg_code_radix": [
        dict(dtype=_F16, code_radix=True, pattern="fp16max", ncols=2048),
        dict(dtype=_BF16, code_radix=False, pattern="ties", ncols=8192),
    ],
    "test_selfsampling_topk_varlen_16bit_row_window_edges": [
        dict(dtype=_BF16, rows=148, ncols=9216),
        dict(dtype=_F16, rows=148, ncols=5120),
    ],
    "test_selfsampling_topk_varlen_16bit_cuda_graph": [dict(dtype=_BF16, rows=8, ncols=8195)],
    "test_selfsampling_topk_varlen_bf16_unpadded_single_row": [dict(pattern="ties")],
    "test_selfsampling_topk_varlen_mixed_dtype_warmup_capture": [dict(rows=256)],
    "test_selfsampling_topk_regclus_mixed_dtype": [dict(with_fp16=False)],
}


def _make_case(batch_size, n_valid, top_k, seed, hit_ratio=0.6):
    """Decode-like fp32 logits + prev-step hint. The padded tail is poisoned
    with +3e38 so any read past n_valid corrupts the top-K values."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    npad = (n_valid + 63) // 64 * 64
    logits = torch.randn((batch_size, npad), generator=gen, dtype=torch.float32, device=_DEV) - 2.0
    logits[:, n_valid:] = 3e38

    ref_vals, ref_idx = torch.topk(logits[:, :n_valid].float(), top_k, dim=1, largest=True)
    # hint: argmax first (anchor), then a hit_ratio slice of the true top-K,
    # the rest random valid indices — mirrors the decode-step temporal hint.
    n_hits = int(top_k * hit_ratio)
    rand_fill = torch.randint(
        0, n_valid, (batch_size, top_k), generator=gen, dtype=torch.int32, device=_DEV
    )
    pre_idx = rand_fill.clone()
    pre_idx[:, :n_hits] = ref_idx[:, :n_hits].to(torch.int32)
    indices = torch.full((batch_size, top_k), -1, dtype=torch.int32, device=_DEV)
    return logits, pre_idx, indices, ref_vals


def _first_row(bad: torch.Tensor):
    """Index of the first row with a True in ``bad`` ([rows] or [rows, cols]), or None."""
    rows = (bad.any(dim=1) if bad.dim() > 1 else bad).nonzero().flatten()
    return int(rows[0]) if rows.numel() else None


def _check_exact(logits, indices, n_valid, ref_vals):
    idx64 = indices.to(torch.int64)
    assert int(idx64.min()) >= 0, "negative output index"
    assert int(idx64.max()) < n_valid, "output index past n_valid"
    ordered = torch.sort(idx64, dim=1).values
    row = _first_row(ordered[:, 1:] == ordered[:, :-1])
    assert row is None, f"row {row}: duplicate indices"
    got = torch.gather(logits, 1, idx64)
    # +0.0 maps -0.0 to +0.0 so signed zeros compare equal bitwise
    got_sorted = torch.sort(got + 0.0, dim=1, descending=True).values
    ref_sorted = torch.sort(ref_vals + 0.0, dim=1, descending=True).values
    assert torch.equal(got_sorted, ref_sorted), (
        "top-K value multiset mismatch (inexact or padding read)"
    )


# (top_k, n_valid) — gate-edge (131075/131076 straddle the K=2048 hint-band
# gate), the small-N floor, the mid band, and the deployment-envelope top.
_CASES = [
    (512, 4099),
    (512, 65536),
    (512, 262143),
    (1024, 16387),
    (1024, 131072),
    (2048, 4111),
    (2048, 131075),
    (2048, 131076),
    (2048, 262144),
]


@pytest.mark.parametrize("batch_size", [1, 4], ids=lambda b: f"bs{b}")
@pytest.mark.parametrize("top_k,n_valid", _CASES, ids=[f"k{k}_n{n}" for k, n in _CASES])
def test_selfsampling_topk_exactness(batch_size, top_k, n_valid):
    logits, pre_idx, indices, ref_vals = _make_case(
        batch_size, n_valid, top_k, seed=n_valid * 31 + top_k + batch_size
    )
    ss_host.run(logits, pre_idx, n_valid, indices)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)


# n_valid <= top_k: every valid position is in the top-K. Production short
# path convention: identity indices + -1 tail padding.
_SHORT_CASES = [
    (512, 256),
    (512, 511),
    (512, 512),
    (1024, 64),
    (1024, 1024),
    (2048, 1000),
    (2048, 2047),
    (2048, 2048),
]


@pytest.mark.parametrize("batch_size", [1, 4], ids=lambda b: f"bs{b}")
@pytest.mark.parametrize("top_k,n_valid", _SHORT_CASES, ids=[f"k{k}_n{n}" for k, n in _SHORT_CASES])
def test_selfsampling_topk_short_path(batch_size, top_k, n_valid):
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    npad = (n_valid + 63) // 64 * 64
    logits = torch.randn((batch_size, npad), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, n_valid:] = 3e38  # poison pad: the short path must never read it
    pre_idx = torch.randint(
        0, n_valid, (batch_size, top_k), generator=gen, dtype=torch.int32, device=_DEV
    )
    indices = torch.full((batch_size, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run(logits, pre_idx, n_valid, indices)
    torch.cuda.synchronize()
    head = indices[:, :n_valid].to(torch.int64)
    expect = torch.arange(n_valid, dtype=torch.int64, device=_DEV).expand(batch_size, n_valid)
    assert torch.equal(torch.sort(head, dim=1).values, expect), "short-path head not {0..n-1}"
    if n_valid < top_k:
        assert torch.equal(
            indices[:, n_valid:],
            torch.full((batch_size, top_k - n_valid), -1, dtype=torch.int32, device=_DEV),
        ), "short-path tail must be -1 padded"


def test_selfsampling_topk_values_output():
    """Opt-in values output (default None = off, matching dsa.py, which
    allocates the values scratch only for the non-CuTeDSL path): must equal
    the gathered top-K values and the torch.topk value multiset."""
    top_k, n_valid = 512, 8192
    logits, pre_idx, indices, ref_vals = _make_case(2, n_valid, top_k, seed=11)
    values = torch.full((2, top_k), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run(logits, pre_idx, n_valid, indices, values)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)
    assert torch.equal(values, torch.gather(logits, 1, indices.to(torch.int64)))
    assert torch.equal(
        torch.sort(values + 0.0, dim=1, descending=True).values,
        torch.sort(ref_vals + 0.0, dim=1, descending=True).values,
    )


def test_selfsampling_topk_values_short_path():
    """Short path with values: head copies logits, tail pads with -FLT_MAX
    (production heuristicTopKDecode pad convention)."""
    top_k, n_valid, bs = 1024, 512, 4
    gen = torch.Generator(device=_DEV).manual_seed(42)
    logits = torch.randn((bs, n_valid), generator=gen, dtype=torch.float32, device=_DEV)
    pre_idx = torch.randint(0, n_valid, (bs, top_k), generator=gen, dtype=torch.int32, device=_DEV)
    indices = torch.full((bs, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((bs, top_k), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run(logits, pre_idx, n_valid, indices, values)
    torch.cuda.synchronize()
    assert torch.equal(values[:, :n_valid], logits)
    fmin = torch.finfo(torch.float32).min
    assert bool((values[:, n_valid:] == fmin).all())
    assert bool((indices[:, n_valid:] == -1).all())


@pytest.mark.parametrize(
    "hint_kind", ["all_zero", "all_same", "all_max", "half_dup", "minus_one_tail", "all_minus_one"]
)
@pytest.mark.parametrize(
    "top_k,n_valid", [(512, 8192), (2048, 131075)], ids=["k512_n8192", "k2048_n131075"]
)
def test_selfsampling_topk_degenerate_hints(hint_kind, top_k, n_valid):
    """Hints only steer the sampling ladder — exactness must survive the
    degenerate hint buffers production can produce: the all-zero cold start
    (dsa.py ``heuristic_prev_topk.zero_()`` init corners), fully duplicated
    hints, and max-index hints."""
    logits, _, indices, ref_vals = _make_case(2, n_valid, top_k, seed=n_valid + top_k)
    if hint_kind == "all_zero":
        pre_idx = torch.zeros((2, top_k), dtype=torch.int32, device=_DEV)
    elif hint_kind == "all_same":
        pre_idx = torch.full((2, top_k), 1234, dtype=torch.int32, device=_DEV)
    elif hint_kind == "all_max":
        pre_idx = torch.full((2, top_k), n_valid - 1, dtype=torch.int32, device=_DEV)
    elif hint_kind == "minus_one_tail":
        # production short-row pad convention writes -1 tails into prev_topk;
        # the next step feeds them back as hints — must stay in-bounds
        gen = torch.Generator(device=_DEV).manual_seed(2)
        pre_idx = torch.randint(
            0, n_valid, (2, top_k), generator=gen, dtype=torch.int32, device=_DEV
        )
        pre_idx[:, top_k // 3 :] = -1
    elif hint_kind == "all_minus_one":
        pre_idx = torch.full((2, top_k), -1, dtype=torch.int32, device=_DEV)
    else:
        gen = torch.Generator(device=_DEV).manual_seed(1)
        pre_idx = torch.randint(
            0, n_valid, (2, top_k), generator=gen, dtype=torch.int32, device=_DEV
        )
        pre_idx[:, top_k // 2 :] = pre_idx[:, :1]
    ss_host.run(logits, pre_idx, n_valid, indices)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)


@pytest.mark.parametrize("n_valid", [3072, 4096], ids=["n3072", "n4096"])
def test_selfsampling_topk_high_anchor_hint_completeness(n_valid):
    """Anchor-only hints whose gathered values all sit ABOVE the true k-th
    value (an argmax anchor over the all-zero cold-start buffer, with a high
    row head) bracket the sampling band so it contains fewer than top_k
    entries. The classify histogram then never reaches k and the crossing
    scan pins its bin-0 fallback as a fake crossing; the register-family
    whole-bin emit must escape to the key-space ranking instead of
    stopping at the histogram total (regression: rows exited with
    out[tot:k) unwritten -- a prefix-only write). Deterministic worst case:
    row[0] = second-max, so the bracket holds exactly two entries. The
    cells pin the vulnerable reg variant (hint-driven bracket + no-clamp
    classify: BRL variants clamp out-of-bracket values into bin 0 and
    cannot under-count, so batch/shape are chosen to compile BRL off).

    The production hint-free bracket cannot under-count (its k source
    values sit inside the band by construction), so this exercises the
    hinted codegen through the batch-uniform TESTING/BENCH entry."""
    top_k = 512
    bs = 256
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((bs, n_valid), generator=gen, dtype=torch.float32, device=_DEV)
    v2 = torch.topk(logits, 2, dim=1).values[:, 1]
    logits[:, 0] = v2  # row head = second-max: bracket = [second-max, max]
    ref_vals, _ = torch.topk(logits, top_k, dim=1)
    pre_idx = torch.zeros((bs, top_k), dtype=torch.int32, device=_DEV)
    pre_idx[:, 0] = logits.argmax(dim=1).to(torch.int32)
    indices = torch.full((bs, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run(logits, pre_idx, n_valid, indices)
    torch.cuda.synchronize()
    assert int((indices == -7).sum()) == 0, "unwritten output slots (prefix-only emit)"
    _check_exact(logits, indices, n_valid, ref_vals)


def test_selfsampling_topk_neginf_tail_completeness():
    """The DEG bracket arm folds the row tail element (the last n % 4
    columns live outside the float4 register batch) into the bracket
    without the > -inf guard the vector loop has: a single in-window -inf
    there drags the bracket low edge to -inf, every classify product
    becomes NaN, the histogram total is zero, and the row exited having
    written nothing (regression: hint-independent zero-write rows). The
    escape such rows now take must also not double-count the tail element
    when the tie class is the -inf key itself (regression: duplicate
    indices from the -inf fill lanes of the last partial float4) -- odd
    rows keep fewer than top_k finite entries to exercise that lane
    bound."""
    top_k = 1024
    bs, npad, n_valid = 256, 4096, 4093  # n_valid % 4 = 1: one tail column
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((bs, npad), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, n_valid:] = 3e38  # poison past the window
    logits[:, n_valid - 1] = float("-inf")  # in-window -inf in the tail column
    logits[1::2, 500:n_valid] = float("-inf")  # odd rows: n_finite < top_k
    masked = logits.clone()
    masked[:, n_valid:] = float("-inf")
    ref_vals, _ = torch.topk(masked, top_k, dim=1)
    indices = torch.full((bs, top_k), -7, dtype=torch.int32, device=_DEV)
    kv = torch.full((bs,), n_valid, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv, indices, max_seq_len=npad)
    torch.cuda.synchronize()
    assert int((indices == -7).sum()) == 0, "unwritten output slots (zero-write rows)"
    _check_exact(logits, indices, n_valid, ref_vals)


@pytest.mark.parametrize("pos", [1000, 3000], ids=["in_window", "out_of_window"])
def test_selfsampling_topk_posinf_completeness(pos):
    """A +inf in the register-family fold window drives the bracket max to
    +inf, so the bracket width GMAX-Tv=+inf and SC=rcp(+inf)=0 fold every
    value into bin 0; the whole-bin emit then drops the +inf from the top-k
    (regression, DKG issue #58). The infinite-width bracket must be rejected
    by the collapse guard and take the key-space escape, where fkey(+inf) is
    the maximum key. Both an in-window and an out-of-window +inf are pinned;
    N=4096 k=1024 keeps the register 'reg' family (not the streaming tiers,
    which never collapse this way)."""
    top_k = 1024
    n_valid = 4096
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((1, n_valid), generator=gen, dtype=torch.float32, device=_DEV) * 2.0
    logits[0, pos] = float("inf")
    ref_vals, _ = torch.topk(logits, top_k, dim=1)
    indices = torch.full((1, top_k), -7, dtype=torch.int32, device=_DEV)
    kv = torch.full((1,), n_valid, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv, indices, max_seq_len=n_valid)
    torch.cuda.synchronize()
    assert int((indices == -7).sum()) == 0, "unwritten output slots"
    assert torch.isinf(logits[0][indices[0].long()]).any(), "+inf dropped from the top-k"
    _check_exact(logits, indices, n_valid, ref_vals)


def test_selfsampling_topk_posinf_regclus_completeness() -> None:
    """A collapsed reg_clus bracket must use its whole-row key-space
    fallback instead of emitting from the lossy float-space histogram."""
    batch_size, n_valid, top_k = 4, 32768, 1024
    assert ss_host.route(batch_size, n_valid, n_valid, top_k)["kernel"] == "reg_clus"
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((batch_size, n_valid), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, 1000] = float("inf")
    ref_vals, _ = torch.topk(logits, top_k, dim=1)
    indices = torch.full((batch_size, top_k), -7, dtype=torch.int32, device=_DEV)
    kv = torch.full((batch_size,), n_valid, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv, indices, max_seq_len=n_valid)
    torch.cuda.synchronize()
    assert int((indices == -7).sum()) == 0, "unwritten output slots"
    assert torch.isposinf(logits.gather(1, indices.long())).any(dim=1).all()
    _check_exact(logits, indices, n_valid, ref_vals)


@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_selfsampling_topk_posinf_unsampled_regclus_completeness(deterministic) -> None:
    """A +inf that no bracket sample sees (finite prefix, finite row end)
    saturates into the top histogram bin together with the finite values
    above the bracket maximum. When that bin is the crossing bin, the emit
    must keep the +inf among the crossing candidates (it is not above the
    top bin), so the key-ordered selection picks it; the deterministic build
    used to classify it as above and dropped it."""
    batch_size, n_valid, top_k = 4, 32768, 1024
    assert ss_host.route(batch_size, n_valid, n_valid, top_k)["kernel"] == "reg_clus"
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid + 1)
    logits = -torch.rand((batch_size, n_valid), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, top_k : top_k + 1025] = 2.0  # above the bracket, 1,025 ties for 1,023 slots
    logits[:, 2180] = float("inf")  # neither in the first K positions nor in the last 64
    ref_vals, _ = torch.topk(logits, top_k, dim=1)
    indices = torch.full((batch_size, top_k), -7, dtype=torch.int32, device=_DEV)
    kv = torch.full((batch_size,), n_valid, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv, indices, max_seq_len=n_valid, deterministic=deterministic)
    torch.cuda.synchronize()
    assert int((indices == -7).sum()) == 0, "unwritten output slots"
    assert torch.isposinf(logits.gather(1, indices.long())).any(dim=1).all(), "+inf dropped"
    _check_exact(logits, indices, n_valid, ref_vals)


def _run_varlen_case(kv, next_n, cr, top_k, seed, with_values=False):
    """Build a per-row-poisoned varlen batch, run run_varlen, verify every
    row against its own n_r (production formula) — short rows included."""
    rows = len(kv) * next_n
    n_r = [(kv[r // next_n] - next_n + (r % next_n) + 1) // cr for r in range(rows)]
    npad = (max(n_r) + 63) // 64 * 64
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    logits = torch.randn((rows, npad), generator=gen, dtype=torch.float32, device=_DEV) - 2.0
    n = torch.tensor(n_r, dtype=torch.int64, device=_DEV)
    logits[torch.arange(npad, device=_DEV) >= n.unsqueeze(1)] = 3e38  # past each row's OWN n_r
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = (
        torch.full((rows, top_k), 7.0, dtype=torch.float32, device=_DEV) if with_values else None
    )
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=cr,
        values=values,
    )
    torch.cuda.synchronize()
    _check_varlen_rows(logits, indices, n, values)


def _check_varlen_rows(logits, indices, n, values=None):
    """Check every row against its own length ``n[r]``. A row with ``n[r] <= K``
    holds the identity 0..n-1 and then -1 (values: its scores, then the fp32
    minimum); a longer row holds K unique indices below ``n[r]`` whose scores
    are its exact Top-K (values: the gathered scores)."""
    rows, top_k = indices.shape
    idx = indices.to(torch.int64)
    slot = torch.arange(top_k, device=idx.device)
    short = (n <= top_k).unsqueeze(1)
    head = slot < n.unsqueeze(1)
    sentinel = torch.iinfo(torch.int64).max
    ordered = torch.sort(torch.where(head, idx, sentinel), dim=1).values
    row = _first_row(short & head & (ordered != slot))
    assert row is None, f"row {row}: short row must be the identity"
    row = _first_row(short & ~head & (idx != -1))
    assert row is None, f"row {row}: short row must pad with -1"
    long_rows = ~short
    row = _first_row(long_rows & ((idx < 0) | (idx >= n.unsqueeze(1))))
    assert row is None, f"row {row}: index outside [0, n)"
    ordered = torch.sort(idx, dim=1).values
    row = _first_row(long_rows & (ordered[:, 1:] == ordered[:, :-1]))
    assert row is None, f"row {row}: duplicate indices"
    gathered = torch.gather(logits, 1, idx.clamp(min=0))
    if bool(long_rows.any()):
        past = torch.arange(logits.shape[1], device=logits.device) >= n.unsqueeze(1)
        ref = torch.topk(logits.masked_fill(past, float("-inf")), top_k, dim=1).values
        got = torch.sort(gathered + 0.0, dim=1, descending=True).values
        row = _first_row(long_rows & (got != torch.sort(ref + 0.0, dim=1, descending=True).values))
        assert row is None, f"row {row} inexact"
    if values is not None:
        fmin = torch.finfo(torch.float32).min
        width = min(top_k, logits.shape[1])
        prefix = torch.full_like(values, fmin)
        prefix[:, :width] = logits[:, :width]
        expected = torch.where(short, torch.where(head, prefix, fmin), gathered)
        row = _first_row(values != expected)
        assert row is None, f"row {row}: values mismatch"


def _reference_varlen_indices(logits, kv_lens, next_n, compress_ratio, top_k):
    """Build a simple torch reference for the hint-free varlen contract."""
    rows, width = logits.shape
    dev = logits.device
    row = torch.arange(rows, device=dev)
    lengths = kv_lens.to(device=dev, dtype=torch.int64)
    valid = (lengths[row // next_n] - next_n + row % next_n + 1).clamp(min=0) // compress_ratio
    valid = valid.clamp(max=width)
    # A stable sort ranks the columns past a row's window below its own -inf scores.
    past = torch.arange(width, device=dev) >= valid.unsqueeze(1)
    order = torch.sort(
        logits.masked_fill(past, float("-inf")), dim=1, descending=True, stable=True
    ).indices
    reference = torch.full((rows, top_k), -1, dtype=torch.int32, device=dev)
    reference[:, : min(top_k, width)] = order[:, :top_k].to(torch.int32)
    slot = torch.arange(top_k, device=dev)
    identity = torch.where(slot < valid.unsqueeze(1), slot, -1).to(torch.int32)
    return torch.where((valid <= top_k).unsqueeze(1), identity, reference)


@pytest.mark.parametrize(
    "kv,next_n,cr,top_k",
    [
        ([33000, 8200, 300], 1, 1, 512),  # v3.2-style heterogeneous + short row
        ([131075, 32800, 2000], 1, 4, 512),  # v4-style compressed index space
        ([9000, 5001], 2, 1, 512),  # MTP: n varies per row within a request
        ([65540], 4, 4, 1024),  # MTP: compressed-boundary-crossing rows
        ([40000, 7003], 3, 4, 512),  # MTP2 (next_n=3): unused in production
        # today, but the window formula must generalize
    ],
    ids=["cr1_hetero_short", "cr4_hetero_short", "cr1_mtp2", "cr4_mtp4", "cr4_mtp3"],
)
def test_selfsampling_topk_varlen(kv, next_n, cr, top_k):
    """Validate the hint-free per-row KV-length and MTP window contract."""
    _run_varlen_case(kv, next_n, cr, top_k, seed=sum(kv) + next_n + cr)


def test_selfsampling_topk_varlen_values():
    _run_varlen_case([40000, 1900], 2, 4, 512, seed=5, with_values=True)


def _order_keys(values):
    """The kernels' total order on fp32 (sign-aware bit key, +0.0 above -0.0), held in int64."""
    bits = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits | 0x80000000)


def _fill_tie_row(row, n, pattern, gen, top_k):
    """Rows whose K-th score sits in a tie class of most of the row (unwritten KV pages score 0)."""
    row[:n] = 0.0
    if pattern == "zero_prefix":  # generated tokens only at the end of the row
        tail = min(1500, n // 8)
        row[n - tail : n] = torch.randn(tail, generator=gen, device=_DEV)
    elif pattern == "few_above":  # a third of the top-K above the tie class, anywhere
        pos = torch.randperm(n, generator=gen, device=_DEV)[: top_k // 3]
        row[pos] = 1.0


@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "det"])
@pytest.mark.parametrize("pattern", ["equal", "zero_prefix", "few_above"])
@pytest.mark.parametrize(
    "kv,next_n,cr,top_k",
    [
        ([180000] * 8, 5, 1, 2048),  # one CTA per row
        ([180000], 5, 1, 2048),  # SPLIT: the last CTA runs the whole-row path
        ([180000] * 30, 5, 1, 2048),  # 150 rows: 512-thread CTAs
        # n = 150000 rows: the first index level's top bin (the smallest indices) is partial
        ([600001, 1048512], 2, 4, 512),
        ([1048512] * 16, 2, 4, 512),  # 4-CTA clusters: rank 0 runs the whole-row path
        ([1048512] * 32, 2, 4, 1024),  # 2-CTA clusters
    ],
    ids=[
        "k2048_rows40",
        "k2048_split",
        "k2048_rows150",
        "k512_cr4_split",
        "k512_clus4",
        "k1024_clus2",
    ],
)
def test_selfsampling_topk_varlen_tie_heavy_rows(kv, next_n, cr, top_k, pattern, deterministic):
    """A K-th score inside a tie class of most of the row (whole-row degenerate path): the
    default build returns the top-K values; the deterministic build returns the smallest
    tied indices, identically on every launch."""
    rows = len(kv) * next_n
    n_r = [(kv[r // next_n] - next_n + (r % next_n) + 1) // cr for r in range(rows)]
    npad = (max(n_r) + 63) // 64 * 64
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    logits = torch.full((rows, npad), 3e38, dtype=torch.float32, device=_DEV)
    for r in range(rows):
        _fill_tie_row(logits[r], n_r[r], pattern, gen, top_k)
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    launches = []
    for _ in range(2 if deterministic else 1):
        indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(
            logits, kv_lens, indices, next_n=next_n, compress_ratio=cr, deterministic=deterministic
        )
        launches.append(indices)
    torch.cuda.synchronize()
    if deterministic:
        assert torch.equal(launches[0], launches[1]), "deterministic launches differ"
    indices = launches[0]
    for r in range(rows):
        n = n_r[r]
        idx = indices[r].to(torch.int64)
        assert int(idx.min()) >= 0 and int(idx.max()) < n, f"row {r}: index out of range"
        assert int(torch.unique(idx).numel()) == top_k, f"row {r}: duplicate indices"
        ref = torch.sort(-_order_keys(logits[r, :n]), stable=True).indices[:top_k]
        if deterministic:
            assert torch.equal(torch.sort(idx).values, torch.sort(ref).values), (
                f"row {r}: not the smallest tied indices"
            )
        else:
            got = torch.sort(logits[r, idx] + 0.0, descending=True).values
            want = torch.sort(logits[r, ref] + 0.0, descending=True).values
            assert torch.equal(got, want), f"row {r} inexact"


def test_selfsampling_topk_varlen_det_tie_probe_ranges():
    """Keep deterministic ties when narrowing on either side of the probed key."""
    rows, k, envelope = 40, 2048, 180000
    short, long = 32768, 131072
    width = (envelope + 63) // 64 * 64
    logits = torch.full((rows, width), 3e38, dtype=torch.float32, device=_DEV)
    logits[::2, :short] = 0
    logits[::2, :short:32] = 1  # All 1024 probe lanes see a winner, fewer than K in total.
    logits[1::2, :long] = 0
    logits[1::2, 1:long:2] = 1  # The zero probes miss 65536 winners that exceed staging.
    limits = torch.tensor([short, long] * (rows // 2), dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, limits, out, max_seq_len=envelope, deterministic=True)
    for offset, n in enumerate((short, long)):
        ref = logits[offset, :n].argsort(descending=True, stable=True)[:k].sort().values
        got = out[offset::2].sort(dim=1).values
        assert torch.equal(got, ref.expand_as(got))


def test_selfsampling_topk_varlen_det_cluster_partial_score_bin():
    """The last occupied score bin in P6 can be partial even when its index is below 255."""
    rows, n, k = 64, 131072, 512
    logits = torch.full((rows, n), -2.0, dtype=torch.float32, device=_DEV)
    logits[:, 16] = -1.125
    logits[:, 32 : 32 + k + 1] = torch.finfo(logits.dtype).max
    # Ninety sampled groups and one unsampled winner still fit the crossing buffer.
    groups, _, stride, _ = ss_host._clus_env_samples(n, k, 2, rows, 8192, 256)
    starts = torch.arange(groups - 90, groups, device=_DEV) * (16 * stride)
    logits[1::2] = 0
    logits[1::2, (starts[:, None] + torch.arange(16, device=_DEV)).flatten()] = 1
    logits[1::2, 64] = 1
    limits = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, limits, out, max_seq_len=n, deterministic=True)
    for offset in (0, 1):
        expected = logits[offset].argsort(descending=True, stable=True)[:k].sort().values
        actual = out[offset::2].sort(dim=1).values
        assert torch.equal(actual, expected.expand_as(actual))


@pytest.mark.skipif(getSMVersion() != 100, reason="four-vector FP32 main tuning runs on SM100")
def test_selfsampling_topk_varlen_fp32_four_vector_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    rows, n, k = 64, 32783, 2048
    width = (n + 63) // 64 * 64
    logits = torch.full((rows, width), float("inf"), dtype=torch.float32, device=_DEV)
    logits[:, :n] = torch.arange(n, device=_DEV) * 257 % 65521
    logits[:, n // 4 * 4 - 1] = 1e6  # Last full float4.
    logits[:, n - 1] = 2e6  # Scalar tail.
    lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    device = ss_host._device()
    compile_main = Mock(wraps=device.get_compiled)
    monkeypatch.setattr(device, "get_compiled", compile_main)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {})
    ss_host.run_varlen(logits, lens, out, max_seq_len=n)
    compile_main.assert_called_once()
    tpl = compile_main.call_args.args[0]
    assert (tpl[0], tpl[1], tpl[5], tpl[-1]) == (1024, 4, False, 1)
    _check_exact(logits, out, n, logits[:, :n].topk(k).values)


def test_selfsampling_topk_varlen_fp16_cluster_prefix_probe():
    """A matching capacity probe must still verify the prefix before discarding any scores."""
    rows, n, k = 64, 131072, 512
    logits = torch.zeros((rows, n), dtype=torch.float16, device=_DEV)
    logits[:, -1500:] = 1.0
    # All rows match at the probe. Odd rows also have K higher scores inside the proposed prefix.
    logits[1::2, n // 2 : n // 2 + k] = 2.0
    # At this shape the sampler reads 16 scores every 768 columns. Only groups 32..63 differ.
    groups = torch.arange(32, 64, device=_DEV)[:, None] * 768 + torch.arange(16, device=_DEV)
    logits[2::4] = 0
    logits[2::4, groups.flatten()] = 1
    limits = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, limits, out, max_seq_len=n)
    _check_exact(logits, out, n, logits.topk(k, dim=1).values)


def test_selfsampling_topk_varlen_fp16_cluster_prefix_tail() -> None:
    """Keep the winner in the last full FP16 vector for every possible scalar-tail length."""
    rows, width, k = 64, 131072, 4
    tail_start = width - 8
    lengths = torch.arange(tail_start, width, device=_DEV, dtype=torch.int32).repeat_interleave(
        rows // 8
    )
    logits = torch.zeros((rows, width), dtype=torch.float16, device=_DEV)
    logits[:, tail_start - 4] = 2
    # For each tail length, half the rows also have a winner at the last valid position.
    logits[torch.arange(1, rows, 2, device=_DEV), lengths[1::2] - 1] = 3
    logits.masked_fill_(torch.arange(width, device=_DEV) >= lengths[:, None], float("inf"))
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, lengths, out, max_seq_len=width)
    props = torch.cuda.get_device_properties(logits.device)
    if (props.major, props.minor, props.multi_processor_count) == (10, 0, 148):
        key = _varlen_cache_key(rows, width, k, width, 1, 1, logits.get_device())
        launcher = ss_host._VARLEN_CACHE_FP16[key]
        assert isinstance(launcher, ss_host._LowpLauncher)
        assert launcher[0] == "clus" and launcher.cluster_size == 2
    _check_low_varlen_exact(logits, out, lengths.tolist())


@pytest.mark.parametrize("rest", ["distinct", "ties"])
@pytest.mark.parametrize(
    "rows,top_k",
    [(32, 2048), (2, 512)],
    ids=["k2048_rows32", "k512_split"],
)
def test_selfsampling_topk_varlen_det_ties_at_row_start(rows, top_k, rest):
    """Deterministic tie break inside the first index level's top bin.

    The K-th score is a tie class at the smallest indices [0, 400) of rows of n = 2^17 + 400
    (the rest below it, or tied with it too), and half of those 400 ties are wanted. The index
    range [2^32 - n, 2^32 - 1] is n wide, so its top bin of 1024 indices is partial: an index
    narrowing that wrapped its upper bound past 2^32 kept more ties than wanted and returned a
    launch-dependent set.
    """
    ties, need = 400, 200
    n = (1 << 17) + ties
    npad = (n + 63) // 64 * 64
    gen = torch.Generator(device=_DEV).manual_seed(n + top_k)
    logits = torch.full((rows, npad), 3e38, dtype=torch.float32, device=_DEV)
    for r in range(rows):
        if rest == "ties":
            logits[r, :n] = 0.0
        else:
            logits[r, :n] = -1.0 - torch.rand(n, generator=gen, device=_DEV)
        logits[r, :ties] = 0.0
        pos = ties + torch.randperm(n - ties, generator=gen, device=_DEV)[: top_k - need]
        logits[r, pos] = 1.0 + torch.rand(top_k - need, generator=gen, device=_DEV)
    kv_lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    launches = []
    for _ in range(2):
        indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(logits, kv_lens, indices, deterministic=True)
        launches.append(indices)
    torch.cuda.synchronize()
    assert torch.equal(launches[0], launches[1]), "deterministic launches differ"
    for r in range(rows):
        ref = torch.sort(-_order_keys(logits[r, :n]), stable=True).indices[:top_k]
        got = launches[0][r].to(torch.int64)
        assert torch.equal(torch.sort(got).values, torch.sort(ref).values), (
            f"row {r}: not the smallest tied indices"
        )


@pytest.mark.parametrize(
    "rows,base,step,top_k",
    [
        (16, 40000, 977, 1024),  # R=9 SPLIT + per-row TSH runtime gate (tsh_en=1)
        (200, 6000, 64, 512),  # BLK=512, SPLIT=False, non-big launch mode
    ],
    ids=["b16_tsh_split", "b200_nonsplit"],
)
def test_selfsampling_topk_varlen_launch_modes(rows, base, step, top_k):
    """Exercise the varlen kernel's other launch modes: the SPLIT + per-row
    TSH-floor runtime gate domain (16 <= b <= 74, k <= 1024) and the
    non-split wide-batch plan."""
    _run_varlen_case([base + step * i for i in range(rows)], 1, 1, top_k, seed=rows)


_WIDE_K = 512
_WIDE_WIDTH = 262144  # n / 4 > 32768: the streaming families, as in the decode arenas


def _wide_batch(rows, kind, seed):
    """Rows of mixed lengths (plain, spiky or tied scores), poisoned past each row's length."""
    gen = torch.Generator().manual_seed(seed)
    lengths = torch.randint(_WIDE_K // 2, _WIDE_WIDTH, (rows,), generator=gen)
    lengths[::7] = _WIDE_WIDTH
    lengths[3::11] = _WIDE_K
    x = torch.randn((rows, _WIDE_WIDTH), generator=gen) * 0.1
    for r in range(rows):
        n = int(lengths[r])
        if kind == "spiky" and r % 3 == 0 and n > 4 * _WIDE_K:
            pick = torch.randperm(n, generator=gen)[:300]
            x[r, pick] = 10.0 + torch.rand(300, generator=gen)
        elif kind == "spiky" and r % 3 == 1 and n > 16 * _WIDE_K:
            pick = torch.randperm(n, generator=gen)[:6000]
            x[r, pick] = 10.0 + torch.rand(6000, generator=gen)
        elif kind == "ties" and r % 2 == 0:
            x[r, :n] = torch.round(x[r, :n] * 16) / 16
        x[r, n:] = 3e38
    return x.to(_DEV), lengths.to(torch.int32).to(_DEV)


def _check_wide(logits, lengths, out):
    """Each row holds min(K, n) unique indices below its length n (the other
    slots negative) whose scores are the exact Top-K of its first n scores."""
    n = lengths.to(torch.int64).unsqueeze(1)
    idx = out.to(torch.int64)
    picked = idx >= 0
    row = _first_row(picked.sum(dim=1, keepdim=True) != n.clamp(max=_WIDE_K))
    assert row is None, f"row {row}: wrong number of indices"
    row = _first_row(picked & (idx >= n))
    assert row is None, f"row {row}: index past the row length"
    slot = torch.arange(idx.shape[1], device=idx.device)
    ordered = torch.sort(torch.where(picked, idx, -1 - slot), dim=1).values
    row = _first_row(ordered[:, 1:] == ordered[:, :-1])
    assert row is None, f"row {row}: duplicate indices"
    past = torch.arange(logits.shape[1], device=logits.device) >= n
    want = torch.topk(logits.masked_fill(past, float("-inf")), _WIDE_K, dim=1).values
    got = torch.gather(logits, 1, idx.clamp(min=0)).masked_fill(~picked, float("-inf"))
    row = _first_row(torch.sort(got, dim=1, descending=True).values != want)
    assert row is None, f"row {row}: inexact Top-K"


@pytest.mark.parametrize("rows", [296])
@pytest.mark.parametrize("kind", ["spiky", "ties"])
def test_selfsampling_topk_varlen_wide_cta(monkeypatch, rows, kind):
    """With wide_cta_rows, 149..296 varlen rows run gvr_main as one 1,024-thread CTA per row and
    select the exact Top-K, as the default 512-thread plan does (eager and CUDA-graph replay)."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as ss_dev

    logits, lengths = _wide_batch(rows, kind, seed=rows)
    blocks = []
    compiled = ss_dev.get_compiled

    def spy(tpl, *args, **kwargs):
        blocks.append(tpl[0])
        return compiled(tpl, *args, **kwargs)

    monkeypatch.setattr(ss_dev, "get_compiled", spy)
    for wide_cta_rows in (False, True):
        ss_host._VARLEN_CACHE.clear()
        blocks.clear()
        out = torch.full((rows, _WIDE_K), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(
            logits,
            lengths,
            out,
            next_n=1,
            compress_ratio=1,
            max_seq_len=_WIDE_WIDTH,
            wide_cta_rows=wide_cta_rows,
        )
        torch.cuda.synchronize()
        assert blocks == ([1024] if wide_cta_rows else [512]), (wide_cta_rows, blocks)
        _check_wide(logits, lengths, out)
    graph = torch.cuda.CUDAGraph()
    out = torch.empty((rows, _WIDE_K), dtype=torch.int32, device=_DEV)
    with torch.cuda.graph(graph):
        ss_host.run_varlen(
            logits,
            lengths,
            out,
            next_n=1,
            compress_ratio=1,
            max_seq_len=_WIDE_WIDTH,
            wide_cta_rows=True,
        )
    fresh, _ = _wide_batch(rows, kind, seed=rows + 1)
    logits.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    _check_wide(logits, lengths, out)
    ss_host._VARLEN_CACHE.clear()


def test_selfsampling_topk_varlen_zero_kv_slot():
    """Padded / evicted CUDA-graph request slots can carry kv_len < next_n
    (even 0): the engine must emit the empty short row (all -1), not raise —
    mixed with live MTP rows of another request in the same launch."""
    gen = torch.Generator(device=_DEV).manual_seed(9)
    logits = torch.randn((8, 8192), generator=gen, dtype=torch.float32, device=_DEV) - 2.0
    kv_lens = torch.tensor([0, 8192], dtype=torch.int32, device=_DEV)
    indices = torch.full((8, 512), -7, dtype=torch.int32, device=_DEV)
    for r in range(4, 8):
        n = 8192 - 4 + (r - 4) + 1
        logits[r, n:] = 3e38
    ss_host.run_varlen(logits, kv_lens, indices, next_n=4, compress_ratio=1)
    torch.cuda.synchronize()
    assert bool((indices[:4] == -1).all()), "kv=0 rows must be all -1"
    for r in range(4, 8):
        n = 8192 - 4 + (r - 4) + 1
        idx = indices[r].to(torch.int64)
        assert int(idx.min()) >= 0 and int(idx.max()) < n
        ref = torch.topk(logits[r, :n], 512).values
        got = torch.sort(torch.gather(logits[r], 0, idx) + 0.0, descending=True).values
        assert torch.equal(got, torch.sort(ref + 0.0, descending=True).values)


def test_selfsampling_topk_varlen_guards():
    logits = torch.randn((2, 8192), dtype=torch.float32, device=_DEV)
    indices = torch.zeros((2, 512), dtype=torch.int32, device=_DEV)
    kv = torch.tensor([8192, 8192], dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="kv_lens length"):
        ss_host.run_varlen(logits, kv[:1], indices)
    with pytest.raises(RuntimeError, match="not divisible"):
        ss_host.run_varlen(logits, kv, indices, next_n=3)
    with pytest.raises(RuntimeError, match="compress_ratio"):
        ss_host.run_varlen(logits, kv, indices, compress_ratio=2)
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        ss_host.run_varlen(logits, kv.cpu(), indices)
    with pytest.raises(RuntimeError, match="num_rows"):
        # request-level-shaped indices under MTP: MUST be rejected (the
        # kernel grid comes from logits rows — silent OOB writes otherwise)
        ss_host.run_varlen(logits, kv[:1], indices[:1], next_n=2)
    with pytest.raises(RuntimeError, match="contiguous"):
        strided = torch.zeros((2, 2), dtype=torch.int32, device=_DEV)[:, 0]
        ss_host.run_varlen(logits, strided, indices)
    # every varlen build stores the output with 16-byte alignment assumed
    misaligned = torch.zeros(2 * 512 + 1, dtype=torch.int32, device=_DEV)[1:].view(2, 512)
    for lg in (logits, logits.to(torch.bfloat16)):
        with pytest.raises(RuntimeError, match="indices base must be 16-byte aligned"):
            ss_host.run_varlen(lg, kv, misaligned)


def test_selfsampling_topk_varlen_cuda_graph():
    """CUDA-graph safety of the in-kernel varlen engine: warm up, capture one
    launch with max_seq_len (capture-stable constant — no host reads, no JIT
    inside capture), then replay while kv_lens grows in place — including a
    row that crosses the n <= k short-path boundary INSIDE the graph and a
    row walking over the 131072 band edge."""
    rows, top_k, msl = 4, 512, 262144
    npad = msl
    logits = torch.randn((rows, npad), dtype=torch.float32, device=_DEV) - 2.0
    kv_lens = torch.tensor([100, 4099, 131070, 200000], dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)

    def refresh(step):
        kv = [100 + step * 137, 4099 + step * 977, 131070 + step, 200000 + step * 3]
        kv_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
        gen = torch.Generator(device=_DEV).manual_seed(1000 + step)
        logits.copy_(
            torch.randn((rows, npad), generator=gen, dtype=torch.float32, device=_DEV) - 2.0
        )
        for r in range(rows):
            n = min(kv[r], npad)
            logits[r, n:] = 3e38
        return kv

    refresh(0)
    ss_host.run_varlen(logits, kv_lens, indices, compress_ratio=1, max_seq_len=msl)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(logits, kv_lens, indices, compress_ratio=1, max_seq_len=msl)
    for step in range(1, 6):
        kv = refresh(step)
        indices.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        for r in range(rows):
            n = min(kv[r], npad)
            if n <= top_k:
                head = torch.sort(indices[r, :n].to(torch.int64)).values
                assert torch.equal(head, torch.arange(n, device=_DEV))
                assert bool((indices[r, n:] == -1).all())
            else:
                idx = indices[r].to(torch.int64)
                assert int(idx.min()) >= 0 and int(idx.max()) < n
                assert int(torch.unique(idx).numel()) == top_k
                ref = torch.topk(logits[r, :n], top_k).values
                got = torch.sort(torch.gather(logits[r], 0, idx) + 0.0, descending=True).values
                assert torch.equal(got, torch.sort(ref + 0.0, descending=True).values), (
                    f"replay step {step} row {r} inexact (n={n})"
                )


def test_selfsampling_topk_run_ws_explicit_workspace():
    """run_ws with a caller-owned workspace must agree with run()."""
    top_k, n_valid = 1024, 65536
    logits, pre_idx, indices, ref_vals = _make_case(2, n_valid, top_k, seed=7)
    ws = torch.zeros(ss_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    ss_host.run_ws(logits, pre_idx, n_valid, indices, ws)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)


def test_selfsampling_topk_guards():
    logits, pre_idx, indices, _ = _make_case(1, 8192, 512, seed=3)
    with pytest.raises(RuntimeError, match="float32"):
        ss_host.run(logits.to(torch.bfloat16), pre_idx, 8192, indices)
    with pytest.raises(RuntimeError, match="non-negative"):
        ss_host.run(logits, pre_idx, -1, indices)
    with pytest.raises(RuntimeError, match="batch dims"):
        ss_host.run(logits, pre_idx[:0], 8192, indices)


def test_selfsampling_route_large_batch_domain():
    """Production num_rows = max_batch_size * next_n can exceed the b<=1024
    range the plans were tuned on (e.g. 1024 * 4 = 4096 rows). route() is a
    pure function — assert the full domain stays well-formed up to 8192 rows."""
    for k in (512, 1024, 2048):
        for n in (k + 1, 4096, 65536, 262144):
            npad = (n + 63) // 64 * 64
            for b in (1536, 2048, 4096, 8192):
                r = ss_host.route(b, n, npad, k)
                assert r is not None and len(r) >= 2, (b, n, k, r)


def test_selfsampling_route_factorization():
    """Two-time-scale dispatch groundwork: route() must factor losslessly
    into route_static (constant on n-bands, freezable at capture time) and
    route_dynamic (the n-continuous scalars the per-row device engine will
    recompute) — recombining them reproduces route() exactly. CPU-only."""
    npad = 1 << 20
    checked = 0
    for b in (1, 8, 16, 64, 148, 296, 1024):
        for k in (512, 1024, 2048):
            ns = set()
            for c in (
                2 * k,
                3 * k,
                4 * k + 64,
                2560,
                4096,
                8192,
                12288,
                16384,
                4 * 1024,
                4 * 4096,
                4 * 32768,
                65536,
                131072,
                262144,
            ):
                ns.update(v for v in range(c - 4, c + 5) if k < v <= npad)
            ns.update(range(k + 1, npad + 1, 4999))
            s = 12345
            for _ in range(400):
                s = (s * 1103515245 + 12345) % (1 << 31)
                ns.add(k + 1 + s % (npad - k - 1))
            for n in sorted(ns):
                assert ss_host.route_split(b, n, npad, k) == ss_host.route(b, n, npad, k), (
                    b,
                    n,
                    k,
                )
                checked += 1
    assert checked > 10_000


def test_selfsampling_route_bands_contiguous():
    """route_bands must tile the envelope contiguously with n-free static fields."""
    bands = ss_host.route_bands(8, 262144, 1024)
    assert bands[0][0] == 1025 and bands[-1][1] == 262144
    for (_, h1, _), (l2, _, _) in zip(bands, bands[1:]):
        assert l2 == h1 + 1
    for _, _, st in bands:
        for f in ss_host._DYN_RT[st["kernel"]]:
            assert f not in st["rt"]


def test_selfsampling_dispatch_is_pure_and_total():
    """route(b, n, npad, k) must return a plan for every in-envelope shape."""
    for k in (512, 1024, 2048):
        for n in (k + 1, 4111, 65536, 131075, 131076, 262144):
            npad = (n + 63) // 64 * 64
            r = ss_host.route(4, n, npad, k)
            assert r["kernel"] in ("main", "reg", "clus", "reg_clus")
            assert r["block"] >= 128 and r["grid"][0] >= 1


def test_selfsampling_route_4k_8k_register_rungs() -> None:
    """Check register launch geometry, boundary tails and histogram layout."""
    for k in (512, 1024, 2048):
        for n in (4100, 6144, 8192, 8195):
            npad = (n + 63) // 64 * 64
            for b in (1, 64, 148):
                r = ss_host.route(b, n, npad, k)
                want = (512, 3, 1) if k == 2048 and n <= 6144 else (1024, 2, 1)
                assert r["kernel"] == "reg" and tuple(r["tpl"][:3]) == want, (b, n, k, r)
                assert r["tpl"][7] == 2 * ss_host.NB
            for b in (149, 160, 256, 296, 297):
                r = ss_host.route(b, n, npad, k)
                want = (512, 3, 2) if n <= 6144 else (512, 4, 2)
                assert r["kernel"] == "reg" and tuple(r["tpl"][:3]) == want, (b, n, k, r)
                assert r["tpl"][7] == ss_host.NB
        lower_edge = {
            512: ("regimg", (1024, 1, 2)),
            1024: ("reg", (1024, 1, 1)),
            2048: ("reg", (512, 2, 1)),
        }
        lo = ss_host.route(64, 4099, 4160, k)
        assert (lo["kernel"], tuple(lo["tpl"][:3])) == lower_edge[k]
        assert tuple(ss_host.route(160, 4099, 4160, k)["tpl"][:3]) == (512, 2, 4)
        hi = ss_host.route(64, 8196, 8256, k)
        assert hi["kernel"] == "reg" and tuple(hi["tpl"][:3]) == (1024, 3, 1)
        mid_hi = ss_host.route(160, 8196, 8256, k)
        assert mid_hi["kernel"] == "reg" and tuple(mid_hi["tpl"][:3]) == (512, 5, 2)
    for k in (512, 1024, 2048):
        for b in (1, 148, 149, 296, 297, 1024):
            for n in range(k + 1, 16385, 97):
                npad = (n + 63) // 64 * 64
                r = ss_host.route(b, n, npad, k)
                if r["kernel"] in ("reg", "regimg"):
                    assert r["rt"]["QC"] == 160, (b, n, k)
                    assert r["rt"]["IMGOFF"] == r["tpl"][7], (
                        b,
                        n,
                        k,
                        r["rt"]["IMGOFF"],
                        r["tpl"][7],
                    )
                    scratch = 2 * r["rt"]["CMP"]
                    if r["kernel"] == "regimg":
                        scratch = max(scratch, (n + 3) & ~3)
                    assert r["smem"] == (r["tpl"][7] + scratch) * 4, (b, n, k, r)


def test_selfsampling_register_rungs_follow_available_sms() -> None:
    """Only register wave boundaries follow the available SM count."""
    for num_sms in (148, 160, 208):
        for k in (512, 1024, 2048):
            n, npad = 8195, 8256
            wide = ss_host.route(num_sms, n, npad, k, num_sms)
            assert wide["kernel"] == "reg"
            assert tuple(wide["tpl"][:3]) == (1024, 2, 1)
            for rows in (num_sms + 1, 2 * num_sms):
                mid = ss_host.route(rows, n, npad, k, num_sms)
                assert mid["kernel"] == "reg"
                assert tuple(mid["tpl"][:3]) == (512, 4, 2)
            tall = ss_host.route(2 * num_sms + 1, n, npad, k, num_sms)
            assert tall["kernel"] == "reg"
            assert tuple(tall["tpl"][:3]) == (512, 4, 2)

            n, npad = 12288, 12288
            wide = ss_host.route(num_sms, n, npad, k, num_sms)
            assert wide["kernel"] == "reg"
            assert tuple(wide["tpl"][:3]) == (1024, 3, 1)
            mid = ss_host.route(num_sms + 1, n, npad, k, num_sms)
            assert mid["kernel"] == "reg"
            assert tuple(mid["tpl"][:3]) == (512, 6, 2)

        # Streaming and clustered-register tuning is intentionally invariant.
        for rows, n, k, family in (
            (52, 32768, 1024, "reg_clus"),
            (32, 262144, 1024, "clus"),
            (192, 131072, 2048, "main"),
            (320, 131072, 2048, "main"),
        ):
            baseline = ss_host.route(rows, n, n, k, 148)
            assert baseline["kernel"] == family
            assert ss_host.route(rows, n, n, k, num_sms) == baseline

        # The default preserves the 148-SM B200 behavior exactly.
        for rows in (148, 149, 296, 297):
            assert ss_host.route(rows, 8195, 8256, 1024) == ss_host.route(
                rows, 8195, 8256, 1024, 148
            )


def test_selfsampling_route_12k_register_coverage() -> None:
    """The 12K register envelope covers both architectures and all batch sizes."""
    for sm_version in (100, 103):
        for num_sms in (148, 160, 208):
            for k in (512, 1024, 2048):
                for rows in (
                    1,
                    num_sms,
                    num_sms + 1,
                    2 * num_sms,
                    2 * num_sms + 1,
                    512,
                    768,
                    1024,
                    1280,
                    2048,
                    8192,
                ):
                    for n in (8196, 10240, 12287, 12288):
                        for det in (False, True):
                            npad = (n + 63) // 64 * 64
                            plan = ss_host.route(rows, n, npad, k, num_sms, sm_version, det)
                            assert plan["kernel"] == "reg", (rows, n, k, plan)
                            assert plan["grid"] == (rows, 1) and plan["cluster"] == 1
                            assert not plan["ws"]
                            assert plan["tpl"][0] * plan["tpl"][1] >= n // 4
                            if det:
                                assert plan["tpl"][1] <= 8

                # K=2048 also retains a float4 rung through its three scalar tails.
                for n in (12289, 12290, 12291, 12292):
                    plan = ss_host.route(8192, n, 12352, k, num_sms, sm_version)
                    family = "reg" if k == 2048 and n <= 12291 else "main"
                    assert plan["kernel"] == family, (n, k, plan)


def test_selfsampling_route_sms_factorization() -> None:
    """The factored route preserves topology-dependent register plans."""
    for num_sms in (148, 160, 208):
        for rows in (num_sms, num_sms + 1, 2 * num_sms, 2 * num_sms + 1):
            for n in (4100, 8195, 12288, 12289, 12292, 131072):
                for k in (512, 1024, 2048):
                    npad = (n + 63) // 64 * 64
                    assert ss_host.route_split(rows, n, npad, k, num_sms) == ss_host.route(
                        rows, n, npad, k, num_sms
                    )


def test_selfsampling_route_sm103_large_batch_k2048_register_rung() -> None:
    """SM100 and SM103 share the large-batch K=2048 register launch geometry."""
    sm100 = ss_host.route(512, 8192, 8192, 2048, 148)
    tuned = ss_host.route(512, 8192, 8192, 2048, 148, sm_version=103)
    assert sm100 == tuned
    assert tuned["kernel"] == "reg"
    assert tuned["tpl"] == (512, 4, 2, 1, True, True, False, 1024)
    assert ss_host.route(1024, 8192, 8192, 2048, 148, 103)["kernel"] == "reg"

    # Nearby K, batch and topology points agree across SM100 and SM103.
    for rows, top_k, num_sms, sm_version in (
        (512, 1024, 148, 103),
        (384, 2048, 148, 103),
        (448, 2048, 148, 103),
        (1025, 2048, 148, 103),
        (512, 2048, 160, 103),
        (512, 2048, 148, 100),
    ):
        assert ss_host.route(rows, 8192, 8192, top_k, num_sms, sm_version) == ss_host.route(
            rows, 8192, 8192, top_k, num_sms
        )

    assert ss_host.route_split(512, 8192, 8192, 2048, 148, 103) == tuned

    for sm_version in (100, 103):
        for n, expected in (
            (4099, (512, 2, 4)),
            (4100, (256, 5, 4)),
            (4111, (256, 5, 4)),
            (6144, (512, 3, 2)),
            (8192, (512, 4, 2)),
            (8195, (512, 4, 2)),
            (8196, (512, 5, 2)),
        ):
            npad = (n + 63) // 64 * 64
            plan = ss_host.route(512, n, npad, 2048, 148, sm_version)
            assert plan["kernel"] == "reg"
            assert tuple(plan["tpl"][:3]) == expected, (n, sm_version, plan)


def test_selfsampling_wave_budget_per_target() -> None:
    """Blackwell keeps the 148-SM streaming and clustered wave budget on every SKU; Hopper
    sizes those waves by its own SM count."""
    assert ss_host.SUPPORTED_SM_VERSIONS == (90, 100, 103, 107)
    for num_sms in (132, 148, 160):
        assert ss_host.wave_sms(num_sms, 100) == 148
        assert ss_host.wave_sms(num_sms, 103) == 148
        assert ss_host.wave_sms(num_sms, 90) == num_sms
        assert ss_host.wave_sms(num_sms, 107) == 148
        assert ss_host._prefill_wave_sms(num_sms, 107) == num_sms
    # one deep single-row slab: a split CTA per SM of the target
    assert ss_host.route(1, 1 << 20, 1 << 20, 1024, 132, 90)["rt"]["R"] == 132
    assert ss_host.route(1, 1 << 20, 1 << 20, 1024, 160, 103)["rt"]["R"] == 148


def test_selfsampling_hopper_split_plans_fit_one_wave() -> None:
    """On a 132-SM Hopper every plan that splits a row over CTAs launches at most one CTA
    per SM, and the factored route stays lossless."""
    num_sms = 132
    for b in (1, 2, 3, 4, 8, 15, 16, 31, 32, 33, 66, 67, 132):
        for k in (512, 1024, 2048):
            for n in (16400, 32768, 65536, 131072, 262144, 1 << 20):
                plan = ss_host.route(b, n, n, k, num_sms, 90)
                split = (
                    plan["rt"]["R"]
                    if plan["kernel"] == "main"
                    else plan["cluster"]
                    if plan["kernel"] in ("clus", "reg_clus")
                    else 1
                )
                if split > 1:
                    assert b * split <= num_sms, (b, n, k, plan)
                assert ss_host.route_split(b, n, n, k, num_sms, 90) == plan


def test_selfsampling_hopper_clusters_are_coresident() -> None:
    """Hopper clustered plans launch no more clusters than the GPU co-schedules (H100 / H200 SXM:
    132 SMs, H20: 78 SMs); Blackwell keeps its tuned cluster rungs (32 rows of 4-CTA clusters)."""
    assert ss_host.cluster_fits(4, 30, 132, 90) and not ss_host.cluster_fits(4, 32, 132, 90)
    assert ss_host.cluster_fits(4, 15, 78, 90) and not ss_host.cluster_fits(4, 16, 78, 90)
    assert ss_host.cluster_fits(12, 1, 78, 90) and not ss_host.cluster_fits(16, 1, 78, 90)
    # other Hopper SM counts scale the 132-SM row and launch no non-portable clusters
    assert ss_host.cluster_fits(8, 12, 114, 90) and not ss_host.cluster_fits(8, 13, 114, 90)
    assert not ss_host.cluster_fits(10, 1, 114, 90)
    assert ss_host.cluster_fits(4, 32, 148, 100) and ss_host.cluster_fits(4, 32, 148, 103)
    assert ss_host.cluster_fits(1, 1024, 132, 90)  # a single CTA is no cluster
    for num_sms in (132, 78):
        for b in (1, 2, 4, 8, 15, 16, 30, 31, 32, 33, 64):
            for k in (512, 1024, 2048):
                for n in (32771, 32783, 65539, 131075, 163775, 262127):
                    for dtype in (None, torch.bfloat16, torch.float16):
                        plan = (
                            ss_host.route(b, n, n, k, num_sms, 90)
                            if dtype is None
                            else ss_host._route_16bit(b, n, n, k, num_sms, 90, dtype=dtype)
                        )
                        if plan["kernel"] in ("clus", "reg_clus"):
                            assert ss_host.cluster_fits(plan["cluster"], b, num_sms, 90), (
                                num_sms,
                                b,
                                n,
                                k,
                                plan,
                            )
    assert ss_host.route(32, 32771, 32832, 1024, 148, 100)["cluster"] == 4
    # FP16 code-radix register clusters: Hopper takes the first geometry that fits, Blackwell its
    # first preference (32 rows of 4-CTA clusters, 8 rows of 10-CTA clusters)
    for num_sms in (132, 78):
        for b in (1, 2, 4, 8, 16, 32, 64):
            for k in (512, 1024, 2048):
                for n in (8195, 16387, 32771, 65539, 131075, 163775, 262127):
                    plan = ss_host._code_radix_cluster_plan_fp16(k, n, b, num_sms, 90)
                    if plan is not None:
                        assert ss_host.cluster_fits(plan[2], b, num_sms, 90), (
                            num_sms,
                            b,
                            n,
                            k,
                            plan,
                        )
    for b in (1, 8, 16, 32, 64):
        for k in (512, 1024, 2048):
            for n in (8195, 16387, 32771, 65539, 131075, 163775, 262127):
                first = next(ss_host._code_radix_cluster_plans_fp16(k, n, b, 148), None)
                assert ss_host._code_radix_cluster_plan_fp16(k, n, b, 148, 100) == first
    assert ss_host._code_radix_cluster_plan_fp16(1024, 32771, 32, 148, 100)[2] == 4
    assert ss_host._code_radix_cluster_plan_fp16(1024, 32771, 32, 132, 90)[2] == 2
    assert ss_host._code_radix_cluster_plan_fp16(2048, 163775, 8, 148, 100)[2] == 10
    assert ss_host._code_radix_cluster_plan_fp16(2048, 163775, 8, 132, 90)[2] == 5
    # K=2048: 32 rows of 4-CTA clusters do not co-reside on Hopper, so 16-bit rows that no 2-CTA
    # register cluster holds stream through 3-CTA clusters on 132 SMs and 2-CTA ones on the H20;
    # Blackwell keeps its plans
    for dtype in (torch.bfloat16, torch.float16):
        for n in (65551, 131087, 163775):
            for num_sms, cs in ((132, 3), (78, 2)):
                plan = ss_host._route_16bit(32, n, n, 2048, num_sms, 90, dtype=dtype)
                assert (plan["kernel"], plan["cluster"]) == ("clus", cs), (dtype, n, plan)
    for n in (65551, 131087, 163775):
        plan = ss_host._route_16bit(32, n, n, 2048, 148, 100, dtype=torch.bfloat16)
        assert plan["cluster"] == 4, (n, plan)


def test_selfsampling_hopper_three_cta_clusters() -> None:
    """132-SM Hopper parts co-schedule 39 three-CTA clusters but only 30 four-CTA ones, so 31- and
    32-row batches split a row over three CTAs rather than two where the third rank pays for its
    sample floor and merge: 16-bit K = 2048 rows, 16-bit K <= 1024 rows above 192K scores and FP32
    rows whose U=8 chunks deal evenly; FP16 K = 2048 code-radix clusters take three CTAs at 31-39
    rows. The H20 and Blackwell keep their clusters."""
    for b in (31, 32):
        for dtype in (torch.bfloat16, torch.float16):
            for k, n, cs in (
                (512, 131075, 2),
                (512, 262127, 3),
                (1024, 131075, 2),
                (1024, 262127, 3),
                (2048, 65551, 3),
                (2048, 163775, 3),
            ):
                plan = ss_host._route_16bit(b, n, n, k, 132, 90, dtype=dtype)
                assert (plan["kernel"], plan["cluster"]) == ("clus", cs), (b, dtype, k, n, plan)
        for k, n, cs in ((1024, 131075, 2), (512, 262127, 3), (1024, 262127, 3)):
            plan = ss_host.route(b, n, n, k, 132, 90)
            assert (plan["kernel"], plan["cluster"]) == ("clus", cs), (b, k, n, plan)
    assert (
        ss_host._route_16bit(33, 262127, 262127, 1024, 132, 90, dtype=torch.bfloat16)["cluster"]
        == 2
    )
    for b in (31, 39):
        assert ss_host._code_radix_cluster_plan_fp16(2048, 32783, b, 132, 90)[1:3] == (3, 3), b
        assert ss_host._code_radix_cluster_plan_fp16(2048, 65551, b, 132, 90)[1:3] == (6, 3), b
    assert ss_host._code_radix_cluster_plan_fp16(2048, 65551, 40, 132, 90)[2] == 2
    for num_sms, sm_version, cs in ((78, 90, 2), (148, 100, 4)):
        plan = ss_host._route_16bit(
            32, 163775, 163775, 2048, num_sms, sm_version, dtype=torch.bfloat16
        )
        assert plan["cluster"] == cs, (num_sms, plan)
        assert ss_host.route(32, 262127, 262127, 1024, num_sms, sm_version)["cluster"] == cs


def test_selfsampling_hopper_bf16_rows_past_coresident_register_clusters() -> None:
    """BF16 rows whose register clusters a Hopper GPU does not co-schedule (H20: 8 rows of 8-CTA
    clusters, any 16-CTA cluster) stream through 4-CTA clusters at K <= 1024 and take twice the
    vectors on half the CTAs at K = 2048 rather than the split main slab; 132-SM Hopper and
    Blackwell keep their 8-CTA register clusters."""
    bf16 = torch.bfloat16
    for k in (512, 1024):
        for b, n in ((8, 131075), (4, 262127), (1, 262127)):
            plan = ss_host._route_16bit(b, n, n, k, 78, 90, dtype=bf16)
            assert (plan["kernel"], plan["cluster"]) == ("clus", 4), (k, b, n, plan)
    for b, n, cs in ((8, 131087, 4), (4, 163775, 8), (1, 163775, 8)):
        plan = ss_host._route_16bit(b, n, n, 2048, 78, 90, dtype=bf16)
        assert (plan["kernel"], plan["tpl"]) == ("reg_clus", (ss_host.BLKC, 4, cs, 2048)), (b, n)
    for k, n in ((512, 131075), (1024, 131075), (2048, 131087)):
        for num_sms, sm_version in ((132, 90), (148, 100)):
            plan = ss_host._route_16bit(8, n, n, k, num_sms, sm_version, dtype=bf16)
            assert plan["tpl"] == (ss_host.BLKC, 2, 8, k), (k, num_sms, plan)


def test_selfsampling_hopper_wide_slab_from_sm_count_threshold() -> None:
    """Hopper streams the K = 512 rows of batches beyond two waves with 512-thread slabs from 64K
    scores per row on 132 SMs and from 128K on the 78-SM H20 (BF16 K = 1024 batches that read
    their survivors from registers start at 128K on both); Blackwell keeps 256 threads."""
    assert ss_host._wide_slab(512, 65538, 512, 132, 90)
    assert not ss_host._wide_slab(512, 65538, 512, 78, 90)
    assert ss_host._wide_slab(512, 131075, 512, 78, 90)
    assert ss_host._wide_slab(156, 65538, 512, 78, 90)  # two waves
    assert not ss_host._wide_slab(512, 131075, 512, 148, 100)
    for n, wide in ((65538, False), (131075, True), (262127, True)):
        npad = (n + 63) // 64 * 64
        for rows in (512, 1024):
            plan = ss_host.route_streaming(rows, n, npad, 512, True, 78, 90)
            assert (plan["tpl"][0] == 512) is wide, (n, rows, plan["tpl"])
            for dtype in (torch.bfloat16, torch.float16):
                plan = ss_host._route_streaming_16bit(rows, n, npad, 512, True, dtype, 78, 90)
                assert (plan["tpl"][0] == 512) is wide, (n, rows, dtype, plan["tpl"])
            assert ss_host.route_streaming(rows, n, npad, 512, True, 132, 90)["tpl"][0] == 512


def _record_compile_requests(monkeypatch) -> list:
    """Route the launchers' compile requests (device module and tall-batch engine) to a recorder
    that returns no-op kernels."""
    requests = []

    def recording(real):
        class Recording:
            def __getattr__(self, name: str):
                if not name.startswith("get_compiled"):
                    return getattr(real, name)

                def compile_request(*args: object, **kwargs: object):
                    requests.append((name, kwargs))
                    return lambda *launch_args: None

                return compile_request

        return Recording

    monkeypatch.setattr(ss_host, "_device", recording(ss_host._device()))
    monkeypatch.setattr(ss_host, "_tallws", recording(ss_host._tallws()))
    for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, cache, {})
    return requests


def _without_tall_ws(monkeypatch) -> None:
    """Switch the tall-batch engine off, so the main-slab rules can be checked on the 132-SM
    Hopper shapes it serves."""
    monkeypatch.setattr(ss_host, "_tallws_gate", lambda *args: False)


def _varlen_plan(rows, n, k, num_sms, sm_version, dtype=torch.float32):
    npad = (n + 63) // 64 * 64
    return ss_host._varlen_launcher(
        rows, npad, k, n, 1, 4, num_sms, sm_version, dtype=dtype, device_index=0
    )


def test_selfsampling_bf16_partitioned_rows_cluster_on_blackwell_only(monkeypatch) -> None:
    """BF16 rows split over CTAs launch each row's parts as one cluster on Blackwell; Hopper
    launches them as plain CTAs (the cluster only co-schedules the parts, and 32 rows of 4-CTA
    clusters would take two waves there)."""
    requests = _record_compile_requests(monkeypatch)
    for rows in (8, 32):
        for (num_sms, sm_version), clustered in (((148, 100), True), ((132, 90), False)):
            requests.clear()
            _varlen_plan(rows, 8195, 1024, num_sms, sm_version, torch.bfloat16)
            partitioned = [kwargs for _, kwargs in requests if kwargs.get("pcw")]
            assert partitioned and partitioned[-1]["parts"] > 1, (rows, sm_version, requests)
            assert partitioned[-1]["pcw_cluster"] is clustered, (rows, sm_version, partitioned[-1])


def test_selfsampling_hopper_long_rows_sample_with_staging_headroom(monkeypatch) -> None:
    """Hopper samples the long rows of tall batches with the full staging headroom (aim 4K, which
    the kernel clamps to SCAP / 2): FP32 rows of 64K or more scores at K <= 1024 (2K below 128K
    at K = 512) and 16-bit rows of 128K or more at K = 1024, or of 64K or more for BF16 batches
    that read their survivors from registers, which keep the 256-thread slab below 128K.
    Blackwell keeps its plans."""
    _record_compile_requests(monkeypatch)
    _without_tall_ws(monkeypatch)  # it serves some 132-SM K <= 1024 shapes below

    def aim(rows, n, k, num_sms, sm_version, dtype):
        launcher = _varlen_plan(rows, n, k, num_sms, sm_version, dtype)
        assert launcher[0] == "main", (rows, n, k, dtype, launcher)
        return launcher[3][0]

    for rows in (256, 512, 1024):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for n in (131075, 262127):
                assert aim(rows, n, 1024, 132, 90, dtype) == 4096, (rows, n, dtype)
        assert aim(rows, 65539, 1024, 132, 90, torch.float32) == 4096
        assert aim(rows, 131075, 512, 132, 90, torch.float32) == 2048
        assert aim(rows, 65538, 512, 132, 90, torch.float32) == 1024
        regsel = rows > 4 * 132
        assert aim(rows, 65539, 1024, 132, 90, torch.bfloat16) == (4096 if regsel else 1408)
        assert aim(rows, 65539, 1024, 132, 90, torch.float16) == 1408
        for dtype in (torch.bfloat16, torch.float16):
            assert aim(rows, 131075, 512, 132, 90, dtype) == 768, (rows, dtype)

    def slab(rows, n, dtype, num_sms=132, sm_version=90):
        plan = ss_host._route_streaming_16bit(rows, n, n, 1024, True, dtype, num_sms, sm_version)
        return plan["tpl"][0]

    assert slab(1024, 65539, torch.bfloat16) == 256
    assert slab(1024, 65539, torch.float16) == slab(512, 65539, torch.bfloat16) == 512
    assert slab(1024, 131075, torch.bfloat16) == 512
    # Blackwell: only BF16 batches beyond two waves (256-thread slabs) raise the K=1024 target
    for dtype, expected in ((torch.float32, 1408), (torch.bfloat16, 2048), (torch.float16, 1408)):
        assert aim(512, 131075, 1024, 148, 100, dtype) == expected, dtype
    assert aim(256, 131075, 1024, 148, 100, torch.bfloat16) == 1408
    assert aim(512, 65538, 512, 148, 100, torch.float32) == 768
    assert slab(1024, 65539, torch.bfloat16, 148, 100) == slab(1024, 65539, torch.float16, 148, 100)


def test_selfsampling_split_k2048_rows_sample_with_one_factor(monkeypatch) -> None:
    """FP32 rows above K = 1024 split over CTAs sample with the same factor at every split: 32-row
    K=2048 batches split each row in two on the 78-SM H20 and in four on 132- and 148-SM GPUs."""
    _record_compile_requests(monkeypatch)

    def split_and_sfac(n, num_sms, sm_version):
        launcher = _varlen_plan(32, n, 2048, num_sms, sm_version, torch.float32)
        assert launcher[0] == "main", (n, num_sms, launcher)
        return launcher[2][5], launcher[3][1]

    for n in (32783, 65551, 131087, 163775):
        assert split_and_sfac(n, 78, 90) == (2, 48), n
    for n in (65551, 131087, 163775):
        assert split_and_sfac(n, 132, 90) == split_and_sfac(n, 148, 100) == (4, 48), n


def test_selfsampling_hopper_reads_shape_constants_at_run_time(monkeypatch) -> None:
    """Kernels that compile a shape constant in keep it at run time on Hopper where that is
    faster: the row stride of FP32 K=1024 register kernels in batches beyond two waves of rows
    above 4K scores, and K in BF16 K=512 main slabs. Blackwell compiles both in."""
    requests = _record_compile_requests(monkeypatch)

    def request(kernel, rows, n, k, num_sms, sm_version, dtype):
        for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16"):
            monkeypatch.setattr(ss_host, cache, {})
        requests.clear()
        _varlen_plan(rows, n, k, num_sms, sm_version, dtype)
        matching = [kwargs for name, kwargs in requests if name == kernel]
        assert matching, (kernel, rows, n, k, sm_version, requests)
        return matching[-1]

    def static_npad(rows, n, num_sms, sm_version):
        kwargs = request("get_compiled__reg", rows, n, 1024, num_sms, sm_version, torch.float32)
        return kwargs["static_npad"]

    for rows, n in ((512, 4099), (1024, 4099), (512, 8195), (1024, 8195)):
        assert static_npad(rows, n, 132, 90) is None, (rows, n)
        assert static_npad(rows, n, 148, 100) == (n + 63) // 64 * 64, (rows, n)
    for rows, n in ((256, 4099), (1024, 2051)):
        assert static_npad(rows, n, 132, 90) == (n + 63) // 64 * 64, (rows, n)

    def staged_k(rows, n, k, num_sms, sm_version):
        kwargs = request("get_compiled", rows, n, k, num_sms, sm_version, torch.bfloat16)
        return kwargs.get("staged_k", 0)

    for rows, n in ((512, 16387), (1024, 16387), (1024, 32771)):
        assert staged_k(rows, n, 512, 132, 90) == 0, (rows, n)
        assert staged_k(rows, n, 512, 148, 100) == 512, (rows, n)
        assert staged_k(rows, n, 1024, 132, 90) == 1024, (rows, n)


def test_selfsampling_hopper_fp16_wide_slabs_issue_samples_first(monkeypatch) -> None:
    """FP16 batches beyond two waves that Hopper streams on 512-thread slabs issue the sample
    loads before the row prologue (env_first) up to 48M scores per batch, the bound of p2.
    Blackwell keeps its rungs: 256-thread slabs, and 512-thread slabs of rows of 128K scores."""
    requests = _record_compile_requests(monkeypatch)
    _without_tall_ws(monkeypatch)  # it serves some 132-SM K <= 1024 shapes below

    def env_first(rows, n, k, num_sms, sm_version):
        monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
        requests.clear()
        _varlen_plan(rows, n, k, num_sms, sm_version, torch.float16)
        (kwargs,) = [kwargs for name, kwargs in requests if name == "get_compiled"]
        return kwargs.get("env_first", False)

    for k in (512, 1024):
        assert env_first(512, 65539, k, 132, 90), k
        assert not env_first(1024, 65539, k, 132, 90), k
        for rows in (512, 1024):
            assert not env_first(rows, 131075, k, 132, 90), (rows, k)
        assert env_first(512, 65539, k, 148, 100), k
        assert env_first(256, 131075, k, 148, 100), k


def test_selfsampling_hopper_fp16_skips_survivor_rereads(monkeypatch) -> None:
    """Hopper FP16 avoids re-reading staged survivors' values, which its L2 no longer holds:
    K = 2048 rows of 64K or more scores in batches beyond two waves take the 512-thread slab
    (which stages the values), and the 256-thread slabs of 132-SM parts skip the p2 pass. BF16,
    the H20 (Blackwell's DRAM bandwidth per SM) and Blackwell keep the p2 pass."""
    for n in (65551, 131087, 163775):
        npad = (n + 63) // 64 * 64
        for dtype, num_sms, sm_version, blk in (
            (torch.float16, 132, 90, 512),
            (torch.bfloat16, 132, 90, 256),
            (torch.float16, 148, 100, 256),
        ):
            plan = ss_host._route_streaming_16bit(
                512, n, npad, 2048, True, dtype, num_sms, sm_version
            )
            assert plan["tpl"][0] == blk, (n, dtype, sm_version, plan["tpl"])
    requests = _record_compile_requests(monkeypatch)
    _without_tall_ws(monkeypatch)  # it serves some 132-SM K = 2048 shapes below

    def p2(rows, n, k, num_sms, sm_version):
        monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
        requests.clear()
        _varlen_plan(rows, n, k, num_sms, sm_version, torch.float16)
        (kwargs,) = [kwargs for name, kwargs in requests if name == "get_compiled"]
        return kwargs.get("p2", False)

    for k, n in ((512, 32771), (1024, 32771), (2048, 32783)):
        assert not p2(512, n, k, 132, 90), (k, n)
        assert p2(512, n, k, 78, 90), (k, n)  # H20: Blackwell's bandwidth per SM
        assert p2(512, n, k, 148, 100), (k, n)
    assert p2(512, 65551, 2048, 132, 90)  # 512-thread slab, n x rows <= 48M scores


def test_selfsampling_hopper_fp16_ranks_survivors_per_warp(monkeypatch) -> None:
    """FP16 main slabs of 132-SM Hopper parts rank survivors per warp with a compile-time K and
    an smem-staged output row, as BF16 does, except in batches beyond two waves that keep the p2
    pass; one-wave batches of 16M scores or more on 512-thread slabs skip p2. The H20 and
    Blackwell keep their options."""
    requests = _record_compile_requests(monkeypatch)
    _without_tall_ws(monkeypatch)  # it serves some 132-SM K = 2048 shapes below

    def options(rows, n, k, num_sms, sm_version):
        monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
        requests.clear()
        _varlen_plan(rows, n, k, num_sms, sm_version, torch.float16)
        (kwargs,) = [kwargs for name, kwargs in requests if name == "get_compiled"]
        return kwargs.get("warp_rank", False), kwargs.get("staged_k", 0), kwargs.get("p2", False)

    assert options(512, 32783, 2048, 132, 90) == (True, 2048, False)
    assert options(128, 65551, 2048, 132, 90) == (True, 2048, True)  # below 16M scores
    assert options(256, 131075, 1024, 132, 90) == (True, 1024, False)
    for k, n in ((1024, 65539), (2048, 65551)):
        assert options(512, n, k, 132, 90) == (False, 0, True), (k, n)
    for num_sms, sm_version in ((78, 90), (148, 100)):
        assert options(256, 131075, 1024, num_sms, sm_version) == (False, 0, True), num_sms


def test_selfsampling_hopper_one_wave_row_pass_evicts_first(monkeypatch) -> None:
    """Main slabs of Hopper parts other than the H20 load their row pass L2 evict_first when every
    CTA of the batch is co-resident and the row holds 32 * K scores or more (128 * K at one CTA
    per SM) and at most 768 KB at two or more CTAs per SM, except on 256-thread K = 2048 slabs;
    BF16 rows that select from registers do so up to two waves. Other batches beyond one wave,
    the H20 and Blackwell keep plain loads."""
    requests = _record_compile_requests(monkeypatch)
    _without_tall_ws(monkeypatch)  # it serves some 132-SM K = 2048 shapes below

    def l2ef(rows, n, k, dtype, num_sms=132, sm_version=90):
        for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
            monkeypatch.setattr(ss_host, cache, {})
        requests.clear()
        _varlen_plan(rows, n, k, num_sms, sm_version, dtype)
        (kwargs,) = [kwargs for name, kwargs in requests if name == "get_compiled"]
        return kwargs.get("l2ef", False)

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        assert l2ef(256, 32771, 1024, dtype), dtype  # 32 * K
        assert l2ef(128, 131075, 1024, dtype), dtype  # one CTA per SM: 128 * K
        assert not l2ef(128, 65539, 1024, dtype), dtype
        assert not l2ef(256, 32783, 2048, dtype), dtype  # 16 * K
        assert not l2ef(1024, 131075, 1024, dtype), dtype  # beyond two waves
        for num_sms, sm_version in ((78, 90), (148, 100)):
            assert not l2ef(256, 131075, 1024, dtype, num_sms, sm_version), (dtype, num_sms)
    assert l2ef(512, 32771, 512, torch.float32)  # one wave of 256-thread slabs
    assert not l2ef(256, 262127, 1024, torch.float32)  # 1 MB rows
    assert l2ef(256, 262127, 1024, torch.bfloat16)  # 512 KB rows
    for dtype in (torch.float32, torch.bfloat16):
        assert not l2ef(512, 131087, 2048, dtype), dtype  # 256-thread K = 2048 slab
    # two waves: BF16 rows that select from registers (256-thread slabs) take it, rows on
    # 512-thread slabs re-read their survivors and do not
    assert l2ef(1024, 65539, 1024, torch.bfloat16)
    for dtype in (torch.bfloat16, torch.float16):
        assert not l2ef(512, 65539, 1024, dtype), dtype


def _succ_la(monkeypatch, requests, rows, n, k, dtype, num_sms=132, sm_version=90):
    for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, cache, {})
    requests.clear()
    _varlen_plan(rows, n, k, num_sms, sm_version, dtype)
    reg = [kwargs for name, kwargs in requests if name == "get_compiled__reg"]
    return reg[-1].get("succ_la", 0) if reg else None


def test_selfsampling_hopper_multiwave_lookahead(monkeypatch) -> None:
    """BF16 code-radix register plans of Hopper parts other than the H20 prefetch the row one wave
    of co-resident CTAs (SMs x minb) ahead when the batch is taller than that wave, except plans
    at the 32-register wall (blk x minb = 2048). One-wave batches, FP16, the H20 and Blackwell
    keep it off."""
    requests = _record_compile_requests(monkeypatch)
    for rows, n, k, wave in (
        (512, 16399, 2048, 264),
        (1024, 16399, 2048, 264),
        (1024, 8207, 2048, 528),
        (1024, 8195, 1024, 528),
        (1024, 8195, 512, 528),
    ):
        assert _succ_la(monkeypatch, requests, rows, n, k, torch.bfloat16) == wave, (rows, n, k)
        assert not _succ_la(monkeypatch, requests, rows, n, k, torch.float16), (rows, n, k)
        for num_sms, sm_version in ((78, 90), (148, 100)):
            assert not _succ_la(
                monkeypatch, requests, rows, n, k, torch.bfloat16, num_sms, sm_version
            ), (rows, n, k, num_sms)
    assert not _succ_la(monkeypatch, requests, 256, 16399, 2048, torch.bfloat16)  # one wave
    assert not _succ_la(monkeypatch, requests, 1057, 3000, 512, torch.bfloat16)  # blk x minb 2048


@pytest.mark.skipif(
    getSMVersion() != 90 or torch.cuda.get_device_properties(0).multi_processor_count != 132,
    reason="requires a 132-SM Hopper GPU (H100 / H200 SXM)",
)
@pytest.mark.parametrize(
    "rows,ncols,top_k,next_n,compress_ratio",
    [
        pytest.param(300, 16399, 2048, 1, 1, id="k2048_partial_wave"),
        pytest.param(600, 16399, 2048, 2, 1, id="k2048_mtp2"),
        pytest.param(600, 8195, 512, 1, 4, id="k512_cr4"),
        pytest.param(1024, 8195, 1024, 2, 4, id="k1024_mtp2"),
    ],
)
def test_selfsampling_hopper_multiwave_lookahead_exact(
    monkeypatch, rows: int, ncols: int, top_k: int, next_n: int, compress_ratio: int
) -> None:
    """Batches taller than one wave that prefetch the next wave's rows stay exact."""
    real = ss_host._device()
    requests = []

    class RecordingDevice:
        def __getattr__(self, name: str):
            attr = getattr(real, name)
            if not name.startswith("get_compiled"):
                return attr

            def compile_request(*args: object, **kwargs: object):
                requests.append((name, kwargs))
                return attr(*args, **kwargs)

            return compile_request

    monkeypatch.setattr(ss_host, "_device", RecordingDevice)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", {})
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, "ties", torch.bfloat16
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    assert any(kwargs.get("succ_la") for name, kwargs in requests if name == "get_compiled__reg")
    _check_low_varlen_exact(logits, indices, lengths)


def test_selfsampling_hopper_tall_batches_run_ws_engine(monkeypatch) -> None:
    """132-SM Hopper parts run tall decode batches on the persistent tall-batch engine: one launch
    of G = ceil(rows / R) CTAs of R = ceil(rows / 132) rows with the sampling ladder of K. A band
    of R, G and row length n (the envelope clamped to the row stride) admits it: at K = 2048 FP32
    rows of 32,768 scores on 64 CTAs or more and 16-bit rows of 65,536 on 128; below K = 2048, on
    128 CTAs or, with three or more rows per CTA, on 110: FP32 K = 1024 rows of 24,576, FP32 K = 512
    rows of 24,576 to 196,607 with two or more rows per CTA, and 16-bit rows of 98,304 with two or
    more rows per CTA or of 49,152 with four or more. Other K, deterministic mode, the H20 and
    Blackwell keep their plans; the FP32 warmup launches the engine once for all its row counts and
    the 16-bit warmup every requested row count."""
    requests = _record_compile_requests(monkeypatch)

    def launcher(rows, n, k, dtype, num_sms=132, sm_version=90, npad=None, det=False, next_n=1):
        for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
            monkeypatch.setattr(ss_host, cache, {})
        requests.clear()
        npad = (n + 63) // 64 * 64 if npad is None else npad
        return ss_host._varlen_launcher(
            rows, npad, k, n, next_n, 4, num_sms, sm_version, dtype=dtype, device_index=0, det=det
        )

    ladder = {512: (1024, 32, 0), 1024: (2048, 64, 0), 2048: (4096, 64, 1)}
    fp32, low = (torch.float32,), (torch.bfloat16, torch.float16)
    # (dtypes, K, rows, n, routed) at every edge of the bands: n, the FP32 K = 512 bound, R (1 up
    # to 132 rows, 2 from 133, 3 from 265, 4 from 397) and G (110 from 328 rows at R = 3 and from
    # 437 at R = 4, 128 from 255 rows at R = 2 and from 382 at R = 3)
    cases = [
        (fp32, 2048, 64, 32768, True),
        (fp32, 2048, 127, 32768, True),
        (fp32, 2048, 133, 32768, True),
        (fp32, 2048, 300, 32768, True),
        (fp32, 2048, 1024, 163775, True),
        (fp32, 2048, 128, 32767, False),
        (fp32, 2048, 63, 262127, False),
        (low, 2048, 128, 65536, True),
        (low, 2048, 255, 65536, True),
        (low, 2048, 382, 65536, True),
        (low, 2048, 1024, 163775, True),
        (low, 2048, 128, 65535, False),
        (low, 2048, 127, 262127, False),
        (low, 2048, 254, 262127, False),
        (low, 2048, 381, 262127, False),
        (fp32, 1024, 128, 24576, True),
        (fp32, 1024, 255, 24576, True),
        (fp32, 1024, 328, 24576, True),
        (fp32, 1024, 1024, 262127, True),
        (fp32, 1024, 127, 262127, False),
        (fp32, 1024, 254, 262127, False),
        (fp32, 1024, 327, 262127, False),
        (fp32, 1024, 1024, 24575, False),
        (fp32, 512, 255, 24576, True),
        (fp32, 512, 437, 196607, True),
        (fp32, 512, 1024, 196607, True),
        (fp32, 512, 128, 65538, False),
        (fp32, 512, 254, 65538, False),
        (fp32, 512, 436, 65538, False),
        (fp32, 512, 1024, 196608, False),
        (fp32, 512, 255, 24575, False),
    ]
    for k in (512, 1024):
        cases += [
            (low, k, 255, 98304, True),
            (low, k, 328, 98304, True),
            (low, k, 396, 98304, True),
            (low, k, 437, 49152, True),
            (low, k, 1024, 262127, True),
            (low, k, 128, 262127, False),
            (low, k, 254, 262127, False),
            (low, k, 255, 98303, False),
            (low, k, 327, 262127, False),
            (low, k, 396, 98303, False),
            (low, k, 436, 262127, False),
            (low, k, 437, 49151, False),
        ]
    for dtypes, k, rows, n, routed in cases:
        for dtype in dtypes:
            lc = launcher(rows, n, k, dtype)
            assert (lc[0] == "tallws") is routed, (dtype, k, rows, n, lc[0])
            if not routed:
                assert all(name != "get_compiled__tallws" for name, _ in requests)
                continue
            npad, grid = (n + 63) // 64 * 64, -(-rows // -(-rows // 132))
            assert lc[2] == (grid, npad, rows, *ladder[k]), (dtype, k, rows, n, lc[2])
            assert requests == [("get_compiled__tallws", {"next_n": 1, "cr_shift": 2})]
            assert launcher(rows, n, k, dtype, next_n=2)[0] == "tallws"
            assert requests == [("get_compiled__tallws", {"next_n": 2, "cr_shift": 2})]
            for profile in ((148, 100), (148, 103), (160, 103), (78, 90)):
                assert launcher(rows, n, k, dtype, *profile)[0] != "tallws", (dtype, k, profile)
                assert all(name != "get_compiled__tallws" for name, _ in requests)
            if dtype is torch.float32:
                assert launcher(rows, n, k, dtype, det=True)[0] != "tallws", (k, rows, n)
    # the row stride bounds the envelope
    assert launcher(512, 65551, 2048, torch.float32, npad=40000)[0] == "tallws"
    assert launcher(512, 65551, 2048, torch.bfloat16, npad=40000)[0] != "tallws"
    assert launcher(1024, 262127, 512, torch.float32, npad=196544)[0] == "tallws"

    # FP32 warmup launches one row count per engine: the first one the tall-batch engine serves
    profile = ss_host._pack_device_profile(132, 90)
    monkeypatch.setattr(ss_host, "_device_profile_key", lambda device: profile)
    monkeypatch.setattr(ss_host, "_VARLEN_WARMUP_DONE", set())
    launched = []
    monkeypatch.setattr(
        ss_host, "run_varlen", lambda logits, *a, **kw: launched.append(len(logits))
    )
    for cache in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, cache, {})
    for k, first in ((2048, 64), (512, 255)):
        launched.clear()
        ss_host.warmup_varlen(k, 65551, num_rows_list=(64, 264), row_stride=65600)
        assert [rows for rows in launched if rows >= first] == [first], (k, launched)
        for rows in (64, 264):
            family = ss_host._VARLEN_CACHE[(rows, 65600, k, 65551, 1, 1, profile)][0]
            assert (family == "tallws") is (rows >= first), (k, rows, family)
    # the 16-bit warmup launches every requested row count
    launched.clear()
    ss_host.warmup_varlen(
        1024, 65551, num_rows_list=(437, 512), row_stride=65600, dtype=torch.bfloat16
    )
    assert launched == [437, 512], launched


@pytest.mark.parametrize(
    "dtype,top_k,rows,ncols,next_n",
    [
        pytest.param(torch.float32, 2048, 400, 40000, 1, id="f32_r4"),
        pytest.param(torch.float32, 2048, 96, 40000, 1, id="f32_g96"),
        pytest.param(torch.bfloat16, 2048, 264, 65551, 2, id="bf16_mtp2"),
        pytest.param(torch.float16, 2048, 396, 65551, 1, id="f16_r3"),
        pytest.param(torch.float32, 1024, 330, 40000, 1, id="f32_k1024_r3"),
        pytest.param(torch.float32, 512, 264, 40000, 2, id="f32_k512_mtp2"),
        pytest.param(torch.bfloat16, 1024, 441, 65551, 1, id="bf16_k1024_r4_uneven"),
        pytest.param(torch.float16, 512, 264, 100000, 2, id="f16_k512_mtp2"),
        pytest.param(torch.float32, 1024, 128, 300007, 1, id="f32_k1024_long"),
        pytest.param(torch.float16, 512, 257, 300007, 1, id="f16_k512_long_uneven"),
        pytest.param(torch.bfloat16, 2048, 128, 300007, 1, id="bf16_long"),
    ],
)
def test_selfsampling_hopper_tall_ws_exact(
    monkeypatch, dtype: torch.dtype, top_k: int, rows: int, ncols: int, next_n: int
) -> None:
    """The tall-batch engine, with the 132-SM Hopper profile forced so any SM90 or SM100 GPU runs
    it (its CTAs never wait on each other), is exact at K = 512, 1024 and 2048 on mixed rows:
    random, ties, constant, more than K +inf, a -inf half, sparse high scores, high scores on
    exactly the sampled positions (the first windows then hold fewer than K scores and the row
    retries down to the floor), and a tie class at the sampled threshold (more survivors than
    staging slots, so the selection re-reads the row), under per-request windows (full, shortened,
    sampled and unsampled rows below the staging capacity, the short path, empty). Several rows
    per CTA carry the ring across rows, also when the rows do not split evenly over the CTAs, and
    rows of more than 262,144 scores gather their samples in several rounds. A warmed (16-bit) or
    once-launched (FP32) batch captures into a CUDA graph and replays exactly on new rows and
    lengths."""
    profile = ss_host._pack_device_profile(132, 90)
    monkeypatch.setattr(ss_host, "_device_profile_key", lambda device: profile)
    for name in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, name, {})
    for name in ("_VARLEN_WARMUP_DONE", "_VARLEN_WARMUP_DONE_BF16", "_VARLEN_WARMUP_DONE_FP16"):
        monkeypatch.setattr(ss_host, name, set())
    stride = (ncols + 63) // 64 * 64
    arena = torch.empty((rows, stride), dtype=dtype, device=_DEV)
    logits = arena[:, :ncols]
    kv_lens = torch.empty((rows // next_n,), dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    # the sampling ladder of these rows reads 8 scores every 512 (K = 2048: aim 4096, factor 64)
    # or every 256 (K = 1024: aim 2048, factor 64; K = 512: aim 1024, factor 32)
    step = 512 if top_k == 2048 else 256
    sampled = torch.arange(ncols // step, device=_DEV)[:, None] * step
    sampled = (sampled + torch.arange(8, device=_DEV)).flatten()

    def fill(seed: int) -> list[int]:
        generator = torch.Generator(device=_DEV).manual_seed(seed)
        data = torch.randn((rows, stride), generator=generator, device=_DEV)
        kind = (torch.arange(rows, device=_DEV) // next_n // 6) % 8
        positions = torch.randperm(ncols, generator=generator, device=_DEV)
        for pattern in range(1, 8):
            sel = (kind == pattern).nonzero().flatten()[:, None]
            if pattern == 1:
                data[sel] = (data[sel] * 2).round()
            elif pattern == 2:
                data[sel] = 0.5
            elif pattern == 3:
                data[sel, positions[: top_k + 5]] = float("inf")
            elif pattern == 4:
                data[sel, ncols // 2 :] = float("-inf")
            elif pattern == 7:
                data[sel] -= 5.0
                data[sel, positions[:15000]] = 0.0
                spread = torch.rand((sel.shape[0], 3000), generator=generator, device=_DEV)
                data[sel, positions[15000:18000]] = spread
            else:
                data[sel] -= 8.0
                spots = sampled if pattern == 5 else positions[: top_k + 10]
                high = torch.rand((sel.shape[0], spots.numel()), generator=generator, device=_DEV)
                data[sel, spots] = 20.0 + 30.0 * (pattern == 5) + 10.0 * high
        arena.copy_(data)
        windows = [ncols, ncols - 7, 5000, top_k + 1, top_k - 3, 0]
        kv = [windows[(request + seed) % len(windows)] for request in range(rows // next_n)]
        kv_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
        lengths = _bf16_varlen_lengths(kv, next_n, 1, ncols)
        for row, valid in enumerate(lengths):
            arena[row, valid:] = float("inf")
        return lengths

    options = {"next_n": next_n, "max_seq_len": ncols}
    assert not ss_host.varlen_ready(logits, indices, **options)
    if dtype is not torch.float32:
        # FP32 warmup also compiles every smaller batch's engine; the routing test covers it
        ss_host.warmup_varlen(
            top_k, ncols, next_n=next_n, num_rows_list=(rows,), row_stride=stride, dtype=dtype
        )
        assert ss_host.varlen_ready(logits, indices, **options)
    lengths = fill(0)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(logits, kv_lens, indices, values=values, **options)
    torch.cuda.synchronize()
    key = (rows, stride, top_k, ncols, next_n, 1)
    if dtype is not torch.float32:
        key += (torch.cuda.current_device(),)
    assert ss_host._varlen_cache_for(dtype)[(*key, profile)][0] == "tallws"
    _check_low_varlen_exact(logits, indices, lengths, values)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(logits, kv_lens, indices, **options)
    for seed in (1, 2):
        lengths = fill(seed)
        indices.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        _check_low_varlen_exact(logits, indices, lengths)


@pytest.mark.skipif(
    getSMVersion() != 90
    or torch.cuda.get_device_properties(0).multi_processor_count
    not in ss_host._HOPPER_CLUSTER_ROWS,
    reason="requires a Hopper GPU of a measured SM count (H100 / H200 SXM, H20)",
)
def test_selfsampling_hopper_cluster_table_within_device_occupancy() -> None:
    """The cluster rows of this GPU's SM count never exceed the clusters it co-schedules at one
    CTA per SM."""
    from cutlass.utils import HardwareInfo

    hardware = HardwareInfo(torch.cuda.current_device())
    num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    for cluster_size in range(2, 17):
        rows = ss_host.hopper_cluster_rows(cluster_size, num_sms)
        assert rows <= hardware.get_max_active_clusters(cluster_size), (cluster_size, rows)


def test_selfsampling_prefill_tiers_follow_wave() -> None:
    """Prefill tier bands and representative rows scale with the wave budget; Blackwell keys
    are unchanged and other budgets get their own keys."""
    assert ss_host._prefill_tier_rows(148) == (75, 149, 297)
    assert ss_host._prefill_tier_rows(132) == (67, 133, 265)
    for rows, tier in ((1, 0), (132, 0), (133, 1), (264, 1), (265, 2)):
        assert ss_host._prefill_tier(rows, 2048, 512, 132) == tier
    key = ss_host._prefill_cache_key(0, 512, 4096, "f32")
    assert ss_host._prefill_cache_key(0, 512, 4096, "f32", wave=148) == key
    assert ss_host._prefill_cache_key(0, 512, 4096, "f32", wave=132) != key


@pytest.mark.skipif(getSMVersion() not in (100, 103), reason="requires an SM100 or SM103 GPU")
def test_selfsampling_sm103_b512_k2048_cuda_graph() -> None:
    """Exercise the shared 148-SM SM100/SM103 plan through warmup and graph replay."""
    rows, n, npad, top_k = 512, 4111, 4160, 2048
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if properties.multi_processor_count != 148:
        pytest.skip("requires an SM100 or SM103 GPU with 148 SMs")
    plan = ss_host.route(
        rows,
        n,
        npad,
        top_k,
        properties.multi_processor_count,
        properties.major * 10 + properties.minor,
    )
    assert plan["kernel"] == "reg"
    assert tuple(plan["tpl"][:3]) == (256, 5, 4)

    ss_host.warmup_varlen(
        top_k,
        n,
        num_rows_list=(rows,),
        row_stride=npad,
    )
    generator = torch.Generator(device=_DEV).manual_seed(103_512_2048)
    logits = torch.randn((rows, npad), generator=generator, dtype=torch.float32, device=_DEV)
    kv_lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    kv_lens[1] = top_k - 5
    kv_lens[2] = 0
    output = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(logits, kv_lens, output, max_seq_len=n)
    key = _varlen_cache_key(rows, npad, top_k, n, 1, 1)
    assert ss_host._VARLEN_CACHE[key][0] == "reg"

    reference = _reference_varlen_indices(logits, kv_lens, 1, 1, top_k)
    for _ in range(2):
        output.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        for row in range(rows):
            if (reference[row] >= 0).any():
                got = logits[row, output[row].long().clamp_min(0)].sort().values
                want = logits[row, reference[row].long().clamp_min(0)].sort().values
                assert torch.equal(got, want), f"row {row} value multiset mismatch"
                assert torch.equal(output[row] < 0, reference[row] < 0)
            else:
                assert torch.equal(output[row], reference[row])


def test_selfsampling_device_profile_is_cached_per_device(monkeypatch) -> None:
    """The SM-count and architecture query is cold-path-only and cached."""
    profiles = {0: (160, 10, 0), 1: (148, 10, 3)}
    queries = []

    class Properties:
        def __init__(self, multi_processor_count: int, major: int, minor: int) -> None:
            self.multi_processor_count = multi_processor_count
            self.major = major
            self.minor = minor

    def get_device_properties(device: int) -> Properties:
        queries.append(device)
        return Properties(*profiles[device])

    monkeypatch.setattr(ss_host, "_DEVICE_PROFILE", {})
    monkeypatch.setattr(ss_host, "_get_device_properties", get_device_properties)
    assert ss_host._unpack_device_profile(ss_host._device_profile_key(0)) == (160, 100)
    assert ss_host._unpack_device_profile(ss_host._device_profile_key(1)) == (148, 103)
    profiles[0] = (148, 10, 3)
    assert ss_host._device_num_sms(0) == 160
    assert queries == [0, 1]


def test_selfsampling_launcher_cache_identity_includes_device_profile(monkeypatch) -> None:
    """Uniform and varlen launchers compiled for different profiles never alias."""

    class FakeCudaTensor:
        is_cuda = True

        def __init__(self, shape: tuple[int, int], dtype: torch.dtype) -> None:
            self.shape = shape
            self.dtype = dtype

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return 0

        def get_device(self) -> int:
            return 0

    current_profile = [148, 100]
    builds = []

    def build_launcher(
        batch_size: int,
        n_valid: int,
        npad: int,
        top_k: int,
        num_sms: int,
        sm_version: int,
    ) -> tuple:
        builds.append((batch_size, n_valid, npad, top_k, num_sms, sm_version))
        return (lambda *args: None, (), False)

    monkeypatch.setattr(ss_host, "_LAUNCH_CACHE", {})
    monkeypatch.setattr(
        ss_host,
        "_device_profile_key",
        lambda device: ss_host._pack_device_profile(*current_profile),
    )
    monkeypatch.setattr(ss_host, "_build_launcher", build_launcher)
    logits = FakeCudaTensor((160, 8192), torch.float32)
    pre_idx = FakeCudaTensor((160, 512), torch.int32)
    indices = FakeCudaTensor((160, 512), torch.int32)

    ss_host._run_impl(logits, pre_idx, 8192, indices, None)
    ss_host._run_impl(logits, pre_idx, 8192, indices, None)
    current_profile[1] = 103
    ss_host._run_impl(logits, pre_idx, 8192, indices, None)
    current_profile[:] = [160, 100]
    ss_host._run_impl(logits, pre_idx, 8192, indices, None)
    assert builds == [
        (160, 8192, 8192, 512, 148, 100),
        (160, 8192, 8192, 512, 148, 103),
        (160, 8192, 8192, 512, 160, 100),
    ]
    assert set(ss_host._LAUNCH_CACHE) == {
        (160, 8192, 8192, 512, ss_host._pack_device_profile(148, 100)),
        (160, 8192, 8192, 512, ss_host._pack_device_profile(148, 103)),
        (160, 8192, 8192, 512, ss_host._pack_device_profile(160, 100)),
    }

    shape = (160, 8192, 512, 8192, 1, 1)
    launcher_sm100 = ("sm100",)
    launcher_sm103 = ("sm103",)
    monkeypatch.setattr(
        ss_host,
        "_VARLEN_CACHE",
        {
            (*shape, ss_host._pack_device_profile(148, 100)): launcher_sm100,
            (*shape, ss_host._pack_device_profile(148, 103)): launcher_sm103,
        },
    )
    assert ss_host._varlen_launcher(*shape, num_sms=148) is launcher_sm100
    assert ss_host._varlen_launcher(*shape, num_sms=148, sm_version=103) is launcher_sm103


def test_selfsampling_topk_varlen_rejects_unsupported_dtype():
    """Unsupported float64 logits fail before compilation; bf16 and fp16 are native dtypes."""
    logits = torch.randn(1, 8192, device=_DEV, dtype=torch.float64)
    kv = torch.tensor([8000], dtype=torch.int32, device=_DEV)
    out = torch.empty(1, 512, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="float32, bfloat16 or float16"):
        ss_host.run_varlen(logits, kv, out, next_n=1, compress_ratio=4, max_seq_len=32768)


def test_selfsampling_topk_varlen_zero_window_rows():
    """CUDA-graph padding dummy rows: kv_lens < next_n makes every MTP-window
    row's valid length n <= 0. The kernel must clamp those rows onto the
    zero-work short path and pad-emit -1 for the whole row, while the normal
    request in the same batch stays exact."""
    torch.manual_seed(0)
    k, nn, cr, msl = 512, 4, 4, 40000
    kv = torch.tensor([msl, 1], dtype=torch.int32, device=_DEV)
    rows = kv.numel() * nn
    npad = (msl // cr + 63) // 64 * 64
    logits = torch.randn(rows, npad, dtype=torch.float32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl)
    torch.cuda.synchronize()
    assert (out[nn:] == -1).all().item(), "n<=0 rows must be fully -1-padded"
    for r in range(nn):
        n_r = (msl - nn + r + 1) // cr
        ref = torch.topk(logits[r, :n_r], k).values.sort().values
        got = logits[r].gather(0, out[r].long().clamp_min(0)).sort().values
        assert torch.equal(ref, got)


def test_selfsampling_warmup_row_stride_matches_arena():
    """warmup_varlen(row_stride=...) must compile the SAME launcher key the
    dispatch derives from a column-sliced arena view (row stride wider than
    the logical width, like the DSL paged-MQA arena's 256-element rounding).
    msl is chosen so 64-rounding != 256-rounding: with a mismatched warmup
    stride, capture below hits the loud not-compiled raise."""
    k, msl = 512, 8300
    stride = (msl + 255) // 256 * 256
    rows = 2
    ss_host.warmup_varlen(
        k, msl, compress_ratio=1, next_n=1, num_rows_list=(rows,), row_stride=stride
    )
    arena = torch.randn(rows, stride, dtype=torch.float32, device=_DEV)
    logits = arena[:, :msl]  # non-contiguous column slice, like serving
    kv = torch.full((rows,), msl, dtype=torch.int32, device=_DEV)
    out = torch.empty(rows, k, dtype=torch.int32, device=_DEV)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ss_host.run_varlen(logits, kv, out, max_seq_len=msl)
    g.replay()
    torch.cuda.synchronize()
    ref = torch.topk(arena[:, :msl], k, dim=1).values.sort(dim=1).values
    got = arena.gather(1, out.long().clamp_min(0)).sort(dim=1).values
    assert torch.equal(ref, got)


def test_selfsampling_varlen_regclus_parity_and_oracle():
    """The varlen launcher must admit the clustered register-resident family
    exactly where the free route picks it (route() parity tier 1), and the
    per-row varlen port must match the reference oracle on a heterogeneous
    batch: long rows, a short row (n <= k, in-kernel identity + -1 tail) and
    a zero-window row, under MTP row windows (next_n=4)."""
    k, msl_c, nn, cr = 1024, 131072, 4, 4
    npad = msl_c  # 256-aligned already
    assert ss_host.route(8, msl_c, npad, k)["kernel"] == "reg_clus"
    batch = 3
    rows = batch * nn
    torch.manual_seed(7)
    lg = torch.randn(rows, npad, dtype=torch.float32, device=_DEV)
    kv = torch.tensor([msl_c * cr, 900, nn - 1], dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl_c * cr)
    key = _varlen_cache_key(rows, npad, k, msl_c, nn, cr)
    if _routes_as_picked():
        assert ss_host._VARLEN_CACHE[key][0] == "reg_clus", ss_host._VARLEN_CACHE[key][0]
    torch.cuda.synchronize()
    ref = _reference_varlen_indices(lg, kv, nn, cr, k)
    for r in range(rows):
        if (ref[r] >= 0).any():
            row = lg[r].float()
            got = row[out[r].long().clamp_min(0)].sort().values
            want = row[ref[r].long().clamp_min(0)].sort().values
            assert torch.equal(got, want), f"row {r} value multiset mismatch"
            assert torch.equal(out[r] < 0, ref[r] < 0), f"row {r} pad mask mismatch"
        else:
            assert torch.equal(out[r], ref[r]), f"row {r} expected all -1"


def test_selfsampling_varlen_regclus_cuda_graph():
    """Cluster-family varlen engine must be CUDA-graph capturable: warmed
    engine, capture one launch, replay twice, tie-aware exact each time."""
    k, msl_c, cr = 1024, 131072, 4
    rows = 8
    torch.manual_seed(11)
    lg = torch.randn(rows, msl_c, dtype=torch.float32, device=_DEV)
    kv = torch.full((rows,), msl_c * cr, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    out.fill_(-7)
    with torch.cuda.graph(g):
        ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    ref_v = torch.topk(lg.float(), k, dim=1).values.sort(dim=1).values
    for _ in range(2):
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = lg.float().gather(1, out.long().clamp_min(0)).sort(dim=1).values
        assert torch.equal(got, ref_v)


def test_selfsampling_route_k2048_regclus() -> None:
    """K=2048 rows above the register window take reg_clus with two hint
    slots per thread, except where the one-wave K=2048 register rung applies."""
    k = 2048
    for b, n in ((1, 16399), (8, 32771), (8, 65551), (16, 32771)):
        plan = ss_host.route(b, n, (n + 63) // 64 * 64, k)
        assert plan["kernel"] == "reg_clus" and plan["tpl"][3] == k, (b, n, plan["kernel"])
    for b in (32, 64):
        assert ss_host.route(b, 16399, 16448, k)["kernel"] == "reg"
    assert ss_host.route(1, 131087, 131136, k)["kernel"] == "main"
    assert ss_host.route(1, 65536, 65536, 1024)["tpl"][3] == 1024


@pytest.mark.parametrize("hint_free", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_selfsampling_regclus_static_k_cache(hint_free: bool, deterministic: bool) -> None:
    """Changing K at fixed cluster geometry must select the matching compiled variant."""
    b, n, npad = 2, 65551, 65600
    gen = torch.Generator(device=_DEV).manual_seed(20998)
    logits = torch.randn((b, npad), generator=gen, device=_DEV)
    logits[:, n:] = 3e38
    lengths = torch.full((b,), n, dtype=torch.int32, device=_DEV)
    # Revisit the first K after compiling both larger variants to exercise cache reuse.
    for k in (512, 1024, 2048, 512):
        assert ss_host.route(b, n, npad, k, det=deterministic)["kernel"] == "reg_clus"
        values, hints = logits[:, :n].topk(k)
        if hint_free:
            out = torch.full((b, k), -7, dtype=torch.int32, device=_DEV)
            ss_host.run_varlen(logits, lengths, out, max_seq_len=n, deterministic=deterministic)
        else:
            # A wider output follows the host's existing packed-row convention.
            out = torch.full((b, k + 64), -7, dtype=torch.int32, device=_DEV)
            ss_host.run(logits, hints.to(torch.int32), n, out, deterministic=deterministic)
            assert bool((out.flatten()[b * k :] == -7).all())
            out = out.flatten()[: b * k].view(b, k)
        torch.cuda.synchronize()
        _check_exact(logits, out[:, :k], n, values)


@pytest.mark.parametrize("pattern", ["randn", "ties", "equal"])
@pytest.mark.parametrize(
    "b,n", [(1, 16399), (4, 65551), (16, 32771), (1, 131072)], ids=lambda v: str(v)
)
def test_selfsampling_varlen_regclus_k2048_exact(b: int, n: int, pattern: str) -> None:
    """K=2048 reg_clus is exact on random, heavily tied and all-equal rows."""
    k, npad = 2048, (n + 63) // 64 * 64
    key = _varlen_cache_key(b, npad, k, n, 1, 1)
    gen = torch.Generator(device=_DEV).manual_seed(n + b)
    lg = torch.randn((b, npad), generator=gen, dtype=torch.float32, device=_DEV)
    if pattern == "ties":
        lg = (lg * 4).round() / 4
    elif pattern == "equal":
        lg.fill_(0.5)
    lg[:, n:] = 3e38
    kv = torch.full((b,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((b, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, max_seq_len=n)
    torch.cuda.synchronize()
    if _routes_as_picked():
        assert ss_host._VARLEN_CACHE[key][0] == "reg_clus"
    _check_exact(lg, out, n, torch.topk(lg[:, :n], k, dim=1).values)


def test_selfsampling_varlen_regclus_k2048_short_rows():
    """K=2048 reg_clus engine: short rows (n <= k, identity spans both hint
    slots), a zero-window row and long rows in one MTP launch."""
    k, msl, nn = 2048, 32771, 2
    npad = (msl + 63) // 64 * 64
    torch.manual_seed(13)
    lg = torch.randn(4 * nn, npad, dtype=torch.float32, device=_DEV)
    kv = torch.tensor([msl, 1500, nn - 1, 20000], dtype=torch.int32, device=_DEV)
    out = torch.full((4 * nn, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=1, max_seq_len=msl)
    assert ss_host._VARLEN_CACHE[_varlen_cache_key(4 * nn, npad, k, msl, nn, 1)][0] == "reg_clus"
    torch.cuda.synchronize()
    ref = _reference_varlen_indices(lg, kv, nn, 1, k)
    for r in range(4 * nn):
        valid = max(0, min(msl, int(kv[r // nn]) - nn + r % nn + 1))
        if valid <= k:
            assert torch.equal(out[r], ref[r]), f"row {r} short-row identity mismatch"
        else:
            row = lg[r]
            got = row[out[r].long().clamp_min(0)].sort().values
            want = row[ref[r].long().clamp_min(0)].sort().values
            assert torch.equal(got, want), f"row {r} value multiset mismatch"
            assert torch.equal(out[r] < 0, ref[r] < 0), f"row {r} pad mask mismatch"


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("b,n", [(1, 16399), (4, 65551), (8, 131071), (16, 32771)])
@pytest.mark.parametrize("pattern", ["hidden_peak", "outlier", "equal", "ties", "infinities"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_selfsampling_regclus_sampling_rescue(
    k: int, b: int, n: int, pattern: str, deterministic: bool
) -> None:
    """Exact selection and stable tie membership across all cluster fragment geometries."""
    npad = (n + 63) // 64 * 64
    gen = torch.Generator().manual_seed(20261026 + n + k)
    row = torch.randn(n, generator=gen)
    if pattern == "hidden_peak":
        row.fill_(1)
        # High scores occupy positions outside both endpoint-inclusive block samplers.
        sample_id = torch.arange(k)
        for width in (32, 64):
            positions = (sample_id // width) * (n - width) // (k // width - 1) + sample_id % width
            row[positions] = 0
    elif pattern == "outlier":
        row[0] = row[-1] = 1e9
    elif pattern == "equal":
        row.fill_(1)
    elif pattern == "ties":
        row.fill_(1)
        row[torch.randperm(n, generator=gen)[: k // 2]] = 2
    else:
        row[0::7] = float("inf")
        row[1::7] = -float("inf")
    logits = torch.full((b, npad), 3e38, dtype=torch.float32, device=_DEV)
    logits[:, :n] = row.to(_DEV)
    lengths = torch.full((b,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((b, k), -7, dtype=torch.int32, device=_DEV)
    kwargs = {"max_seq_len": n, "deterministic": deterministic}
    ss_host.run_varlen(logits, lengths, out, **kwargs)
    torch.cuda.synchronize()
    assert ss_host.route(b, n, npad, k, det=deterministic)["kernel"] == "reg_clus"
    reference = torch.topk(logits[:, :n], k, dim=1).values
    _check_exact(logits, out, n, reference)
    first = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(logits, lengths, out, **kwargs)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        _check_exact(logits, out, n, reference)
        if deterministic:
            assert torch.equal(first, out), "rescue output order changed across graph replay"
    if deterministic:
        expected = torch.argsort(row, descending=True, stable=True)[:k].sort().values.to(_DEV)
        assert torch.equal(out.long().sort(dim=1).values, expected.expand(b, -1))
        ss_host.run_varlen(logits, lengths, out, sorting="ascending", **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(out.long(), expected.expand(b, -1))


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("deterministic", [False, True])
def test_selfsampling_regclus_rescue_negative_inf_tail(k: int, deterministic: bool) -> None:
    """Partial float4 slots must not duplicate the separately loaded scalar tail."""
    envelope = 131072
    valid_lengths = [base + tail for base in (k, 65536) for tail in (1, 2, 3)]
    rows = len(valid_lengths)
    assert ss_host.route(rows, envelope, envelope, k, det=deterministic)["kernel"] == "reg_clus"
    logits = torch.full((rows, envelope), 3e38, dtype=torch.float32, device=_DEV)
    for row, valid in enumerate(valid_lengths):
        logits[row, :valid] = -float("inf")
        # The threshold is -inf, while every real tail element is a strict winner.
        logits[row, valid // 4 * 4 : valid] = 1
    lengths = torch.tensor(valid_lengths, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, lengths, out, max_seq_len=envelope, deterministic=deterministic)
    torch.cuda.synchronize()
    for row, valid in enumerate(valid_lengths):
        values = logits[row : row + 1, :valid]
        _check_exact(logits[row : row + 1], out[row : row + 1], valid, values.topk(k).values)
        if deterministic:
            expected = torch.argsort(values, descending=True, stable=True)[:, :k]
            assert torch.equal(out[row : row + 1].long().sort().values, expected.sort().values)


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("candidates", [16384, 16385])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_selfsampling_regclus_rescue_candidate_limit(
    k: int, candidates: int, tied: bool, deterministic: bool
) -> None:
    """Both sides of the rescue limit preserve strict winners and threshold ties."""
    n, npad = 65551, 65600
    assert ss_host.route(1, n, npad, k, det=deterministic)["kernel"] == "reg_clus"
    logits = torch.full((1, npad), 3e38, dtype=torch.float32, device=_DEV)
    logits[:, :n] = 0
    logits[:, : k // 2] = 2
    begin = (n - candidates) // 2
    logits[:, begin : begin + candidates] = (
        1 if tied else torch.linspace(1, 1.0001, candidates, device=_DEV)
    )
    lengths = torch.tensor([n], dtype=torch.int32, device=_DEV)
    out = torch.full((1, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, lengths, out, max_seq_len=n, deterministic=deterministic)
    torch.cuda.synchronize()
    _check_exact(logits, out, n, logits[:, :n].topk(k).values)
    if deterministic:
        expected = torch.argsort(logits[:, :n], descending=True, stable=True)[:, :k]
        assert torch.equal(out.long().sort(dim=1).values, expected.sort(dim=1).values)


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize("deterministic", [False, True])
def test_selfsampling_regclus_rescue_mtp_short_rows(
    k: int, compress_ratio: int, deterministic: bool
) -> None:
    """An MTP launch may mix rescued long rows, identity rows and empty windows."""
    next_n, envelope = 4, 32771
    npad = (envelope + 63) // 64 * 64
    assert ss_host.route(4 * next_n, envelope, npad, k, det=deterministic)["kernel"] == "reg_clus"
    raw_lengths = [
        0,
        (k - 1) * compress_ratio,
        k * compress_ratio + next_n - 1,
        envelope * compress_ratio + next_n - 1,
    ]
    logits = torch.full((4 * next_n, npad), 3e38, dtype=torch.float32, device=_DEV)
    valid_lengths = []
    for row in range(4 * next_n):
        valid = max(
            0,
            min(
                envelope, (raw_lengths[row // next_n] - next_n + row % next_n + 1) // compress_ratio
            ),
        )
        valid_lengths.append(valid)
        logits[row, :valid] = 1
    lengths = torch.tensor(raw_lengths, dtype=torch.int32, device=_DEV)
    out = torch.full((4 * next_n, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        lengths,
        out,
        next_n=next_n,
        compress_ratio=compress_ratio,
        max_seq_len=envelope * compress_ratio,
        deterministic=deterministic,
    )
    torch.cuda.synchronize()
    for row, valid in enumerate(valid_lengths):
        if valid <= k:
            assert torch.equal(out[row, :valid], torch.arange(valid, device=_DEV))
            assert bool((out[row, valid:] == -1).all())
        else:
            _check_exact(
                logits[row : row + 1], out[row : row + 1], valid, torch.ones((1, k), device=_DEV)
            )
            if deterministic:
                assert torch.equal(out[row].sort().values, torch.arange(k, device=_DEV))


def test_selfsampling_varlen_reg_parity_and_oracle():
    """The varlen launcher must admit the register-resident family (and its
    img flavor) exactly where the free route picks it (route() parity tier 2),
    and the per-row varlen port must match the reference oracle on a
    heterogeneous batch: long rows, a short row (n <= k; k can exceed BLK on
    this family, exercising the strided identity + -1 tail loop) and a
    zero-window row, under MTP row windows (next_n=4)."""
    torch.manual_seed(13)
    # (k, msl_c, cr, expected free-route family)
    cases = [
        (512, 6144, 4, "reg"),  # v4-style small-N band
        (2048, 8192, 1, "reg"),  # k > BLK: strided short-row emit
        (512, 3072, 4, "regimg"),  # img window (n4 in (512, 1024])
    ]
    nn = 4
    batch = 3
    rows = batch * nn
    for k, msl_c, cr, want in cases:
        npad = (msl_c + 63) // 64 * 64
        fam = ss_host.route(rows, msl_c, npad, k)["kernel"]
        assert fam == want, (fam, want, k, msl_c)
        msl = msl_c * cr
        lg = torch.randn(rows, npad, dtype=torch.float32, device=_DEV)
        kv = torch.tensor([msl, max((k - 3) * cr, nn), nn - 1], dtype=torch.int32, device=_DEV)
        out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl)
        key = _varlen_cache_key(rows, npad, k, msl_c, nn, cr)
        assert ss_host._VARLEN_CACHE[key][0] == "reg", ss_host._VARLEN_CACHE[key][0]
        torch.cuda.synchronize()
        ref = _reference_varlen_indices(lg, kv, nn, cr, k)
        for r in range(rows):
            if (ref[r] >= 0).any():
                row = lg[r].float()
                got = row[out[r].long().clamp_min(0)].sort().values
                want_v = row[ref[r].long().clamp_min(0)].sort().values
                assert torch.equal(got, want_v), f"k={k} row {r} value multiset mismatch"
                assert torch.equal(out[r] < 0, ref[r] < 0), f"k={k} row {r} pad mask mismatch"
            else:
                assert torch.equal(out[r], ref[r]), f"k={k} row {r} expected all -1"


def test_selfsampling_varlen_clus_parity_and_oracle():
    """The varlen launcher must admit the cluster-split family exactly where
    the free route picks it (route() parity tier 3), and the per-row varlen
    port must match the reference oracle on a heterogeneous batch: full rows,
    mid rows BELOW the family's standalone admission floor (n <= SCAP,
    exercising the always-on per-row QUAD schedule), a short row (n <= k,
    in-kernel identity + -1 tail from cluster rank 0) and a zero-window row,
    under MTP row windows (next_n=4). Covers CS=2 and CS=4 clusters."""
    torch.manual_seed(23)
    nn = 4
    # (rows, msl_c, k, expected cluster size)
    cases = [(64, 131072, 1024, 2), (32, 131072, 1024, 4)]
    cr = 4
    for rows, msl_c, k, want_cs in cases:
        npad = msl_c
        plan = ss_host.route(rows, msl_c, npad, k)
        assert plan["kernel"] == "clus" and plan["cluster"] == want_cs, plan
        batch = rows // nn
        lg = torch.randn(rows, npad, dtype=torch.float32, device=_DEV)
        lens = [msl_c * cr, 900, nn - 1, 20000, 40000, 300000, msl_c * cr // 2, 5000]
        kv = torch.tensor(
            [lens[i % len(lens)] for i in range(batch)], dtype=torch.int32, device=_DEV
        )
        out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl_c * cr)
        key = _varlen_cache_key(rows, npad, k, msl_c, nn, cr)
        if _routes_as_picked():
            assert ss_host._VARLEN_CACHE[key][0] == "clus", ss_host._VARLEN_CACHE[key][0]
        torch.cuda.synchronize()
        ref = _reference_varlen_indices(lg, kv, nn, cr, k)
        for r in range(rows):
            if (ref[r] >= 0).any():
                row = lg[r].float()
                got = row[out[r].long().clamp_min(0)].sort().values
                want = row[ref[r].long().clamp_min(0)].sort().values
                assert torch.equal(got, want), f"cs={want_cs} row {r} value multiset mismatch"
                assert torch.equal(out[r] < 0, ref[r] < 0), f"cs={want_cs} row {r} pad mask"
            else:
                assert torch.equal(out[r], ref[r]), f"cs={want_cs} row {r} expected all -1"


@pytest.mark.skipif(getSMVersion() != 100, reason="FP32 rolling cluster prefetch runs on SM100")
def test_selfsampling_varlen_clus_long_stream_tail() -> None:
    """A strict winner in the last full vector survives the partial rolling-prefetch tile."""
    rows, envelope, n, k = 64, 131080, 131077, 512
    row = ((torch.arange(envelope, device=_DEV) * 131) % 262144).float()
    row[n - n % 4 - 1] = 1e8
    row[n:] = float("inf")
    logits = row.repeat(rows, 1)
    lengths = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, lengths, out, max_seq_len=envelope)
    launcher = ss_host._VARLEN_CACHE[_varlen_cache_key(rows, envelope, k, envelope, 1, 1)]
    assert launcher[3][1]["long_stream"]
    expected = row[:n].topk(k).indices.sort().values
    assert torch.equal(out.sort(dim=1).values, expected.expand_as(out))


def test_selfsampling_varlen_clus_cuda_graph():
    """Cluster-split-family varlen engine must be CUDA-graph capturable:
    warmed engine, capture one launch, replay twice, tie-aware exact each
    time."""
    k, msl_c, cr = 1024, 131072, 4
    rows = 32
    torch.manual_seed(29)
    lg = torch.randn(rows, msl_c, dtype=torch.float32, device=_DEV)
    kv = torch.full((rows,), msl_c * cr, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, msl_c, k, msl_c, 1, cr)
    assert ss_host._VARLEN_CACHE[key][0] == "clus", ss_host._VARLEN_CACHE[key][0]
    g = torch.cuda.CUDAGraph()
    out.fill_(-7)
    with torch.cuda.graph(g):
        ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    ref_v = torch.topk(lg.float(), k, dim=1).values.sort(dim=1).values
    for _ in range(2):
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = lg.float().gather(1, out.long().clamp_min(0)).sort(dim=1).values
        assert torch.equal(got, ref_v)


def test_selfsampling_varlen_reg_cuda_graph():
    """Register-family varlen engine must be CUDA-graph capturable: warmed
    engine, capture one launch, replay twice, tie-aware exact each time."""
    k, msl_c, cr = 512, 4096, 4
    rows = 16
    torch.manual_seed(17)
    lg = torch.randn(rows, msl_c, dtype=torch.float32, device=_DEV)
    kv = torch.full((rows,), msl_c * cr, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, msl_c, k, msl_c, 1, cr)
    assert ss_host._VARLEN_CACHE[key][0] == "reg", ss_host._VARLEN_CACHE[key][0]
    g = torch.cuda.CUDAGraph()
    out.fill_(-7)
    with torch.cuda.graph(g):
        ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
    ref_v = torch.topk(lg.float(), k, dim=1).values.sort(dim=1).values
    for _ in range(2):
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = lg.float().gather(1, out.long().clamp_min(0)).sort(dim=1).values
        assert torch.equal(got, ref_v)


@pytest.mark.parametrize("rows,n", [(256, 8196), (1024, 9216), (256, 12288)])
def test_selfsampling_register_histogram_layout_exactness(rows: int, n: int) -> None:
    """Both register entry points use the shared-memory layout selected by NBH."""
    top_k = 512
    npad = (n + 63) // 64 * 64
    plan = ss_host.route(rows, n, npad, top_k)
    assert plan["kernel"] == "reg" and plan["tpl"][7] == 1024
    assert plan["rt"]["IMGOFF"] == 1024
    assert plan["smem"] == (1024 + 2 * plan["rt"]["CMP"]) * 4

    logits, pre_idx, indices, ref_vals = _make_case(rows, n, top_k, seed=rows + n)
    ss_host.run(logits, pre_idx, n, indices)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n, ref_vals)

    kv_lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    indices.fill_(-7)
    ss_host.run_varlen(logits, kv_lens, indices, max_seq_len=n)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n, ref_vals)


@pytest.mark.parametrize(
    "rows,n,top_k,expected_tpl",
    [
        (64, 8192, 512, (1024, 2, 1)),
        (148, 4100, 2048, (512, 3, 1)),
        (160, 8195, 512, (512, 4, 2)),
        (256, 6144, 1024, (512, 3, 2)),
        (296, 8192, 2048, (512, 4, 2)),
    ],
    ids=["wide_b64_k512", "wide_b148_k2048", "mid_b160_k512", "mid_b256_k1024", "mid_b296_k2048"],
)
def test_selfsampling_varlen_4k_8k_rungs_exact(
    rows: int, n: int, top_k: int, expected_tpl: tuple[int, int, int]
) -> None:
    """The 4K < n <= 8K register rungs under the hint-free varlen engine on a
    heterogeneous batch: full rows, mid-length rows, a short row (n <= k), a
    two-valued row (boundary tie class of thousands -> the crossing-bin count
    saturates, non-quad refine) and a heavy-tailed row."""
    npad = (n + 63) // 64 * 64
    plan = ss_host.route(rows, n, npad, top_k)
    assert plan["kernel"] == "reg" and tuple(plan["tpl"][:3]) == expected_tpl, plan["tpl"]
    gen = torch.Generator(device=_DEV).manual_seed(rows + n)
    logits = torch.randn((rows, npad), generator=gen, dtype=torch.float32, device=_DEV) - 2.0
    kv = [n - (i % 7) * 3 for i in range(rows)]
    kv[1] = n // 2
    kv[2] = max(top_k - 5, 1)  # short row: identity head + -1 tail
    logits[3, : kv[3]] = torch.randint(0, 2, (kv[3],), generator=gen, device=_DEV).float()
    cauchy = torch.randn((kv[4],), generator=gen, device=_DEV) / torch.randn(
        (kv[4],), generator=gen, device=_DEV
    )
    logits[4, : kv[4]] = cauchy.clamp(-1e30, 1e30)
    for r in range(rows):
        logits[r, kv[r] :] = 3e38  # poison beyond each row's own length
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv_lens, out, next_n=1, compress_ratio=1, max_seq_len=n)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, npad, top_k, n, 1, 1)
    assert ss_host._VARLEN_CACHE[key][0] == "reg", ss_host._VARLEN_CACHE[key][0]
    ref = _reference_varlen_indices(logits, kv_lens, 1, 1, top_k)
    for r in range(rows):
        row = logits[r]
        got = row[out[r].long().clamp_min(0)].sort().values
        want_v = row[ref[r].long().clamp_min(0)].sort().values
        assert torch.equal(got, want_v), f"row {r} value multiset mismatch"
        assert torch.equal(out[r] < 0, ref[r] < 0), f"row {r} pad mask mismatch"
        # the two-valued row has thousands of tied values: a duplicated index
        # would still match the value multiset, so pin uniqueness of the head
        head = out[r][out[r] >= 0]
        assert int(torch.unique(head).numel()) == head.numel(), f"row {r} duplicate indices"


def test_selfsampling_varlen_mid_rung_mtp_cr4():
    """The 148 < b <= 296 register rung under the production DSv4 window
    contract: compress_ratio=4, next_n=4 (40 requests x 4 rows), per-row n
    derived from KV tokens, with a short request and a zero-window request."""
    k, msl_c, cr, nn = 512, 8192, 4, 4
    rows = 160
    npad = msl_c
    plan = ss_host.route(rows, msl_c, npad, k)
    assert plan["kernel"] == "reg" and tuple(plan["tpl"][:3]) == (512, 4, 2), plan["tpl"]
    torch.manual_seed(23)
    lg = torch.randn(rows, npad, dtype=torch.float32, device=_DEV)
    kv_list = [msl_c * cr - (i % 5) * 7 for i in range(rows // nn)]
    kv_list[1] = (k - 3) * cr  # short rows: identity head + -1 tail
    kv_list[2] = nn - 1  # zero-window request: every row all -1
    kv_list[3] = msl_c * cr // 2
    kv = torch.tensor(kv_list, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl_c * cr)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, npad, k, msl_c, nn, cr)
    assert ss_host._VARLEN_CACHE[key][0] == "reg", ss_host._VARLEN_CACHE[key][0]
    ref = _reference_varlen_indices(lg, kv, nn, cr, k)
    for r in range(rows):
        if (ref[r] >= 0).any():
            row = lg[r]
            got = row[out[r].long().clamp_min(0)].sort().values
            want_v = row[ref[r].long().clamp_min(0)].sort().values
            assert torch.equal(got, want_v), f"row {r} value multiset mismatch"
            assert torch.equal(out[r] < 0, ref[r] < 0), f"row {r} pad mask mismatch"
        else:
            assert torch.equal(out[r], ref[r]), f"row {r} expected all -1"


def test_selfsampling_varlen_mid_rung_cuda_graph():
    """The 148 < b <= 296 register rung must be CUDA-graph capturable: warmed
    engine, capture one launch, replay twice, tie-aware exact each time."""
    k, n, rows = 512, 8192, 160
    torch.manual_seed(19)
    lg = torch.randn(rows, n, dtype=torch.float32, device=_DEV)
    kv = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=1, max_seq_len=n)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, n, k, n, 1, 1)
    assert ss_host._VARLEN_CACHE[key][0] == "reg", ss_host._VARLEN_CACHE[key][0]
    assert tuple(ss_host.route(rows, n, n, k)["tpl"][:3]) == (512, 4, 2)
    g = torch.cuda.CUDAGraph()
    out.fill_(-7)
    with torch.cuda.graph(g):
        ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=1, max_seq_len=n)
    ref_v = torch.topk(lg.float(), k, dim=1).values.sort(dim=1).values
    for _ in range(2):
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = lg.float().gather(1, out.long().clamp_min(0)).sort(dim=1).values
        assert torch.equal(got, ref_v)


def test_selfsampling_varlen_full_row_range():
    """Full-range production contract: with self-sampling enabled, EVERY row
    count dispatches to the self-sampling engines (no rows-based fall-through)
    — spot-check the throughput end (rows 304 and 1024) for tie-aware
    exactness at a mid-size envelope."""
    k, msl_c, cr = 1024, 65536, 4
    torch.manual_seed(3)
    for rows in (304, 1024):
        lg = torch.randn(rows, msl_c, dtype=torch.float32, device=_DEV)
        kv = torch.full((rows,), msl_c * cr, dtype=torch.int32, device=_DEV)
        out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(lg, kv, out, next_n=1, compress_ratio=cr, max_seq_len=msl_c * cr)
        torch.cuda.synchronize()
        key = _varlen_cache_key(rows, msl_c, k, msl_c, 1, cr)
        assert key in ss_host._VARLEN_CACHE, "row count must dispatch in-engine"
        ref_v = torch.topk(lg.float(), k, dim=1).values.sort(dim=1).values
        got = lg.float().gather(1, out.long().clamp_min(0)).sort(dim=1).values
        assert torch.equal(got, ref_v), f"rows={rows} value multiset mismatch"


def test_selfsampling_warmup_band_enumeration_bounded():
    """warmup_varlen must cover arbitrarily large batch lists by warming one
    representative row per distinct engine compile key — bounded time and
    memory (the representative rows saturate a few hundred, never the
    requested thousands)."""
    k, msl = 512, 65536  # kv tokens, cr=4 -> n_env 16384: few bands, fast
    before = len(ss_host._VARLEN_WARMUP_DONE)
    ss_host.warmup_varlen(
        k,
        msl,
        compress_ratio=4,
        next_n=4,
        num_rows_list=(4096,),
        row_stride=(msl // 4 + 255) // 256 * 256,
    )
    assert len(ss_host._VARLEN_WARMUP_DONE) == before + 1


def test_selfsampling_varlen_heterogeneous_lengths_main():
    """Row-independence contract at throughput scale on the streaming main
    family: rows are naturally independent tasks — per-row data AND length
    (random kv_lens spanning long / mid / short / n<=k / zero-window rows in
    one 304-row batch, MTP row windows via next_n=4). Every row must match
    its own per-prefix torch.topk value multiset; short rows must be
    identity + (-1) tail; zero-window rows all -1."""
    k, msl_c, cr, nn = 1024, 65536, 4, 4
    batch = 76
    rows = batch * nn  # 304 -> route_streaming main family
    torch.manual_seed(5)
    lg = torch.randn(rows, msl_c, dtype=torch.float32, device=_DEV)
    kv = torch.randint(1, msl_c * cr, (batch,), dtype=torch.int32, device=_DEV)
    kv[0] = msl_c * cr  # full length
    kv[1] = 900  # short (n <= k)
    kv[2] = nn - 1  # zero-window (every row of the request empty)
    kv[3] = k * cr + nn  # just above the short path
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(lg, kv, out, next_n=nn, compress_ratio=cr, max_seq_len=msl_c * cr)
    torch.cuda.synchronize()
    kl = kv.tolist()
    for r in range(rows):
        n_r = max(kl[r // nn] - nn + (r % nn) + 1, 0) // cr
        n_r = min(n_r, msl_c)
        if n_r <= 0:
            assert (out[r] == -1).all(), f"row {r}: zero-window must be all -1"
            continue
        if n_r <= k:
            want = list(range(n_r)) + [-1] * (k - n_r)
            assert out[r].tolist() == want, f"row {r}: short path identity+pad"
            continue
        row = lg[r].float()[:n_r]
        ref_v = torch.topk(row, k).values.sort().values
        got = row[out[r].long()].sort().values
        assert torch.equal(got, ref_v), f"row {r}: value multiset mismatch (n={n_r})"


def test_selfsampling_varlen_narrow_logits_clamps_envelope_to_row_width() -> None:
    """Logits narrower than k + 1 with kv lengths beyond k: the launch
    envelope must be the physical row width, so every row takes the in-kernel
    short path (identity + -1 tail) instead of reading k + 1 elements across
    the row stride (DKG issue #60, item 1)."""
    rows, n, k = 2, 256, 512
    lg = torch.randn(rows, n, dtype=torch.float32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    lc = ss_host._varlen_launcher(rows, n, k, n, 1, 1)
    if lc[0] != "main":  # main derives the envelope from npad in-kernel
        env = lc[2] if not isinstance(lc[2], tuple) else lc[2][0]
        assert env == n, (lc[0], env)
    want = torch.full((rows, k), -1, dtype=torch.int32, device=_DEV)
    want[:, :n] = torch.arange(n, dtype=torch.int32, device=_DEV)
    for kv_len in (100000, n):  # kv far beyond the row width, and exactly the row width
        kv = torch.full((rows,), kv_len, dtype=torch.int32, device=_DEV)
        out.fill_(-7)
        ss_host.run_varlen(lg, kv, out, max_seq_len=n)
        torch.cuda.synchronize()
        assert torch.equal(out, want), kv_len


def test_selfsampling_warmup_incremental_rows_populate_exact_launchers() -> None:
    """A later warmup_varlen call whose new row count falls inside an already
    warmed engine band must still create that row count's launcher entry, so a
    CUDA-graph capture at it finds its key (DKG issue #60, item 2)."""
    k, msl, cr, nn = 512, 8192, 1, 1
    npad = (msl + 63) // 64 * 64
    ss_host.warmup_varlen(k, msl, compress_ratio=cr, next_n=nn, num_rows_list=(64,))
    key63 = _varlen_cache_key(63, npad, k, min(msl, npad), nn, cr)
    ss_host._VARLEN_CACHE.pop(key63, None)  # independent of earlier tests in this process
    ss_host.warmup_varlen(k, msl, compress_ratio=cr, next_n=nn, num_rows_list=(63, 64))
    assert key63 in ss_host._VARLEN_CACHE
    lg = torch.randn(63, npad, dtype=torch.float32, device=_DEV)
    kv = torch.full((63,), msl, dtype=torch.int32, device=_DEV)
    out = torch.empty(63, k, dtype=torch.int32, device=_DEV)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ss_host.run_varlen(lg[:, :msl], kv, out, max_seq_len=msl)
    g.replay()
    torch.cuda.synchronize()
    ref = torch.topk(lg[:, :msl], k, dim=1).values.sort(dim=1).values
    got = lg.gather(1, out.long().clamp_min(0)).sort(dim=1).values
    assert torch.equal(ref, got)


def test_validate_run_ws_requires_16_byte_alignment() -> None:
    """The workspace fake declares 16-byte alignment; the host check matches
    it so an 8-but-not-16-byte workspace fails here instead of at DSL
    conversion (DKG issue #60, item 3)."""
    logits = torch.zeros(1, 64, dtype=torch.float32, device=_DEV)
    base = torch.zeros(ss_host.WS_BYTES // 4 + 4, dtype=torch.int32, device=_DEV)
    ss_host.validate_run_ws(base[4:], logits)  # +16 B
    with pytest.raises(RuntimeError, match="16-byte"):
        ss_host.validate_run_ws(base[2:], logits)  # +8 B


# ===========================================================================
# ==== prefill: per-row [ks, ke) windows (run_prefill) ======================
# ===========================================================================
# Contract: Top-K of logits[r, ks:ke] in the local frame (column - ks), -1 pad,
# identity for nv <= k. Misaligned starts (ks % 4 in {1,2,3} for fp32, ks % 8 in
# 1..7 for 16-bit logits) are exercised with poison written at [ks-7, ks) and
# [ke, npad).


def _prefill_reference(logits, row_starts, row_ends, top_k):
    rows, ncols = logits.shape
    out = torch.full((rows, top_k), -1, dtype=torch.int32, device=logits.device)
    ks, ke = row_starts.tolist(), row_ends.tolist()
    for r in range(rows):
        nv = max(min(ke[r], ncols) - ks[r], 0)
        if nv == 0:
            continue
        if nv <= top_k:
            out[r, :nv] = torch.arange(nv, dtype=torch.int32, device=logits.device)
        else:
            out[r] = torch.topk(logits[r, ks[r] : ks[r] + nv], top_k).indices.to(torch.int32)
    return out


def _check_prefill_exact(logits, got, row_starts, row_ends, top_k):
    """Tie-aware radix-parity check: -1 pad from lengths, unique head in [0, nv),
    identity for nv <= k; exact set when the k-th value is unique, else the
    strictly-above set plus a tie-class count. NaN-in-window rows: structure only."""
    assert got.shape == (logits.shape[0], top_k) and got.dtype == torch.int32
    rows, ncols = logits.shape
    if rows == 0:
        return
    dev = logits.device
    ks = row_starts.to(device=dev, dtype=torch.int64)
    nv = (row_ends.to(device=dev, dtype=torch.int64).clamp(max=ncols) - ks).clamp(min=0)
    idx = got.to(torch.int64)
    slot = torch.arange(top_k, device=dev)
    head = slot < nv.clamp(max=top_k).unsqueeze(1)
    row = _first_row(~head & (idx != -1))
    assert row is None, f"row {row}: pad must be trailing -1"
    row = _first_row(head & (idx == -1))
    assert row is None, f"row {row}: -1 inside the valid head"
    row = _first_row(head & ((idx < 0) | (idx >= nv.unsqueeze(1))))
    assert row is None, f"row {row}: index outside [0, nv)"
    ordered = torch.sort(torch.where(head, idx, ncols + slot), dim=1).values
    row = _first_row(ordered[:, 1:] == ordered[:, :-1])
    assert row is None, f"row {row}: duplicate indices"

    # Window-relative scores; columns past a row's window read as -inf.
    width = int(nv.max())
    if width == 0:
        return
    col = torch.arange(width, device=dev)
    in_win = col < nv.unsqueeze(1)
    win = logits.gather(1, (ks.unsqueeze(1) + col).clamp(max=ncols - 1))
    win = win.masked_fill(~in_win, float("-inf"))
    # NaN in the window is out of contract for both kernels; those rows check structure only.
    checked = ~(torch.isnan(win) & in_win).any(dim=1)
    short = checked & (nv <= top_k)
    row = _first_row(short.unsqueeze(1) & head & (ordered != slot))
    assert row is None, f"row {row}: short row must be identity"

    long_rows = (checked & (nv > top_k)).nonzero().flatten()
    if long_rows.numel() == 0:
        return
    win, in_win = win[long_rows], in_win[long_rows]
    picked = torch.zeros_like(in_win).scatter_(1, idx[long_rows], True)
    kth = torch.topk(win, top_k + 1, dim=1).values
    v_k, v_next = kth[:, top_k - 1 : top_k], kth[:, top_k:]
    unique_kth = (v_k != v_next).squeeze(1)
    # A unique k-th value: the picks are exactly the scores at or above it.
    at_or_above = in_win & (win >= v_k)
    bad = unique_kth & (picked != at_or_above).any(dim=1)
    row = _first_row(bad)
    assert row is None, f"row {int(long_rows[row])}: index set mismatch"
    # A tied k-th value: every score above it, then the rest of the K picks from its tie class.
    above = in_win & (win > v_k)
    tied = ~unique_kth
    bad = tied & ((picked & (win > v_k)) != above).any(dim=1)
    row = _first_row(bad)
    assert row is None, f"row {int(long_rows[row])}: strictly-above set mismatch"
    bad = tied & ((picked & (win == v_k)).sum(dim=1) != top_k - above.sum(dim=1))
    row = _first_row(bad)
    assert row is None, f"row {int(long_rows[row])}: wrong number of boundary-tied picks"
    bad = tied & (picked & (win < v_k)).any(dim=1)
    row = _first_row(bad)
    assert row is None, f"row {int(long_rows[row])}: value below k-th selected"


_DTYPE_IDS = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}
_PREFILL_DTYPES = pytest.mark.parametrize("dtype", list(_DTYPE_IDS), ids=list(_DTYPE_IDS.values()))


def _make_prefill_case(
    rows, ncols, ks_list, ke_list, *, top_k, seed, dist="randn", dtype=torch.float32
):
    """DeepGEMM-like storage: stride = align(ncols + 256, 256), column slice
    [:, :ncols]; outside-window columns poisoned so an over-read/frame bug is
    caught (+inf at [ks-7, ks), rotating NaN/inf/3e38/-inf elsewhere). 16-bit
    cases are the RNE conversion of the fp32 construction (3e38 -> +inf in fp16,
    the finite 3.004e38 in bf16)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    stride = ((ncols + 256 + 255) // 256) * 256
    if dist == "randn":
        full = torch.randn((rows, stride), generator=gen, dtype=torch.float32, device=_DEV)
    elif dist == "equal":
        full = torch.ones((rows, stride), dtype=torch.float32, device=_DEV)
    elif dist == "twoval":
        full = torch.randint(0, 2, (rows, stride), generator=gen, device=_DEV).float()
    elif dist == "subnormal":
        # fp16 subnormal band 2^-24 .. 2^-14 with random signs: the K-th lands inside it
        full = torch.exp2(torch.rand((rows, stride), generator=gen, device=_DEV) * 10.0 - 24.0)
        full = torch.where(
            torch.rand((rows, stride), generator=gen, device=_DEV) < 0.5, -full, full
        )
    elif dist == "zero_band":
        # (0, 2^-25] casts to +-0 and (2^-25, 2^-24] to 0x0001 in fp16: the K-th lands inside
        full = torch.rand((rows, stride), generator=gen, device=_DEV) * 2.0**-24
        full = torch.where(
            torch.rand((rows, stride), generator=gen, device=_DEV) < 0.5, -full, full
        )
    else:
        raise ValueError(dist)
    logits = full[:, :ncols]
    row_starts = torch.tensor(ks_list, dtype=torch.int32, device=_DEV)
    row_ends = torch.tensor(ke_list, dtype=torch.int32, device=_DEV)
    cols = torch.arange(stride, device=_DEV).unsqueeze(0)
    outside = (cols < row_starts.unsqueeze(1)) | (cols >= row_ends.unsqueeze(1))
    pat = torch.tensor([float("nan"), float("inf"), 3e38, float("-inf")], device=_DEV)[
        cols % 4
    ].expand(rows, -1)
    full.masked_scatter_(outside, pat[outside])
    starts = row_starts.unsqueeze(1)
    full.masked_fill_((cols >= (starts - 7).clamp(min=0)) & (cols < starts), float("inf"))
    if dtype is not torch.float32:
        full = full.to(dtype)
        logits = full[:, :ncols]
    return logits, row_starts, row_ends


@_PREFILL_DTYPES
@pytest.mark.parametrize("top_k", [512, 1024, 2048], ids=lambda k: f"k{k}")
def test_prefill_causal_ramp(top_k, dtype):
    """Causal ramp (ks=0), 148 rows with nv = 1..148 < k: one tier-0 launch, all
    short-row identity. k boundary: test_prefill_short_rows; mixed short/long
    rows in one launch: test_prefill_packed_misaligned_ks."""
    rows = 148
    ks = [0] * rows
    ke = list(range(1, rows + 1))
    lg, rs, re = _make_prefill_case(rows, rows, ks, ke, top_k=top_k, seed=top_k, dtype=dtype)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, top_k)


@pytest.mark.parametrize(
    "dtype, lead",
    [(torch.float32, 1), (torch.float32, 2), (torch.float32, 3)]
    + [(dtype, lead) for dtype in (torch.bfloat16, torch.float16) for lead in range(1, 8)],
    ids=lambda v: f"lead{v}" if isinstance(v, int) else _DTYPE_IDS[v],
)
@pytest.mark.parametrize("top_k", [512, 2048], ids=lambda k: f"k{k}")
def test_prefill_packed_misaligned_ks(top_k, lead, dtype):
    """Multi-request chunk: request 2 starts at ks % vector == lead (vector =
    4 fp32 / 8 16-bit elements) with +inf poison at [ks-lead, ks). A leaked lead
    lane would become top-1 (wrong)."""
    a = 300
    ks1 = ((a + 7) // 8) * 8 + lead
    n1 = 4096 + 17
    rows = a + n1
    ncols = ks1 + n1
    ks = [0] * a + [ks1] * n1
    ke = list(range(1, a + 1)) + [ks1 + n1] * n1
    lg, rs, re = _make_prefill_case(
        rows, ncols, ks, ke, top_k=top_k, seed=top_k * 100 + lead, dtype=dtype
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    assert int(out.min()) >= -1, "negative index leaked (missed -lead correction / guard)"
    _check_prefill_exact(lg, out, rs, re, top_k)


@_PREFILL_DTYPES
@pytest.mark.parametrize("rows", [4, 300], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("top_k", [512, 1024], ids=lambda k: f"k{k}")
def test_prefill_short_rows(top_k, rows, dtype):
    """nv in {0, 1, k-1, k, k+1..k+3}: identity 0..nv-1 + trailing -1 (radix short
    contract) up to nv == k; nv==0 (ks==ke) -> all -1. 300 rows run the BLK=256
    engine (16-bit: v16 staging)."""
    for nv in (0, 1, top_k - 1, top_k, top_k + 1, top_k + 2, top_k + 3):
        ncols = max(nv, 1) + 8
        ks = [0] * rows
        ke = [nv] * rows
        lg, rs, re = _make_prefill_case(
            rows, ncols, ks, ke, top_k=top_k, seed=nv + top_k, dtype=dtype
        )
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_prefill(lg, rs, re, out)
        torch.cuda.synchronize()
        _check_prefill_exact(lg, out, rs, re, top_k)


@_PREFILL_DTYPES
@pytest.mark.parametrize("rows", [16, 300], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("dist", ["equal", "twoval", "subnormal", "zero_band"], ids=lambda d: d)
@pytest.mark.parametrize("top_k", [512, 1024], ids=lambda k: f"k{k}")
def test_prefill_ties_degenerate(top_k, dist, rows, dtype):
    """All-equal (whole tie class) and two-valued (massive ties) rows drive the
    degenerate A/B narrowing paths; the fp16 subnormal and zero bands put the
    K-th among tiny codes (plain small normals in fp32/bf16); tie-aware acceptance.
    300 rows run the BLK=256 engine (16-bit: v16 staging)."""
    n = 4096
    ks = [0] * rows
    ke = [n] * rows
    lg, rs, re = _make_prefill_case(
        rows, n, ks, ke, top_k=top_k, seed=top_k, dist=dist, dtype=dtype
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, top_k)


@pytest.mark.parametrize(
    "dtype, lead",
    [(torch.float32, 1), (torch.float32, 2), (torch.float32, 3)]
    + [(dtype, lead) for dtype in (torch.bfloat16, torch.float16) for lead in (1, 3, 5, 7)],
    ids=lambda v: f"lead{v}" if isinstance(v, int) else _DTYPE_IDS[v],
)
@pytest.mark.parametrize("rows", [5, 300], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("top_k", [512, 1024], ids=lambda k: f"k{k}")
def test_prefill_neginf_tie_class(top_k, rows, lead, dtype):
    """nv > k with fewer than k finite values -> the k-th boundary is in the
    -inf tie class (degen B), crossed with misaligned lead. A -inf-valued mask
    would be emitted here as a negative index (== -lead); assert none leaks.
    300 rows run the BLK=256 engine (16-bit: v16 staging)."""
    n_finite = top_k - 100
    nv = top_k + 400
    ks1 = ((37 + 7) // 8) * 8 + lead
    ncols = ks1 + nv
    gen = torch.Generator(device=_DEV).manual_seed(top_k * 10 + lead)
    stride = ((ncols + 256 + 255) // 256) * 256
    full = torch.full((rows, stride), float("-inf"), dtype=torch.float32, device=_DEV)
    for r in range(rows):
        full[r, ks1 : ks1 + n_finite] = torch.randn(n_finite, generator=gen, device=_DEV)
        full[r, :ks1] = float("inf")
        full[r, ks1 + nv :] = 3e38
    full = full.to(dtype)
    logits = full[:, :ncols]
    rs = torch.tensor([ks1] * rows, dtype=torch.int32, device=_DEV)
    re = torch.tensor([ks1 + nv] * rows, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(logits, rs, re, out)
    torch.cuda.synchronize()
    assert int(out.min()) >= -1, "negative index leaked in a -inf tie class"
    _check_prefill_exact(logits, out, rs, re, top_k)


@_PREFILL_DTYPES
@pytest.mark.parametrize("rows", [128, 256, 300], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("top_k", [512, 1024, 2048], ids=lambda k: f"k{k}")
def test_prefill_tie_heavy_chunk(top_k, rows, dtype):
    """A chunk of tie-heavy rows (values on a half-integer grid, so the K-th value sits in a
    large tie class) whose windows grow by one column every four rows: the radix narrowing
    ends inside a tie class on most rows, on the BLK=1024, 512 and 256 plans (BF16 prefill
    narrows 16-bit keys)."""
    n = 4096
    gen = torch.Generator(device=_DEV).manual_seed(top_k + rows)
    stride = ((n + 256 + 255) // 256) * 256
    full = torch.round(torch.randn((rows, stride), generator=gen, device=_DEV) * 64) / 2
    lg = full.to(dtype)[:, :n]
    r = torch.arange(rows, device=_DEV)
    re = (n - (rows - 1 - r) // 4).to(torch.int32)
    rs = torch.zeros((rows,), dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, top_k)


@_PREFILL_DTYPES
@pytest.mark.parametrize("top_k, n", [(512, 4099), (2048, 131075)], ids=lambda v: f"n{v}")
def test_prefill_deepgemm_single_row_odd_width(top_k, n, dtype):
    """A 1-row tile with an odd num_k_tokens on a DeepGEMM-strided view must
    use stride(0) (not shape[1]) and stay exact — the fully-cached follow-up
    turn that the varlen 1-row rule would wrongly reject."""
    rows = 1
    ks = [0]
    ke = [n]
    lg, rs, re = _make_prefill_case(rows, n, ks, ke, top_k=top_k, seed=n, dtype=dtype)
    assert lg.stride(0) % 256 == 0 and lg.shape[1] == n  # DeepGEMM-like view
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, top_k)


def test_prefill_slab_over_gridy_limit():
    """> 65535 rows in one call must be slabbed (gridDim.y <= 65535)."""
    k = 512
    rows = 70000
    n = 2048
    stride = ((n + 256 + 255) // 256) * 256
    lg = torch.randn((rows, stride), dtype=torch.float32, device=_DEV)[:, :n]
    rs = torch.zeros((rows,), dtype=torch.int32, device=_DEV)
    re = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    idx = torch.tensor([0, 1, 32767, 32768, 65535, 65536, 69999], device=_DEV)
    _check_prefill_exact(lg[idx], out[idx].contiguous(), rs[idx], re[idx], k)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda d: _DTYPE_IDS[d])
def test_prefill_16bit_slab_tail_on_another_tier(dtype):
    """A 16-bit call of 32768 + 200 rows runs a BLK=256 v16 slab and a 200-row BLK=512
    tail slab; rows of both slabs are exact."""
    k = 512
    rows = 32768 + 200
    n = 2048
    assert ss_host._prefill_tier(32768, n, k) == 2 and ss_host._prefill_tier(200, n, k) == 1
    stride = ((n + 256 + 255) // 256) * 256
    lg = torch.randn((rows, stride), dtype=torch.float32, device=_DEV).to(dtype)[:, :n]
    rs = torch.zeros((rows,), dtype=torch.int32, device=_DEV)
    re = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out)
    torch.cuda.synchronize()
    idx = torch.tensor([0, 1, 32767, 32768, 32900, rows - 1], device=_DEV)
    _check_prefill_exact(lg[idx], out[idx].contiguous(), rs[idx], re[idx], k)


def test_prefill_engine_key_distinct_from_decode():
    """The prefill compile shares the DSv3.2 decode varlen tuple (next_n=1,
    cr_shift=0) but has a distinct prologue, so the compile keys must differ."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as dev

    tpl = (256, 8, 4, 256, 2, False, False, 1, 0, 1)
    a = dev.get_compiled(tpl, hint_free=True)
    b = dev.get_compiled(tpl, hint_free=True, prefill=True)
    assert a is not b
    # the bf16 prefill engine is a third, dtype-keyed specialization
    tpl16 = (256, 4, 4, 256, 2, False, False, 1, 0, 1)
    c = dev.get_compiled(tpl16, hint_free=True, prefill=True, dtype="bf16")
    d16 = dev.get_compiled(tpl16, hint_free=True, dtype="bf16")
    assert c is not d16 and c is not dev.get_compiled(tpl16, hint_free=True, prefill=True)
    # the fp16 engines are keyed apart from both the fp32 and the bf16 ones
    h = dev.get_compiled(tpl16, hint_free=True, prefill=True, dtype="f16")
    assert h is not c and h is not dev.get_compiled(tpl16, hint_free=True, dtype="f16")


def test_prefill_guards():
    k = 512
    n = 4096
    stride = ((n + 256 + 255) // 256) * 256
    lg = torch.randn((3, stride), dtype=torch.float32, device=_DEV)[:, :n]
    rs = torch.zeros((3,), dtype=torch.int32, device=_DEV)
    re = torch.full((3,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((3, k), -7, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="float32, bfloat16 or float16"):
        ss_host.run_prefill(lg.to(torch.float64), rs, re, out)
    for dtype in (torch.bfloat16, torch.float16):
        # 16-bit rows must keep a 16-byte (8-element) row stride; a float4-only stride is rejected
        lg16_bad = torch.randn((3, n + 4), dtype=dtype, device=_DEV)[:, :n]
        with pytest.raises(RuntimeError, match="multiple of 8"):
            ss_host.run_prefill(lg16_bad, rs, re, out)
        # a well-formed 16-bit view runs (and is exact)
        lg16 = lg.to(dtype)
        out16 = torch.full((3, k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_prefill(lg16, rs, re, out16)
        torch.cuda.synchronize()
        _check_prefill_exact(lg16, out16, rs, re, k)
        # 16-bit prefill needs K >= 8: a shorter window would run entirely in the tail loop,
        # which does not mask the lanes before a misaligned window start
        with pytest.raises(RuntimeError, match="index_topk >= 8"):
            ss_host.run_prefill(
                lg16, rs, re, torch.full((3, 4), -7, dtype=torch.int32, device=_DEV)
            )
    with pytest.raises(RuntimeError, match="row_starts"):
        ss_host.run_prefill(lg, rs.to(torch.int64), re, out)
    with pytest.raises(RuntimeError, match="row_starts/row_ends length"):
        ss_host.run_prefill(lg, rs[:2], re, out)
    with pytest.raises(RuntimeError, match="multiple of 4"):
        ss_host.run_prefill(lg, rs, re, torch.full((3, k + 2), -7, dtype=torch.int32, device=_DEV))
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ss_host.run_prefill(lg[:, 1:], rs, re, out)  # base offset by 1 float


def test_prefill_fp16_exact() -> None:
    """The fp16 prefill engine (main family, window mode) is exact
    across misaligned window starts, a short row, an identity row and poisoned out-of-window
    columns, and the readiness query sees the compiled engine."""
    rows, n, k = 8, 8192, 512
    ks = [0, 5, 9, 16, 0, 3, 7, 1]
    ke = [n, n - 3, n // 2, n, k + 1, k - 5, n - 100, n]
    lg, rs, re = _make_prefill_case(rows, n, ks, ke, top_k=k, seed=1616, dtype=torch.float16)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out, max_row_len=n)
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, k)
    assert ss_host.prefill_ready(lg, out, max_row_len=n)


@_PREFILL_DTYPES
def test_prefill_warmup_idempotent_and_no_rejit(dtype):
    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as dev

    k = 512
    ss_host.warmup_prefill(k, 32768, dtype=dtype)
    before = len(ss_host._PREFILL_WARMUP_DONE)
    ss_host.warmup_prefill(k, 32768, dtype=dtype)
    assert len(ss_host._PREFILL_WARMUP_DONE) == before, "warmup not idempotent"
    orig = dev.get_compiled
    calls = {"n": 0}

    def counting(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    dev.get_compiled = counting
    try:
        for rows in (1, 8, 37, 74, 100, 296, 297, 4096):
            for nkv in (4096, 16384, 32768):
                stride = ((nkv + 256 + 255) // 256) * 256
                lg = torch.zeros((rows, stride), dtype=dtype, device=_DEV)[:, :nkv]
                rs = torch.zeros((rows,), dtype=torch.int32, device=_DEV)
                re = torch.full((rows,), nkv, dtype=torch.int32, device=_DEV)
                out = torch.empty((rows, k), dtype=torch.int32, device=_DEV)
                ss_host.run_prefill(lg, rs, re, out, max_row_len=nkv)
    finally:
        dev.get_compiled = orig
    assert calls["n"] == 0, f"warmup missed keys: {calls['n']} live compiles"
    tag = _DTYPE_IDS[dtype]
    # the reachable engine set for this k above the k-th column: one tier-0 key
    # per bucket where a <= wave-row launch keeps the BLK=1024 plan at either
    # bucket edge, plus the bucket-free tier-1 and tier-2 keys — and nothing else
    # (buckets <= k belong to identity-only launches other tests make directly;
    # production never requests them: scores.shape[1] <= top_k takes the radix path).
    # Every row stride here fits 16-bit indices, so the 16-bit tier-2 key is the v16 one.
    lo = ss_host._prefill_bucket(k + 1)
    want = {
        _prefill_key(1, k, 0, tag),
        _prefill_key(2, k, 0, tag, v16=dtype is not torch.float32),
    }
    bk = lo
    while bk <= 32768:
        for n_env in (bk // 2 + 1, bk):
            if ss_host._prefill_tier(1, n_env, k, _device_wave()) == 0:
                want.add(_prefill_key(0, k, bk, tag))
        bk <<= 1
    # deterministic prefill keys carry a fifth element (True); an earlier
    # deterministic test in the same process must not enter the comparison
    have = {
        kk
        for kk in ss_host._PREFILL_CACHE
        if kk[4:5] != (True,) and kk[1] == k and kk[3] == tag and (kk[0] != 0 or kk[2] >= lo)
    }
    assert have == want, (have, want)
    # the capture-time readiness query agrees with the cache: warmed shape
    # ready, an unwarmed k (4 is valid but never compiled) not ready
    assert ss_host.prefill_ready(lg, out)
    assert not ss_host.prefill_ready(lg[:1], torch.empty((1, 4), dtype=torch.int32, device=_DEV))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda d: _DTYPE_IDS[d])
def test_prefill_16bit_tier2_staging_follows_row_stride(dtype, monkeypatch):
    """16-bit launches beyond two device waves (the BLK=256 tier-2 engine) stage code16|idx16
    words when the row stride fits 16-bit indices and keep the 32-bit staging above 65536.
    Warmup with an envelope whose rows can have a wider stride (65400 columns) compiles both
    engines; each launch below then looks up exactly the engine of its row stride and compiles
    nothing. Windows mix short and long rows, and the wide case selects past column 65535."""
    k = 1024  # leaves test_prefill_warmup_idempotent_and_no_rejit's k=512 key set intact
    tier2_start = 2 * _device_wave() + 1
    rows = tier2_start + 3
    tag = _DTYPE_IDS[dtype]
    ss_host.warmup_prefill(k, 65400, num_rows_list=(tier2_start,), dtype=dtype)
    for v16 in (True, False):
        assert _prefill_key(2, k, 0, tag, v16=v16) in ss_host._PREFILL_CACHE
    looked = []

    class _Recording(dict):
        def get(self, key, default=None):
            looked.append(key)
            return super().get(key, default)

    monkeypatch.setattr(ss_host, "_PREFILL_CACHE", _Recording(ss_host._PREFILL_CACHE))
    for ncols in (8192, 70000):
        ks = [0] * rows
        ke = [(r * 977) % ncols + 1 for r in range(rows)]
        ke[-1] = ncols
        lg, rs, re = _make_prefill_case(rows, ncols, ks, ke, top_k=k, seed=ncols, dtype=dtype)
        assert (lg.stride(0) <= 65536) == (ncols == 8192)
        out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
        assert ss_host.prefill_ready(lg, out)
        looked.clear()
        ss_host.run_prefill(lg, rs, re, out)
        # one lookup and no launcher build: the warmed engine of this row stride ran
        assert looked == [_prefill_key(2, k, 0, tag, v16=ncols == 8192)], looked
        torch.cuda.synchronize()
        _check_prefill_exact(lg, out, rs, re, k)


@_PREFILL_DTYPES
@pytest.mark.parametrize("rows", [64, None], ids=["r64", "tier2"])
def test_prefill_capture_no_host_sync(rows, dtype):
    """After warmup, a run_prefill call captures under a CUDA graph (proves no
    .item()/.max() host read); the larger case captures the BLK=256 engine (16-bit: v16)."""
    if rows is None:
        rows = 2 * _device_wave() + 1
    k = 512
    n = 8192
    ss_host.warmup_prefill(k, max(n, 32768), dtype=dtype)
    stride = ((n + 256 + 255) // 256) * 256
    lg = torch.randn((rows, stride), dtype=torch.float32, device=_DEV).to(dtype)[:, :n]
    rs = torch.zeros((rows,), dtype=torch.int32, device=_DEV)
    re = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(lg, rs, re, out, max_row_len=n)  # compile outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ss_host.run_prefill(lg, rs, re, out, max_row_len=n)
    g.replay()
    torch.cuda.synchronize()
    _check_prefill_exact(lg, out, rs, re, k)


@_PREFILL_DTYPES
def test_prefill_small_envelope_tier0_uses_sampled_plan(dtype):
    """<= 148-row prefill launches whose envelope lies above the tier-1 BLK=512
    plan's pair-sample gate (4096 for k <= 1024, 8192 for k > 1024) by the
    margin and at most 16384 must take that engine: the BLK=1024 tier-0 plan's
    compile-time gate is n > 16384, so under such an envelope every row would
    run the unsampled path. Tier selection is CPU-only; the launches below check
    the (tier, k, bucket) key each envelope creates, prefill_ready's agreement
    with it, and exactness on causal-ramp tail rows (ks = 0) and on a
    prefix-cache-hit window with a misaligned start (ks % 4 = lead) for every
    production K."""
    for rows in (1, 75, 148):
        for k in (512, 1024):
            for n_env in (1024, 2048, 4096, 4352):
                assert ss_host._prefill_tier(rows, n_env, k) == 0
            for n_env in (4353, 5000, 8192, 16384):
                assert ss_host._prefill_tier(rows, n_env, k) == 1
            assert (
                ss_host._prefill_tier(rows, 16385, k) == 0
                and ss_host._prefill_tier(rows, 32768, k) == 0
            )
        for n_env in (4099, 8192, 8448):
            assert ss_host._prefill_tier(rows, n_env, 2048) == 0
        for n_env in (8449, 12288, 16384):
            assert ss_host._prefill_tier(rows, n_env, 2048) == 1
        assert ss_host._prefill_tier(rows, 32768, 2048) == 0
    for rows in (149, 296):
        assert (
            ss_host._prefill_tier(rows, 4099, 512) == 1
            and ss_host._prefill_tier(rows, 32768, 512) == 1
        )
    assert (
        ss_host._prefill_tier(297, 8192, 512) == 2 and ss_host._prefill_tier(297, 32768, 2048) == 2
    )
    rows = 64
    for k in (512, 1024, 2048):
        for n in (4099, 8192, 16384, 32768):
            tier = ss_host._prefill_tier(rows, n, k, _device_wave())
            assert tier == (
                1 if ss_host._prefill_scpb_tier1(k) + ss_host._PREFILL_T1_MARGIN < n <= 16384 else 0
            )
            ks = [0] * rows
            ke = list(range(n - rows + 1, n + 1))
            lg, rs, re = _make_prefill_case(rows, n, ks, ke, top_k=k, seed=n + k, dtype=dtype)
            out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
            ss_host.run_prefill(lg, rs, re, out, max_row_len=n)
            torch.cuda.synchronize()
            bucket = ss_host._prefill_bucket(n)
            assert _prefill_key(tier, k, bucket, _DTYPE_IDS[dtype]) in ss_host._PREFILL_CACHE
            assert ss_host.prefill_ready(lg, out, max_row_len=n)
            _check_prefill_exact(lg, out, rs, re, k)
        # prefix-cache-hit window on the small-envelope tier-1 engine: ks % 4 == 1
        n = 8192
        ks = [4 * 100 + 1] * rows
        ke = list(range(n - rows + 1, n + 1))
        lg, rs, re = _make_prefill_case(rows, n, ks, ke, top_k=k, seed=7 * k, dtype=dtype)
        out = torch.full((rows, k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_prefill(lg, rs, re, out, max_row_len=n)
        torch.cuda.synchronize()
        _check_prefill_exact(lg, out, rs, re, k)


def _bf16_varlen_lengths(kv: list[int], next_n: int, compress_ratio: int, ncols: int) -> list[int]:
    return [
        min(max(kv[row // next_n] - next_n + row % next_n + 1, 0) // compress_ratio, ncols)
        for row in range(len(kv) * next_n)
    ]


_DTYPES_16BIT = (torch.bfloat16, torch.float16)
_LOW_DTYPE_PARAMS = pytest.mark.parametrize(
    "dtype", _DTYPES_16BIT, ids=[_DTYPE_IDS[dtype] for dtype in _DTYPES_16BIT]
)
# fp16 encoding edge patterns (subnormals, zero band, signed zeros, +inf runs, the fp16 maximum);
# bf16 runs the same rows as ordinary data
_FP16_EDGE_PATTERNS = (
    "subnormal",
    "zero_band",
    "zero_kth_pos",
    "zero_kth_neg",
    "posinf_many",
    "fp16max",
)


def _make_low_varlen_case(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """16-bit varlen case in an arena of ``dtype`` (RNE cast of the fp32 construction): aligned
    storage offset, odd logical width (rounded up to a multiple of 8 for a single row, whose
    width is its npad), per-request windows (full row, shortened row, short path, empty).
    Patterns: the generic ones (ties / infinities / crosszero) and the fp16 edge patterns --
    subnormal band 2^-24..2^-14 with the K-th inside it, zero band (0, 2^-25] -> +-0 and
    (2^-25, 2^-24] -> 0x0001 with the K-th inside it, the K-th exactly +0.0 or -0.0, more than K
    elements equal to +inf, the K-th at the fp16 maximum 65504 with fp32 values above it casting
    to +inf."""
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    # An aligned storage offset and an odd logical width exercise arena views.
    stride = (ncols + 255) // 256 * 256 + (256 if rows > 1 else 0)
    offset = 8
    storage = torch.empty(rows * stride + offset, dtype=dtype, device=_DEV)
    arena = storage[offset:].view(rows, stride)
    arena.copy_(torch.randn((rows, stride), generator=generator, device=_DEV))
    if pattern == "ties":
        arena.copy_((arena.float() * 2).round())
        arena[:, 0::7] = -0.0
        arena[:, 1::7] = 0.0
    elif pattern == "infinities":
        arena[:, 17] = float("inf")
        arena[1::4] = float("-inf")
        arena[2::4, top_k // 2 :] = float("-inf")
        arena[3::4, : top_k + 11] = float("inf")
    elif pattern == "crosszero":
        arena.copy_(-arena.float().abs() * 0.015625)
        arena[:, : top_k // 2].abs_()
        arena[:, top_k // 2 : 3 * top_k // 4] = 0.0
    elif pattern == "subnormal":
        # magnitudes 2^-24 .. 2^-14; top_k // 2 positives, so the K-th is a negative band value
        magnitude = torch.exp2(
            torch.rand((rows, stride), generator=generator, device=_DEV) * 10.0 - 24.0
        )
        arena.copy_(-magnitude)
        arena[:, : top_k // 2] = magnitude[:, : top_k // 2]
    elif pattern == "zero_band":
        arena.copy_(-arena.float().abs() - 0.5)
        band = torch.randperm(ncols, generator=generator, device=_DEV)[: 2 * top_k]
        signs = torch.where(
            torch.rand((rows, band.numel()), generator=generator, device=_DEV) < 0.5, -1.0, 1.0
        )
        arena[:, band] = (
            torch.rand((rows, band.numel()), generator=generator, device=_DEV) * 2.0**-24 * signs
        ).to(dtype)
    elif pattern in ("zero_kth_pos", "zero_kth_neg"):
        arena.copy_(-arena.float().abs() - 0.5)
        zeros = torch.randperm(ncols, generator=generator, device=_DEV)[: top_k + top_k // 4]
        arena[:, zeros] = 0.0 if pattern == "zero_kth_pos" else -0.0
    elif pattern == "posinf_many":
        many = torch.randperm(ncols, generator=generator, device=_DEV)[: top_k + 7]
        arena[:, many] = float("inf")
    elif pattern == "fp16max":
        # fp16 rounds the finite construction to the 65k binade; 70000 casts to +inf (finite in bf16)
        arena.copy_(torch.randn((rows, stride), generator=generator, device=_DEV) * 8.0 + 65400.0)
        arena[:, :5] = torch.tensor(70000.0, dtype=torch.float32, device=_DEV).to(dtype)
        arena[:, 5 : 5 + top_k + top_k // 4] = 65504.0
    else:
        raise ValueError(f"unknown test pattern: {pattern}")
    # A single row has no row stride: the host takes its logical width as npad (multiple of 8).
    logits = arena[:, : ncols if rows > 1 else (ncols + 7) // 8 * 8]
    kv_pattern = [ncols * compress_ratio, (ncols - 7) * compress_ratio, top_k - 3, 0]
    kv = [kv_pattern[request % len(kv_pattern)] for request in range(rows // next_n)]
    lengths = _bf16_varlen_lengths(kv, next_n, compress_ratio, ncols)
    for row, valid in enumerate(lengths):
        arena[row, valid:] = float("inf")
    return logits, torch.tensor(kv, dtype=torch.int32, device=_DEV), lengths


def _check_low_varlen_exact(
    logits: torch.Tensor,
    indices: torch.Tensor,
    lengths: list[int],
    values: torch.Tensor | None = None,
) -> None:
    top_k = indices.shape[1]
    output_values = None
    if values is not None:
        # Optional values retain the existing flattened [rows * K] ABI even
        # when the supplied scratch buffer has more than K columns.
        count = logits.shape[0] * top_k
        output_values = values.flatten()[:count].view(-1, top_k)
        assert bool((values.flatten()[count:] == 7.0).all())
    for row, valid in enumerate(lengths):
        count = min(valid, top_k)
        idx = indices[row, :count].long()
        assert bool(((idx >= 0) & (idx < valid)).all()), f"row {row}: out-of-range index"
        assert idx.unique().numel() == count, f"row {row}: duplicate indices"
        assert bool((indices[row, count:] == -1).all()), f"row {row}: invalid tail padding"
        gathered = logits[row, idx]
        reference = torch.topk(logits[row, :valid], count).values
        assert torch.equal(
            (gathered.float() + 0.0).sort().values,
            (reference.float() + 0.0).sort().values,
        ), f"row {row}: {logits.dtype} top-K value multiset mismatch"
        if output_values is not None:
            assert torch.equal(output_values[row, :count], gathered.float())
            assert bool((output_values[row, count:] == torch.finfo(torch.float32).min).all())


@_LOW_DTYPE_PARAMS
def test_selfsampling_topk_low_precision_tie_rows(dtype: torch.dtype) -> None:
    """A packed vector can cross the valid boundary on any of the five decode steps."""
    batch, next_n, k, width = 32, 5, 2048, 180032
    kv = [180003, 65539, k + 3, 4] * (batch // 4)
    lengths = [max(0, n - next_n + j + 1) for n in kv for j in range(next_n)]
    logits = torch.full((batch * next_n, width), float("inf"), dtype=dtype, device=_DEV)
    for r, n in enumerate(lengths):
        row = logits[r, :n]
        row.zero_()
        if r % next_n == 1 and n:
            row[-15:] = 2
        elif r % next_n == 2 and n:
            row[::17] = -0.0
            row[-1] = float("inf")
        elif r % next_n == 3 and n:
            row[0] = -1
            row[7::37] = 1
        elif r % next_n == 4 and n:
            row[1::2] = -float("inf")
            row[3::71] = 1
    lens = torch.tensor(kv, device=_DEV, dtype=torch.int32)
    indices = torch.full((batch * next_n, k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((batch * next_n, k + 13), 7.0, device=_DEV)

    def run():
        ss_host.run_varlen(
            logits, lens, indices, max_seq_len=width, next_n=next_n, compress_ratio=1, values=values
        )

    run()
    _check_low_varlen_exact(logits, indices, lengths, values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    shorter = [min(n, k + 11) for n in kv]
    lens.copy_(torch.tensor(shorter, dtype=torch.int32, device=_DEV))
    graph.replay()
    lengths = [max(0, n - next_n + j + 1) for n in shorter for j in range(next_n)]
    _check_low_varlen_exact(logits, indices, lengths, values)


def test_selfsampling_bf16_cluster_long_zero_prefix_replay() -> None:
    """A zero sample can hide winners in either CTA, a partial vector, or the padded tail."""
    batch, next_n, cr, k, width = 32, 2, 4, 512, 262144
    kv = [width * cr - 64, width * cr - 17, (k + 1) * cr, 0] * (batch // 4)
    lens = torch.tensor(kv, device=_DEV, dtype=torch.int32)
    logits = torch.empty((batch * next_n, width), dtype=torch.bfloat16, device=_DEV)
    indices = torch.full((batch * next_n, k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((batch * next_n, k + 1), 7.0, device=_DEV)

    def fill(lengths: list[int], step: int) -> None:
        logits.fill_(float("inf"))
        for r, n in enumerate(lengths):
            row = logits[r, :n]
            row.zero_()
            if not n:
                continue
            pattern = (r // 2 + r % 2 + step) % 10
            if pattern == 1:
                row[-1] = float("inf")
            elif pattern == 2:
                row[n // 2] = 2.0
                row[min(n - 1, 8199)] = 3.0
            elif pattern == 3:
                row[-min(n, 1500) :: 3] = 1.0
            elif pattern == 4:
                row[::3] = -0.0
                row[19::397] = 1.0
            elif pattern == 5:
                row[0] = -float("inf")
                row[1::467] = 1.0
            elif pattern == 6:
                row.fill_(-0.0)
                row[n // 4] = float("inf")
            elif pattern in (7, 8):
                # Aligned 7680- and 7688-score windows straddle the 8196-record staging limit.
                row[0] = 1.0
                row[min(n - 1, 7679 + (pattern - 7) * 8)] = 2.0
            elif pattern == 9:
                row[n // 8 : n // 8 + 600] = 1.0
                row[3 * n // 4 : 3 * n // 4 + 600] = 2.0

    def run() -> None:
        ss_host.run_varlen(
            logits,
            lens,
            indices,
            max_seq_len=width * cr,
            next_n=next_n,
            compress_ratio=cr,
            values=values,
        )

    lengths = _bf16_varlen_lengths(kv, next_n, cr, width)
    fill(lengths, 0)
    run()
    _check_low_varlen_exact(logits, indices, lengths, values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    kv = kv[1:] + kv[:1]
    lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
    lengths = _bf16_varlen_lengths(kv, next_n, cr, width)
    fill(lengths, 1)
    indices.fill_(-7)
    values.fill_(7.0)
    graph.replay()
    _check_low_varlen_exact(logits, indices, lengths, values)


def _routes_as_picked() -> bool:
    """Whether this GPU routes the fixed test shapes as the GPUs they were picked on (datacenter
    Blackwell and 132-SM Hopper). A smaller Hopper part such as the 78-SM H20 routes some of them
    to another kernel family; the tests still check the results there."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor != 90 or props.multi_processor_count == 132


def _picked_family(family: str, rows: int, n: int, top_k: int, dtype: torch.dtype) -> str:
    """The family a fixed test shape picked for ``family`` runs on this GPU: 132-SM Hopper parts
    run the tall batches the tall-batch engine takes (its routing test checks the bands)."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    sm_version = props.major * 10 + props.minor
    tall = ss_host._tallws_gate(
        rows, n, top_k, props.multi_processor_count, sm_version, dtype, False
    )
    return "tallws" if tall else family


def _launcher_family(
    dtype: torch.dtype,
    logits: torch.Tensor,
    top_k: int,
    n_env: int,
    next_n: int,
    compress_ratio: int,
) -> str:
    """Family of the cached 16-bit launcher a ``run_varlen`` call used (the launcher key layout
    of ``_run_varlen_16``: rows, row stride, K, clamped envelope, next_n, cr, device, profile)."""
    rows = logits.shape[0]
    npad = logits.stride(0) if rows > 1 else logits.shape[1]
    key = _varlen_cache_key(
        rows,
        npad,
        top_k,
        min(max(n_env, 1), npad),
        next_n,
        compress_ratio,
        torch.cuda.current_device(),
    )
    return str(ss_host._varlen_cache_for(dtype)[key][0])


_LOW_VARLEN_CASES = [
    pytest.param(1, 65536, 2048, 1, 1, "ties", id="regclus_bs1_k2048"),
    pytest.param(4, 131072, 1024, 1, 4, "infinities", id="regclus_cr4"),
    pytest.param(4, 262144, 2048, 1, 1, "infinities", id="regclus_cs16"),
    pytest.param(4, 32768, 512, 4, 4, "ties", id="regclus_mtp4"),
    pytest.param(4, 8192, 2048, 4, 1, "infinities", id="reg_mtp4"),
    pytest.param(8, 4099, 512, 4, 4, "ties", id="reg_odd_width"),
    pytest.param(4, 2048, 1024, 1, 4, "infinities", id="reg_small"),
    pytest.param(64, 65536, 2048, 1, 1, "crosszero", id="dense_crosszero_b64"),
    pytest.param(128, 65536, 2048, 1, 1, "crosszero", id="dense_crosszero_b128"),
    pytest.param(16, 262144, 2048, 1, 1, "infinities", id="dense_split"),
    pytest.param(256, 32768, 1024, 1, 4, "ties", id="main_nonsplit"),
    pytest.param(32, 262144, 512, 4, 4, "infinities", id="cluster_mtp4"),
    pytest.param(4, 8195, 512, 1, 1, "infinities", id="reg_odd_tail"),
]


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize("rows,ncols,top_k,next_n,compress_ratio,pattern", _LOW_VARLEN_CASES)
def test_selfsampling_topk_varlen_16bit_exactness(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
    dtype: torch.dtype,
) -> None:
    """Native 16-bit paths give the exact top-K value multiset, valid unique indices, -1 tails and
    the FP32 values output under per-request row windows."""
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, pattern, dtype
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    _check_low_varlen_exact(logits, indices, lengths, values)


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize("pattern", _FP16_EDGE_PATTERNS)
@pytest.mark.parametrize(
    "rows,ncols,top_k,compress_ratio,family",
    [
        pytest.param(128, 65536, 2048, 1, "main", id="main_dense"),
        pytest.param(512, 16384, 512, 4, "main", id="main_v16"),
        pytest.param(64, 65536, 1024, 4, "clus", id="clus"),
        pytest.param(4, 2048, 1024, 4, None, id="reg_small"),
        pytest.param(4, 131072, 1024, 4, None, id="regclus_cr4"),
        pytest.param(8, 1027, 1024, 4, "complement", id="complement"),
    ],
)
def test_selfsampling_topk_varlen_16bit_edge_patterns(
    rows: int,
    ncols: int,
    top_k: int,
    compress_ratio: int,
    family: str | None,
    pattern: str,
    dtype: torch.dtype,
) -> None:
    """fp16 edge patterns on every family -- subnormal band, zero band,
    K-th exactly +-0, more than K infinities, 65504 at the K-th -- with bf16 running the same
    rows as the control."""
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, 1, compress_ratio, pattern, dtype
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    if family is not None and _routes_as_picked():
        assert _launcher_family(dtype, logits, top_k, ncols, 1, compress_ratio) == _picked_family(
            family, rows, ncols, top_k, dtype
        )
    _check_low_varlen_exact(logits, indices, lengths, values)


@pytest.mark.parametrize(
    "rows,ncols,top_k,compress_ratio,family",
    [
        pytest.param(128, 65536, 2048, 1, "main", id="main_dense"),
        pytest.param(512, 8192, 512, 4, "main", id="main_v16"),
        pytest.param(512, 32768, 2048, 1, "main", id="main_v16_dense"),
        pytest.param(256, 32768, 1024, 4, "main", id="main_blk512"),
        pytest.param(8, 262144, 1024, 4, "main", id="main_split_bs8"),
        pytest.param(64, 65536, 1024, 4, "clus", id="clus"),
    ],
)
def test_selfsampling_topk_varlen_fp16_main_clus_smoke(
    rows: int, ncols: int, top_k: int, compress_ratio: int, family: str, monkeypatch
) -> None:
    """Native FP16 on the streaming families: tie-aware exact
    top-K values, valid unique indices, -1 tails and the FP32 values output on random fp16
    rows whose windows cover the full row, a shortened row, the short path and an empty row. The FP16
    code-radix routes and the tall-batch engine are switched off so each shape keeps the streaming
    family under test."""
    monkeypatch.setattr(ss_host, "_REG_CODE_RADIX_16BIT", False)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
    _without_tall_ws(monkeypatch)  # it takes main_dense on 132-SM Hopper
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    logits = torch.randn((rows, ncols), generator=generator, device=_DEV).to(torch.float16)
    kv_pattern = [ncols * compress_ratio, (ncols - 7) * compress_ratio, top_k - 3, 0]
    kv = [kv_pattern[row % len(kv_pattern)] for row in range(rows)]
    lengths = _bf16_varlen_lengths(kv, 1, compress_ratio, ncols)
    for row, valid in enumerate(lengths):
        logits[row, valid:] = float("inf")
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    key = _varlen_cache_key(
        rows, ncols, top_k, ncols, 1, compress_ratio, torch.cuda.current_device()
    )
    if _routes_as_picked():
        assert ss_host._VARLEN_CACHE_FP16[key][0] == family
    _check_low_varlen_exact(logits, indices, lengths, values)


_FP16_REG_PATTERNS = (
    "ties",
    "infinities",
    "crosszero",
    "narrow_band",
    "subnormal_band",
    "zero_band",
    "zero_kth",
    "max65504",
    "posinf_many",
)


def _make_fp16_reg_case(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """fp16 register-family case with the arena layout and request windows of
    ``_make_low_varlen_case``: an fp32 arena built per pattern and cast once (RNE) to float16, so
    the reference is torch.topk of exactly the rows the kernel reads.

    Beyond the three generic patterns: ``narrow_band`` (one binade [-2, -1] on a 1/256 grid, so the
    K-th sits in a large tie class), ``subnormal_band`` (the first K columns hold the top-K with
    magnitudes 2^-24 .. 1.5 * 2^-14, so the codes around the K-th are subnormal), ``zero_band``
    ((0, 2^-25] -> +-0 and (2^-25, 2^-24] -> 0x0001), ``zero_kth`` (the K-th exactly +-0),
    ``max65504`` (ties at -65504 / -65472, next to -inf; fp32 magnitudes above 65504 saturate to
    +-inf) and ``posinf_many`` (more than K elements equal to +inf: the key-space escape).
    """
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    stride = (ncols + 255) // 256 * 256 + (256 if rows > 1 else 0)
    offset = 8
    storage = torch.empty(rows * stride + offset, dtype=torch.float16, device=_DEV)
    arena = storage[offset:].view(rows, stride)
    base = torch.randn((rows, stride), generator=generator, device=_DEV)
    if pattern == "ties":
        base = (base * 2).round()
        base[:, 0::7] = -0.0
        base[:, 1::7] = 0.0
    elif pattern == "infinities":
        base[:, 17] = float("inf")
        base[1::4] = float("-inf")
        base[2::4, top_k // 2 :] = float("-inf")
        base[3::4, : top_k + 11] = float("inf")
    elif pattern == "crosszero":
        base = -base.abs() * 0.015625
        base[:, : top_k // 2].abs_()
        base[:, top_k // 2 : 3 * top_k // 4] = 0.0
    elif pattern == "narrow_band":
        base = -(1.0 + torch.rand((rows, stride), generator=generator, device=_DEV))
        base = (base * 256).round() / 256
    elif pattern == "subnormal_band":
        magnitude = torch.exp2(
            torch.rand((rows, stride), generator=generator, device=_DEV) * 3.0 - 13.0
        )
        head = torch.exp2(torch.rand((rows, top_k), generator=generator, device=_DEV) * 10.0 - 24.0)
        head[:, top_k - 1] = 1.5 * 2.0**-14
        magnitude[:, :top_k] = head
        base = -magnitude
        base[:, : top_k // 8] = magnitude[:, : top_k // 8]
    elif pattern == "zero_band":
        base = -base.abs() - 0.5
        band = torch.randperm(stride, generator=generator, device=_DEV)[: 2 * top_k]
        signs = torch.where(
            torch.rand((rows, 2 * top_k), generator=generator, device=_DEV) < 0.5, -1.0, 1.0
        )
        base[:, band] = (
            torch.rand((rows, 2 * top_k), generator=generator, device=_DEV) * 2.0**-24 * signs
        )
    elif pattern == "zero_kth":
        base = -base.abs() - 0.5
        zero_cols = torch.randperm(stride, generator=generator, device=_DEV)[: top_k + top_k // 4]
        base[:, zero_cols] = 0.0
        base[:, zero_cols[::2]] = -0.0
    elif pattern == "max65504":
        base = -((base * 2).round() + 65500.0)
        base[1::2, 5::97] = -70000.0
        base[:, 11::131] = 70000.0
    elif pattern == "posinf_many":
        many = torch.randperm(ncols, generator=generator, device=_DEV)[: top_k + 7]
        base[:, many] = float("inf")
    else:
        raise ValueError(f"unknown fp16 test pattern: {pattern}")
    arena.copy_(base)
    logits = arena[:, :ncols]
    kv_pattern = [ncols * compress_ratio, (ncols - 7) * compress_ratio, top_k - 3, 0]
    kv = [kv_pattern[request % len(kv_pattern)] for request in range(rows // next_n)]
    lengths = _bf16_varlen_lengths(kv, next_n, compress_ratio, ncols)
    for row, valid in enumerate(lengths):
        arena[row, valid:] = float("inf")
    if pattern == "posinf_many":
        # the edge case is present: more than K +inf inside row 0's window
        assert int(torch.isposinf(logits[0, : lengths[0]]).sum()) > top_k
    return logits, torch.tensor(kv, dtype=torch.int32, device=_DEV), lengths


@pytest.mark.parametrize("pattern", _FP16_REG_PATTERNS)
@pytest.mark.parametrize(
    "rows,ncols,top_k,next_n,compress_ratio",
    [
        pytest.param(4, 8192, 2048, 4, 1, id="reg_mtp4"),
        pytest.param(8, 4099, 512, 4, 4, id="reg_odd_width"),
        pytest.param(4, 2048, 1024, 1, 4, id="reg_small"),
        pytest.param(4, 8195, 512, 1, 1, id="reg_odd_tail"),
    ],
)
def test_selfsampling_topk_varlen_fp16_reg_exactness(
    rows: int, ncols: int, top_k: int, next_n: int, compress_ratio: int, pattern: str
) -> None:
    """Native FP16 on the register family under default routing (which sends most of these shapes
    to the code-radix kernels): the four register-routed shapes of the 16-bit exactness set under
    the generic and the fp16 edge patterns; tie-aware exact values, valid unique indices, -1 tails
    and the FP32 values output, with the register family asserted on the fp16 launcher cache."""
    logits, kv_lens, lengths = _make_fp16_reg_case(
        rows, ncols, top_k, next_n, compress_ratio, pattern
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    npad = logits.stride(0) if rows > 1 else ncols
    families = {
        key: launcher[0]
        for key, launcher in ss_host._VARLEN_CACHE_FP16.items()
        if key[:6] == (rows, npad, top_k, ncols, next_n, compress_ratio)
    }
    assert set(families.values()) == {"reg"}, families
    _check_low_varlen_exact(logits, indices, lengths, values)


_FP16_REGCLUS_SHAPES = [
    pytest.param(1, 65536, 2048, 1, 1, id="regclus_bs1_k2048"),
    pytest.param(4, 131072, 1024, 1, 4, id="regclus_cr4"),
    pytest.param(4, 262144, 2048, 1, 1, id="regclus_cs16"),
    pytest.param(4, 32768, 512, 4, 4, id="regclus_mtp4"),
    # fp16 window on single-vector (VPT == 1) K=2048 builds at N = 16K, 32K and 64K (odd width) and
    # an MTP row set; the window either hits (whole-bin emit of the K-th code) or misses into the
    # linear rebuild, both tie-aware exact
    pytest.param(2, 16400, 2048, 1, 1, id="window_n16k"),
    pytest.param(4, 32768, 2048, 1, 1, id="window_n32k"),
    pytest.param(2, 65551, 2048, 1, 1, id="window_n64k_odd"),
    pytest.param(4, 32768, 2048, 4, 1, id="window_mtp4"),
]
_FP16_PATTERNS = (
    "ties",
    "infinities",
    "subnormal",
    "zero_kth",
    "large",
    "zero_band",
    "posinf_many",
)


def test_selfsampling_topk_fp16_dense_window_geometry() -> None:
    """The fp16 dense window keeps one exact code per bin over the value reach of the bf16
    window on the 1024-thread builds: 8x the bins (2,048, an 8 KB histogram), an 11-bit bin
    field in the staged word, a 1,023-code re-anchor below the sampled K-th, and the
    histogram's extra words taken from the staging capacity so the smem total (the
    shared-memory carveout) equals the bf16 build's. The non-split 512/256-thread fp16 builds
    take 2x the bins (512, a 511-code window); bf16 and fp32 builds and fp16 linear-bin builds
    keep the 256-bin geometry. All but the 1024-thread fp16 builds keep the module-level
    index width."""
    import cutlass

    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as dev

    def kernel(dtype, dense: bool, tpl):
        return dev.GvrMainKernel(
            *tpl, varlen=True, next_n=1, cr_shift=0, hint_free=True, dtype=dtype, dense=dense
        )

    def geometry(dtype, dense: bool, tpl=(1024, 4, 1, 256, 2, False, False)):
        kern = kernel(dtype, dense, tpl)
        return kern.nbd, kern.hb, kern.idxb, kern.idxm, kern.anchor_lo

    base = (256, 256, dev.IDXB__main, dev.IDXM__main, 127)
    wide = (2048, 2048, 21, (1 << 21) - 1, 1023)
    mid = (512, 512, dev.IDXB__main, dev.IDXM__main, 255)
    assert geometry(cutlass.Float16, True) == wide
    assert geometry(cutlass.Float16, True, (1024, 1, 1, 256, 2, True, False)) == wide
    assert geometry(cutlass.Float16, True, (512, 4, 2, 256, 4, False, False)) == mid
    assert geometry(cutlass.Float16, True, (256, 4, 4, 256, 8, False, False)) == mid
    assert geometry(cutlass.Float16, False) == base
    assert geometry(cutlass.BFloat16, True) == base
    assert geometry(cutlass.BFloat16, False) == base
    assert geometry(cutlass.Float32, False) == base
    assert dev.IDXB__main == 22
    for tpl in ((1024, 4, 1, 256, 2, False, False), (1024, 1, 1, 256, 2, True, False)):
        f16 = kernel(cutlass.Float16, True, tpl)
        bf16 = kernel(cutlass.BFloat16, True, tpl)
        # smem-neutral: blob + histogram equal; the staging gives up exactly the extra words
        assert f16.dyn_bytes + 4 * f16.hb == bf16.dyn_bytes + 4 * bf16.hb
        assert f16.scpb == f16.sample_scpb < bf16.scpb
        assert f16.cmpb == bf16.cmpb and f16.sampling_cap == bf16.sampling_cap
    for tpl in ((512, 4, 2, 256, 4, False, False), (256, 4, 4, 256, 8, False, False)):
        f16 = kernel(cutlass.Float16, True, tpl)
        bf16 = kernel(cutlass.BFloat16, True, tpl)
        # 2x histogram words in static smem; the staging and the dynamic smem are unchanged
        assert f16.hb == 2 * bf16.hb
        assert (f16.scpb, f16.sample_scpb, f16.dyn_bytes) == (
            bf16.scpb,
            bf16.sample_scpb,
            bf16.dyn_bytes,
        )


def test_selfsampling_topk_main_kernel_compile_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh main-family specialization traces ``GvrMainKernel.kern`` with the launcher ABI
    and the resulting executable is reused from the compile cache."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as dev

    compile_kernel = dev.cute.compile
    compiled_kernels = []

    def record_compile(kernel, *args, **kwargs):
        assert isinstance(kernel, dev.GvrMainKernel)
        assert kernel.kern is not None
        assert len(args) == 21
        compiled_kernels.append(kernel)
        return compile_kernel(kernel, *args, **kwargs)

    monkeypatch.setattr(dev, "_COMPILE_CACHE", {})
    monkeypatch.setattr(dev.cute, "compile", record_compile)
    tpl = (256, 4, 4, 256, 8, False, False)

    compiled = dev.get_compiled(tpl)

    assert dev.get_compiled(tpl) is compiled
    assert len(compiled_kernels) == 1
    kernel = compiled_kernels[0]
    assert (kernel.blk, kernel.u, kernel.minb, kernel.nbs, kernel.kpt, kernel.split) == tpl[:6]


@pytest.mark.parametrize(
    "rows,ncols,top_k",
    [
        pytest.param(16, 262144, 2048, id="split"),
        pytest.param(128, 65536, 2048, id="blk1024"),
        pytest.param(1024, 65551, 2048, id="blk256_packed_idx"),
        pytest.param(512, 24591, 2048, id="v16"),
    ],
)
def test_selfsampling_topk_varlen_fp16_dense_window_exactness(
    rows: int, ncols: int, top_k: int, monkeypatch
) -> None:
    """fp16 K=2048 rows whose top values spread over several binades (the K-th sits
    hundreds to thousands of fp16 codes above the sampled rung) stay exact on every
    dense-window build: SPLIT, 1024-thread, 256-thread packed-index (a 512-thread slab on
    132-SM Hopper) and v16 staging. The tall-batch engine is switched off so each shape keeps
    the main family."""
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})  # its key does not record the gate
    _without_tall_ws(monkeypatch)  # it takes blk1024 and blk256_packed_idx on 132-SM Hopper
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    # odd logical widths ride a 64-aligned row stride (the 16-bit host needs a multiple of 8);
    # the stride tail and every row's tail beyond its length carry the +inf pad
    stride = (ncols + 63) // 64 * 64
    arena = torch.randn((rows, stride), generator=generator, device=_DEV) - 4.0
    spread = torch.rand((rows, 3 * top_k), generator=generator, device=_DEV) * 60.0 + 0.5
    arena[:, : 3 * top_k] = spread  # wide upper tail: the K-th is ~2,048th of 6,144 spread values
    arena[1::3, top_k // 2 : top_k] = 7.0  # a tie class well below the K-th
    arena = arena.to(torch.float16)
    arena[:, ncols:] = float("inf")
    logits = arena[:, :ncols]
    kv_pattern = [ncols, ncols - 7, top_k - 3, 0]
    kv = [kv_pattern[row % len(kv_pattern)] for row in range(rows)]
    lengths = _bf16_varlen_lengths(kv, 1, 1, ncols)
    for row, valid in enumerate(lengths):
        arena[row, valid:] = float("inf")
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(logits, kv_lens, indices, values=values, max_seq_len=ncols)
    torch.cuda.synchronize()
    key = _varlen_cache_key(rows, stride, top_k, ncols, 1, 1, torch.cuda.current_device())
    if _routes_as_picked():
        assert ss_host._VARLEN_CACHE_FP16[key][0] == "main"
    _check_low_varlen_exact(logits, indices, lengths, values)


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize(
    "rows,ncols,top_k,compress_ratio",
    [
        pytest.param(64, 32783, 2048, 1, id="regclus_k2048"),
        pytest.param(16, 163775, 2048, 1, id="clus_k2048"),
        pytest.param(64, 65536, 1024, 4, id="clus_k1024"),
        pytest.param(512, 16384, 512, 4, id="main_v16"),
        pytest.param(8, 8195, 512, 1, id="reg"),
        pytest.param(2, 32783, 2048, 1, id="bs2_k2048"),
    ],
)
def test_selfsampling_topk_varlen_16bit_near_k_rows(
    rows: int, ncols: int, top_k: int, compress_ratio: int, dtype: torch.dtype
) -> None:
    """Rows of K+3, K+2, K+1, K and K-3 valid elements next to full and empty rows, on half-integer
    data with ties at every K-th: the K-th of a near-K row sits at the row minimum, outside the
    sampled window, and short rows wider than one CTA still get the identity + (-1) tail."""
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    stride = (ncols + 63) // 64 * 64
    arena = (torch.randn((rows, stride), generator=generator, device=_DEV) * 6).round() / 2
    arena = arena.to(dtype)
    pattern = [ncols, top_k + 3, top_k + 2, top_k + 1, top_k, top_k - 3, 0, ncols - 7]
    kv = [pattern[row % len(pattern)] * compress_ratio for row in range(rows)]
    lengths = _bf16_varlen_lengths(kv, 1, compress_ratio, ncols)
    for row, valid in enumerate(lengths):
        arena[row, valid:] = float("inf")
    logits = arena[:, :ncols]
    kv_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    _check_low_varlen_exact(logits, indices, lengths, values)


def _make_fp16_varlen_case(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """fp16 reg_clus case (same arena layout and KV pattern as ``_make_low_varlen_case``) with the
    fp16 patterns: ``subnormal`` = magnitudes 2^-24 .. 2^-14 around the K-th, ``zero_kth`` = more
    than K signed zeros so the K-th is exactly +-0, ``large`` = values near 65504 with ties at 65504
    and fp32 values above it saturating to +inf, ``zero_band`` = elements in (0, 2^-24] that cast to
    +-0 or 0x0001, ``posinf_many`` = more than K elements equal to +inf. The fp32 construction is
    cast once (RNE) and the reference is the cast tensor."""
    generator = torch.Generator(device=_DEV).manual_seed(rows + ncols + top_k)
    stride = (ncols + 255) // 256 * 256 + (256 if rows > 1 else 0)
    offset = 8
    storage = torch.empty(rows * stride + offset, dtype=torch.float16, device=_DEV)
    arena = storage[offset:].view(rows, stride)
    base = torch.randn((rows, stride), generator=generator, device=_DEV)
    if pattern == "ties":
        base = (base * 2).round()
        base[:, 0::7] = -0.0
        base[:, 1::7] = 0.0
    elif pattern == "infinities":
        base[:, 17] = float("inf")
        base[1::4] = float("-inf")
        base[2::4, top_k // 2 :] = float("-inf")
        base[3::4, : top_k + 11] = float("inf")
    elif pattern == "subnormal":
        magnitude = torch.pow(
            2.0, torch.rand((rows, stride), generator=generator, device=_DEV) * 10.0 - 24.0
        )
        base = -magnitude
        base[:, : top_k // 2] = magnitude[:, : top_k // 2]
    elif pattern == "zero_kth":
        base = -base.abs() - 0.5
        zero_cols = torch.randperm(stride, generator=generator, device=_DEV)[: top_k + top_k // 4]
        base[:, zero_cols] = 0.0
        base[:, zero_cols[::2]] = -0.0
    elif pattern == "large":
        base = base * 8.0 + 65400.0
        base[:, 2::11] = 65504.0
        base[:, 5 :: max(ncols // 3, 1)] = 70000.0
    elif pattern == "zero_band":
        base = -base.abs() - 0.5
        band = torch.randperm(stride, generator=generator, device=_DEV)[: 2 * top_k]
        signs = torch.where(
            torch.rand((rows, 2 * top_k), generator=generator, device=_DEV) < 0.5, -1.0, 1.0
        )
        base[:, band] = torch.rand((rows, 2 * top_k), generator=generator, device=_DEV) * 2.0**-24
        base[:, band] *= signs
    elif pattern == "posinf_many":
        base = base * 1.5 - 3.5
        many = torch.randperm(ncols, generator=generator, device=_DEV)[: top_k + 7]
        base[:, many] = float("inf")
    else:
        raise ValueError(f"unknown fp16 test pattern: {pattern}")
    arena.copy_(base)
    logits = arena[:, :ncols]
    kv_pattern = [ncols * compress_ratio, (ncols - 7) * compress_ratio, top_k - 3, 0]
    kv = [kv_pattern[request % len(kv_pattern)] for request in range(rows // next_n)]
    lengths = _bf16_varlen_lengths(kv, next_n, compress_ratio, ncols)
    for row, valid in enumerate(lengths):
        arena[row, valid:] = float("inf")
    if pattern == "posinf_many":
        # the edge case is present: more than K +inf inside row 0's window
        assert int(torch.isposinf(logits[0, : lengths[0]]).sum()) > top_k
    return logits, torch.tensor(kv, dtype=torch.int32, device=_DEV), lengths


@pytest.mark.parametrize("pattern", _FP16_PATTERNS)
@pytest.mark.parametrize("rows,ncols,top_k,next_n,compress_ratio", _FP16_REGCLUS_SHAPES)
def test_selfsampling_topk_varlen_fp16_regclus_exactness(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
    monkeypatch,
) -> None:
    """Native FP16 on the clustered register family: the reg_clus shapes (BS 1 at K=2048, cr4, cs16,
    mtp4 and the single-vector window builds) stay on reg_clus and are tie-aware exact on the generic
    and the fp16-specific patterns, with the FP32 values output. The K=2048 shapes run the fp16
    bits-domain window anchored at the sampled K-th (single-code bins). The FP16 code-radix routes
    (which take some of these shapes in production) are switched off so the reg_clus kernel stays
    under test."""
    monkeypatch.setattr(ss_host, "_REG_CODE_RADIX_16BIT", False)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
    logits, kv_lens, lengths = _make_fp16_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, pattern
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    npad = logits.stride(0) if rows > 1 else ncols
    key = _varlen_cache_key(
        rows, npad, top_k, ncols, next_n, compress_ratio, torch.cuda.current_device()
    )
    if _routes_as_picked():
        assert ss_host._VARLEN_CACHE_FP16[key][0] == "reg_clus"
    _check_low_varlen_exact(logits, indices, lengths, values)


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize("extra", [1, 2, 3])
def test_selfsampling_topk_varlen_16bit_complement(
    top_k: int, extra: int, dtype: torch.dtype
) -> None:
    """Near-K complement selection (envelope K+1..K+3) remains exact across 16-bit ties and
    infinities, and the complement launcher is the one the host picks for both 16-bit dtypes."""
    rows, ncols = 4, top_k + extra
    logits, _, _ = _make_low_varlen_case(rows, ncols, top_k, 1, 1, "ties", dtype)
    logits[0, :ncols] = float("-inf")
    logits[0, 0] = float("inf")
    logits[1, :ncols] = 0.0
    lengths = [ncols, ncols, top_k - 1, 0]
    kv_lens = torch.tensor(lengths, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv_lens, indices, max_seq_len=ncols)
    torch.cuda.synchronize()
    assert _launcher_family(dtype, logits, top_k, ncols, 1, 1) == "complement"
    _check_low_varlen_exact(logits, indices, lengths)


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize("pattern", ("infinities", *_FP16_EDGE_PATTERNS))
@pytest.mark.parametrize(
    "rows,top_k,compress_ratio",
    [(1, 1024, 4), (64, 1024, 4), (1024, 1024, 4), (8, 512, 4), (8, 2048, 1)],
    ids=["pro_bs1", "pro_bs64", "pro_bs1024", "flash_bs8", "v32_bs8"],
)
def test_selfsampling_topk_varlen_16bit_complement_patterns(
    rows: int, top_k: int, compress_ratio: int, pattern: str, dtype: torch.dtype
) -> None:
    """The complement route at its grid envelopes (Pro N=1027 / Flash N=515 / V3.2 N=2051 = K+3)
    for BS 1..1024 on the infinities and fp16 edge patterns, with per-request windows that
    include the shortened, short-path and empty rows."""
    ncols = top_k + 3
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, 1, compress_ratio, pattern, dtype
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        compress_ratio=compress_ratio,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    assert _launcher_family(dtype, logits, top_k, ncols, 1, compress_ratio) == "complement"
    _check_low_varlen_exact(logits, indices, lengths)


# Register plans of both 16-bit dtypes under the code-radix kernel (`kern_cr`; some FP16 plans take
# its cluster variant) and, with the host switch forced off, under the bracket kernel: eager / DEG,
# odd-width MTP, bin-proof, pk16, BLK-256 remap and staged-output (rows > SMs) plans with short,
# shortened and empty request windows
_REG_CODE_RADIX_PATTERNS = ("ties", "infinities", "subnormal", "zero_kth_neg", "fp16max")
_REG_CODE_RADIX_CASES = [
    pytest.param(4, 2048, 1024, 1, 4, id="reg_small"),
    pytest.param(8, 4099, 512, 4, 4, id="reg_odd_width"),
    pytest.param(4, 8192, 2048, 4, 1, id="reg_mtp4_k2048"),
    pytest.param(1, 8195, 1024, 1, 4, id="reg_8k_bs1"),
    pytest.param(32, 16387, 1024, 1, 4, id="reg_16k_pk16"),
    pytest.param(256, 8207, 2048, 1, 1, id="reg_8k_staged"),
    pytest.param(1024, 4099, 1024, 1, 4, id="reg_blk256_remap"),
]


def _launcher_entry(
    dtype: torch.dtype,
    logits: torch.Tensor,
    top_k: int,
    n_env: int,
    next_n: int,
    compress_ratio: int,
) -> tuple:
    rows = logits.shape[0]
    npad = logits.stride(0) if rows > 1 else logits.shape[1]
    key = _varlen_cache_key(
        rows,
        npad,
        top_k,
        min(max(n_env, 1), npad),
        next_n,
        compress_ratio,
        torch.cuda.current_device(),
    )
    return ss_host._varlen_cache_for(dtype)[key]


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize("code_radix", (True, False), ids=("radix", "bracket"))
@pytest.mark.parametrize("pattern", _REG_CODE_RADIX_PATTERNS)
@pytest.mark.parametrize("rows,ncols,top_k,next_n,compress_ratio", _REG_CODE_RADIX_CASES)
def test_selfsampling_topk_varlen_16bit_reg_code_radix(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    pattern: str,
    code_radix: bool,
    dtype: torch.dtype,
    monkeypatch,
) -> None:
    """The code-radix register kernel (forced onto every register plan) and the bracket kernel
    (switch off) give the exact top-K value multiset, valid unique indices, the (-1) tail of short
    rows and the FP32 values output on every register plan geometry, for bf16 and fp16."""
    monkeypatch.setattr(ss_host, "_REG_CODE_RADIX_16BIT", code_radix)
    monkeypatch.setattr(ss_host, "_REG_CODE_RADIX_FORCE", code_radix)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", {})
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
    device = ss_host._device()
    get_compiled_reg = device.get_compiled__reg
    reg_requests = []  # (compiled kernel, requested code_radix) per register compile request

    def record_reg_request(*args: object, **kwargs: object) -> object:
        compiled = get_compiled_reg(*args, **kwargs)
        reg_requests.append((compiled, bool(kwargs.get("code_radix", False))))
        return compiled

    monkeypatch.setattr(device, "get_compiled__reg", record_reg_request)
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, pattern, dtype
    )
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        values=values,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    family, compiled = _launcher_entry(dtype, logits, top_k, ncols, next_n, compress_ratio)[:2]
    assert family == "reg", family
    # the launcher's register kernel was requested in the forced mode
    modes = {mode for fn, mode in reg_requests if fn is compiled}
    assert modes == {code_radix}, modes
    _check_low_varlen_exact(logits, indices, lengths, values)


@pytest.mark.parametrize("pattern", ["ties", "infinities"])
def test_selfsampling_topk_varlen_bf16_unpadded_single_row(pattern: str, monkeypatch) -> None:
    """A single BF16 row whose width is not a multiple of 64 (the packed clamp window kernel needs a
    64-element row stride) takes another register plan and is exact."""
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", {})
    rows, ncols, top_k = 1, 8195, 1024
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, 1, 4, pattern, torch.bfloat16
    )
    assert logits.shape[1] % 64 != 0
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    values = torch.full((rows, top_k + 13), 7.0, dtype=torch.float32, device=_DEV)
    ss_host.run_varlen(
        logits, kv_lens, indices, compress_ratio=4, values=values, max_seq_len=ncols * 4
    )
    torch.cuda.synchronize()
    _check_low_varlen_exact(logits, indices, lengths, values)


class _CompileRequests:
    """Device-module stand-in for the router: records compile requests instead of compiling."""

    STATIC_BYTES = 512

    def __init__(self) -> None:
        self.requests = []

    def __getattr__(self, name: str):
        if not name.startswith("get_compiled"):
            raise AttributeError(name)

        def record(*args, **kwargs):
            self.requests.append((name, args, kwargs))
            return name

        return record


def _row_window_envelopes(top_k: int) -> list[int]:
    """Envelopes past every single-CTA 16-bit row window 4 * BLK * VPT + BLK up to 34K (the
    register plans) and around the FP16 cluster code-radix envelopes."""
    bounds = {4 * blk * vpt + blk for blk in (128, 256, 512, 1024) for vpt in range(1, 17)}
    envelopes = {
        bound + delta
        for bound in bounds
        if bound <= 34000
        for delta in (1, 3, 64, 127, 128, 255, 256, 511, 512)
    }
    envelopes |= {
        base + delta
        for base in (8192, 16384, 32768, 65536, 131072, 163840, 262144)
        for delta in (-127, -1, 0, 1, 64, 255, 256, 257, 511, 512)
    }
    return sorted(n for n in envelopes if n > top_k + 3)


def _device_row_window(blk: int, vpt: int, clus: int = 1, vector: int = 4) -> int:
    """Scores per row a 16-bit register plan classifies, written out from the device kernels
    rather than taken from the router: ``clus * blk * vpt`` vectors of ``vector`` scores, then a
    scalar tail that only threads ``tid < tail`` read (the ``n4`` / ``ntail`` row window of
    GvrTopkRegKernel.kern_cr, kern_cr2 and kern_crc; GvrRegClusKernel loads eight-score vectors).
    """
    return vector * clus * blk * vpt + blk


def _register_window(name: str, args: tuple, kwargs: dict) -> tuple[str, int] | None:
    """(build, scores per row) of one recorded 16-bit register compile request, else None."""
    if name == "get_compiled__regclus":
        blk, vpt, clus = args[0][:3]
        return "reg_clus", _device_row_window(blk, vpt, clus, vector=8)
    if name != "get_compiled__reg":
        return None
    blk, vpt = args[0][:2]
    clus = kwargs.get("clus", 1)
    if clus > 1:
        build = "cluster"
    elif kwargs.get("cr2"):
        build = "cr2"
    elif kwargs.get("code_radix"):
        build = "radix"
    else:
        build = "bracket"
    return build, _device_row_window(blk, vpt, clus)


def test_selfsampling_16bit_register_row_window_covers_envelope(monkeypatch) -> None:
    """Every 16-bit register plan the varlen router compiles classifies the whole envelope.

    The 16-bit register kernels classify ``clus * BLK * VPT`` four-score vectors and a scalar tail
    of at most BLK scores per row (``_device_row_window``; reg_clus: eight-score vectors), so no
    plan may hold fewer scores than the clamped envelope. Host only: the router's compile requests
    are recorded, nothing compiles or launches.
    """
    recorder = _CompileRequests()
    monkeypatch.setattr(ss_host, "_device", lambda: recorder)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", {})
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
    profiles = ((148, 100), (148, 103), (132, 90), (78, 90))
    base_rows = (1, 8, 65, 75, 96, 132, 148, 160, 256, 300, 512, 600, 1024, 2048, *range(149, 157))
    builds = set()
    for (num_sms, sm_version), dtype, top_k in itertools.product(
        profiles, _DTYPES_16BIT, (512, 1024, 2048)
    ):
        # the router's SM-relative row bands: half a wave and around one, two and four waves
        row_counts = sorted(
            {*base_rows, num_sms // 2 + 1}
            | {waves * num_sms + d for waves in (1, 2, 4) for d in (-1, 0, 1)}
        )
        compress_ratio = 1 if top_k == 2048 else 4
        for n_env, rows, next_n in itertools.product(
            _row_window_envelopes(top_k), row_counts, (1, 2)
        ):
            if rows % next_n:
                continue
            for npad in {(n_env + 7) // 8 * 8, (n_env + 63) // 64 * 64}:
                ss_host._VARLEN_CACHE_BF16.clear()
                ss_host._VARLEN_CACHE_FP16.clear()
                recorder.requests.clear()
                ss_host._varlen_launcher(
                    rows,
                    npad,
                    top_k,
                    n_env,
                    next_n,
                    compress_ratio,
                    num_sms,
                    sm_version,
                    dtype=dtype,
                    device_index=0,
                )
                for name, args, kwargs in recorder.requests:
                    window = _register_window(name, args, kwargs)
                    if window is None:
                        continue
                    builds.add(window[0])
                    assert min(n_env, npad) <= window[1], (
                        f"{dtype} K={top_k} n_env={n_env} npad={npad} rows={rows} "
                        f"profile=({num_sms}, {sm_version}): {window[0]} {args[0][:3]} holds "
                        f"{window[1]} scores"
                    )
    assert builds == {"bracket", "radix", "cr2", "cluster", "reg_clus"}, builds


# Formerly over-capacity 16-bit register plans (BLK-halving remaps left more than BLK scores past
# the vector batch): both ends of each N interval on the B200 profile, MTP rows on half of them
_ROW_WINDOW_CASES = [
    pytest.param(600, 2305, 512, 2, 4, torch.bfloat16, "ties", id="bf16_k512_blk256_lo"),
    pytest.param(512, 2560, 1024, 1, 4, torch.bfloat16, "infinities", id="bf16_k1024_blk256_hi"),
    pytest.param(600, 4353, 512, 2, 4, torch.bfloat16, "crosszero", id="bf16_k512_v4_lo"),
    pytest.param(300, 4608, 1024, 1, 4, torch.bfloat16, "ties", id="bf16_k1024_v4_hi"),
    pytest.param(132, 4609, 1024, 2, 4, torch.bfloat16, "ties", id="bf16_k1024_blk512_lo"),
    pytest.param(148, 9216, 1024, 1, 4, torch.bfloat16, "infinities", id="bf16_k1024_v4x2_hi"),
    pytest.param(96, 16897, 1024, 2, 4, torch.bfloat16, "ties", id="bf16_k1024_v8_lo"),
    pytest.param(4, 4609, 2048, 2, 1, torch.bfloat16, "ties", id="bf16_k2048_lo"),
    pytest.param(148, 5120, 2048, 1, 1, torch.bfloat16, "crosszero", id="bf16_k2048_hi"),
    pytest.param(600, 1153, 512, 2, 4, torch.float16, "subnormal", id="fp16_k512_cr2_lo"),
    pytest.param(600, 2560, 1024, 1, 4, torch.float16, "ties", id="fp16_k1024_cr2_hi"),
    pytest.param(256, 4353, 512, 2, 4, torch.float16, "zero_kth_neg", id="fp16_k512_cr2_v4_lo"),
    pytest.param(600, 6656, 2048, 1, 1, torch.float16, "ties", id="fp16_k2048_cr2_v6_hi"),
    pytest.param(8, 4609, 512, 2, 4, torch.float16, "ties", id="fp16_k512_counter_lo"),
    pytest.param(148, 5120, 512, 1, 4, torch.float16, "fp16max", id="fp16_k512_counter_hi"),
    pytest.param(600, 2305, 512, 2, 4, torch.float16, "ties", id="fp16_k512_bracket_lo"),
    pytest.param(512, 4608, 1024, 1, 4, torch.float16, "infinities", id="fp16_k1024_bracket_hi"),
    pytest.param(64, 5119, 2048, 2, 1, torch.float16, "ties", id="fp16_k2048_radix_hi"),
    pytest.param(4, 16641, 1024, 1, 4, torch.float16, "ties", id="fp16_k1024_cluster_lo"),
    pytest.param(8, 16896, 2048, 2, 1, torch.float16, "infinities", id="fp16_k2048_cluster_hi"),
]


@pytest.mark.parametrize("rows,ncols,top_k,next_n,compress_ratio,dtype,pattern", _ROW_WINDOW_CASES)
def test_selfsampling_topk_varlen_16bit_row_window_edges(
    rows: int,
    ncols: int,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    dtype: torch.dtype,
    pattern: str,
    monkeypatch,
) -> None:
    """Envelopes just past a 16-bit register row window are exact and every compiled register
    plan holds the envelope (code radix, cr2, FP16 counter, bracket and cluster builds). The last
    valid score of each row is +inf, so a row that drops it fails."""
    monkeypatch.setattr(
        ss_host, "_device_profile_key", lambda device: ss_host._pack_device_profile(148, 100)
    )
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", {})
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", {})
    device = ss_host._device()
    get_compiled_reg = device.get_compiled__reg
    windows = []

    def record_window(config: tuple[int, ...], *args: object, **kwargs: object) -> object:
        blk, vpt = config[:2]
        clus = kwargs.get("clus", 1)
        assert isinstance(clus, int)
        windows.append(_device_row_window(blk, vpt, clus))
        return get_compiled_reg(config, *args, **kwargs)

    monkeypatch.setattr(device, "get_compiled__reg", record_window)
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, pattern, dtype
    )
    for row, valid in enumerate(lengths):
        if valid > top_k:
            logits[row, valid - 1] = float("inf")
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        max_seq_len=ncols * compress_ratio,
    )
    torch.cuda.synchronize()
    _check_low_varlen_exact(logits, indices, lengths)
    assert windows and min(windows) >= ncols, windows


@_LOW_DTYPE_PARAMS
@pytest.mark.parametrize(
    "rows,ncols,top_k,next_n,compress_ratio",
    [
        pytest.param(8, 8195, 512, 4, 4, id="reg_mtp4"),
        pytest.param(4, 32768, 1024, 1, 4, id="regclus"),
        pytest.param(1, 65536, 2048, 1, 1, id="regclus_bs1_k2048"),
        pytest.param(16, 262144, 2048, 1, 1, id="main_split"),
        pytest.param(4, 1027, 1024, 1, 4, id="complement"),
    ],
)
def test_selfsampling_topk_varlen_16bit_cuda_graph(
    rows: int, ncols: int, top_k: int, next_n: int, compress_ratio: int, dtype: torch.dtype
) -> None:
    """16-bit warmup permits graph capture and replay with changed device KV lengths."""
    logits, kv_lens, lengths = _make_low_varlen_case(
        rows, ncols, top_k, next_n, compress_ratio, "ties", dtype
    )
    original = logits.clone()
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.warmup_varlen(
        top_k,
        ncols * compress_ratio,
        next_n=next_n,
        compress_ratio=compress_ratio,
        num_rows_list=(rows,),
        row_stride=logits.stride(0) if rows > 1 else logits.shape[1],
        dtype=dtype,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(
            logits,
            kv_lens,
            indices,
            next_n=next_n,
            compress_ratio=compress_ratio,
            max_seq_len=ncols * compress_ratio,
        )
    for step in range(3):
        if step:
            options = [top_k - 3, ncols - 11, 0, top_k + 3]
            kv = [
                options[(request + step) % len(options)] * compress_ratio
                for request in range(rows // next_n)
            ]
            kv_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
            lengths = _bf16_varlen_lengths(kv, next_n, compress_ratio, ncols)
            logits.copy_(original)
            for row, valid in enumerate(lengths):
                logits[row, valid:] = float("inf")
        indices.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        _check_low_varlen_exact(logits, indices, lengths)


@_LOW_DTYPE_PARAMS
def test_selfsampling_topk_varlen_16bit_layout_guards(dtype: torch.dtype) -> None:
    """Reject unsafe 16-bit vector-load layouts before compiling a launcher."""
    kv_lens = torch.full((2,), 8192, dtype=torch.int32, device=_DEV)
    indices = torch.empty((2, 512), dtype=torch.int32, device=_DEV)
    arena = torch.empty((2, 8256), dtype=dtype, device=_DEV)
    unaligned_storage = torch.empty(2 * 8256 + 1, dtype=dtype, device=_DEV)
    unaligned = unaligned_storage[1:].view(2, 8256)[:, :8192]
    for logits, message in (
        (arena[:, ::2], "inner stride"),
        (torch.empty((2, 8193), dtype=dtype, device=_DEV), "multiple of 8"),
        (unaligned, "aligned"),
    ):
        with pytest.raises(RuntimeError, match=message):
            ss_host.run_varlen(logits, kv_lens, indices, max_seq_len=8192)
    with pytest.raises(RuntimeError, match="values must be CUDA float32"):
        ss_host.run_varlen(arena, kv_lens, indices, values=torch.empty_like(indices, dtype=dtype))


@_LOW_DTYPE_PARAMS
def test_selfsampling_topk_16bit_rejects_deterministic(dtype: torch.dtype) -> None:
    """The deterministic engines are FP32-only: 16-bit logits with deterministic mode (or, for
    decode, a sorting order) raise in run_varlen, run_prefill and both warmups."""
    message = "deterministic mode requires float32"
    logits = torch.zeros((2, 8192), dtype=dtype, device=_DEV)
    kv_lens = torch.full((2,), 8192, dtype=torch.int32, device=_DEV)
    indices = torch.empty((2, 512), dtype=torch.int32, device=_DEV)
    for options in (
        {"deterministic": True},
        {"deterministic": True, "sorting": "ascending"},
        {"sorting": "ascending"},
    ):
        with pytest.raises(RuntimeError, match=message):
            ss_host.run_varlen(logits, kv_lens, indices, max_seq_len=8192, **options)
    row_starts = torch.zeros((2,), dtype=torch.int32, device=_DEV)
    row_ends = torch.full((2,), 8192, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match=message):
        ss_host.run_prefill(logits, row_starts, row_ends, indices, deterministic=True)
    with pytest.raises(RuntimeError, match=message):
        ss_host.warmup_varlen(512, 8192, deterministic=True, dtype=dtype)
    with pytest.raises(RuntimeError, match=message):
        ss_host.warmup_prefill(512, 8192, deterministic=True, dtype=dtype)


@pytest.mark.parametrize("dtype", list(_DTYPE_IDS), ids=list(_DTYPE_IDS.values()))
def test_selfsampling_topk_varlen_ready_matches_launcher_cache(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """varlen_ready is True exactly when run_varlen reuses a compiled launcher: after a call with
    the same rows, row stride, k, envelope, next_n, compression, dtype and det, and not for
    another row stride, envelope or det, nor without max_seq_len."""
    for name in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, name, {})
    rows, width, stride, top_k, next_n, compress_ratio = 4, 8000, 8192, 512, 2, 4
    logits = torch.randn((rows, stride), device=_DEV).to(dtype)[:, :width]
    kv_lens = torch.full((rows // next_n,), width * compress_ratio, dtype=torch.int32, device=_DEV)
    out = torch.empty((rows, top_k), dtype=torch.int32, device=_DEV)
    options = {"next_n": next_n, "compress_ratio": compress_ratio}
    envelope = width * compress_ratio

    assert not ss_host.varlen_ready(logits, out, max_seq_len=envelope, **options)
    ss_host.run_varlen(logits, kv_lens, out, max_seq_len=envelope, **options)
    torch.cuda.synchronize()
    assert ss_host.varlen_ready(logits, out, max_seq_len=envelope, **options)
    assert ss_host.varlen_ready(logits[:0], out[:0], max_seq_len=envelope, **options)
    assert not ss_host.varlen_ready(logits, out, **options)
    assert not ss_host.varlen_ready(
        logits, out, max_seq_len=envelope - 64 * compress_ratio, **options
    )
    other_stride = torch.zeros((rows, stride + 64), device=_DEV, dtype=dtype)[:, :width]
    assert not ss_host.varlen_ready(other_stride, out, max_seq_len=envelope, **options)
    assert not ss_host.varlen_ready(
        logits, out, max_seq_len=envelope, deterministic=True, **options
    )
    if dtype == torch.float32:
        ss_host.run_varlen(
            logits, kv_lens, out, max_seq_len=envelope, deterministic=True, **options
        )
        torch.cuda.synchronize()
        assert ss_host.varlen_ready(
            logits, out, max_seq_len=envelope, deterministic=True, **options
        )


def test_selfsampling_topk_varlen_cache_dtype_device_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared launcher keeps dtypes, devices and architecture profiles isolated."""
    shape = (160, 8192, 512, 8192, 1, 1)
    profile_sm100 = ss_host._pack_device_profile(148, 100)
    profile_sm103 = ss_host._pack_device_profile(148, 103)
    launchers = {
        (*shape, 0, profile_sm100): ("device0_sm100",),
        (*shape, 1, profile_sm100): ("device1_sm100",),
        (*shape, 0, profile_sm103): ("device0_sm103",),
    }
    fp32 = ("fp32_sm100",)
    fp16 = {
        (*shape, 0, profile_sm100): ("device0_sm100_fp16",),
        (*shape, 1, profile_sm100): ("device1_sm100_fp16",),
    }
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {(*shape, profile_sm100): fp32})
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_BF16", launchers)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE_FP16", fp16)
    assert ss_host._varlen_launcher(*shape, 148, 100) is fp32
    for key, launcher in fp16.items():
        assert (
            ss_host._varlen_launcher(*shape, 148, 100, dtype=torch.float16, device_index=key[-2])
            is launcher
        )
    for key, launcher in launchers.items():
        device_index, profile = key[-2:]
        num_sms, sm_version = ss_host._unpack_device_profile(profile)
        assert (
            ss_host._varlen_launcher(
                *shape,
                num_sms,
                sm_version,
                dtype=torch.bfloat16,
                device_index=device_index,
            )
            is launcher
        )
    assert ss_host._varlen_launcher(*shape, 148, 100, dtype=torch.float32) is fp32


@pytest.mark.parametrize(
    "rows,ncols,top_k,compress_ratio,dtypes",
    [
        pytest.param(4, 32768, 1024, 4, (torch.float32, torch.bfloat16), id="regclus_f32_bf16"),
        pytest.param(
            4, 32768, 1024, 4, (torch.float32, torch.bfloat16, torch.float16), id="regclus_three"
        ),
        pytest.param(
            256, 32768, 1024, 4, (torch.float32, torch.bfloat16, torch.float16), id="main_three"
        ),
    ],
)
def test_selfsampling_topk_varlen_mixed_dtype_warmup_capture(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    ncols: int,
    top_k: int,
    compress_ratio: int,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    """Repeated warmup of every dtype keeps each captured launcher usable; the graphs replay
    interleaved."""
    for name in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(ss_host, name, {})
    for name in ("_VARLEN_WARMUP_DONE", "_VARLEN_WARMUP_DONE_BF16", "_VARLEN_WARMUP_DONE_FP16"):
        monkeypatch.setattr(ss_host, name, set())

    generator = torch.Generator(device=_DEV).manual_seed(8173)
    original = torch.randn((rows, ncols), generator=generator, device=_DEV).round()
    logits = {dtype: original.to(dtype=dtype, copy=True) for dtype in dtypes}
    indices = {
        dtype: torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV) for dtype in dtypes
    }
    kv_lens = torch.full((rows,), ncols * compress_ratio, dtype=torch.int32, device=_DEV)
    for dtype in (*dtypes, *dtypes):
        ss_host.warmup_varlen(
            top_k,
            ncols * compress_ratio,
            compress_ratio=compress_ratio,
            num_rows_list=(rows,),
            row_stride=ncols,
            dtype=dtype,
        )

    graphs = {}
    for dtype in dtypes:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ss_host.run_varlen(
                logits[dtype],
                kv_lens,
                indices[dtype],
                compress_ratio=compress_ratio,
                max_seq_len=ncols * compress_ratio,
            )
        graphs[dtype] = graph

    for lengths in ([ncols, ncols - 11, top_k - 1, 0], [top_k + 3, 0, ncols // 2, top_k]):
        kv = [lengths[request % len(lengths)] for request in range(rows)]
        kv_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV) * compress_ratio)
        for dtype in dtypes:
            logits[dtype].copy_(original)
            for row, valid in enumerate(kv):
                logits[dtype][row, valid:] = float("inf")
        for dtype in (*dtypes, torch.float32, *reversed(dtypes)):
            indices[dtype].fill_(-7)
            graphs[dtype].replay()
            torch.cuda.synchronize()
            _check_low_varlen_exact(logits[dtype], indices[dtype], kv)


@pytest.mark.parametrize("with_fp16", [False, True], ids=["bf16", "bf16_fp16"])
def test_selfsampling_topk_regclus_mixed_dtype(
    monkeypatch: pytest.MonkeyPatch, with_fp16: bool
) -> None:
    """Interleaved specializations preserve FP32 defaults and immutable layouts: regclus engines
    of every dtype (4-slot tpl; 512- and 1024-bin bf16, fp16) plus one main, clus, reg and
    complement engine per 16-bit dtype compile under the same guard (module-level int constants
    are unchanged by compilation), and the compiled regclus engines run interleaved on their own
    dtype."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as device

    constants = {
        name: value
        for name, value in vars(device).items()
        if isinstance(value, int) and (name.isupper() or name.endswith("__regclus"))
    }
    compile_kernel = device.cute.compile

    def guarded_compile(*args: object, **kwargs: object) -> object:
        assert {name: getattr(device, name) for name in constants} == constants
        compiled = compile_kernel(*args, **kwargs)
        assert {name: getattr(device, name) for name in constants} == constants
        return compiled

    for name in (
        "_COMPILE_CACHE",
        "_COMPILE_CACHE__reg",
        "_COMPILE_CACHE__clus",
        "_COMPILE_CACHE__regclus",
        "_COMPLEMENT_COMPILE_CACHE",
    ):
        monkeypatch.setattr(device, name, {})
    monkeypatch.setattr(device.cute, "compile", guarded_compile)
    tpl = (1024, 2, 4, 1024)
    options = {"varlen": True, "next_n": 1, "cr_shift": 0, "hint_free": True}
    fp32 = device.get_compiled__regclus(tpl, **options)
    bf16_512 = device.get_compiled__regclus(tpl, dtype="bf16", nbh=512, **options)
    bf16_1024 = device.get_compiled__regclus(tpl, dtype="bf16", nbh=1024, **options)
    assert fp32 is not bf16_512 and fp32 is not bf16_1024
    assert bf16_512 is not bf16_1024
    assert device.get_compiled__regclus(tpl, **options) is fp32
    # one engine of every other family per 16-bit dtype under the same guard
    for tag in ("bf16", "f16") if with_fp16 else ("bf16",):
        device.get_compiled(
            (1024, 1, 1, 256, 2, True, False, 1, 0, 40), hint_free=True, dtype=tag, dense=True
        )
        device.get_compiled__clus(
            (1024, 4, 1, 256, 4), varlen=True, next_n=1, cr_shift=2, hint_free=True, dtype=tag
        )
        device.get_compiled_complement(1024, 1027, 1, 2, dtype=tag)
        device.get_compiled__reg(
            (1024, 4, 1, 1, True, False, False, 2048),
            varlen=True,
            next_n=1,
            cr_shift=2,
            hint_free=True,
            static_k=1024,
            static_npad=16448,
            warp_rank=True,
            dtype=tag,
        )
    f16_512 = None
    if with_fp16:
        f16_512 = device.get_compiled__regclus(tpl, dtype="f16", nbh=512, **options)
        assert f16_512 is not bf16_512 and f16_512 is not fp32
        assert device.get_compiled__regclus(tpl, dtype="bf16", nbh=512, **options) is bf16_512

    rows, n_valid, top_k = 2, 32768, 1024
    generator = torch.Generator(device=_DEV).manual_seed(32768)
    logits_fp32 = torch.randn((rows, n_valid), generator=generator, device=_DEV)
    logits_bf16 = logits_fp32.to(torch.bfloat16)
    lengths = torch.full((rows,), n_valid, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    sequence = [
        (fp32, logits_fp32),
        (bf16_512, logits_bf16),
        (bf16_1024, logits_bf16),
        (fp32, logits_fp32),
    ]
    if f16_512 is not None:
        logits_f16 = logits_fp32.to(torch.float16)
        sequence += [(f16_512, logits_f16), (bf16_512, logits_bf16), (f16_512, logits_f16)]
    for compiled, logits in sequence:
        indices.fill_(-7)
        compiled(logits, indices, lengths, indices, n_valid)
        torch.cuda.synchronize()
        reference = torch.topk(logits, top_k, dim=1).values
        _check_exact(logits, indices, n_valid, reference)


@pytest.mark.parametrize(
    "batch_size,n_valid,split",
    [(304, 16387, False), (1, 131087, True)],
    ids=["single_cta", "split"],
)
@pytest.mark.parametrize("distribution", ["equal", "boundary_ties"])
def test_selfsampling_varlen_main_deterministic_ties(batch_size, n_valid, split, distribution):
    """Main-family ties select smaller indices and preserve output order on replay."""
    top_k = 2048
    npad = (n_valid + 63) // 64 * 64
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    plan = ss_host.route(
        batch_size,
        n_valid,
        npad,
        top_k,
        num_sms=properties.multi_processor_count,
        sm_version=getSMVersion(),
        det=True,
    )
    assert plan["kernel"] == "main"
    assert plan["tpl"][5] == split

    row_scores = torch.zeros(n_valid, dtype=torch.float32, device=_DEV)
    if distribution == "boundary_ties":
        row_scores[::3] = 1.0
        row_scores[::257] = 2.0
    logits = torch.full((batch_size, npad), 3e38, dtype=torch.float32, device=_DEV)
    logits[:, :n_valid] = row_scores
    kv_lens = torch.full((batch_size,), n_valid, dtype=torch.int32, device=_DEV)
    indices = torch.full((batch_size, top_k), -7, dtype=torch.int32, device=_DEV)
    expected = torch.argsort(row_scores, descending=True, stable=True)[:top_k]
    expected = expected.sort().values.unsqueeze(0).expand(batch_size, -1)
    ref_vals = torch.topk(row_scores, top_k).values.unsqueeze(0).expand(batch_size, -1)

    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        max_seq_len=n_valid,
        deterministic=True,
    )
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)
    assert torch.equal(indices.to(torch.int64).sort(dim=1).values, expected), (
        "deterministic ties must select the smallest indices at the top-K boundary"
    )
    first_indices = indices.clone()
    indices.fill_(-9)
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        max_seq_len=n_valid,
        deterministic=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(indices, first_indices), "deterministic output order changed on replay"


def test_selfsampling_topk_main_sampling_exactness():
    batch_size, top_k, n_valid = 128, 512, 16391
    assert ss_host.route(batch_size, n_valid, 16448, top_k)["kernel"] == "main"
    logits, pre_idx, indices, ref_vals = _make_case(
        batch_size, n_valid, top_k, seed=n_valid * 31 + top_k + batch_size
    )
    ss_host.run(logits, pre_idx, n_valid, indices)
    torch.cuda.synchronize()
    _check_exact(logits, indices, n_valid, ref_vals)


def test_selfsampling_sm103_clus_push_fused_dispatch_policy(monkeypatch) -> None:
    """SM103 FP32 non-deterministic clus (CS >= 4, n > 65536) enables DSMEM push + fused
    merge automatically with zero env knobs, while keeping CS == 2, deterministic mode,
    and non-SM103 targets (Hopper, SM100, Rubin) isolated."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    compile_spy = Mock(return_value=object())
    fake_device = SimpleNamespace(
        STATIC_BYTES=0,
        get_compiled=compile_spy,
        get_compiled__reg=compile_spy,
        get_compiled__regclus=compile_spy,
        get_compiled__clus=compile_spy,
        get_compiled_complement=compile_spy,
    )
    monkeypatch.setattr(ss_host, "_dev_mod", fake_device)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {})

    def _launch(rows, n, k, sms, sm, *, det=False, r_cap=0):
        compile_spy.reset_mock()
        npad = (n + 63) // 64 * 64
        lc = ss_host._varlen_launcher(rows, npad, k, n, 1, 1, sms, sm, det=det, r_cap=r_cap)
        assert compile_spy.call_count == 1
        return lc, compile_spy.call_args.kwargs

    # SM103 FP32 CS=4 and CS=8 long-ISL enable both push_merge and fused_merge.
    for rows, n, k, r_cap in (
        (24, 65540, 512, 0),
        (6, 167000, 512, 4),
        (6, 668000, 512, 8),
        (6, 668000, 1024, 8),
    ):
        lc, kw = _launch(rows, n, k, 152, 103, r_cap=r_cap)
        assert lc[0] == "clus"
        assert kw.get("push_merge") is True
        assert kw.get("fused_merge") is True

    # CS=2 on SM103, deterministic mode, and non-SM103 targets (Hopper/SM100/Rubin) stay off.
    for rows, n, k, sms, sm, det, r_cap in (
        (48, 167000, 512, 152, 103, False, 0),  # CS=2
        (6, 668000, 512, 152, 103, True, 8),  # deterministic
        (6, 668000, 512, 148, 100, False, 8),  # SM100
        (6, 668000, 512, 132, 90, False, 4),  # Hopper
        (6, 668000, 512, 208, 107, False, 8),  # Rubin
    ):
        lc, kw = _launch(rows, n, k, sms, sm, det=det, r_cap=r_cap)
        assert lc[0] == "clus"
        assert not kw.get("push_merge", False)
        assert not kw.get("fused_merge", False)


@pytest.mark.parametrize(
    "r_cap,use_finalize",
    [(4, False), (8, False), (8, True)],
    ids=["cs4_plain", "cs8_plain", "cs8_finalize_pdl"],
)
def test_selfsampling_long_isl_clus_push_fused_exactness_and_graph(
    r_cap: int, use_finalize: bool
) -> None:
    """Long-ISL FP32 clustered streaming (covering SM103 DSMEM push+fused) stays exact
    across mixed varlen lengths (short row, uniform, multi-attempt retry, heavy-tail
    with -inf holes, boundary ties, whole-row exit-barrier skip), PDL, paged finalize
    fold, and CUDA graph replay."""
    rows, top_k, n_long = 7, 512, 668000
    npad = (n_long + 63) // 64 * 64
    page_size = 64
    gen = torch.Generator(device=_DEV).manual_seed(20260598 + r_cap)

    row_lens = [256, n_long, n_long, n_long, n_long - 3, n_long, n_long]
    logits = torch.full((rows, npad), 3e38, dtype=torch.float32, device=_DEV)
    # Row 0: short row (nv <= k) verifies cluster-uniform short bypass without deadlock.
    logits[0, : row_lens[0]] = torch.randn((row_lens[0],), generator=gen, device=_DEV)
    # Row 1: uniform long-ISL.
    logits[1, : row_lens[1]] = torch.rand((row_lens[1],), generator=gen, device=_DEV)
    # Row 2: two-tier sampled spikes (24 >= TGT=16 at 10.0, 24 at 5.0 so 2*TGT=32 sets
    # s_tsh ~= 5.0) plus 800 unsampled hot entries spread across all 8 chunk ranks.
    # Attempt 0 (TF ~= 9.96) sees only 24 < k=512 and forces a retry; attempt 1
    # (TF ~= 4.96) reuses s_hmbar phase 1 across all ranks and accepts non-degenerately.
    r2 = torch.rand((row_lens[2],), generator=gen, device=_DEV)
    r2[0:16] = 10.0
    r2[2000:2008] = 10.0
    r2[4000:4016] = 5.0
    r2[6000:6008] = 5.0
    for chunk in range(8):
        start = chunk * 32768 + 500
        r2[start : start + 100] = torch.rand((100,), generator=gen, device=_DEV) * 2.95 + 5.05
    logits[2, : row_lens[2]] = r2
    # Row 3: heavy-tail + spikes + -inf masked page holes (degen fallback + hole filtering).
    r3 = torch.clamp(torch.randn((row_lens[3],), generator=gen, device=_DEV), min=0.0).pow(2.0)
    r3[:64] += 14.0
    r3[640:1280] = float("-inf")
    logits[3, : row_lens[3]] = r3
    # Row 4: Gaussian with non-multiple-of-4 tail length.
    logits[4, : row_lens[4]] = torch.randn((row_lens[4],), generator=gen, device=_DEV) - 2.0
    # Row 5: crossing-bin boundary ties.
    r5 = torch.zeros((row_lens[5],), dtype=torch.float32, device=_DEV)
    r5[1000 : 1000 + top_k - 32] = 2.0
    r5[200000 : 200000 + 256] = 1.0
    logits[5, : row_lens[5]] = r5
    # Row 6: exactly top_k tied highs spread across all 8 chunk ranks above a [0, 1)
    # background, landing alone in the top bin (above=0, m=top_k -> whole == 1) to
    # exercise the non-fin FP32 exit-barrier skip across every rank.
    r6 = torch.rand((row_lens[6],), generator=gen, device=_DEV)
    per_chunk = top_k // 8
    for chunk in range(8):
        start = chunk * 32768 + 1000
        r6[start : start + per_chunk] = 2.0
    logits[6, : row_lens[6]] = r6

    kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
    indices = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    n_pages = (npad + page_size - 1) // page_size
    valid_pages = torch.ones((rows, n_pages), dtype=torch.uint8, device=_DEV)
    valid_pages[0, 1] = 0  # page [64..127] invalid on short row
    valid_pages[3, 10:20] = 0  # pages [640..1279] invalid on row 3

    def _make_finalize():
        if not use_finalize:
            return None
        return {
            "valid": valid_pages,
            "visible": kv_lens,
            "width": npad,
            "page": page_size,
            "done": False,
        }

    def _verify(out: torch.Tensor, fin_state: dict | None) -> None:
        if fin_state is not None:
            assert fin_state["done"] is True
        # Row 0 (short row)
        if use_finalize:
            expected_r0 = torch.cat(
                [
                    torch.arange(0, 64, dtype=torch.int32, device=_DEV),
                    torch.arange(128, 256, dtype=torch.int32, device=_DEV),
                    torch.full((top_k - 192,), -1, dtype=torch.int32, device=_DEV),
                ]
            )
            assert torch.equal(out[0], expected_r0)
        else:
            head0 = out[0, : row_lens[0]].to(torch.int64).sort().values
            assert torch.equal(head0, torch.arange(row_lens[0], device=_DEV))
            assert bool((out[0, row_lens[0] :] == -1).all())
        # Rows 1..6 (long rows)
        for r in range(1, rows):
            n_r = row_lens[r]
            ref_vals = torch.topk(logits[r : r + 1, :n_r], top_k, dim=1, largest=True).values
            _check_exact(logits[r : r + 1], out[r : r + 1], n_r, ref_vals)
            if use_finalize:
                assert bool((out[r, 1:] > out[r, :-1]).all()), f"row {r} finalize not ascending"

    # Eager run (also warms up the compiled cache before CUDA graph capture).
    fin_eager = _make_finalize()
    ss_host.run_varlen(
        logits,
        kv_lens,
        indices,
        max_seq_len=n_long,
        pdl=use_finalize,
        r_cap=r_cap,
        finalize=fin_eager,
    )
    torch.cuda.synchronize()
    _verify(indices, fin_eager)

    if getSMVersion() == 103:
        key = _varlen_cache_key(rows, npad, top_k, n_long, 1, 1) + ss_host._varlen_key_flags(
            False, False, use_finalize, r_cap
        )
        lc = ss_host._VARLEN_CACHE[key]
        assert lc[0] == "clus"
        opts = lc[3][1]
        assert opts["push_merge"] and opts["fused_merge"]

    # CUDA graph capture and replay on mutated input scores.
    fin_graph = _make_finalize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(
            logits,
            kv_lens,
            indices,
            max_seq_len=n_long,
            pdl=use_finalize,
            r_cap=r_cap,
            finalize=fin_graph,
        )
    # A long all-zero row bypasses the first merge and must still wait for the prologue arrival.
    logits[1, : row_lens[1]].zero_()
    indices.fill_(-9)
    graph.replay()
    torch.cuda.synchronize()
    _verify(indices, fin_graph)


_ADVERSARIAL_PATTERNS = [
    "attention_sink",
    "prefix_sink_512",
    "neg_outlier",
    "dual_extreme",
    "span_overflow",
    "relu_sparse_995",
    "tie_30pct",
    "odd_period_127",
    "gvr_guard_plateau",
    "heavy_tail_pareto",
    "local_burst_25k",
]


def _fill_adversarial_logits(
    rows: int,
    n_valid: int,
    npad: int,
    dtype: torch.dtype,
    pattern: str,
    seed: int,
    row_lens: list[int] | None = None,
) -> torch.Tensor:
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    big = 1e4 if dtype is torch.float16 else 1e6
    poison = 6.5e4 if dtype is torch.float16 else 3.3e38
    x = torch.rand((rows, n_valid), generator=gen, dtype=torch.float32, device=_DEV) * 0.5
    if pattern == "attention_sink":
        x[:, :32] = 500.0 + torch.rand((rows, 32), generator=gen, device=_DEV) * 10.0
    elif pattern == "prefix_sink_512":
        x[:, :512] = 500.0 + torch.rand((rows, 512), generator=gen, device=_DEV) * 10.0
    elif pattern == "neg_outlier":
        x[:, ::16] = -big
    elif pattern == "dual_extreme":
        x[:, :32] = big
        x[:, 32::16] = -big
    elif pattern == "span_overflow":
        hi = 4e4 if dtype is torch.float16 else 3e38
        x[:, ::8] = -hi
        x[:, 1::8] = hi
    elif pattern == "relu_sparse_995":
        x.zero_()
        pos_cnt = max(1, n_valid // 200)
        idx = torch.randperm(n_valid, generator=gen, device=_DEV)[:pos_cnt]
        x[:, idx] = 0.5 + torch.rand((rows, pos_cnt), generator=gen, device=_DEV) * 2.0
    elif pattern == "tie_30pct":
        tie_cnt = (n_valid * 3) // 10
        x = -1.0 - torch.rand((rows, n_valid), generator=gen, device=_DEV)
        x[:, :tie_cnt] = 0.0
        above = min(512, max(1, n_valid // 256))
        x[:, tie_cnt : tie_cnt + above] = 1.0 + torch.rand(
            (rows, above), generator=gen, device=_DEV
        )
    elif pattern == "odd_period_127":
        x.zero_()
        x[:, ::8] = 1.0
        x[:, ::127] = 3.0
    elif pattern == "gvr_guard_plateau":
        x.zero_()
        x[:, ::8] = 1.0
        x[:, ::128] = 3.0
    elif pattern == "heavy_tail_pareto":
        u = torch.rand((rows, n_valid), generator=gen, device=_DEV).clamp(min=1e-4)
        x = u.pow(-0.6).clamp(max=big)
    elif pattern == "local_burst_25k":
        burst = min(25000, n_valid // 3)
        start = n_valid // 2
        x[:, start : start + burst] = 20.0 + torch.rand((rows, burst), generator=gen, device=_DEV)
    elif pattern == "all_equal":
        x.fill_(1.25)
    else:
        raise ValueError(f"unknown adversarial pattern: {pattern}")

    out = torch.full((rows, npad), poison, dtype=dtype, device=_DEV)
    out[:, :n_valid] = x.to(dtype)
    if row_lens is not None:
        for r, nr in enumerate(row_lens):
            if nr < npad:
                out[r, nr:] = poison
    return out


def _check_adversarial_exact(
    logits: torch.Tensor,
    indices: torch.Tensor,
    row_lens: list[int],
    deterministic: bool,
) -> None:
    rows, top_k = indices.shape
    for r in range(rows):
        n = row_lens[r]
        idx = indices[r].to(torch.int64)
        assert int(idx.min()) >= 0 and int(idx.max()) < n, f"row {r}: index outside [0, {n})"
        assert int(torch.unique(idx).numel()) == top_k, f"row {r}: duplicate indices"
        row_f32 = logits[r, :n].float()
        if deterministic:
            ref = torch.sort(-_order_keys(row_f32), stable=True).indices[:top_k]
            assert torch.equal(torch.sort(idx).values, torch.sort(ref).values), (
                f"row {r}: deterministic tie-break mismatch"
            )
        else:
            ref_vals = torch.topk(row_f32, top_k, largest=True).values
            got_vals = torch.sort(row_f32[idx] + 0.0, descending=True).values
            want_vals = torch.sort(ref_vals + 0.0, descending=True).values
            assert torch.equal(got_vals, want_vals), f"row {r}: value multiset mismatch"


@pytest.mark.parametrize("pattern", _ADVERSARIAL_PATTERNS)
@pytest.mark.parametrize(
    "rows,n_valid,top_k,dtype,deterministic",
    [
        pytest.param(8, 180231, 2048, torch.float32, True, id="main_split_f32_det"),
        pytest.param(8, 180231, 2048, torch.bfloat16, False, id="main_split_bf16"),
        pytest.param(8, 180231, 2048, torch.float16, False, id="main_split_fp16"),
        pytest.param(64, 180231, 2048, torch.float32, True, id="main_unsplit_f32_det"),
        pytest.param(16, 131079, 1024, torch.float32, True, id="clus_f32_det"),
        pytest.param(16, 131079, 1024, torch.bfloat16, False, id="clus_bf16"),
        pytest.param(20, 81927, 1024, torch.float16, False, id="clus_fp16"),
        pytest.param(400, 40003, 2048, torch.float32, False, id="tall_ws_f32"),
        pytest.param(512, 65543, 2048, torch.bfloat16, False, id="tall_ws_bf16"),
    ],
)
def test_selfsampling_topk_varlen_adversarial_distributions(
    rows: int,
    n_valid: int,
    top_k: int,
    dtype: torch.dtype,
    deterministic: bool,
    pattern: str,
) -> None:
    """Check exact selection across the streaming, clustered and tall-WS kernels.
    Exercise extreme outliers, periodic inputs, tie plateaus and local score bursts."""
    npad = (n_valid + 63) // 64 * 64
    row_lens = [n_valid - (r % 8) for r in range(rows)]
    logits = _fill_adversarial_logits(
        rows,
        n_valid,
        npad,
        dtype,
        pattern,
        seed=rows * 17 + top_k + len(pattern),
        row_lens=row_lens,
    )
    kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
    launches = []
    for _ in range(2 if deterministic else 1):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_valid, deterministic=deterministic)
        launches.append(out)
    torch.cuda.synchronize()
    if not deterministic and _routes_as_picked():
        props = torch.cuda.get_device_properties(logits.device)
        if ss_host._tallws_gate(
            rows,
            n_valid,
            top_k,
            props.multi_processor_count,
            props.major * 10 + props.minor,
            dtype,
            False,
        ):
            if dtype is torch.float32:
                key = _varlen_cache_key(rows, npad, top_k, n_valid, 1, 1)
                family = str(ss_host._varlen_cache_for(dtype)[key][0])
            else:
                family = _launcher_family(dtype, logits, top_k, n_valid, 1, 1)
            assert family == "tallws", f"expected tallws routing, got {family}"
        elif dtype is torch.float16 and top_k == 1024 and rows == 20 and n_valid == 81927:
            family = _launcher_family(dtype, logits, top_k, n_valid, 1, 1)
            assert family == "clus", f"expected clus routing for clus_fp16, got {family}"
    if deterministic:
        assert torch.equal(launches[0], launches[1]), "deterministic replay mismatch"
    check_rows = (
        list(range(rows)) if rows <= 32 else list(range(8)) + [rows // 2, rows - 2, rows - 1]
    )
    _check_adversarial_exact(
        logits[check_rows],
        launches[0][check_rows],
        [row_lens[r] for r in check_rows],
        deterministic,
    )


@pytest.mark.parametrize(
    "pattern",
    [
        "attention_sink",
        "prefix_sink_512",
        "dual_extreme",
        "tie_30pct",
        "odd_period_127",
        "gvr_guard_plateau",
        "local_burst_25k",
    ],
)
@pytest.mark.parametrize(
    "dtype,deterministic",
    [
        pytest.param(torch.float32, True, id="f32_det"),
        pytest.param(torch.bfloat16, False, id="bf16"),
        pytest.param(torch.float16, False, id="fp16"),
    ],
)
def test_selfsampling_topk_prefill_adversarial_distributions(
    dtype: torch.dtype, deterministic: bool, pattern: str
) -> None:
    """Prefill streaming windows remain exact under adversarial outliers, ties, and periodic patterns."""
    rows, n_cols, top_k = 16, 65536, 1024
    logits = _fill_adversarial_logits(
        rows, n_cols, n_cols, dtype, pattern, seed=4099 + len(pattern)
    )
    ks = torch.tensor([(r * 137) % 4096 for r in range(rows)], dtype=torch.int32, device=_DEV)
    ke = torch.tensor(
        [n_cols - ((r * 73) % 1024) for r in range(rows)], dtype=torch.int32, device=_DEV
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(logits, ks, ke, out, deterministic=deterministic)
    torch.cuda.synchronize()
    if deterministic:
        out2 = torch.full((rows, top_k), -9, dtype=torch.int32, device=_DEV)
        ss_host.run_prefill(logits, ks, ke, out2, deterministic=True)
        torch.cuda.synchronize()
        assert torch.equal(out, out2), "prefill deterministic replay mismatch"
    for r in (0, 3, rows - 1):
        s, e = int(ks[r]), int(ke[r])
        win = logits[r, s:e].float()
        idx = out[r].to(torch.int64)
        assert int(idx.min()) >= 0 and int(idx.max()) < (e - s)
        assert int(torch.unique(idx).numel()) == top_k
        if deterministic:
            ref = torch.sort(-_order_keys(win), stable=True).indices[:top_k]
            assert torch.equal(torch.sort(idx).values, torch.sort(ref).values)
        else:
            ref_vals = torch.topk(win, top_k, largest=True).values
            got_vals = torch.sort(win[idx] + 0.0, descending=True).values
            assert torch.equal(got_vals, torch.sort(ref_vals + 0.0, descending=True).values)


@pytest.mark.parametrize(
    "rows,n_valid,top_k,dtype,deterministic",
    [
        pytest.param(8, 180224, 2048, torch.float32, True, id="main_split_f32_det"),
        pytest.param(8, 180224, 2048, torch.bfloat16, False, id="main_split_bf16"),
        pytest.param(16, 131072, 1024, torch.float32, True, id="clus_f32_det"),
    ],
)
def test_selfsampling_topk_adversarial_cuda_graph_replay(
    rows: int, n_valid: int, top_k: int, dtype: torch.dtype, deterministic: bool
) -> None:
    """A single captured CUDA graph must remain exact and deadlock-free across in-place input
    mutations spanning fast-path, refined-outlier, parallel-tie, and full-fallback regimes."""
    npad = (n_valid + 63) // 64 * 64
    row_lens = [n_valid - (r % 4) for r in range(rows)]
    kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
    logits = _fill_adversarial_logits(
        rows, n_valid, npad, dtype, "attention_sink", seed=77, row_lens=row_lens
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    # Warmup before capture
    ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_valid, deterministic=deterministic)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_valid, deterministic=deterministic)

    for step, pat in enumerate(
        [
            "attention_sink",
            "prefix_sink_512",
            "tie_30pct",
            "relu_sparse_995",
            "local_burst_25k",
            "all_equal",
        ]
    ):
        fresh = _fill_adversarial_logits(
            rows, n_valid, npad, dtype, pat, seed=900 + step, row_lens=row_lens
        )
        logits.copy_(fresh)
        out.fill_(-9)
        graph.replay()
        torch.cuda.synchronize()
        _check_adversarial_exact(logits, out, row_lens, deterministic)
        if deterministic:
            first = out.clone()
            out.fill_(-11)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, first), f"CUDA graph deterministic replay mismatch on {pat}"


def test_selfsampling_topk_deterministic_signed_zero_par_tie() -> None:
    """Deterministic parallel tie scans rank +0.0 strictly above -0.0 in prefill and varlen."""
    # Exact 65,537-element window in a padded row: +0.0 sits at scalar tail index 65536.
    top_k = 1024
    pad_cols = 65600
    tail_logits = torch.full((4, pad_cols), -0.0, dtype=torch.float32, device=_DEV)
    tail_logits[:, 65536] = 0.0
    tail_logits[:, 65537:] = 3.3e38
    tail_ks = torch.zeros(4, dtype=torch.int32, device=_DEV)
    tail_ke = torch.full((4,), 65537, dtype=torch.int32, device=_DEV)
    tail_out = torch.full((4, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(tail_logits, tail_ks, tail_ke, tail_out, deterministic=True)
    torch.cuda.synchronize()
    want_tail = torch.cat(
        [
            torch.arange(top_k - 1, dtype=torch.int64, device=_DEV),
            torch.tensor([65536], dtype=torch.int64, device=_DEV),
        ]
    )
    for r in range(4):
        assert torch.equal(torch.sort(tail_out[r].to(torch.int64)).values, want_tail), (
            f"prefill scalar-tail signed-zero row {r}: expected 0..1022 and 65536"
        )

    rows, n_cols = 8, 65536
    logits = torch.full((rows, n_cols), -0.0, dtype=torch.float32, device=_DEV)
    ks = torch.tensor([(r * 137) % 1024 for r in range(rows)], dtype=torch.int32, device=_DEV)
    ke = torch.tensor([n_cols - (r % 8) for r in range(rows)], dtype=torch.int32, device=_DEV)
    for r in range(rows):
        e = int(ke[r])
        pos_cnt = 1 if r == 0 else (5 if r == 1 else (top_k // 2 if r < 5 else top_k - 3))
        logits[r, e - pos_cnt : e] = 0.0
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_prefill(logits, ks, ke, out, deterministic=True)
    torch.cuda.synchronize()
    for r in range(rows):
        s, e = int(ks[r]), int(ke[r])
        win = logits[r, s:e]
        ref = torch.sort(-_order_keys(win), stable=True).indices[:top_k]
        assert torch.equal(torch.sort(out[r].to(torch.int64)).values, torch.sort(ref).values), (
            f"prefill row {r}: signed-zero deterministic mismatch"
        )

    for v_rows in (8, 64):
        n_valid, v_k = 180231, 2048
        npad = (n_valid + 63) // 64 * 64
        row_lens = [n_valid - (r % 8) for r in range(v_rows)]
        v_logits = torch.full((v_rows, npad), -0.0, dtype=torch.float32, device=_DEV)
        for r, nr in enumerate(row_lens):
            pos_cnt = 1 if r % 3 == 0 else (7 if r % 3 == 1 else v_k // 2)
            v_logits[r, nr - pos_cnt : nr] = 0.0
            v_logits[r, nr:] = 3.3e38
        kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
        v_out = torch.full((v_rows, v_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(v_logits, kv_lens, v_out, max_seq_len=n_valid, deterministic=True)
        torch.cuda.synchronize()
        check_rows = list(range(min(v_rows, 8))) + [v_rows - 1]
        _check_adversarial_exact(
            v_logits[check_rows],
            v_out[check_rows],
            [row_lens[r] for r in check_rows],
            deterministic=True,
        )


def test_selfsampling_topk_tie_barrier_stress() -> None:
    """Exercise split T == SENT_LO tie-hint graph replay and tall-WS tie-fill barriers."""
    assert ss_host._tallws_gate(512, 65543, 2048, 132, 90, torch.float32, False)
    assert ss_host._tallws_gate(512, 65543, 2048, 132, 90, torch.bfloat16, False)

    # Mixed-length split batch with length-9216 flat rows (SCPB=8192 < n <= 3*16384/4) under
    # repeated CUDA graph replay exercises the late T == SENT_LO tie-hint promotion barrier.
    for dtype, det in ((torch.float32, True), (torch.bfloat16, False)):
        rows, n_env, top_k = 8, 180224, 2048
        npad = (n_env + 63) // 64 * 64
        row_lens = [9216 + r if r < 5 else n_env - (r % 4) for r in range(rows)]
        logits = _fill_adversarial_logits(
            rows, n_env, npad, dtype, "all_equal", seed=313, row_lens=row_lens
        )
        kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_env, deterministic=det)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_env, deterministic=det)

        first_flat = None
        for step in range(16):
            pat = "all_equal" if step % 2 == 0 else "attention_sink"
            fresh = _fill_adversarial_logits(
                rows, n_env, npad, dtype, pat, seed=500 + step, row_lens=row_lens
            )
            logits.copy_(fresh)
            out.fill_(-9)
            graph.replay()
            torch.cuda.synchronize()
            _check_adversarial_exact(logits, out, row_lens, det)
            if det and pat == "all_equal":
                if first_flat is None:
                    first_flat = out.clone()
                else:
                    assert torch.equal(out, first_flat), "split flat CUDA graph replay mismatch"

    # Tall-WS FP32 and BF16 with 512 rows, K=2048, n=65543 (all 8 tail residues): plateau plus
    # K-1 greater values near the end sets need_eq=1 and stresses consumer warp sync in fe_go.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    rows, n_valid, top_k = 512, 65543, 2048
    npad = (n_valid + 63) // 64 * 64
    row_lens = [n_valid - (r % 8) for r in range(rows)]
    kv_lens = torch.tensor(row_lens, dtype=torch.int32, device=_DEV)
    check_rows = list(range(8)) + [rows // 2, rows - 2, rows - 1]
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.full((rows, npad), 0.0, dtype=dtype, device=_DEV)
        hi_vals = torch.linspace(1.0, 2.0, top_k - 1, dtype=torch.float32, device=_DEV).to(dtype)
        for r, nr in enumerate(row_lens):
            logits[r, nr - (top_k - 1) : nr] = hi_vals
            if nr < npad:
                logits[r, nr:] = 3.3e38
        outs = [torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV) for _ in range(4)]
        for out in outs:
            ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_valid, deterministic=False)
        torch.cuda.synchronize()
        if _routes_as_picked() and ss_host._tallws_gate(
            rows,
            n_valid,
            top_k,
            props.multi_processor_count,
            props.major * 10 + props.minor,
            dtype,
            False,
        ):
            if dtype is torch.float32:
                key = _varlen_cache_key(rows, npad, top_k, n_valid, 1, 1)
                family = str(ss_host._varlen_cache_for(dtype)[key][0])
            else:
                family = _launcher_family(dtype, logits, top_k, n_valid, 1, 1)
            assert family == "tallws", f"expected tallws routing, got {family}"
        for out in outs:
            _check_adversarial_exact(
                logits[check_rows],
                out[check_rows],
                [row_lens[r] for r in check_rows],
                deterministic=False,
            )

    # Hint-enabled run() with mixed finite and -inf values refining to T == -inf (needg == 1)
    # exercises the s_wmn/s_wmx barrier before gather_hint in both main and cluster kernels.
    for rows_h, n_h, top_k_h, want_fam in (
        (8, 163840, 2048, "main"),
        (24, 163840, 512, "clus"),
    ):
        if _routes_as_picked():
            assert (
                ss_host.route(
                    rows_h,
                    n_h,
                    n_h,
                    top_k_h,
                    props.multi_processor_count,
                    props.major * 10 + props.minor,
                    False,
                )["kernel"]
                == want_fam
            )
        logits_h = torch.full((rows_h, n_h), float("-inf"), dtype=torch.float32, device=_DEV)
        fin_pos = torch.linspace(0, n_h - 1, top_k_h // 2, device=_DEV).long()
        fin_vals = torch.linspace(1.0, 2.0, top_k_h // 2, dtype=torch.float32, device=_DEV)
        logits_h[:, fin_pos] = fin_vals
        pre_idx = (
            torch.arange(top_k_h, dtype=torch.int32, device=_DEV)
            .unsqueeze(0)
            .expand(rows_h, -1)
            .contiguous()
        )
        outs_h = [
            torch.full((rows_h, top_k_h), -7, dtype=torch.int32, device=_DEV) for _ in range(4)
        ]
        for out_h in outs_h:
            ss_host.run(logits_h, pre_idx, n_h, out_h)
        torch.cuda.synchronize()
        for out_h in outs_h:
            _check_adversarial_exact(logits_h, out_h, [n_h] * rows_h, deterministic=False)


def _reference_page_table_remap(
    local_idx: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    num_rows = local_idx.shape[0]
    req = req_id[:num_rows]
    if block_table.shape[0] == 0 or block_table.shape[1] == 0:
        return torch.full_like(local_idx, -1)
    block_id = torch.div(local_idx, block_size, rounding_mode="floor")
    inblock = local_idx - block_id * block_size
    valid_req = (req >= 0) & (req < block_table.shape[0])
    valid_tok = (local_idx >= 0) & valid_req.unsqueeze(1) & (block_id < block_table.shape[1])
    safe_req = req.clamp(0, block_table.shape[0] - 1).to(torch.int64)
    safe_blk = block_id.clamp(0, block_table.shape[1] - 1).to(torch.int64)
    base = block_table[safe_req.unsqueeze(1), safe_blk]
    out = base * stride_factor + inblock + layer_id * block_size
    return torch.where(valid_tok & (base >= 0), out.to(torch.int32), -1)


def _populate_adaptive_split_mixed_logits(
    logits: torch.Tensor,
    row_lens: list[int],
    top_k: int,
    seed: int = 123,
) -> None:
    """Populate mixed Gaussian, crossing-bin tie plateau, and sparse +/-0.0 rows."""
    rows, npad = logits.shape
    gen = torch.Generator(device=_DEV)
    gen.manual_seed(seed)
    logits.normal_(generator=gen)
    pos_nz = torch.arange(0, 8192, device=_DEV)
    for r, nr in enumerate(row_lens):
        if nr <= top_k:
            pass
        elif r % 16 in (2, 10):
            # ~7,000 exact ties at 3.2 crossing top_k -> parallel degen A on R_eff=1 and R_eff>1.
            logits[r, :nr].clamp_min_(0.0)
            tail_s = max(0, nr - 8192)
            logits[r, tail_s:nr].add_(3.2)
            logits[r, tail_s : tail_s + 1400] = 3.2
            logits[r, tail_s + 1400 : min(nr, tail_s + 2600)] = 4.5
            logits[r, min(nr, tail_s + 2600) : nr] = 3.2
        elif r % 16 in (4, 12):
            # Sparse positive ties (> K) over +/-0.0 -> fast staged par_tie (total_gt >= K).
            logits[r, :nr] = -0.0
            logits[r, 1:nr:3] = 0.0
            stride = max(1, nr // (top_k + 600))
            hi = torch.arange(0, nr, stride, device=_DEV)[: top_k + 600]
            logits[r, hi] = (hi % 7 + 1).to(torch.float32)
        elif r % 16 in (5, 13):
            # SignedZeros_Ties (~99.2% +/-0.0, ~0.8% {1,2,3,4}) -> exercises need_ref SMEM cache,
            # par_tie U=4 unrolled scan, and gbuf->SMEM copy before degen A.
            logits[r, :nr] = -0.0
            logits[r, 0:nr:2] = 0.0
            n_hi = max(top_k + 128, int(nr * 0.008))
            n_hi = min(n_hi, nr)
            stride = max(1, nr // n_hi)
            hi = torch.arange(0, nr, stride, device=_DEV)[:n_hi]
            logits[r, hi] = (hi % 4 + 1).to(torch.float32)
        elif r % 16 in (6, 14):
            # Sparse positives (< K) over +/-0.0 -> par_tie with +0.0 > -0.0 ordering.
            logits[r, :nr] = -0.0
            logits[r, 3:nr:5] = 0.0
            logits[r, pos_nz[: top_k // 2] % nr] = 5.0
        if nr < npad:
            logits[r, nr:] = 3.3e38


def _check_varlen_rows_exact(
    logits: torch.Tensor,
    indices: torch.Tensor,
    row_lens: list[int],
    check_rows: list[int],
    deterministic: bool,
) -> None:
    top_k = indices.shape[1]
    long_rows = []
    for r in check_rows:
        nr = row_lens[r]
        if nr <= top_k:
            if nr > 0:
                exp = torch.arange(nr, dtype=torch.int32, device=indices.device)
                assert torch.equal(indices[r, :nr], exp), f"short row {r} (n={nr}) prefix mismatch"
            if nr < top_k:
                assert bool((indices[r, nr:] == -1).all()), (
                    f"short row {r} (n={nr}) -1 pad mismatch"
                )
        else:
            long_rows.append(r)
    if long_rows:
        _check_adversarial_exact(
            logits[long_rows],
            indices[long_rows],
            [row_lens[r] for r in long_rows],
            deterministic=deterministic,
        )


def test_selfsampling_adaptive_split_routing_gate(monkeypatch) -> None:
    """Verify explicit adaptive_split opt-in and exact 262144 envelope cutoff with fixed stride."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    compile_spy = Mock(return_value=Mock())
    fake_device = SimpleNamespace(
        get_compiled=compile_spy,
        get_compiled__reg=compile_spy,
        get_compiled__regclus=compile_spy,
        get_compiled__clus=compile_spy,
        get_compiled_complement=compile_spy,
    )
    monkeypatch.setattr(ss_host, "_dev_mod", fake_device)
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {})

    def _plan(rows, n_env, npad, k, sms, sm, *, adaptive_split=False, det=True):
        compile_spy.reset_mock()
        lc = ss_host._varlen_launcher(
            rows,
            npad,
            k,
            n_env,
            1,
            1,
            sms,
            sm,
            det=det,
            adaptive_split=adaptive_split,
        )
        assert compile_spy.call_count == 1
        return lc, compile_spy.call_args.args[0], compile_spy.call_args.kwargs

    # Fixed stride npad=262152 isolates envelope vs stride at the 262144 gate on 212 SMs.
    lc_base, key_base, kw_base = _plan(64, 262145, 262152, 2048, 212, 107, adaptive_split=False)
    assert lc_base[0] == "main" and key_base[-1] == 1
    assert "adaptive_split" not in kw_base

    lc_at, key_at, kw_at = _plan(64, 262144, 262152, 2048, 212, 107, adaptive_split=True)
    assert lc_at[0] == "main" and key_at[-1] == 1
    assert "adaptive_split" not in kw_at

    lc_over, key_over, kw_over = _plan(64, 262145, 262152, 2048, 212, 107, adaptive_split=True)
    assert lc_over[0] == "main" and key_over[-1] == 5
    assert kw_over["adaptive_split"] == 262144
    assert kw_over["adaptive_sms"] == 212

    # Base schedule keeps 96 rows unsplit on 148 SMs unless caller explicitly opts in.
    _, key_b200_base, kw_b200_base = _plan(96, 524288, 524288, 2048, 148, 100, adaptive_split=False)
    assert key_b200_base[-1] == 1 and "adaptive_split" not in kw_b200_base
    _, key_b200_as, kw_b200_as = _plan(96, 524288, 524288, 2048, 148, 100, adaptive_split=True)
    assert key_b200_as[-1] == 6
    assert kw_b200_as["adaptive_split"] == 262144
    assert kw_b200_as["adaptive_sms"] == 148


def test_selfsampling_topk_adaptive_split_and_ties() -> None:
    """Verify per-row adaptive split (R_eff(n)), parallel degen A, fast par_tie, and dynamic CUDA
    Graph replay across short, non-split, and multi-CTA long rows."""
    batch, next_n, top_k = 12, 8, 2048
    rows = batch * next_n
    max_seq_len = 524288
    npad = max_seq_len
    # Mix short (<= K), non-split (<= 262144), boundary, and multi-CTA long rows (> 262144).
    req_lens_a = [
        0,
        1024,
        2048,
        2049,
        65537,
        180224,
        262144,
        262145,
        262147,
        393219,
        524285,
        524288,
    ]
    row_lens_a = [
        max(0, min(req_lens_a[r // next_n] - next_n + (r % next_n) + 1, npad)) for r in range(rows)
    ]
    logits = torch.empty((rows, npad), dtype=torch.float32, device=_DEV)
    _populate_adaptive_split_mixed_logits(logits, row_lens_a, top_k, seed=401)
    kv_lens = torch.tensor(req_lens_a, dtype=torch.int32, device=_DEV)
    private_ws = torch.zeros(ss_host.WS_BYTES, dtype=torch.uint8, device=_DEV)
    check_rows = sorted(
        {
            r
            for req in range(batch)
            for r in (
                req * next_n,
                req * next_n + 2,
                req * next_n + 4,
                req * next_n + 5,
                req * next_n + 6,
                req * next_n + next_n - 1,
            )
        }
    )

    with pytest.raises(RuntimeError, match="private workspace"):
        ss_host.run_varlen(
            logits,
            kv_lens,
            torch.empty((rows, top_k), dtype=torch.int32, device=_DEV),
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=True,
            adaptive_split=True,
        )

    for det, sorting in ((True, None), (True, "ascending"), (False, None)):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(
            logits,
            kv_lens,
            out,
            next_n=next_n,
            max_seq_len=max_seq_len,
            workspace=private_ws,
            deterministic=det,
            sorting=sorting,
            adaptive_split=True,
        )
        torch.cuda.synchronize()
        _check_varlen_rows_exact(logits, out, row_lens_a, check_rows, deterministic=det)
        if sorting == "ascending":
            for r in check_rows:
                valid_n = min(row_lens_a[r], top_k)
                row_vals = out[r, :valid_n]
                if valid_n > 1:
                    assert bool((row_vals[:-1] < row_vals[1:]).all())
                if valid_n < top_k:
                    assert bool((out[r, valid_n:] == -1).all())

    # Poisoned CUDA Graph replay: capture with R_eff=1 lengths, then replay with long-tail R_eff>1
    # and reversed short/long assignments using a retained private workspace.
    kv_graph = torch.tensor([163840] * batch, dtype=torch.int32, device=_DEV)
    out_graph = torch.full((rows, top_k), -9, dtype=torch.int32, device=_DEV)
    ss_host.warmup_varlen(
        top_k=top_k,
        max_seq_len=max_seq_len,
        next_n=next_n,
        num_rows_list=[rows],
        row_stride=npad,
        deterministic=True,
        adaptive_split=True,
    )
    assert ss_host.varlen_ready(
        logits,
        out_graph,
        next_n=next_n,
        max_seq_len=max_seq_len,
        deterministic=True,
        adaptive_split=True,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ss_host.run_varlen(
            logits,
            kv_graph,
            out_graph,
            next_n=next_n,
            max_seq_len=max_seq_len,
            workspace=private_ws,
            deterministic=True,
            adaptive_split=True,
        )
    req_lens_b = [
        524288,
        524285,
        393219,
        262145,
        262144,
        180224,
        2049,
        2048,
        512,
        0,
        458755,
        262147,
    ]
    for seq_lens in (req_lens_a, req_lens_b, [524288] * batch, [131072] * batch):
        row_lens = [
            max(0, min(seq_lens[r // next_n] - next_n + (r % next_n) + 1, npad))
            for r in range(rows)
        ]
        _populate_adaptive_split_mixed_logits(logits, row_lens, top_k, seed=sum(seq_lens) % 997)
        kv_graph.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=_DEV))
        out_graph.fill_(-9)
        g.replay()
        torch.cuda.synchronize()
        _check_varlen_rows_exact(logits, out_graph, row_lens, check_rows, deterministic=True)


@pytest.mark.parametrize(
    "rows,dtype,deterministic",
    [
        # FP32 uses unsplit, split and index-only staging, respectively.
        (40, torch.float32, False),
        (40, torch.float32, True),
        (2, torch.float32, False),
        (2, torch.float32, True),
        (300, torch.float32, False),
        (300, torch.float32, True),
        (24, torch.bfloat16, False),
        (24, torch.float16, False),
    ],
)
def test_selfsampling_topk_par_tie_large_k_bypass(
    rows: int, dtype: torch.dtype, deterministic: bool
) -> None:
    """Check whole-row selection when the tie flag is set and K exceeds staging capacity."""
    n_valid, top_k = 65536, 18432
    # Distribute 17000 strict winners so at most 68 of the 256 samples beat zero.
    # The target rank is 72, so refinement hits the zero plateau for every jitter.
    row = torch.zeros(n_valid, dtype=dtype, device=_DEV)
    row[1::4] = torch.linspace(1.0, 2.0, 16384, dtype=torch.float32, device=_DEV)
    row[63075::4] = torch.linspace(2.0, 2.5, 616, dtype=torch.float32, device=_DEV)
    if dtype != torch.float32:
        # Make the 16-bit candidate probe miss the plateau. Multiple writers in
        # the split fallback can then produce duplicate or missing indices.
        row[0] = -1.0
        row[n_valid // 4] = -2.0

    logits = row.expand(rows, -1).contiguous()
    kv_lens = torch.full((rows,), n_valid, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(logits, kv_lens, out, max_seq_len=n_valid, deterministic=deterministic)
    _check_varlen_rows_exact(logits, out, [n_valid] * rows, [0, rows - 1], deterministic)


def test_selfsampling_topk_fused_page_table_remap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compile-time fused global page-table remap epilogue, host fallback, CUDA Graph
    replay, warmup/ready queries, and edge-case bounds clamping."""
    batch, next_n, top_k = 12, 8, 2048
    rows = batch * next_n
    max_seq_len = 524288
    npad = max_seq_len
    req_lens = [0, 1024, 2048, 2049, 65537, 180224, 196608, 196609, 262147, 393219, 524285, 524288]
    row_lens = [
        max(0, min(req_lens[r // next_n] - next_n + (r % next_n) + 1, npad)) for r in range(rows)
    ]
    logits = torch.empty((rows, npad), dtype=torch.float32, device=_DEV)
    _populate_adaptive_split_mixed_logits(logits, row_lens, top_k, seed=709)
    kv_lens = torch.tensor(req_lens, dtype=torch.int32, device=_DEV)

    num_reqs = batch
    # Test both power-of-2 (bit-shift specialization) and non-power-of-2 block sizes,
    # non-contiguous strided block_table, stride_factor != block_size, layer_id > 0, and OOB guards.
    for block_size, stride_factor, layer_id, det, sorting in (
        (64, 128, 3, True, "ascending"),
        (64, 64, 0, True, None),
        (48, 96, 2, True, "ascending"),
        (64, 128, 1, False, None),
    ):
        max_blocks = (max_seq_len // block_size) - 2  # intentionally clamp highest blocks to -1
        bt_storage = torch.randint(
            0, 4096, (num_reqs, max_blocks + 7), dtype=torch.int32, device=_DEV
        )
        block_table = bt_storage[:, :max_blocks]  # non-contiguous outer stride
        block_table[:, 1::17] = -1  # negative padding entries
        req_id = torch.tensor([r // next_n for r in range(rows)], dtype=torch.int32, device=_DEV)
        req_id[3] = -1  # negative req_id -> all -1
        req_id[rows - 2] = num_reqs + 5  # OOB req_id -> all -1

        loc = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        glob = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(
            logits,
            kv_lens,
            loc,
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=det,
            sorting=sorting,
        )
        props = torch.cuda.get_device_properties(logits.device)
        is_sm90_132 = props.major * 10 + props.minor == 90 and props.multi_processor_count == 132
        expect_fused = bool(det or not is_sm90_132)
        remap_cfg = {
            "req_id": req_id,
            "block_table": block_table,
            "block_size": block_size,
            "stride_factor": stride_factor,
            "layer_id": layer_id,
            "fused_only": expect_fused,
            "done": False,
        }
        ss_host.run_varlen(
            logits,
            kv_lens,
            glob,
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=det,
            sorting=sorting,
            remap=remap_cfg,
        )
        torch.cuda.synchronize()
        assert remap_cfg["done"] is True
        ref = _reference_page_table_remap(
            loc, req_id, block_table, block_size, stride_factor, layer_id
        )
        if det:
            assert torch.equal(glob, ref), (
                f"fused remap mismatch (bs={block_size}, det={det}, sorting={sorting})"
            )
        else:
            # Non-det tie-breaking is unconstrained: check OOB req_id and short rows here;
            # all 96 rows (including tie rows) are verified by inverse page-table mapping below.
            assert bool((glob[3] == -1).all()) and bool((glob[rows - 2] == -1).all())
            short_rows = [r for r in range(rows) if r not in (3, rows - 2) and row_lens[r] <= top_k]
            assert torch.equal(glob[short_rows], ref[short_rows])
        assert ss_host.varlen_ready(
            logits,
            glob,
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=det,
            remap_block_size=block_size,
            remap_sort=(sorting == "ascending"),
        )

    # Non-deterministic fused remap with an injective valid page table: invert global indices back
    # to local indices and verify bounds, uniqueness, and score multiset on EVERY row (including
    # Gaussian rows without assuming unique cutoff membership and all long tie rows).
    inv_bs, inv_sf, inv_lid = 64, 128, 1
    inv_max_blocks = max_seq_len // inv_bs + 1
    inv_bt = (
        torch.arange(num_reqs * inv_max_blocks, dtype=torch.int32, device=_DEV)
        .view(num_reqs, inv_max_blocks)
        .contiguous()
    )
    inv_req = torch.tensor([r // next_n for r in range(rows)], dtype=torch.int32, device=_DEV)
    inv_glob = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    props_inv = torch.cuda.get_device_properties(logits.device)
    inv_is_sm90_132 = (
        props_inv.major * 10 + props_inv.minor == 90 and props_inv.multi_processor_count == 132
    )
    inv_remap = {
        "req_id": inv_req,
        "block_table": inv_bt,
        "block_size": inv_bs,
        "stride_factor": inv_sf,
        "layer_id": inv_lid,
        "fused_only": not inv_is_sm90_132,
        "done": False,
    }
    ss_host.run_varlen(
        logits,
        kv_lens,
        inv_glob,
        next_n=next_n,
        max_seq_len=max_seq_len,
        deterministic=False,
        remap=inv_remap,
    )
    torch.cuda.synchronize()
    assert inv_remap["done"] is True
    inv_layer_off = inv_lid * inv_bs
    for r in range(rows):
        nr = row_lens[r]
        valid_n = min(nr, top_k)
        g_row = inv_glob[r]
        valid_mask = g_row >= 0
        assert int(valid_mask.sum().item()) == valid_n, f"non-det row {r} valid count mismatch"
        if valid_n == 0:
            assert bool((g_row == -1).all())
            continue
        if valid_n < top_k:
            assert bool((g_row[~valid_mask] == -1).all())
        g_val = g_row[valid_mask] - inv_layer_off
        page_id = torch.div(g_val, inv_sf, rounding_mode="floor")
        inblock = g_val - page_id * inv_sf
        assert bool(((inblock >= 0) & (inblock < inv_bs)).all()), f"non-det row {r} bad inblock"
        req_base = (r // next_n) * inv_max_blocks
        blk_id = page_id - req_base
        assert bool(((blk_id >= 0) & (blk_id < inv_max_blocks)).all()), f"non-det row {r} bad page"
        loc_inv = blk_id * inv_bs + inblock
        assert bool(((loc_inv >= 0) & (loc_inv < nr)).all()), f"non-det row {r} local OOB"
        assert torch.unique(loc_inv).numel() == valid_n, f"non-det row {r} duplicate indices"
        if nr <= top_k:
            assert torch.equal(
                torch.sort(loc_inv).values, torch.arange(nr, dtype=torch.int32, device=_DEV)
            )
        else:
            got_scores = torch.sort(logits[r, loc_inv.to(torch.int64)]).values
            exp_scores = torch.sort(torch.topk(logits[r, :nr], top_k).values).values
            assert torch.equal(got_scores, exp_scores), f"non-det row {r} score multiset mismatch"

    # CUDA Graph capture + replay mutating kv_lens, req_id, and block_table in-place.
    block_size = 64
    max_blocks = max_seq_len // block_size + 1
    bt_g = torch.randint(0, 4096, (num_reqs, max_blocks), dtype=torch.int32, device=_DEV)
    req_g = torch.tensor([r // next_n for r in range(rows)], dtype=torch.int32, device=_DEV)
    kv_g = kv_lens.clone()
    out_g = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    remap_g = {
        "req_id": req_g,
        "block_table": bt_g,
        "block_size": block_size,
        "stride_factor": 128,
        "layer_id": 2,
    }
    ss_host.run_varlen(
        logits,
        kv_g,
        out_g,
        next_n=next_n,
        max_seq_len=max_seq_len,
        deterministic=True,
        sorting="ascending",
        remap=remap_g,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ss_host.run_varlen(
            logits,
            kv_g,
            out_g,
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=True,
            sorting="ascending",
            remap=remap_g,
        )
    bt_g.random_(0, 2048)
    bt_g[:, 0] = -1
    req_g.copy_(
        torch.tensor(
            [(rows - 1 - r) // next_n for r in range(rows)], dtype=torch.int32, device=_DEV
        )
    )
    req_g[5] = -1
    kv_g.copy_(torch.tensor(list(reversed(req_lens)), dtype=torch.int32, device=_DEV))
    out_g.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    loc_ref = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ss_host.run_varlen(
        logits,
        kv_g,
        loc_ref,
        next_n=next_n,
        max_seq_len=max_seq_len,
        deterministic=True,
        sorting="ascending",
    )
    torch.cuda.synchronize()
    assert torch.equal(out_g, _reference_page_table_remap(loc_ref, req_g, bt_g, block_size, 128, 2))

    # Host fallback path (small reg-family FP32 + 16-bit BF16) with OOB req_id and strided table.
    for dtype, det in ((torch.float32, True), (torch.bfloat16, False)):
        s_rows, s_n, s_k = 8, 4096, 128
        s_kv_list = [64, 128, 256, 512, 1024, 2048, 3072, 4096]
        s_kv = torch.tensor(s_kv_list, dtype=torch.int32, device=_DEV)
        # Place exactly s_k scores >= 2.0 inside each row's valid [0, kv_len) prefix so the
        # top-K set is unique across two non-deterministic BF16 launches.
        s_lg = torch.full((s_rows, s_n), -1.0, dtype=dtype, device=_DEV)
        for r, n_r in enumerate(s_kv_list):
            if n_r > s_k:
                perm = torch.randperm(n_r, device=_DEV)
                s_lg[r, perm[:s_k]] = torch.linspace(
                    2.0, 10.0, s_k, dtype=torch.float32, device=_DEV
                ).to(dtype)
        s_bt = torch.randint(0, 512, (s_rows, 70), dtype=torch.int32, device=_DEV)[:, :64]
        s_bt[:, 3] = -1
        s_req = torch.arange(s_rows, dtype=torch.int32, device=_DEV)
        s_req[1] = -1
        s_req[6] = s_rows + 2
        s_loc = torch.empty((s_rows, s_k), dtype=torch.int32, device=_DEV)
        s_glob = torch.empty((s_rows, s_k), dtype=torch.int32, device=_DEV)
        s_remap = {
            "req_id": s_req,
            "block_table": s_bt,
            "block_size": 64,
            "stride_factor": 128,
            "layer_id": 1,
        }
        ss_host.run_varlen(
            s_lg,
            s_kv,
            s_loc,
            max_seq_len=s_n,
            deterministic=det,
            sorting="ascending" if det else None,
        )
        ss_host.run_varlen(
            s_lg,
            s_kv,
            s_glob,
            max_seq_len=s_n,
            deterministic=det,
            sorting="ascending" if det else None,
            remap=s_remap,
        )
        torch.cuda.synchronize()
        assert s_remap["done"] is True
        s_ref = _reference_page_table_remap(s_loc, s_req, s_bt, 64, 128, 1)
        if det:
            assert torch.equal(s_glob, s_ref)
        else:
            assert torch.equal(torch.sort(s_glob, dim=1).values, torch.sort(s_ref, dim=1).values)
        # fused_only=True must reset a stale done=True flag and leave fallback outputs local.
        s_fo_remap = {**s_remap, "fused_only": True, "done": True}
        s_fo_out = torch.empty((s_rows, s_k), dtype=torch.int32, device=_DEV)
        ss_host.run_varlen(
            s_lg,
            s_kv,
            s_fo_out,
            max_seq_len=s_n,
            deterministic=det,
            sorting="ascending" if det else None,
            remap=s_fo_remap,
        )
        torch.cuda.synchronize()
        assert s_fo_remap["done"] is False
        if det:
            assert torch.equal(s_fo_out, s_loc)
        else:
            assert torch.equal(torch.sort(s_fo_out, dim=1).values, torch.sort(s_loc, dim=1).values)

    # Isolate both caches so another test cannot prime the launcher.
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {})
    monkeypatch.setattr(ss_host, "_VARLEN_WARMUP_DONE", set())
    w_lg = torch.empty((12, 4096), dtype=torch.float32, device=_DEV)
    w_out = torch.empty((12, 128), dtype=torch.int32, device=_DEV)
    assert not ss_host.varlen_ready(
        w_lg,
        w_out,
        next_n=1,
        max_seq_len=4096,
        deterministic=True,
        remap_block_size=32,
        remap_sort=True,
    )
    ss_host.warmup_varlen(
        top_k=128,
        max_seq_len=4096,
        num_rows_list=[12],
        next_n=1,
        row_stride=4096,
        deterministic=True,
        remap_block_size=32,
        remap_sort=True,
    )
    assert ss_host.varlen_ready(
        w_lg,
        w_out,
        next_n=1,
        max_seq_len=4096,
        deterministic=True,
        remap_block_size=32,
        remap_sort=True,
    )

    # The bitonic store cannot handle a non-power-of-two width.
    with pytest.raises(RuntimeError, match="power-of-two"):
        ss_host.run_varlen(
            logits,
            kv_lens,
            torch.empty((rows, 768), dtype=torch.int32, device=_DEV),
            next_n=next_n,
            max_seq_len=max_seq_len,
            deterministic=True,
            sorting="ascending",
            remap=remap_cfg,
        )
    assert remap_cfg["done"] is False
    with pytest.raises(RuntimeError, match="finalize cannot be combined with remap"):
        ss_host.run_varlen(logits, kv_lens, glob, next_n=next_n, finalize={}, remap=remap_cfg)
    for invalid, error in ((-1, RuntimeError), (1.5, TypeError)):
        with pytest.raises(error):
            ss_host.varlen_ready(w_lg, w_out, max_seq_len=4096, remap_block_size=invalid)
        with pytest.raises(error):
            ss_host.warmup_varlen(128, 4096, remap_block_size=invalid)

    # Validation errors: bad block_size and values+remap conflict.
    with pytest.raises(RuntimeError, match="block_size must be positive"):
        ss_host.run_varlen(
            logits[:8, :4096],
            kv_lens[:1],
            torch.empty((8, 128), dtype=torch.int32, device=_DEV),
            next_n=8,
            max_seq_len=4096,
            remap={
                "req_id": torch.zeros((8,), dtype=torch.int32, device=_DEV),
                "block_table": torch.zeros((1, 1), dtype=torch.int32, device=_DEV),
                "block_size": 0,
                "stride_factor": 64,
                "layer_id": 0,
            },
        )
    with pytest.raises(RuntimeError, match="values cannot be combined with remap"):
        ss_host.run_varlen(
            logits[:8, :4096],
            kv_lens[:1],
            torch.empty((8, 128), dtype=torch.int32, device=_DEV),
            next_n=8,
            values=torch.empty((8, 128), dtype=torch.float32, device=_DEV),
            max_seq_len=4096,
            remap={
                "req_id": torch.zeros((8,), dtype=torch.int32, device=_DEV),
                "block_table": torch.zeros((1, 1), dtype=torch.int32, device=_DEV),
                "block_size": 64,
                "stride_factor": 64,
                "layer_id": 0,
            },
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_selfsampling_topk_empty_remap(dtype: torch.dtype) -> None:
    """Reject conflicting outputs before the empty-batch return and reset a reused descriptor."""
    logits = torch.empty((0, 64), dtype=dtype, device=_DEV)
    kv_lens = torch.empty(0, dtype=torch.int32, device=_DEV)
    indices = torch.empty((0, 16), dtype=torch.int32, device=_DEV)
    values = torch.empty_like(indices, dtype=torch.float32)
    remap = {
        "req_id": kv_lens,
        "block_table": torch.empty((0, 1), dtype=torch.int32, device=_DEV),
        "block_size": 64,
        "stride_factor": 64,
        "layer_id": 0,
    }
    ss_host.run_varlen(logits, kv_lens, indices, max_seq_len=64, remap=remap)
    assert remap["done"] is True
    with pytest.raises(RuntimeError, match="values cannot be combined with remap"):
        ss_host.run_varlen(logits, kv_lens, indices, values=values, max_seq_len=64, remap=remap)
    assert remap["done"] is False


def test_selfsampling_topk_remap_warmup_cropped_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warm both singleton keys before capture with a padded paged-MQA arena."""
    monkeypatch.setattr(ss_host, "_VARLEN_CACHE", {})
    monkeypatch.setattr(ss_host, "_VARLEN_WARMUP_DONE", set())
    width, stride, top_k = 180228, 180480, 2048
    arena = torch.empty((1, stride), dtype=torch.float32, device=_DEV)
    out = torch.empty((1, top_k), dtype=torch.int32, device=_DEV)
    options = dict(max_seq_len=width, remap_block_size=64, deterministic=True, remap_sort=True)
    assert not ss_host.varlen_ready(arena[:, :width], out, **options)
    ss_host.warmup_varlen(top_k, row_stride=stride, num_rows_list=[1], **options)
    assert ss_host.varlen_ready(arena[:, :width], out, **options)
    assert ss_host.varlen_ready(arena, out, **options)
    assert {launcher[0] for launcher in ss_host._VARLEN_CACHE.values()} == {"main_remap"}
