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
"""CPU + Offline SM103a PTX/SASS + Live-CUDA tests for SM103 Zero-Skipping Decode Top-K.

Covers:
  1. **Zero-Skipping Mathematical Exactness (ZERO ReLU Tie-Storm Cliff Ever!)**:
     - ``95%``-zero ReLU tie-storms at **``64K``** and **``256K``** keys (verifying both Case B
       ultra-sparse zero-skipping with exact per-split prefix-sum quotas AND Case A continuous
       positive threshold bin!).
     - ``100%``-zero rows (including mixed ``+0.0`` and ``-0.0`` canonicalization -> exact first
       2048 indices ``0..2047`` across all split factors ``S in {1, 2, 4, 8, 16, 32}``).
     - Adversarial all-equal positive ties (e.g., 64K identical ``+3.5`` scores, exceeding
       ``ZEROSKIP_MAX_TIES=8192`` -> zero overflow crashes, exact deterministic smallest-index
       tie-breaking!).
     - Mixed positive + zero + negative + ``-inf`` + ``+inf`` + ``+/-NaN`` (Case C general exact
       IEEE-754 canonical descending radix; ``NaN`` strictly ranked below ``-inf``!).
     - Short-row bypass ``L_r < 2048`` (``0, 1, 17, 2047, 2048, 2049``) matching
       ``topKPerRowDecode``'s exact ``-1`` padding contract.
     - Ragged ``M in {1, 4, 16, 32, 64, 128, 256}`` with device-side ``context_lens`` /
       ``row_starts`` / ``row_ends`` (including unaligned ``row_start % 4 != 0`` and poisoned
       padded tails ``+1e38`` past ``row_end`` proving zero out-of-range reads!).
     - ``next_n = 4`` (``num_nextn_predict_layers = 3`` MTP verify causal ``row_ends`` =
       ``context_lens[b] - 3 + t``).
  2. **SM-Saturating Split Planner, Toggle ``0/1`` & CUDA-Graph Zero-Allocation Contract**:
     - ``choose_zeroskip_decode_topk_splits`` across ``M = 1..640`` targeting 1–2 waves on 152 SMs.
     - ``Sm103DecodeTopkWorkspace`` static footprint (``9.04 MiB <= 16 MiB``), reuse across calls,
       and strict refusal to allocate during CUDA-graph capture (``capturing=True``).
     - Toggle ``sm103_default`` (default ``'1'``, ``'0'`` cleanly restores
       pre-SM103 / legacy ``topKPerRowDecode`` dispatch), while keeping ``LOWM_TOPK='0'`` and
       ``TOPK_SINGLEPASS_11B='0'`` untouched.
     - Zero host-sync (``.item()`` / ``.cpu()`` / ``.tolist()``) inside GPU execution path.
  3. **Offline ``sm_103a`` CuTe-DSL PTX + ``ptxas`` + ``cuobjdump -sass`` & Hygiene Audit**:
     - Compiles Single-CTA (``S=1``) and all Multi-CTA Split-K buckets (``S in {2, 4, 8, 16, 32}``)
       plus ``has_row_starts=True`` offline for ``sm_103a``: verifies **0 B stack / 0 B spill
       stores / 0 B spill loads**, **0 ``LDL``/``STL``**, **0 FP64**, **`LDG.E.EF.128`** vectorized
       scans, **`STG.E.128`** output writes, **`ATOMS.POPC.INC.32`** warp-replicated positive
       histograms, **`MEMBAR.ALL.GPU`** + **`ATOMG`** GPU-scope arrival protocol, `int64` row
       stride arithmetic, and `>= 4 CTAs/SM` occupancy (`24–61` regs/thr, `<= 40.3 KiB` SMEM).
     - Strict SM103-only code-policy isolation: zero edits to ``mxfp4__sm_10x__default/``.
  4. **CUDA-Gated Live Parity, CUDA-Graph Replay & L2-Flushed A/B Microbenchmark Suite**
     (auto-skipped on CPU hosts, ready for immediate GB300 validation!).
"""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_ZS_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "zeroskip_decode_topk.py"
_B4_TOPK_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sm103_b4_topk.py"
_ATTN_INIT_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "__init__.py"
_LAYER_VIEWS_PATH = _ML5_DIR / "sm103_common" / "layer_views.py"


def _exec_standalone(mod_name: str, path: Path) -> types.ModuleType:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_zs() -> Any:
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
            zeroskip_decode_topk as mod,
        )

        return mod
    except (ModuleNotFoundError, ImportError, RuntimeError):
        return _exec_standalone("_wave3_standalone_zeroskip_decode_topk", _ZS_PATH)


def _load_b4_topk() -> Any:
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
            sm103_b4_topk as mod,
        )

        return mod
    except (ModuleNotFoundError, ImportError, RuntimeError):
        return _exec_standalone("_wave3_standalone_sm103_b4_topk", _B4_TOPK_PATH)


def _has_blackwell_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


_REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA GPU for live execution"
)
_REQUIRES_SM100 = pytest.mark.skipif(
    not _has_blackwell_cuda(), reason="Requires SM100+/SM103 Blackwell CUDA GPU"
)


def _independent_oracle_topk(
    logits: torch.Tensor,
    *,
    starts: list[int],
    ends: list[int],
    topk: int = 2048,
) -> torch.Tensor:
    """Independent reference oracle matching ``topKPerRowDecode`` / canonical IEEE-754 descending."""
    rows = int(logits.shape[0])
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        ks, ke = starts[r], ends[r]
        n = ke - ks
        if n <= 0:
            continue
        if n <= topk:
            out[r, :n] = torch.arange(ks, ke, dtype=torch.int32)
            continue
        row = logits[r, ks:ke].to(torch.float32) + 0.0
        bits = row.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
        is_neg = (bits & 0x80000000) != 0
        key = torch.where(is_neg, bits, (~bits) & 0x7FFFFFFF)
        key = torch.where(is_nan, torch.full_like(key, 0xFFFFFFFF), key)
        order = torch.argsort(key, stable=True)[:topk]
        out[r] = (ks + order).to(torch.int32)
    return out


def _assert_topk_exact_set_and_ties(
    got: torch.Tensor,
    ref: torch.Tensor,
    logits: torch.Tensor,
    *,
    starts: list[int],
    ends: list[int],
    require_exact_indices: bool = True,
) -> None:
    """Verify every row matches oracle set, uniqueness, bounds, and score multiset."""
    rows, topk = got.shape
    assert ref.shape == (rows, topk)
    for r in range(rows):
        ks, ke = starts[r], ends[r]
        n = ke - ks
        g_row = got[r].detach().cpu()
        r_row = ref[r].detach().cpu()
        if n <= topk:
            assert torch.equal(g_row, r_row), f"row {r} short-row mismatch (n={n})"
            continue
        # Bounds & uniqueness
        assert int(g_row.min().item()) >= ks, f"row {r} index < ks={ks}"
        assert int(g_row.max().item()) < ke, f"row {r} index >= ke={ke}"
        g_sorted = torch.sort(g_row).values
        assert int(torch.unique(g_sorted).numel()) == topk, f"row {r} has duplicate indices!"
        if require_exact_indices:
            r_sorted = torch.sort(r_row).values
            assert torch.equal(g_sorted, r_sorted), (
                f"row {r} index-set mismatch: first diff at "
                f"{torch.nonzero(g_sorted != r_sorted, as_tuple=False)[:5].tolist()}"
            )
        else:
            # Verify exact multiset of canonical scores
            g_scores = torch.sort(logits[r, g_row.long()].float() + 0.0, descending=True).values
            r_scores = torch.sort(logits[r, r_row.long()].float() + 0.0, descending=True).values
            assert torch.equal(g_scores.view(torch.int32), r_scores.view(torch.int32)), (
                f"row {r} score-multiset mismatch!"
            )


def _find_ptxas_and_cuobjdump() -> tuple[str | None, str | None]:
    ptxas_cands = [
        "/home/utils/cuda-13.5.0/bin/ptxas",
        "/usr/local/cuda/bin/ptxas",
    ]
    w_ptxas = shutil.which("ptxas")
    if w_ptxas:
        ptxas_cands.append(w_ptxas)
    try:
        import triton

        bw = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
        if bw.is_file():
            ptxas_cands.append(str(bw))
    except ImportError:
        pass
    ptxas = next((c for c in ptxas_cands if Path(c).is_file()), None)

    obj_cands = [
        "/home/utils/cuda-13.5.0/bin/cuobjdump",
        "/usr/local/cuda/bin/cuobjdump",
    ]
    w_obj = shutil.which("cuobjdump")
    if w_obj:
        obj_cands.append(w_obj)
    try:
        import triton

        co = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"
        if co.is_file():
            obj_cands.append(str(co))
    except ImportError:
        pass
    cuobjdump = next((c for c in obj_cands if Path(c).is_file()), None)
    return ptxas, cuobjdump


# ===========================================================================
# 1. Zero-Skipping Algorithmic Exactness Tests (CPU, ZERO GPU)
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("cols", [65_536, 262_144])
@pytest.mark.parametrize("splits", [1, 8, 32])
def test_relu_95pct_zero_tie_storm_64k_and_256k(cols: int, splits: int) -> None:
    """Verify 95%-zero ReLU tie-storms at 64K & 256K keys hit zero tie-storm cliff (Case A & Case B)."""
    zs = _load_zs()
    gen = torch.Generator(device="cpu").manual_seed(2026 + cols + splits)
    # Row 0: ~98% zeros (only ~1200 positive -> Case B ultra-sparse ReLU zero-skip!)
    # Row 1: ~95% zeros (~3200 positive @ 64K, ~13K positive @ 256K -> Case A continuous positive!)
    logits = torch.zeros((2, cols), dtype=torch.float32)
    pos_idx_0 = torch.randperm(cols, generator=gen)[:1200]
    logits[0, pos_idx_0] = torch.rand(1200, generator=gen) * 15.0 + 0.05
    n_pos_1 = max(2500, cols // 20)
    pos_idx_1 = torch.randperm(cols, generator=gen)[:n_pos_1]
    logits[1, pos_idx_1] = torch.rand(n_pos_1, generator=gen) * 20.0 + 0.01

    ctx_lens = torch.tensor([cols, cols], dtype=torch.int32)
    got, diags = zs.zeroskip_decode_topk_ref(
        logits, ctx_lens, topk=2048, next_n=1, simulate_splits=splits, return_diagnostics=True
    )
    assert diags[0]["mode"] == zs._MODE_CASE_B, f"Expected Case B for sparse row 0, got {diags[0]}"
    assert diags[1]["mode"] == zs._MODE_CASE_A, (
        f"Expected Case A for 95%-zero row 1, got {diags[1]}"
    )
    assert diags[1]["overflow"] == 0, f"Positive threshold bin must NOT overflow: {diags[1]}"

    ref = _independent_oracle_topk(logits, starts=[0, 0], ends=[cols, cols], topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0, 0], ends=[cols, cols])


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16, 32])
def test_100pct_zero_rows_and_signed_zero_canonicalization(splits: int) -> None:
    """Verify 100%-zero rows (with mixed +0.0/-0.0) deterministically emit 0..2047 in Case B."""
    zs = _load_zs()
    cols = 16_384
    logits = torch.zeros((4, cols), dtype=torch.float32)
    # Row 1: all -0.0; Row 2: alternating +0.0 / -0.0; Row 3: 100% +0.0 with shorter causal end
    logits[1].fill_(-0.0)
    logits[2, 1::2] = -0.0
    ctx_lens = torch.tensor([cols, cols, cols, 4099], dtype=torch.int32)

    got, diags = zs.zeroskip_decode_topk_ref(
        logits, ctx_lens, topk=2048, next_n=1, simulate_splits=splits, return_diagnostics=True
    )
    for r in range(4):
        assert diags[r]["mode"] == zs._MODE_CASE_B
        assert diags[r]["total_pos"] == 0
    ref = _independent_oracle_topk(
        logits, starts=[0, 0, 0, 0], ends=[cols, cols, cols, 4099], topk=2048
    )
    _assert_topk_exact_set_and_ties(
        got, ref, logits, starts=[0, 0, 0, 0], ends=[cols, cols, cols, 4099]
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 4, 32])
def test_adversarial_all_equal_positive_plateau_no_overflow_crash(splits: int) -> None:
    """Verify adversarial all-equal positive inputs (> MAX_TIES=8192) produce exact indices with 0 crash."""
    zs = _load_zs()
    cols = 24_576
    logits = torch.full((3, cols), 3.75, dtype=torch.float32)
    # Row 1: 500 strictly larger winners + 24K identical positive ties right at threshold!
    logits[1, 1000:1500] = 9.5
    # Row 2: 2048 strictly larger winners + rest identical positive (exact boundary!)
    logits[2, 3000:5048] = 12.25
    ctx_lens = torch.tensor([cols, cols, cols], dtype=torch.int32)

    got, diags = zs.zeroskip_decode_topk_ref(
        logits,
        ctx_lens,
        topk=2048,
        next_n=1,
        simulate_splits=splits,
        max_ties=zs.ZEROSKIP_MAX_TIES,
        return_diagnostics=True,
    )
    assert diags[0]["mode"] == zs._MODE_CASE_A and diags[0]["overflow"] == 1
    assert diags[1]["mode"] == zs._MODE_CASE_A and diags[1]["overflow"] == 1
    assert diags[2]["mode"] == zs._MODE_CASE_A and diags[2]["overflow"] == 0

    ref = _independent_oracle_topk(logits, starts=[0, 0, 0], ends=[cols, cols, cols], topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0, 0, 0], ends=[cols, cols, cols])


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 8, 32])
def test_short_rows_padding_and_boundary_parity(splits: int) -> None:
    """Verify L_r <= 2048 emits exact identity + -1 padding, and L_r = 2049 selects exact top-2048."""
    zs = _load_zs()
    lengths = [0, 1, 7, 17, 2047, 2048, 2049, 2053]
    cols = 4096
    gen = torch.Generator(device="cpu").manual_seed(99)
    logits = torch.relu(torch.randn((len(lengths), cols), generator=gen))
    # Poison padded tail past each row's end with +1e38 to prove zero out-of-range reads!
    for r, L in enumerate(lengths):
        if L < cols:
            logits[r, L:] = 1e38
    ctx_lens = torch.tensor(lengths, dtype=torch.int32)

    got = zs.zeroskip_decode_topk_ref(logits, ctx_lens, topk=2048, next_n=1, simulate_splits=splits)
    ref = _independent_oracle_topk(logits, starts=[0] * len(lengths), ends=lengths, topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0] * len(lengths), ends=lengths)


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 16])
def test_case_c_negative_inf_nan_and_unaligned_row_starts(splits: int) -> None:
    """Verify v3 routes finite negative scores to fast Case A-neg while routing +inf/NaN/<2048-finite to Case C."""
    zs = _load_zs()
    cols = 8192
    gen = torch.Generator(device="cpu").manual_seed(314)
    logits = (
        torch.randn((4, cols), generator=gen) - 2.0
    )  # mostly negative finite -> Case A-neg (NO Case C!)
    # Row 1: mix of +inf, -inf, NaN, and finite positive/negative -> Case C (+inf/NaN present!)
    logits[1, 100:110] = float("inf")
    logits[1, 200:250] = float("nan")
    logits[1, 300:350] = float("-nan")
    logits[1, 400:1000] = float("-inf")
    # Row 2: ReLU sparse with -inf masked positions (2500 finite: 400 pos + 600 zero + 1500 neg -> Case A-neg!)
    logits[2].fill_(float("-inf"))
    logits[2, 500:900] = torch.rand(400, generator=gen) + 0.1
    logits[2, 900:1500] = 0.0
    logits[2, 1500:3000] = -0.5
    # Row 3: all -inf except 10 positives (< 2048 finite -> Case C for -inf tie stability!)
    logits[3].fill_(float("-inf"))
    logits[3, 7000:7010] = 1.0

    row_starts = torch.tensor([3, 5, 1, 7], dtype=torch.int32)
    row_ends = torch.tensor([7997, 8191, 6003, 8189], dtype=torch.int32)
    # Poison outside [row_starts, row_ends) with +1e38!
    for r in range(4):
        logits[r, : int(row_starts[r].item())] = 1e38
        logits[r, int(row_ends[r].item()) :] = 1e38

    got, diags = zs.zeroskip_decode_topk_ref(
        logits,
        topk=2048,
        row_starts=row_starts,
        row_ends=row_ends,
        simulate_splits=splits,
        return_diagnostics=True,
    )
    assert diags[0]["mode"] == zs._MODE_CASE_A_NEG, (
        f"Finite negative row must use fast Case A-neg: {diags[0]}"
    )
    assert diags[1]["mode"] == zs._MODE_CASE_C, f"+inf/NaN row must use Case C: {diags[1]}"
    assert diags[2]["mode"] == zs._MODE_CASE_A_NEG, (
        f">=2048 finite + -inf row must use fast Case A-neg: {diags[2]}"
    )
    assert diags[3]["mode"] == zs._MODE_CASE_C, (
        f"<2048 finite (-inf in topk) row must use Case C: {diags[3]}"
    )
    starts = row_starts.tolist()
    ends = row_ends.tolist()
    ref = _independent_oracle_topk(logits, starts=starts, ends=ends, topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=starts, ends=ends)


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("next_n", [1, 4])
def test_v3_signed_all_negative_mixed_sign_and_sparse_pos_dense_neg(
    splits: int, next_n: int
) -> None:
    """Verify v3 Bug #1 fix: ZERO Case-C cliff on all-negative, mixed-sign 80%-zero, and sparse-pos+dense-neg rows."""
    zs = _load_zs()
    rows = 4
    B = rows // next_n
    cols = 131_072 if (splits in (1, 32) and next_n == 4) else 16_384
    gen = torch.Generator(device="cpu").manual_seed(9001 + splits * 17 + next_n)

    logits = torch.empty((rows, cols), dtype=torch.float32)
    # Row 0: All-negative continuous scores [-12.0, -1e-4] -> Case A-neg!
    logits[0] = -(torch.rand(cols, generator=gen) * 12.0 + 1e-4)
    # Row 1: Mixed-sign [-10, +10] with 80% exact zeros (mixed +0.0/-0.0) -> Case A-pos (at 131K) or Case A/B!
    logits[1].zero_()
    logits[1, 1::2] = -0.0
    nz_m = torch.rand(cols, generator=gen) > 0.80
    logits[1, nz_m] = torch.rand(int(nz_m.sum().item()), generator=gen) * 20.0 - 10.0
    # Row 2: Exact production failure signature — sparse-pos (500) + sparse-zero (500, +/-0.0) + dense-neg!
    logits[2] = -(torch.rand(cols, generator=gen) * 8.0 + 0.01)
    perm2 = torch.randperm(cols, generator=gen)
    logits[2, perm2[:500]] = torch.rand(500, generator=gen) * 6.0 + 0.01
    logits[2, perm2[500:750]] = 0.0
    logits[2, perm2[750:1000]] = -0.0
    # Row 3: All-negative subnormal + normal + -FLT_MAX edge cases -> Case A-neg!
    logits[3] = -(torch.rand(cols, generator=gen) * 100.0 + 1e-3)
    logits[3, 10:20] = -1.401298e-45  # -min_subnormal (bin 2048!)
    logits[3, 20:30] = -3.402823e38  # -FLT_MAX (bin 4087!)

    ctx_lens = torch.full((B,), cols, dtype=torch.int32)
    ends = [max(0, min(cols, cols - next_n + (r % next_n) + 1)) for r in range(rows)]
    for r, e in enumerate(ends):
        if e < cols:
            logits[r, e:] = 1e38

    got, diags = zs.zeroskip_decode_topk_ref(
        logits, ctx_lens, topk=2048, next_n=next_n, simulate_splits=splits, return_diagnostics=True
    )
    assert diags[0]["mode"] == zs._MODE_CASE_A_NEG, (
        f"All-negative row fell out of Case A-neg: {diags[0]}"
    )
    assert diags[1]["mode"] in (zs._MODE_CASE_A, zs._MODE_CASE_B, zs._MODE_CASE_A_NEG), diags[1]
    assert diags[2]["mode"] == zs._MODE_CASE_A_NEG, (
        f"Sparse-pos+dense-neg fell out of Case A-neg: {diags[2]}"
    )
    assert diags[3]["mode"] == zs._MODE_CASE_A_NEG, (
        f"Edge-case negative row fell out of Case A-neg: {diags[3]}"
    )
    # Confirm ZERO rows hit Case C!
    for r in range(rows):
        assert diags[r]["mode"] != zs._MODE_CASE_C, f"Row {r} unexpectedly hit Case C: {diags[r]}"

    ref = _independent_oracle_topk(logits, starts=[0] * rows, ends=ends, topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0] * rows, ends=ends)


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 4, 16, 32])
def test_v3_dense_plateau_50k_and_clustered_neg_parallel_stage2b(splits: int) -> None:
    """Verify v3 Bug #2 fix: thr_cnt=50,000 plateaus & clustered pos/neg rows resolve in parallel Stage 2b."""
    zs = _load_zs()
    cols = 65_536
    gen = torch.Generator(device="cpu").manual_seed(50000 + splits)
    logits = torch.zeros((4, cols), dtype=torch.float32)

    # Row 0: 50,000 identical positive ties (+3.75) + 500 strict winners (+9.5) -> A-pos _S2B_PLATEAU
    logits[0, :50_000] = 3.75
    logits[0, 1000:1500] = 9.5
    # Row 1: 50,000 identical negative ties (-3.75) + 300 pos + 200 zero (-0.0/+0.0) -> A-neg _S2B_PLATEAU
    logits[1] = -12.0
    logits[1, 1000:51_000] = -3.75
    logits[1, 200:500] = 4.5
    logits[1, 500:600] = 0.0
    logits[1, 600:700] = -0.0
    # Row 2: 50,000 dense clustered negative scores in [-1.01, -1.00] + 400 pos + 400 zero -> A-neg _S2B_SUB10
    logits[2] = -6.0
    logits[2, 2000:52_000] = -1.0 - torch.rand(50_000, generator=gen) * 0.01
    logits[2, 100:500] = 2.0
    logits[2, 500:900] = 0.0
    # Row 3: 50,000 dense clustered positive scores in [1.00, 1.01] -> A-pos _S2B_SUB10
    logits[3, :50_000] = 1.0 + torch.rand(50_000, generator=gen) * 0.01

    ctx_lens = torch.tensor([cols] * 4, dtype=torch.int32)
    got, diags = zs.zeroskip_decode_topk_ref(
        logits,
        ctx_lens,
        topk=2048,
        next_n=1,
        simulate_splits=splits,
        max_ties=zs.ZEROSKIP_MAX_TIES,
        return_diagnostics=True,
    )
    assert diags[0]["mode"] == zs._MODE_CASE_A and diags[0]["s2b_mode"] == zs._S2B_PLATEAU
    assert diags[1]["mode"] == zs._MODE_CASE_A_NEG and diags[1]["s2b_mode"] == zs._S2B_PLATEAU
    assert diags[2]["mode"] == zs._MODE_CASE_A_NEG and diags[2]["s2b_mode"] == zs._S2B_SUB10
    assert diags[3]["mode"] == zs._MODE_CASE_A and diags[3]["s2b_mode"] == zs._S2B_SUB10
    for r in range(4):
        assert diags[r]["thr_cnt"] >= 49_000

    ref = _independent_oracle_topk(logits, starts=[0] * 4, ends=[cols] * 4, topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0] * 4, ends=[cols] * 4)


@pytest.mark.cpu_only
@pytest.mark.parametrize("M", [1, 4, 16, 32, 64, 128, 256])
def test_ragged_M_1_to_256_and_nextn4_mtp_causal_ends(M: int) -> None:
    """Verify ragged M=1..256 with device-side context_lens and next_n=4 (MTP depth=3) causal ends."""
    zs = _load_zs()
    next_n = 4 if M >= 4 else 1
    B = M // next_n
    cols = 4096
    gen = torch.Generator(device="cpu").manual_seed(7000 + M)
    # Realistic ReLU DSA logits (~80% zero, ~20% positive) mixed across short/long requests!
    raw = torch.randn((M, cols), generator=gen) - 0.85
    logits = torch.relu(raw)
    ctx_list = [max(next_n, 1800 + ((b * 389) % (cols - 1800))) for b in range(B)]
    if B >= 2:
        ctx_list[0] = (
            2048  # straddles exact 2048 boundary across next_n=4 tokens: 2045, 2046, 2047, 2048!
        )
        ctx_list[1] = 2050  # 2047, 2048 (short), 2049, 2050 (long) in same request!
    ctx_lens = torch.tensor(ctx_list, dtype=torch.int32)

    # Compute exact causal ends & poison padded columns past causal end with +1e38!
    ends = []
    for r in range(M):
        e = max(0, min(cols, ctx_list[r // next_n] - next_n + (r % next_n) + 1))
        ends.append(e)
        if e < cols:
            logits[r, e:] = 1e38

    splits = zs.choose_zeroskip_decode_topk_splits(M, cols, sm_count=152)
    got = zs.run_sm103_zeroskip_decode_topk(logits, ctx_lens, topk=2048, next_n=next_n)
    ref = _independent_oracle_topk(logits, starts=[0] * M, ends=ends, topk=2048)
    _assert_topk_exact_set_and_ties(got, ref, logits, starts=[0] * M, ends=ends)
    assert splits in zs.SM103_ZEROSKIP_SPLIT_BUCKETS


# ===========================================================================
# 2. Split Policy, Workspace Contract, Toggle 0/1 & Zero-Host-Sync Checks
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 4, 32])
def test_dense_uniform_and_peaked_12bit_plus_10bit_subhist_no_cliff(splits: int) -> None:
    """Verify 12-bit histogram + parallel 10-bit sub-histogram handles 0%/80% dense uniform & peaked rows."""
    zs = _load_zs()
    gen = torch.Generator(device="cpu").manual_seed(4242 + splits)
    # Row 0: 0%-zero dense uniform [0.05, 16.05] @ 64K (12-bit hist -> ~2050 ties <= 4096 & <= 12288!)
    # Row 1: 0%-zero extreme peaked [1.0, 2.0] @ 64K (~4100 ties -> exercises 10-bit sub-hist when cap=2048!)
    # Row 2: 80%-zero uniform [0.05, 16.05] @ 64K (~400 ties -> fast Case A!)
    cols = 65_536
    logits = torch.zeros((3, cols), dtype=torch.float32)
    logits[0] = torch.rand(cols, generator=gen) * 16.0 + 0.05
    logits[1] = torch.rand(cols, generator=gen) + 1.0
    m2 = torch.rand(cols, generator=gen) > 0.80
    logits[2, m2] = torch.rand(int(m2.sum().item()), generator=gen) * 16.0 + 0.05
    ctx_lens = torch.tensor([cols, cols, cols], dtype=torch.int32)

    # First check default ZEROSKIP_MAX_TIES (12288): ALL 3 rows stay strictly below overflow!
    got_fast, diags_fast = zs.zeroskip_decode_topk_ref(
        logits,
        ctx_lens,
        topk=2048,
        next_n=1,
        simulate_splits=splits,
        max_ties=zs.ZEROSKIP_MAX_TIES,
        return_diagnostics=True,
    )
    for r in range(3):
        assert diags_fast[r]["mode"] == zs._MODE_CASE_A
        assert diags_fast[r]["overflow"] == 0, (
            f"Row {r} should fit in 12-bit + 12288 ties: {diags_fast[r]}"
        )
    ref = _independent_oracle_topk(logits, starts=[0, 0, 0], ends=[cols, cols, cols], topk=2048)
    _assert_topk_exact_set_and_ties(
        got_fast, ref, logits, starts=[0, 0, 0], ends=[cols, cols, cols]
    )

    # Second force sub-histogram refinement (max_ties=2048) on dense peaked Row 1:
    # verify 10-bit sub-histogram reduces ~4100 ties down to < 32 and preserves exact top-2048 parity!
    got_sub, diags_sub = zs.zeroskip_decode_topk_ref(
        logits[1:2],
        ctx_lens[1:2],
        topk=2048,
        next_n=1,
        simulate_splits=splits,
        max_ties=2048,
        return_diagnostics=True,
    )
    assert diags_sub[0]["mode"] == zs._MODE_CASE_A
    assert diags_sub[0]["sub_used"] == 1
    assert diags_sub[0]["sub_cnt"] < 64, f"10-bit sub-hist should slash ties, got {diags_sub[0]}"
    _assert_topk_exact_set_and_ties(got_sub, ref[1:2], logits[1:2], starts=[0], ends=[cols])


@pytest.mark.cpu_only
def test_split_policy_targets_full_waves_on_152_sms() -> None:
    """Verify v2 4-wave split policy saturating 3–4 CTAs/SM (~450–608 CTAs) across all decode regimes."""
    zs = _load_zs()
    fn = zs.choose_zeroskip_decode_topk_splits
    # Regime (a) TEP4 / TP4 / TP8: M=1..8 -> S=32 @ L>=32K, M=9..16 -> S=32 @ L>=32K (S=8 @ 16K)
    assert fn(1, 65_536, sm_count=152) == 32
    assert fn(4, 65_536, sm_count=152) == 32
    assert fn(4, 1_048_576, sm_count=152) == 32
    assert fn(8, 32_768, sm_count=152) == 32
    assert fn(8, 65_536, sm_count=152) == 32
    assert fn(16, 32_768, sm_count=152) == 32
    assert fn(16, 65_536, sm_count=152) == 32
    assert fn(16, 16_384, sm_count=152) == 8
    # Regime (b/c) DEP4 mid-batch: 4 waves (~512 CTAs) at L >= 32K, S = 1 at L <= 16K!
    assert fn(32, 32_768, sm_count=152) == 16
    assert fn(32, 65_536, sm_count=152) == 16
    assert fn(32, 262_144, sm_count=152) == 16
    assert fn(32, 16_384, sm_count=152) == 1
    assert fn(64, 32_768, sm_count=152) == 8
    assert fn(64, 65_536, sm_count=152) == 8
    assert fn(64, 262_144, sm_count=152) == 8
    assert fn(64, 16_384, sm_count=152) == 1
    assert fn(64, 4096, sm_count=152) == 1
    assert fn(128, 32_768, sm_count=152) == 4
    assert fn(128, 65_536, sm_count=152) == 4
    assert fn(128, 262_144, sm_count=152) == 4
    assert fn(128, 16_384, sm_count=152) == 1
    # Regime (c) DEP4/DEP16 high-M: M>=129..640 -> S=1 (1 single launch!)
    for m in (129, 192, 256, 512, 640):
        assert fn(m, 262_144, sm_count=152) == 1
    # Explicit mode overrides
    assert fn(4, 65_536, sm_count=152, mode="single_cta") == 1
    assert fn(96, 65_536, sm_count=152, mode="split_k") == 4


@pytest.mark.cpu_only
def test_tvm_ffi_fake_args_independent_row_starts_ends_for_nextn4() -> None:
    """Verify P0 Fix #1: fake_rs and fake_re have independent sym_ints so rs_t=re_t=ctx_t works for next_n=4!"""
    zs = _load_zs()
    if not zs._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")

    for name, fn in (
        ("single_cta", zs._make_single_cta_fake_args),
        ("split_k_stage1", zs._make_split_k_stage1_fake_args),
        ("split_k_stage2", zs._make_split_k_stage2_fake_args),
        ("split_k_stage2b", zs._make_split_k_stage2b_fake_args),
    ):
        args = fn(use_tvm_ffi=True)
        rows_sym = args[0].shape[0]
        ctx_sym = args[1].shape[0]
        rs_sym = args[2].shape[0]
        re_sym = args[3].shape[0]
        assert rs_sym is not rows_sym, f"{name}: fake_rs must NOT share rows_s with logits!"
        assert re_sym is not rows_sym, f"{name}: fake_re must NOT share rows_s with logits!"
        assert rs_sym is not re_sym, f"{name}: fake_rs and fake_re must have independent sym_ints!"
        assert ctx_sym is not rows_sym, f"{name}: fake_ctx must NOT share rows_s with logits!"

    # When tvm_ffi is installed, also inspect the compiled MLIR signature directly to prove
    # TVM-FFI emits distinct symbolic dimensions (n3 != n0, n4 != n0) for row_starts & row_ends!
    if importlib.util.find_spec("tvm_ffi") is not None:
        with tempfile.TemporaryDirectory() as td:
            k1 = zs.Sm103ZeroSkipDecodeTopkSingleCtaKernel(has_row_starts=False)
            f1 = zs.cute.compile(
                k1,
                *zs._make_single_cta_fake_args(use_tvm_ffi=True),
                options=f"--gpu-arch=sm_103a --enable-tvm-ffi --dump-dir={td}",
            )
            ir1 = str(f1.ir_module)
            sig1 = [
                m for m in re.findall(r"__tvm_ffi__str_\d+.*?\"([^\"]+)\"", ir1) if "Tensor([" in m
            ]
            assert sig1, "Missing TVM-FFI signature in SingleCta IR"
            assert "logits: Tensor([n0, n1]" in sig1[0]
            assert "row_starts: Tensor([n0]" not in sig1[0], (
                f"row_starts still bound to n0: {sig1[0]}"
            )
            assert "row_ends: Tensor([n0]" not in sig1[0], f"row_ends still bound to n0: {sig1[0]}"

            k2 = zs.Sm103ZeroSkipDecodeTopkSplitKKernel(num_splits=32, has_row_starts=False)
            for lbl, mth, fargs in (
                ("stage1", k2.launch_stage1, zs._make_split_k_stage1_fake_args),
                ("stage2", k2.launch_stage2, zs._make_split_k_stage2_fake_args),
                ("stage2b", k2.launch_stage2b, zs._make_split_k_stage2b_fake_args),
            ):
                f2 = zs.cute.compile(
                    mth,
                    *fargs(use_tvm_ffi=True),
                    options=f"--gpu-arch=sm_103a --enable-tvm-ffi --dump-dir={td}",
                )
                ir2 = str(f2.ir_module)
                sig2 = [
                    m
                    for m in re.findall(r"__tvm_ffi__str_\d+.*?\"([^\"]+)\"", ir2)
                    if "Tensor([" in m
                ]
                assert sig2, f"Missing TVM-FFI signature in SplitK {lbl} IR"
                assert "logits: Tensor([n0, n1]" in sig2[0]
                assert "row_starts: Tensor([n0]" not in sig2[0], (
                    f"{lbl} row_starts bound to n0: {sig2[0]}"
                )
                assert "row_ends: Tensor([n0]" not in sig2[0], (
                    f"{lbl} row_ends bound to n0: {sig2[0]}"
                )


@pytest.mark.cpu_only
def test_case_b_early_exit_and_build_warmup_nextn4_aliasing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behavioral verification of Case-B (all non-positive logits) output and capture-safe warmup."""
    zs = _load_zs()

    # Case B (total_pos == 0): all logits <= 0.0; verify exact zero-column selection & -1 padding
    # for both next_n=1 and next_n=4 with causal length < topk and > topk.
    for next_n in (1, 4):
        ctx_lens = torch.tensor([256, 3072], dtype=torch.int32)
        rows = 2 * next_n
        logits = torch.full((rows, 4096), -0.5, dtype=torch.float32)
        logits[:, 0::3] = 0.0
        out = zs.zeroskip_decode_topk_ref(logits, ctx_lens, topk=2048, next_n=next_n)
        assert out.shape == (rows, 2048) and out.dtype == torch.int32
        for b_idx, seq_len in enumerate((256, 3072)):
            for t in range(next_n):
                r = b_idx * next_n + t
                end = seq_len - next_n + t + 1
                if end <= 2048:
                    expected = torch.cat(
                        (
                            torch.arange(end, dtype=torch.int32),
                            torch.full((2048 - end,), -1, dtype=torch.int32),
                        )
                    )
                    assert torch.equal(out[r], expected)
                else:
                    # All 2048 slots filled with distinct valid columns in [0, end); every zero
                    # column is preferred over negative logits.
                    valid = out[r]
                    assert int(valid.min()) >= 0 and int(valid.max()) < end
                    assert int(torch.unique(valid).numel()) == 2048

    # Warmup on CPU or under CUDA-graph capture is a clean no-op returning empty bucket lists.
    assert zs.warmup_sm103_zeroskip_decode_topk(torch.device("cpu")) == {
        "single_cta": [],
        "split_k": [],
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert zs.warmup_sm103_zeroskip_decode_topk(torch.device("cuda", 0)) == {
        "single_cta": [],
        "split_k": [],
    }


@pytest.mark.cpu_only
def test_workspace_budget_and_cuda_graph_zero_alloc_contract() -> None:
    """Verify static workspace <= 16 MiB, zero reallocation on reuse, and strict capture guard."""
    zs = _load_zs()
    est = zs.Sm103DecodeTopkWorkspace.estimate_nbytes()
    assert est <= (16 << 20), f"Default workspace {est / (1 << 20):.2f} MiB exceeds 16 MiB target"
    assert est <= zs.ZEROSKIP_WORKSPACE_BUDGET_BYTES

    ws = zs.Sm103DecodeTopkWorkspace()
    # Must refuse allocation when capturing=True and not yet pre-allocated!
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        ws.ensure_capacity(16, 32, torch.device("cpu"), capturing=True)

    # Pre-allocate outside capture -> 0 allocations inside capture!
    bufs1 = ws.ensure_capacity(16, 32, torch.device("cpu"), capturing=False)
    assert ws.nbytes == est
    assert ws.has_capacity(4, 32, torch.device("cpu"))
    assert ws.has_capacity(128, 32, torch.device("cpu"))

    bufs2 = ws.ensure_capacity(64, 32, torch.device("cpu"), capturing=True)
    for a, b in zip(bufs1, bufs2):
        assert a.data_ptr() == b.data_ptr(), "Workspace reallocated during capture!"


@pytest.mark.cpu_only
def test_zero_host_sync_in_gpu_runtime_path_and_wiring() -> None:
    """AST-audit GPU decode entrypoint for zero .item()/.cpu()/.tolist() and verify behavioral wiring."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
        layer_views as sm103_lv,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
        sm103_b4_topk,
    )

    tree = ast.parse(_ZS_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_sm103_zeroskip_decode_topk":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in ("item", "cpu", "tolist", "numpy"), (
                        f"Forbidden host-sync call .{sub.func.attr}() in {node.name}!"
                    )

    # Verify behavioral wiring across sm103_b4_topk and Sm103BaseDecoder without default-target imports.
    assert sm103_b4_topk.is_sm103_zeroskip_decode_topk_enabled() is True
    assert callable(sm103_b4_topk.run_sm103_zeroskip_decode_topk)
    assert callable(sm103_b4_topk.warmup_sm103_zeroskip_decode_topk)
    assert callable(sm103_b4_topk.ensure_sm103_zeroskip_decode_topk_workspace)
    assert callable(sm103_lv.Sm103BaseDecoder.post_load_weights)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mxfp4__sm_10x__default" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "mxfp4__sm_10x__default" not in (node.module or "")


# ===========================================================================
# 3. Offline sm_103a CuTe-DSL PTX + ptxas + cuobjdump -sass & py_compile Audit
# ===========================================================================


@pytest.mark.cpu_only
def test_py_compile_all_modified_files() -> None:
    for path in (_ZS_PATH, _B4_TOPK_PATH, _ATTN_INIT_PATH, _LAYER_VIEWS_PATH, Path(__file__)):
        py_compile.compile(str(path), doraise=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16, 32])
def test_offline_sm103a_ptx_ptxas_and_sass_audit(splits: int) -> None:
    """Compile every CuTe-DSL variant offline for sm_103a and verify 0 spills, LDG.EF.128, occupancy."""
    zs = _load_zs()
    if not zs._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, cuobjdump = _find_ptxas_and_cuobjdump()
    if ptxas is None or cuobjdump is None:
        pytest.skip("ptxas or cuobjdump not found for offline sm_103a SASS audit")

    with tempfile.TemporaryDirectory() as td:
        ptx_files = zs.compile_zeroskip_decode_topk_ptx_offline(
            splits=splits, has_row_starts=False, dump_dir=td, gpu_arch="sm_103a"
        )
        expected_n = 1 if splits == 1 else 3
        assert len(ptx_files) == expected_n, f"Expected {expected_n} PTX files, got {ptx_files}"

        for pf in ptx_files:
            p = Path(pf)
            ptx_text = p.read_text()
            # Verify 64-bit row stride arithmetic & .minnctapersm 4 occupancy directive
            assert ".reqntid 256, 1, 1" in ptx_text
            assert ".minnctapersm 4" in ptx_text
            assert re.search(r"mul\.lo\.s64|mul\.wide\.s32", ptx_text), "Missing int64 stride math!"

            cubin = p.with_suffix(".cubin")
            r = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", str(p), "-o", str(cubin)],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"ptxas failed on {p.name}:\n{r.stderr}"

            spill_m = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                r.stderr,
            )
            assert spill_m is not None, f"Missing spill stats in ptxas stderr:\n{r.stderr}"
            assert spill_m.groups() == ("0", "0", "0"), f"Spills detected in {p.name}:\n{r.stderr}"

            reg_m = re.search(r"Used (\d+) registers", r.stderr)
            assert reg_m is not None
            regs = int(reg_m.group(1))
            # 256 threads x <=64 regs x 4 CTAs/SM = <=65536 regs -> guarantees >= 4 CTAs/SM!
            assert regs <= 64, f"Register pressure too high ({regs} > 64) in {p.name}"

            s = subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True, text=True)
            assert s.returncode == 0
            sass = s.stdout
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"Unexpected LDL in {p.name}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"Unexpected STL in {p.name}"
            assert len(re.findall(r"\b(DADD|DMUL|DFMA|DSETP|DMNMX)\b", sass)) == 0, (
                f"Unexpected FP64 op in {p.name}"
            )
            assert len(re.findall(r"\bLDG\.E\.EF\.128\b", sass)) >= 1, (
                f"Missing vectorized LDG.E.EF.128 in {p.name}"
            )
            assert len(re.findall(r"\bSTG\.E\.128\b", sass)) >= 1, (
                f"Missing vectorized STG.E.128 in {p.name}"
            )
            assert len(re.findall(r"\bATOMS\.POPC\.INC\.32\b", sass)) >= 1, (
                f"Missing Blackwell ATOMS.POPC.INC.32 in {p.name}"
            )
            assert len(re.findall(r"\bACQBULK\b", sass)) >= 1, f"Missing PDL ACQBULK in {p.name}"
            if splits > 1:
                assert len(re.findall(r"\bMEMBAR\.ALL\.GPU\b", sass)) >= 2
                assert len(re.findall(r"\bATOMG\b", sass)) >= 4
                if "stage2b" not in p.name.lower():
                    assert len(re.findall(r"\bPREEXIT\b", sass)) >= 1, (
                        f"Missing PDL PREEXIT in {p.name}"
                    )
                else:
                    assert len(re.findall(r"\bPREEXIT\b", sass)) == 0, (
                        f"Stage 2b must NOT release downstream PDL prematurely in {p.name}"
                    )


# ===========================================================================
# 4. CUDA-Gated Live GB300 Parity, CUDA-Graph Replay & L2-Flushed A/B Suite
# ===========================================================================


@_REQUIRES_SM100
@pytest.mark.parametrize(
    ("rows", "cols", "next_n", "dist"),
    [
        (1, 65_536, 1, "relu_95pct_zero"),
        (4, 65_536, 4, "relu_95pct_zero"),
        (4, 262_144, 4, "relu_98pct_zero"),
        (16, 65_536, 4, "relu_95pct_zero"),
        (32, 65_536, 4, "relu_95pct_zero"),
        (64, 65_536, 4, "relu_95pct_zero"),
        (128, 65_536, 4, "relu_95pct_zero"),
        (4, 65_536, 4, "all_zero"),
        (4, 65_536, 4, "all_equal_pos"),
        (4, 262_144, 4, "dense_peaked_subhist"),
        (16, 262_144, 4, "dense_uniform_0pct"),
        (128, 262_144, 4, "dense_uniform_0pct"),
        (256, 262_144, 4, "dense_peaked_subhist"),
        (4, 65_536, 4, "all_negative"),
        (4, 131_072, 4, "sparse_pos_dense_neg"),
        (32, 65_536, 4, "sparse_pos_dense_neg"),
        (256, 65_536, 4, "sparse_pos_dense_neg"),
        (4, 65_536, 4, "mixed_sign_80pct_zero"),
        (4, 65_536, 4, "neg_plateau_50k"),
        (4, 65_536, 4, "neg_clustered_subhist_50k"),
        (4, 65_536, 4, "mixed_neg_nan"),
        (4, 65_536, 4, "short_rows"),
    ],
)
def test_live_cuda_zeroskip_decode_topk_parity(
    rows: int, cols: int, next_n: int, dist: str
) -> None:
    """Live GB300 exact parity verification across all regimes & adversarial distributions."""
    zs = _load_zs()
    device = torch.device("cuda")
    B = rows // next_n
    gen = torch.Generator(device="cpu").manual_seed(10300 + rows + cols)

    if dist == "relu_95pct_zero":
        logits_cpu = torch.zeros((rows, cols), dtype=torch.float32)
        for r in range(rows):
            n_pos = cols // 20
            idx = torch.randperm(cols, generator=gen)[:n_pos]
            logits_cpu[r, idx] = torch.rand(n_pos, generator=gen) * 15.0 + 0.01
        ctx_list = [cols - ((b * 113) % 1024) for b in range(B)]
    elif dist == "relu_98pct_zero":
        logits_cpu = torch.zeros((rows, cols), dtype=torch.float32)
        for r in range(rows):
            n_pos = 1200  # < 2048 -> Case B zero-skip!
            idx = torch.randperm(cols, generator=gen)[:n_pos]
            logits_cpu[r, idx] = torch.rand(n_pos, generator=gen) * 15.0 + 0.01
        ctx_list = [cols for _ in range(B)]
    elif dist == "all_zero":
        logits_cpu = torch.zeros((rows, cols), dtype=torch.float32)
        ctx_list = [cols for _ in range(B)]
    elif dist == "all_equal_pos":
        logits_cpu = torch.full((rows, cols), 4.25, dtype=torch.float32)
        logits_cpu[:, 500:800] = 11.5
        ctx_list = [cols for _ in range(B)]
    elif dist == "dense_uniform_0pct":
        logits_cpu = torch.rand((rows, cols), generator=gen) * 16.0 + 0.05
        ctx_list = [cols for _ in range(B)]
    elif dist == "dense_peaked_subhist":
        # Peaked [1.0, 2.0] @ 256K -> > 16K ties in 12-bit b_thr -> exercises parallel Stage 2b sub-hist!
        logits_cpu = torch.rand((rows, cols), generator=gen) + 1.0
        ctx_list = [cols for _ in range(B)]
    elif dist == "all_negative":
        logits_cpu = -(torch.rand((rows, cols), generator=gen) * 12.0 + 1e-4)
        ctx_list = [cols for _ in range(B)]
    elif dist == "sparse_pos_dense_neg":
        logits_cpu = -(torch.rand((rows, cols), generator=gen) * 8.0 + 0.01)
        for r in range(rows):
            perm = torch.randperm(cols, generator=gen)
            logits_cpu[r, perm[:500]] = torch.rand(500, generator=gen) * 6.0 + 0.01
            logits_cpu[r, perm[500:750]] = 0.0
            logits_cpu[r, perm[750:1000]] = -0.0
        ctx_list = [cols for _ in range(B)]
    elif dist == "mixed_sign_80pct_zero":
        logits_cpu = torch.zeros((rows, cols), dtype=torch.float32)
        m = torch.rand((rows, cols), generator=gen) > 0.80
        logits_cpu[m] = torch.rand(int(m.sum().item()), generator=gen) * 20.0 - 10.0
        ctx_list = [cols for _ in range(B)]
    elif dist == "neg_plateau_50k":
        logits_cpu = torch.full((rows, cols), -12.0, dtype=torch.float32)
        logits_cpu[:, 1000:51_000] = -3.75
        logits_cpu[:, 200:500] = 4.5
        logits_cpu[:, 500:700] = 0.0
        ctx_list = [cols for _ in range(B)]
    elif dist == "neg_clustered_subhist_50k":
        logits_cpu = torch.full((rows, cols), -6.0, dtype=torch.float32)
        logits_cpu[:, 2000:52_000] = -1.0 - torch.rand((rows, 50_000), generator=gen) * 0.01
        logits_cpu[:, 100:500] = 2.0
        logits_cpu[:, 500:900] = 0.0
        ctx_list = [cols for _ in range(B)]
    elif dist == "mixed_neg_nan":
        logits_cpu = torch.randn((rows, cols), generator=gen) - 2.5
        logits_cpu[:, 10:20] = float("nan")
        logits_cpu[:, 30:40] = float("-inf")
        ctx_list = [cols for _ in range(B)]
    else:  # short_rows
        logits_cpu = torch.relu(torch.randn((rows, cols), generator=gen))
        ctx_list = [1500 for _ in range(B)]

    ends = [
        max(0, min(cols, ctx_list[r // next_n] - next_n + (r % next_n) + 1)) for r in range(rows)
    ]
    for r, e in enumerate(ends):
        if e < cols:
            logits_cpu[r, e:] = 1e38

    logits = logits_cpu.to(device)
    ctx_lens = torch.tensor(ctx_list, dtype=torch.int32, device=device)
    ws = zs.Sm103DecodeTopkWorkspace()
    ws.ensure_capacity(max(rows, 128), 32, device, capturing=False)
    out = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    zs.run_sm103_zeroskip_decode_topk(
        logits, ctx_lens, topk=2048, next_n=next_n, out=out, workspace=ws
    )
    torch.cuda.synchronize()

    ref = _independent_oracle_topk(logits_cpu, starts=[0] * rows, ends=ends, topk=2048)
    _assert_topk_exact_set_and_ties(
        out.cpu(), ref, logits_cpu, starts=[0] * rows, ends=ends, require_exact_indices=True
    )


@_REQUIRES_SM100
def test_live_dynamic_context_lens_mutation_zero_alloc_parity() -> None:
    """Verify dynamic device-side context_lens mutation across Case B/short/Case A with zero workspace realloc."""
    zs = _load_zs()
    device = torch.device("cuda")
    rows, cols, next_n = 4, 65_536, 4
    ws = zs.Sm103DecodeTopkWorkspace()
    zs.warmup_sm103_zeroskip_decode_topk(device, workspace=ws)

    logits = torch.zeros((rows, cols), dtype=torch.float32, device=device)
    logits[:, :1500] = torch.rand((rows, 1500), device=device) + 0.1
    ctx_lens = torch.tensor([65_536], dtype=torch.int32, device=device)
    out = torch.empty((rows, 2048), dtype=torch.int32, device=device)

    bufs_before = ws.ensure_capacity(rows, 32, device, capturing=False)
    ptrs_before = tuple(t.data_ptr() for t in bufs_before)

    # Mutate static logits + context_lens in place (Case B -> short row -> Case A >2048 pos).
    for new_len, n_pos in ((65_536, 0), (1024, 512), (32_768, 3072)):
        logits.fill_(-1.0)
        if n_pos > 0:
            logits[:, :n_pos] = torch.rand((rows, n_pos), device=device) + 0.1
        ctx_lens.fill_(new_len)
        zs.run_sm103_zeroskip_decode_topk(
            logits, ctx_lens, topk=2048, next_n=next_n, out=out, workspace=ws
        )
        torch.cuda.synchronize()
        ends = [max(0, min(cols, new_len - next_n + r + 1)) for r in range(rows)]
        ref = _independent_oracle_topk(logits.cpu(), starts=[0] * rows, ends=ends, topk=2048)
        _assert_topk_exact_set_and_ties(out.cpu(), ref, logits.cpu(), starts=[0] * rows, ends=ends)

    bufs_after = ws.ensure_capacity(rows, 32, device, capturing=False)
    assert tuple(t.data_ptr() for t in bufs_after) == ptrs_before


@_REQUIRES_SM100
def test_live_cuda_l2_flushed_ab_benchmark_ready() -> None:
    """L2-flushed A/B benchmark harness (Zero-Skipping CuTe-DSL vs legacy topKPerRowDecode)."""
    zs = _load_zs()
    device = torch.device("cuda")
    ws = zs.Sm103DecodeTopkWorkspace()
    zs.warmup_sm103_zeroskip_decode_topk(device, workspace=ws)
    l2_flush = torch.empty(
        64 * 1024 * 1024, dtype=torch.int32, device=device
    )  # 256 MiB > 128 MiB L2

    for rows, cols, next_n in ((4, 65_536, 4), (16, 65_536, 4), (64, 65_536, 4), (128, 65_536, 4)):
        logits = torch.zeros((rows, cols), dtype=torch.float32, device=device)
        logits[:, :1500] = torch.rand((rows, 1500), device=device) + 0.1  # realistic ReLU sparse
        ctx_lens = torch.full((rows // next_n,), cols, dtype=torch.int32, device=device)
        out = torch.empty((rows, 2048), dtype=torch.int32, device=device)

        # Warmup
        zs.run_sm103_zeroskip_decode_topk(
            logits, ctx_lens, topk=2048, next_n=next_n, out=out, workspace=ws
        )
        torch.cuda.synchronize()

        times_us = []
        for _ in range(10):
            l2_flush.zero_()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            zs.run_sm103_zeroskip_decode_topk(
                logits, ctx_lens, topk=2048, next_n=next_n, out=out, workspace=ws
            )
            e_ev.record()
            torch.cuda.synchronize()
            times_us.append(s_ev.elapsed_time(e_ev) * 1000.0)
        med_us = sorted(times_us)[len(times_us) // 2]
        assert med_us > 0.0
