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
"""Unit tests for SM103: SM103 DEP ADP vocab-parallel FP32 LM head.

Covers:
1. Exact crossover dispatch gating (``sm103_default``, draft greedy ``M_d <= 192``,
   target verify greedy ``padded <= 256``, target verify full FP32 ``padded <= 128`` on DEP4 and
   ``padded <= 96`` on DEP8, local replicated fallback above the ridge / non-MNNVL / CPU / penalties
   / guided decoder / unsupported geometry).
2. Exact ``torch.argmax`` tie-breaking semantics (NaN wins over finite/inf, multiple NaNs pick
   lowest global index, equal values pick lowest global index, -0.0 == +0.0 tie-break, -inf/inf).
3. Zero-copy ``shard_weight`` view preservation (replicated ``lm_head.weight`` untouched in HBM) and
   exact parity vs full replicated FP32 ``torch.mm`` across uniform, uneven, and zero-row ranks.
4. Modeling wiring in ``Mistral5FlashMxfp4Sm103DepForCausalLM`` / ``Sm103DepMTPEagleWorker``
   (draft head fast path, verify argmax precomputed sentinel, verify FP32 shard, ridge fallback).
5. Static hygiene: AST Triton 3.9+ zero non-constexpr module-global references across all
   ``@triton.jit`` kernels in ``mxfp4__sm_103__dep/``, zero ``@cute.struct`` at module/class scope
   under ``from __future__ import annotations`` (cutlass 4.8.0 rule), ``py_compile``, and zero
   cross-family imports (``kimi_k31``, ``mistral_large4``, ``mxfp4__sm_10x__default``, etc.).
6. CUDA-marked tests validating ``_local_fp32_argmax_pack_kernel`` Triton execution and FP32
   ``torch.mm(..., out_dtype=torch.float32)`` shard parity on GPU when CUDA + Triton are present.
"""

from __future__ import annotations

import ast
import py_compile
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
    adp_rows_exchange as adp_kernels,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
    adp_vocab_head as adp_ops,
)

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm/_torch/modeling_v2/models/mistral_5_flash"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"


def _f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]


def _make_fake_mapping(
    *,
    world: int = 4,
    rank: int = 0,
    enable_attention_dp: bool = True,
    enable_lm_head_tp_in_adp: bool = False,
    cp_size: int = 1,
    has_pp: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        world_size=world,
        rank=rank,
        enable_attention_dp=enable_attention_dp,
        enable_lm_head_tp_in_adp=enable_lm_head_tp_in_adp,
        cp_size=cp_size,
        has_pp=lambda: has_pp,
    )


# ---------------------------------------------------------------------------
# 1. Crossover Dispatch Policy Tests (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "padded", "expected"),
    [
        (2, 1, adp_ops.MODE_SHARD_ARGMAX),
        (4, 16, adp_ops.MODE_SHARD_ARGMAX),
        (4, 128, adp_ops.MODE_SHARD_ARGMAX),
        (4, 192, adp_ops.MODE_SHARD_ARGMAX),
        (4, 193, adp_ops.MODE_LOCAL),
        (8, 128, adp_ops.MODE_SHARD_ARGMAX),
        (8, 192, adp_ops.MODE_SHARD_ARGMAX),
        (8, 256, adp_ops.MODE_LOCAL),
        (16, 192, adp_ops.MODE_SHARD_ARGMAX),
    ],
)
def test_crossover_policy_draft_greedy_boundaries(
    world: int,
    padded: int,
    expected: str,
) -> None:
    """3x MTP greedy draft (M_d <= 192): ALWAYS shard + argmax; falls back above 192."""
    mode = adp_ops.select_adp_head_mode(
        stage="draft",
        world=world,
        padded=padded,
        hidden=adp_ops.ML5_HIDDEN_SIZE,
        vocab=adp_ops.ML5_VOCAB_SIZE,
        is_greedy=True,
        group_greedy_safe=True,
        enabled=True,
        has_workspace=True,
    )
    assert mode == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "padded", "expected"),
    [
        (4, 64, adp_ops.MODE_SHARD_ARGMAX),
        (4, 128, adp_ops.MODE_SHARD_ARGMAX),
        (4, 256, adp_ops.MODE_SHARD_ARGMAX),
        (4, 257, adp_ops.MODE_LOCAL),
        (8, 128, adp_ops.MODE_SHARD_ARGMAX),
        (8, 256, adp_ops.MODE_SHARD_ARGMAX),
        (8, 512, adp_ops.MODE_LOCAL),
    ],
)
def test_crossover_policy_verify_greedy_boundaries(
    world: int,
    padded: int,
    expected: str,
) -> None:
    """Target verify greedy (padded <= 256): shard + argmax when group-safe."""
    mode = adp_ops.select_adp_head_mode(
        stage="verify",
        world=world,
        padded=padded,
        hidden=adp_ops.ML5_HIDDEN_SIZE,
        vocab=adp_ops.ML5_VOCAB_SIZE,
        is_greedy=True,
        group_greedy_safe=True,
        enabled=True,
        has_workspace=True,
    )
    assert mode == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "padded", "expected"),
    [
        # DEP4 (and DEP2): FP32 shard return ONLY when padded <= 128.
        (2, 128, adp_ops.MODE_SHARD_FP32),
        (2, 129, adp_ops.MODE_LOCAL),
        (4, 64, adp_ops.MODE_SHARD_FP32),
        (4, 128, adp_ops.MODE_SHARD_FP32),
        (4, 129, adp_ops.MODE_LOCAL),
        (4, 192, adp_ops.MODE_LOCAL),
        (4, 256, adp_ops.MODE_LOCAL),
        (4, 512, adp_ops.MODE_LOCAL),
        # DEP8 (and DEP16): FP32 shard return ONLY when padded <= 96.
        (8, 64, adp_ops.MODE_SHARD_FP32),
        (8, 96, adp_ops.MODE_SHARD_FP32),
        (8, 97, adp_ops.MODE_LOCAL),
        (8, 128, adp_ops.MODE_LOCAL),
        (8, 256, adp_ops.MODE_LOCAL),
        (16, 96, adp_ops.MODE_SHARD_FP32),
        (16, 97, adp_ops.MODE_LOCAL),
    ],
)
def test_crossover_policy_verify_fp32_ridge_boundaries(
    world: int,
    padded: int,
    expected: str,
) -> None:
    """Target verify full FP32: shard ONLY <= 128 (DEP4) or <= 96 (DEP8), else local replicated."""
    mode = adp_ops.select_adp_head_mode(
        stage="verify",
        world=world,
        padded=padded,
        hidden=adp_ops.ML5_HIDDEN_SIZE,
        vocab=adp_ops.ML5_VOCAB_SIZE,
        is_greedy=False,
        group_greedy_safe=False,
        enabled=True,
        has_workspace=True,
    )
    assert mode == expected


@pytest.mark.cpu_only
def test_crossover_policy_safety_guards_and_env_toggle() -> None:
    """Verify ADP LM head defaults ON with no env switch and enforces all fail-closed safety guards."""
    assert adp_ops.dep_adp_head_enabled() is True
    assert not hasattr(adp_ops, "DEP_ADP_HEAD_ENV_VAR")
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft",
            world=4,
            padded=32,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            is_greedy=True,
            group_greedy_safe=True,
            enabled=False,
            has_workspace=True,
        )
        == adp_ops.MODE_LOCAL
    )

    # No workspace / non-MNNVL -> local fallback.
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft",
            world=4,
            padded=32,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            has_workspace=False,
        )
        == adp_ops.MODE_LOCAL
    )

    # Advanced draft sampling -> local fallback.
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft",
            world=4,
            padded=32,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            wants_advanced_draft_sampling=True,
            has_workspace=True,
        )
        == adp_ops.MODE_LOCAL
    )

    # Guided decoder -> local fallback for both draft and verify.
    for stage in ("draft", "verify"):
        assert (
            adp_ops.select_adp_head_mode(
                stage=stage,
                world=4,
                padded=32,
                hidden=adp_ops.ML5_HIDDEN_SIZE,
                vocab=adp_ops.ML5_VOCAB_SIZE,
                is_greedy=True,
                group_greedy_safe=True,
                has_guided_decoder=True,
                has_workspace=True,
            )
            == adp_ops.MODE_LOCAL
        )

    # Unsynchronized greedy verify (group_greedy_safe=False) must NOT pick shard_argmax;
    # at padded=64 (DEP4 <= 128) it drops to shard_fp32, and at padded=192 (> 128) to local.
    assert (
        adp_ops.select_adp_head_mode(
            stage="verify",
            world=4,
            padded=64,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            is_greedy=True,
            group_greedy_safe=False,
            has_workspace=True,
        )
        == adp_ops.MODE_SHARD_FP32
    )
    assert (
        adp_ops.select_adp_head_mode(
            stage="verify",
            world=4,
            padded=192,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            is_greedy=True,
            group_greedy_safe=False,
            has_workspace=True,
        )
        == adp_ops.MODE_LOCAL
    )

    # Penalties disable verify shard_argmax (drops to shard_fp32 <= 128, local > 128).
    assert (
        adp_ops.select_adp_head_mode(
            stage="verify",
            world=4,
            padded=64,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            is_greedy=True,
            group_greedy_safe=True,
            has_penalties=True,
            has_workspace=True,
        )
        == adp_ops.MODE_SHARD_FP32
    )
    assert (
        adp_ops.select_adp_head_mode(
            stage="verify",
            world=4,
            padded=160,
            hidden=adp_ops.ML5_HIDDEN_SIZE,
            vocab=adp_ops.ML5_VOCAB_SIZE,
            is_greedy=True,
            group_greedy_safe=True,
            has_penalties=True,
            has_workspace=True,
        )
        == adp_ops.MODE_LOCAL
    )

    # Unsupported geometry: world=1, hidden*2 not multiple of 16, vocab not divisible by world.
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft", world=1, padded=16, hidden=5632, vocab=262144, has_workspace=True
        )
        == adp_ops.MODE_LOCAL
    )
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft", world=4, padded=16, hidden=36, vocab=262144, has_workspace=True
        )
        == adp_ops.MODE_LOCAL
    )
    assert (
        adp_ops.select_adp_head_mode(
            stage="draft", world=4, padded=16, hidden=5632, vocab=262145, has_workspace=True
        )
        == adp_ops.MODE_LOCAL
    )


# ---------------------------------------------------------------------------
# 2. Exact torch.argmax Tie-Breaking & NaN Semantics (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_local_argmax_pack_and_cross_rank_reduce_exact_tie_breaking() -> None:
    """Verify exact ``torch.argmax`` semantics: NaN wins, else max val, else lowest global idx."""
    world = 4
    shard = 16
    vocab = world * shard

    rows_data = [
        # Row 0: distinct unique maximum on shard 2.
        [float(i) if i != 37 else 100.5 for i in range(vocab)],
        # Row 1: exact tie across all 4 shards -> lowest global index (rank 0, col 3 = 3) wins.
        [5.0 if i in (3, 19, 35, 51) else -1.0 for i in range(vocab)],
        # Row 2: exact tie between shard 1 (col 20) and shard 3 (col 50) -> 20 wins.
        [7.25 if i in (20, 50) else 0.0 for i in range(vocab)],
        # Row 3: single NaN on shard 3 beats +inf on shard 0 -> NaN index (55) wins.
        [float("inf") if i == 2 else (float("nan") if i == 55 else 1.0) for i in range(vocab)],
        # Row 4: multiple NaNs on shard 1 (col 18) and shard 2 (col 33) -> lowest NaN (18) wins.
        [float("nan") if i in (18, 33, 60) else 999.0 for i in range(vocab)],
        # Row 5: all -inf -> index 0 wins.
        [float("-inf") for _ in range(vocab)],
        # Row 6: -0.0 on shard 0 (col 5) vs +0.0 on shard 2 (col 40) -> equal in IEEE-754 -> col 5 wins.
        [-0.0 if i == 5 else (0.0 if i == 40 else -1.0) for i in range(vocab)],
        # Row 7: all +inf ties across shards 1 and 2 -> lowest +inf index (17) wins.
        [float("inf") if i in (17, 41) else 0.0 for i in range(vocab)],
    ]
    full_logits = torch.tensor(rows_data, dtype=torch.float32)
    expected = torch.argmax(full_logits, dim=-1).to(torch.int32)

    packed_per_rank = [
        adp_kernels.local_fp32_argmax_pack(full_logits[:, r * shard : (r + 1) * shard], r * shard)
        for r in range(world)
    ]
    for packed in packed_per_rank:
        assert packed.shape == (len(rows_data), adp_kernels.ARGMAX_PAIR_WORDS)
        assert packed.dtype == torch.int32
        assert torch.all(packed[:, 2:] == 0)

    # Stack as [rows, W, 4] and also test reversed shard arrival order to ensure symmetry.
    stacked_fwd = torch.stack(packed_per_rank, dim=1)
    stacked_rev = torch.stack(list(reversed(packed_per_rank)), dim=1)

    got_fwd = adp_kernels.reduce_packed_argmax_pairs_ref(stacked_fwd)
    got_rev = adp_kernels.reduce_packed_argmax_pairs_ref(stacked_rev)

    assert torch.equal(got_fwd, expected), f"fwd={got_fwd.tolist()} != expected={expected.tolist()}"
    assert torch.equal(got_rev, expected), f"rev={got_rev.tolist()} != expected={expected.tolist()}"


@pytest.mark.cpu_only
def test_reduce_packed_argmax_direct_bit_patterns() -> None:
    """Directly verify packed IEEE-754 FP32 bit patterns including quiet NaN payloads and ties."""
    packed = torch.tensor(
        [
            # Row 0: tie on 3.5 -> index 100 beats 200 regardless of peer order.
            [[_f32_bits(3.5), 200, 0, 0], [_f32_bits(3.5), 100, 0, 0]],
            # Row 1: NaN on rank 1 beats +inf on rank 0.
            [[_f32_bits(float("inf")), 5, 0, 0], [_f32_bits(float("nan")), 50000, 0, 0]],
            # Row 2: NaN on both ranks -> lower global idx 12 beats 99.
            [[_f32_bits(float("nan")), 99, 0, 0], [_f32_bits(float("nan")), 12, 0, 0]],
            # Row 3: high vocab id near 262143 (exact in int32; no float32 index truncation!).
            [[_f32_bits(1.0), 10, 0, 0], [_f32_bits(2.0), 262143, 0, 0]],
        ],
        dtype=torch.int32,
    )
    got = adp_kernels.reduce_packed_argmax_pairs_ref(packed)
    assert got.tolist() == [100, 50000, 12, 262143]


# ---------------------------------------------------------------------------
# 3. Zero-Copy Shard View & Exact Parity vs Full Replicated FP32 LM Head (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "rows_per_rank"),
    [
        (2, [4, 4]),
        (4, [8, 8, 8, 8]),
        (4, [5, 0, 13, 2]),
        (4, [0, 0, 0, 0]),
        (8, [3, 1, 0, 7, 2, 0, 4, 6]),
    ],
)
def test_zero_copy_shard_view_and_multi_rank_parity_cpu(
    world: int,
    rows_per_rank: list[int],
) -> None:
    """Verify zero-copy shard slicing preserves replicated weight and matches full FP32 mm."""
    gen = torch.Generator(device="cpu").manual_seed(103 + world)
    hidden_dim = 64
    vocab = 64 * world  # divisible by world and 16B aligned
    weight = (
        torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.25
    ).contiguous()

    # Check zero-copy storage sharing for every rank's shard view.
    base_ptr = weight.data_ptr()
    shard = vocab // world
    for r in range(world):
        shard_w, col_base = adp_ops.slice_vocab_shard_weight(weight, r, world)
        assert col_base == r * shard
        assert shard_w.shape == (shard, hidden_dim)
        assert shard_w.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        assert shard_w.data_ptr() == base_ptr + r * shard * hidden_dim * weight.element_size()

    per_rank_hidden = [
        torch.randn((n, hidden_dim), generator=gen, dtype=torch.bfloat16) for n in rows_per_rank
    ]

    # Exact reference: replicated local FP32 linear + argmax on each rank independently.
    ref_logits = [adp_ops.local_replicated_fp32_logits(h, weight) for h in per_rank_hidden]
    ref_tokens = [adp_ops.local_replicated_greedy_tokens(h, weight) for h in per_rank_hidden]

    got_logits = adp_ops.simulate_adp_vocab_fp32_logits_cpu(per_rank_hidden, weight)
    got_tokens = adp_ops.simulate_adp_vocab_argmax_cpu(per_rank_hidden, weight)

    for r in range(world):
        assert got_logits[r].shape == ref_logits[r].shape
        assert got_logits[r].dtype == torch.float32
        torch.testing.assert_close(got_logits[r], ref_logits[r], atol=1e-5, rtol=1e-5)
        assert got_tokens[r].shape == ref_tokens[r].shape
        assert got_tokens[r].dtype == torch.int32
        assert torch.equal(got_tokens[r], ref_tokens[r])


@pytest.mark.cpu_only
def test_adp_ops_cpu_fallback_matches_replicated_fp32() -> None:
    """On CPU / without MNNVL workspace, adp_vocab_* cleanly falls back to local replicated FP32."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    weight = torch.randn((128, 32), generator=gen, dtype=torch.bfloat16)
    hidden = torch.randn((6, 32), generator=gen, dtype=torch.bfloat16)
    mapping = _make_fake_mapping(world=4, rank=1)

    ref_logits = adp_ops.local_replicated_fp32_logits(hidden, weight)
    ref_tokens = torch.argmax(ref_logits, dim=-1).to(torch.int32)

    got_logits = adp_ops.adp_vocab_fp32_logits(hidden, weight, mapping, [6, 6, 6, 6])
    got_tokens = adp_ops.adp_vocab_argmax_tokens(hidden, weight, mapping, [6, 6, 6, 6])

    torch.testing.assert_close(got_logits, ref_logits, atol=0.0, rtol=0.0)
    assert torch.equal(got_tokens, ref_tokens)

    # Also check `out=` path on fallback.
    out_tok = torch.empty((6,), dtype=torch.int32)
    ret_tok = adp_ops.adp_vocab_argmax_tokens(hidden, weight, mapping, [6, 6, 6, 6], out=out_tok)
    assert ret_tok is out_tok
    assert torch.equal(out_tok, ref_tokens)


# ---------------------------------------------------------------------------
# 4. Draft Head & Modeling Wiring Tests (CPU, with mock workspace)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_ml5_adp_draft_head_supports_and_sample_contract() -> None:
    """Verify ``Ml5AdpDraftHead`` respects crossover boundaries and delegates to workspace when active."""
    weight = torch.randn((256, 32), dtype=torch.bfloat16)
    lm_head = SimpleNamespace(weight=weight)
    mapping = _make_fake_mapping(world=4, rank=0)

    class _FakeWs:
        def serves_argmax(self, padded: int, hidden: int, vocab: int) -> bool:
            return 0 < padded <= 256 and hidden == 32 and vocab == 256

    head = adp_ops.Ml5AdpDraftHead(lm_head, mapping, workspace=_FakeWs())  # type: ignore[arg-type]

    # CPU weight is not CUDA -> supports() must return False (clean fallback to local FP32).
    head.set_step_rows_per_rank([16, 16, 16, 16])
    assert head.supports(16) is False

    # Mismatched local row count -> False.
    assert head.supports(8) is False

    # sample() on CPU still returns exact local replicated FP32 argmax tokens.
    h = torch.randn((16, 32), dtype=torch.bfloat16)
    out = torch.empty((16,), dtype=torch.int32)
    toks = head.sample(h, out=out)
    assert toks is out
    expected = adp_ops.local_replicated_greedy_tokens(h, weight)
    assert torch.equal(toks, expected)


@pytest.mark.cpu_only
def test_dep_worker_verify_rows_group_identical_contract() -> None:
    """Verify HEAD-B2 strict group-identical ``_verify_rows_per_rank`` contract (pure-gen,
    uniform ``all_rank_draft_lens``, exact ``all_rank_num_tokens``, no unsafe fallback)."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling import (
        Mistral5FlashMxfp4Sm103DepForCausalLM,
        Sm103DepMTPEagleWorker,
    )

    assert Mistral5FlashMxfp4Sm103DepForCausalLM is Mistral5FlashMxfp4Sm103DepForCausalLM
    assert not hasattr(adp_ops, "Ml5AdpPrecomputedTargetLogits")

    mapping = _make_fake_mapping(world=4, rank=2)

    # Pure generation decode verify: uniform draft_len=3, all_rank_num_gens == all_rank_num_seqs,
    # and exact all_rank_num_tokens == [g * 4].
    spec_gen = SimpleNamespace(
        all_rank_num_seqs=[16, 12, 16, 0],
        all_rank_num_gens=[16, 12, 16, 0],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[64, 48, 64, 0],
        runtime_draft_len=3,
        is_ragged_verify=False,
    )
    for r, local_r in enumerate([64, 48, 64, 0]):
        m_r = _make_fake_mapping(world=4, rank=r)
        assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_gen, None, m_r, local_r) == [
            64,
            48,
            64,
            0,
        ]

    # Mixed context + gen verify MUST fail closed to None on ALL ranks (even ranks with 0 ctx).
    spec_mixed = SimpleNamespace(
        all_rank_num_seqs=[4, 2, 5, 0],
        all_rank_num_gens=[3, 2, 5, 0],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[112, 8, 20, 0],
        runtime_draft_len=3,
        is_ragged_verify=False,
    )
    for r, local_r in enumerate([13, 8, 20, 0]):
        m_r = _make_fake_mapping(world=4, rank=r)
        assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_mixed, None, m_r, local_r) is None

    # Mixed draft_len across ranks (e.g. rank 0 drafts 3, rank 1 drafts 0) MUST fail closed on ALL ranks.
    spec_mixed_dlen = SimpleNamespace(
        all_rank_num_seqs=[4, 4, 4, 4],
        all_rank_num_gens=[4, 4, 4, 4],
        all_rank_draft_lens=[3, 0, 3, 3],
        all_rank_num_tokens=[16, 4, 16, 16],
        runtime_draft_len=3,
        is_ragged_verify=False,
    )
    assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_mixed_dlen, None, mapping, 16) is None

    # Missing all_rank_draft_lens or mismatched all_rank_num_tokens fails closed (no unsafe fallback).
    spec_no_dlen = SimpleNamespace(
        all_rank_num_seqs=[16, 16, 16, 16],
        all_rank_num_gens=[16, 16, 16, 16],
        all_rank_num_tokens=[64, 64, 64, 64],
        runtime_draft_len=3,
        is_ragged_verify=False,
    )
    assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_no_dlen, None, mapping, 64) is None

    spec_bad_toks = SimpleNamespace(
        all_rank_num_seqs=[16, 16, 16, 16],
        all_rank_num_gens=[16, 16, 16, 16],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[100, 64, 64, 64],
        runtime_draft_len=3,
        is_ragged_verify=False,
    )
    assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_bad_toks, None, mapping, 64) is None

    # Mismatched local_rows fails closed to None.
    assert Sm103DepMTPEagleWorker._verify_rows_per_rank(spec_gen, None, mapping, 99) is None


@pytest.mark.cpu_only
def test_dep_worker_target_logits_and_draft_head_dispatch_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise ``Sm103DepMTPEagleWorker.target_logits``, ``_sample_tokens_for_batch``,
    HEAD-B1 (real 2D Tensor placeholder, ``make_weak_ref``, idle ADP ``[:0]``, ``skip_drafting``),
    HEAD-B2 (group-identical logprob/greedy sync & reachable ``MODE_SHARD_ARGMAX``), and draft head."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
        modeling as dep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling import (
        Mistral5FlashMxfp4Sm103DepForCausalLM,
        Sm103DepMTPEagleWorker,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
    from tensorrt_llm._torch.utils import make_weak_ref

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device("cuda:0")

        def detach(self) -> "_FakeTensor":
            return self

    class _FakeWorkspace:
        def __init__(self, max_rows: int = 256, max_fp32: int = 128) -> None:
            self.max_rows = max_rows
            self.max_fp32_return_rows = max_fp32
            self.hidden = adp_ops.ML5_HIDDEN_SIZE
            self.vocab = adp_ops.ML5_VOCAB_SIZE

        def serves_argmax(self, padded: int, hidden: int, vocab: int) -> bool:
            return 0 < padded <= self.max_rows and hidden == self.hidden and vocab == self.vocab

        def serves_fp32_return(self, padded: int, hidden: int, vocab: int) -> bool:
            return (
                0 < padded <= self.max_fp32_return_rows
                and hidden == self.hidden
                and vocab == self.vocab
            )

    mapping = _make_fake_mapping(world=4, rank=1)
    lm_head = SimpleNamespace(
        weight=_FakeTensor((adp_ops.ML5_VOCAB_SIZE, adp_ops.ML5_HIDDEN_SIZE), torch.bfloat16)
    )
    ws = _FakeWorkspace(max_rows=256, max_fp32=128)

    worker = Sm103DepMTPEagleWorker.__new__(Sm103DepMTPEagleWorker)
    worker.mapping = mapping
    worker.spec_config = SimpleNamespace(use_rejection_sampling=True)
    worker.guided_decoder = None
    worker.draft_head = None
    worker._adp_head_workspace = ws
    worker._adp_draft_head = None
    worker._adp_head_reserved = True
    worker._pending_target_tokens = None
    worker._pending_target_placeholder = None
    worker._adp_verify_bf16_keys = None
    worker._retired_adp_verify_keys = []
    worker._verifies_target_by_argmax = lambda: True  # type: ignore[method-assign]

    # HEAD-B2 reachability: samples_from_vocab_shards advertises True when DEP ADP workspace is ready
    # so DecoderRunner runs sync_group_all_greedy_sample and populates group_all_greedy_sample.
    assert worker.samples_from_vocab_shards is True
    shell = object.__new__(Mistral5FlashMxfp4Sm103DepForCausalLM)
    shell.__dict__["spec_worker"] = worker
    assert shell.samples_from_vocab_shards is True
    assert Mistral5FlashMxfp4Sm103DepForCausalLM.spec_worker_cls is Sm103DepMTPEagleWorker
    # Also verify multimodal wrapper delegates samples_from_vocab_shards to inner language_model.
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal import (
        Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
    )

    vlm = object.__new__(Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2)
    vlm.__dict__["llm"] = shell
    assert vlm.samples_from_vocab_shards is True

    calls: list[tuple[str, Any]] = []
    sentinel_tokens = torch.arange(256, dtype=torch.int32)
    sentinel_fp32 = torch.zeros((128, 8), dtype=torch.float32)
    sentinel_local = torch.ones((192, 8), dtype=torch.float32)

    monkeypatch.setattr(
        dep_modeling,
        "adp_vocab_argmax_tokens",
        lambda h, w, m, rows, **kw: (
            calls.append(("shard_argmax", rows)),
            sentinel_tokens[: h.shape[0]],
        )[1],
    )
    monkeypatch.setattr(
        dep_modeling,
        "adp_vocab_fp32_logits",
        lambda h, w, m, rows, **kw: (calls.append(("shard_fp32", rows)), sentinel_fp32)[1],
    )

    def _local_processor(h: Any, head: Any, md: Any, ret_ctx: bool) -> Any:
        del head, md, ret_ctx
        calls.append(("local", h.shape[0]))
        return sentinel_local

    # Case A (HEAD-B1 + HEAD-B2): Target verify greedy (padded=256 <= 256, group_all_greedy_sample=True)
    # -> shard_argmax returns a genuine 2D float32 torch.Tensor placeholder of shape (256, 0).
    spec_greedy = SimpleNamespace(
        all_rank_num_seqs=[64, 64, 64, 64],
        all_rank_num_gens=[64, 64, 64, 64],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[256, 256, 256, 256],
        runtime_draft_len=3,
        is_ragged_verify=False,
        enable_penalty=False,
        is_all_greedy_sample=True,
        group_all_greedy_sample=True,
        request_logprob_divisors=None,
        can_hold_logprob_request=False,
        # Even if rank-local has_logprob_request were True on one rank, target_logits MUST ignore it
        # and rely strictly on group-identical flags.
        has_logprob_request=True,
        watermark_ready=False,
    )
    out_a = worker.target_logits(
        _FakeTensor((256, adp_ops.ML5_HIDDEN_SIZE)),
        lm_head,
        _local_processor,
        None,
        spec_greedy,
        None,
    )
    assert isinstance(out_a, torch.Tensor)
    assert out_a.shape == (256, 0)
    assert out_a.dtype == torch.float32
    assert calls[-1] == ("shard_argmax", [256, 256, 256, 256])

    # Verify HEAD-B1 compatibility with CUDAGraphRunner make_weak_ref() and idle ADP [:0] restore.
    fake_outputs = {
        "logits": out_a,
        "new_tokens": torch.zeros((64, 4), dtype=torch.int32),
        "new_tokens_lens": torch.ones((64,), dtype=torch.int32),
    }
    weak_out = make_weak_ref(fake_outputs)
    assert isinstance(weak_out["logits"], torch.Tensor)
    assert weak_out["logits"].shape == (256, 0)
    idle_req = SimpleNamespace(is_attention_dp_phase_idle=True)
    restored = DecoderRunner._restore_attention_dp_semantic_outputs(idle_req, fake_outputs)
    assert isinstance(restored["logits"], torch.Tensor)
    assert restored["logits"].shape == (0, 0)

    # _sample_tokens_for_batch consumes the staged precomputed tokens cleanly (and clears them).
    assert torch.equal(worker._sample_tokens_for_batch(out_a, spec_greedy, 0, 64), sentinel_tokens)
    assert worker._pending_target_tokens is None

    # Verify HEAD-B1 compatibility with skip_drafting (runtime_draft_len == 0).
    spec_skip = SimpleNamespace(
        all_rank_num_seqs=[4, 4, 4, 4],
        all_rank_num_gens=[4, 4, 4, 4],
        all_rank_draft_lens=[0, 0, 0, 0],
        all_rank_num_tokens=[4, 4, 4, 4],
        runtime_draft_len=0,
        is_ragged_verify=False,
        enable_penalty=False,
        is_all_greedy_sample=True,
        group_all_greedy_sample=True,
        request_logprob_divisors=None,
        can_hold_logprob_request=False,
        watermark_ready=False,
    )
    out_skip = worker.target_logits(
        _FakeTensor((4, adp_ops.ML5_HIDDEN_SIZE)),
        lm_head,
        _local_processor,
        None,
        spec_skip,
        None,
    )
    assert isinstance(out_skip, torch.Tensor) and out_skip.shape == (4, 0)
    skip_attn = SimpleNamespace(num_seqs=4, num_contexts=0, kv_cache_manager=None)
    skip_res = worker.skip_drafting(
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((4, adp_ops.ML5_HIDDEN_SIZE), dtype=torch.bfloat16),
        out_skip,
        skip_attn,
        spec_skip,
        None,
    )
    assert isinstance(skip_res["logits"], torch.Tensor)
    assert skip_res["logits"].shape == (4, 0)
    assert torch.equal(skip_res["new_tokens"][:, 0], sentinel_tokens[:4])
    assert isinstance(make_weak_ref(skip_res)["logits"], torch.Tensor)

    # Case B: Target verify full FP32 (DEP4, padded=128 <= 128, non-greedy) -> shard_fp32.
    spec_fp32_below = SimpleNamespace(
        all_rank_num_seqs=[32, 32, 32, 32],
        all_rank_num_gens=[32, 32, 32, 32],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[128, 128, 128, 128],
        runtime_draft_len=3,
        is_ragged_verify=False,
        enable_penalty=False,
        is_all_greedy_sample=False,
        group_all_greedy_sample=False,
        request_logprob_divisors=torch.zeros(32),
        can_hold_logprob_request=True,
        watermark_ready=False,
    )
    out_b = worker.target_logits(
        _FakeTensor((128, adp_ops.ML5_HIDDEN_SIZE)),
        lm_head,
        _local_processor,
        None,
        spec_fp32_below,
        None,
    )
    assert out_b is sentinel_fp32
    assert calls[-1] == ("shard_fp32", [128, 128, 128, 128])

    # Case B2: When request_logprob_divisors is present AND can_hold_logprob_request is True,
    # target verify MUST NOT pick MODE_SHARD_ARGMAX (group-identical fallback to shard_fp32/local).
    spec_logprob_capable = SimpleNamespace(
        all_rank_num_seqs=[32, 32, 32, 32],
        all_rank_num_gens=[32, 32, 32, 32],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[128, 128, 128, 128],
        runtime_draft_len=3,
        is_ragged_verify=False,
        enable_penalty=False,
        is_all_greedy_sample=True,
        group_all_greedy_sample=True,
        request_logprob_divisors=torch.zeros(32),
        can_hold_logprob_request=True,
        watermark_ready=False,
    )
    out_lp = worker.target_logits(
        _FakeTensor((128, adp_ops.ML5_HIDDEN_SIZE)),
        lm_head,
        _local_processor,
        None,
        spec_logprob_capable,
        None,
    )
    assert out_lp is sentinel_fp32
    assert calls[-1] == ("shard_fp32", [128, 128, 128, 128])

    # Case C: Target verify full FP32 above DEP4 ridge (padded=192 > 128) -> local replicated fallback!
    spec_fp32_above = SimpleNamespace(
        all_rank_num_seqs=[48, 48, 48, 48],
        all_rank_num_gens=[48, 48, 48, 48],
        all_rank_draft_lens=[3, 3, 3, 3],
        all_rank_num_tokens=[192, 192, 192, 192],
        runtime_draft_len=3,
        is_ragged_verify=False,
        enable_penalty=False,
        is_all_greedy_sample=False,
        group_all_greedy_sample=False,
        request_logprob_divisors=None,
        can_hold_logprob_request=False,
        watermark_ready=False,
    )
    out_c = worker.target_logits(
        _FakeTensor((192, adp_ops.ML5_HIDDEN_SIZE)),
        lm_head,
        _local_processor,
        None,
        spec_fp32_above,
        None,
    )
    assert out_c is sentinel_local
    assert calls[-1] == ("local", 192)

    # Case D: Draft head binding & supports() gating across M_d=192 (ON) vs M_d=193 (OFF)
    # and HEAD-B2 group_safe guard against mixed-rank rejection-sampling deadlock.
    worker._bind_adp_draft_head(lm_head, ws)  # type: ignore[arg-type]
    assert isinstance(worker.draft_head, adp_ops.Ml5AdpDraftHead)
    worker.draft_head.set_step_rows_per_rank([192, 192, 192, 192], group_safe=True)
    assert worker.draft_head.supports(192) is True
    worker.draft_head.set_step_rows_per_rank([192, 192, 192, 192], group_safe=False)
    assert worker.draft_head.supports(192) is False
    worker.draft_head.set_step_rows_per_rank([193, 193, 193, 193], group_safe=True)
    assert worker.draft_head.supports(193) is False
    worker.draft_head.set_step_rows_per_rank(None)
    assert worker.draft_head.supports(16) is False

    # Case E (HEAD-B2): _forward_impl sets group_safe=False when use_rejection_sampling=True and
    # group_all_greedy_sample is None (unsynchronized), and True when synced with uniform draft_lens.
    observed_supports: list[bool] = []

    def _spy_super_forward_impl(self_w, *args, **kwargs):
        del self_w, args, kwargs
        observed_supports.append(worker.draft_head.supports(16))
        return {"logits": torch.empty((16, 0), dtype=torch.float32)}

    monkeypatch.setattr(dep_modeling.Sm103MTPEagleWorker, "_forward_impl", _spy_super_forward_impl)
    spec_unsynced = SimpleNamespace(
        subseq_all_rank_num_tokens=[16, 16, 16, 16],
        all_rank_draft_lens=[3, 3, 3, 3],
        runtime_draft_len=3,
        use_rejection_sampling=True,
        group_all_greedy_sample=None,
    )
    worker._forward_impl(None, None, None, None, None, spec_unsynced, None)
    assert observed_supports[-1] is False

    spec_mixed_draft_lens = SimpleNamespace(
        subseq_all_rank_num_tokens=[16, 16, 16, 16],
        all_rank_draft_lens=[3, 0, 3, 3],
        runtime_draft_len=3,
        use_rejection_sampling=False,
        group_all_greedy_sample=True,
    )
    worker._forward_impl(None, None, None, None, None, spec_mixed_draft_lens, None)
    assert observed_supports[-1] is False

    spec_synced = SimpleNamespace(
        subseq_all_rank_num_tokens=[16, 16, 16, 16],
        all_rank_draft_lens=[3, 3, 3, 3],
        runtime_draft_len=3,
        use_rejection_sampling=True,
        group_all_greedy_sample=True,
    )
    worker._forward_impl(None, None, None, None, None, spec_synced, None)
    assert observed_supports[-1] is True
    # Cleanup in finally cleared rows_per_rank.
    assert worker.draft_head.supports(16) is False


@pytest.mark.cpu_only
def test_head_b3_ptx_early_clobber_and_workspace_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HEAD-B3 early-clobber PTX constraint in ``select_argmax_pair``, HEAD-M1 collective
    ``try/except`` in ``Ml5AdpExchangeWorkspace.__init__``, HEAD-M2 16B alignment handling in
    ``return_fp32_logits``, and HEAD-L1 ``_RETIRED_WORKSPACES`` retention."""
    # HEAD-B3: select_argmax_pair MUST mark both output operands early-clobber ("=&r,=&r,r,r,r,r")
    # so LLVM cannot alias $0 with $3/$5 across the two selp.b32 instructions.
    src = (_DEP_DIR / "kernels/comm/adp_rows_exchange.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    select_fn = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "select_argmax_pair"
        ),
        None,
    )
    assert select_fn is not None
    str_literals = [
        n.value
        for n in ast.walk(select_fn)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    assert "=&r,=&r,r,r,r,r" in str_literals, (
        f"HEAD-B3 regression: select_argmax_pair missing early-clobber constraint; found {str_literals}"
    )
    assert "=r,=r,r,r,r,r" not in str_literals

    # HEAD-M1: If _make_mnnvl_mcast_buffer raises on one rank, _mnnvl_workspace_all_succeeded MUST
    # still be invoked with local_ok=False so peer ranks do not hang forever.
    seen_ok: list[bool] = []
    monkeypatch.setattr(adp_ops, "_HAS_CUTEDSL", True)
    monkeypatch.setattr(adp_ops._dist_ops, "_get_mnnvl_workspace_comm", lambda _m: object())
    monkeypatch.setattr(adp_ops._dist_ops, "use_mnnvl_fabric_handle", lambda _m: False)

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("simulated OOM on rank 0")

    monkeypatch.setattr(adp_ops._dist_ops, "_make_mnnvl_mcast_buffer", _boom)
    monkeypatch.setattr(
        adp_ops._dist_ops,
        "_mnnvl_workspace_all_succeeded",
        lambda _comm, ok: (seen_ok.append(bool(ok)), False)[1],
    )
    with pytest.raises(RuntimeError, match="simulated OOM on rank 0"):
        adp_ops.Ml5AdpExchangeWorkspace(_make_fake_mapping(world=4, rank=0), max_rows=16)
    assert seen_ok == [False]

    # HEAD-L1: reserve_adp_head_workspace retains superseded workspace in _RETIRED_WORKSPACES.
    orig_ws_cls = adp_ops.Ml5AdpExchangeWorkspace
    assert hasattr(adp_ops, "_RETIRED_WORKSPACES")
    mapping = _make_fake_mapping(world=4, rank=0)
    key = adp_ops._workspace_key(mapping)
    old_ws = SimpleNamespace(
        world=4, max_rows=16, max_fp32_return_rows=16, hidden=64, vocab=128, total_bytes=1 << 20
    )
    new_ws = SimpleNamespace(
        world=4, max_rows=32, max_fp32_return_rows=32, hidden=64, vocab=128, total_bytes=2 << 20
    )
    monkeypatch.setitem(adp_ops._WORKSPACES, key, old_ws)
    retired_before = len(adp_ops._RETIRED_WORKSPACES)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(adp_ops, "Ml5AdpExchangeWorkspace", lambda *a, **k: new_ws)
    monkeypatch.setattr(adp_ops._x, "compiled_gather", lambda *a, **k: None)
    monkeypatch.setattr(adp_ops._x, "compiled_argmax_return", lambda *a, **k: None)
    monkeypatch.setattr(adp_ops._x, "compiled_fp32_return", lambda *a, **k: None)
    got = adp_ops.reserve_adp_head_workspace(mapping, max_rows=32, hidden=64, vocab=128)
    assert got is new_ws
    assert adp_ops._RETIRED_WORKSPACES[-1] is old_ws
    del adp_ops._RETIRED_WORKSPACES[retired_before:]

    # HEAD-M2: return_fp32_logits handles misaligned (data_ptr % 16 != 0) caller-supplied out
    # by writing into an aligned staging buffer and copying back into out.
    captured_dst_ptrs: list[int] = []
    aligned_staging: list[torch.Tensor] = []

    class _FakeCudaTensor:
        def __init__(self, raw: torch.Tensor, *, ptr_override: int | None = None) -> None:
            self._t = raw
            self._ptr = ptr_override if ptr_override is not None else raw.data_ptr()
            self.dtype = raw.dtype
            self.shape = raw.shape
            self.device = torch.device("cuda", 0)
            self.is_cuda = True

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def data_ptr(self) -> int:
            return self._ptr

        def copy_(self, src: torch.Tensor) -> None:
            self._t.copy_(src)

    fake_ws = object.__new__(orig_ws_cls)
    fake_ws.world = 2
    fake_ws.rank = 0
    fake_ws.vocab = 16
    fake_ws.max_fp32_return_rows = 4
    fake_ws.num_sms = 8
    fake_ws.peers = SimpleNamespace(data_ptr=lambda: 0x1000)
    fake_ws.base = 0x2000
    fake_ws.roff = 0x3000
    fake_ws._stream = lambda: 0

    def _fake_empty(shape, *, dtype, device):
        buf = torch.full(shape, 7.25, dtype=dtype)
        aligned_staging.append(buf)
        return buf

    monkeypatch.setattr(adp_ops.torch, "empty", _fake_empty)
    monkeypatch.setattr(
        adp_ops._x,
        "compiled_fp32_return",
        lambda _w, _cb: lambda _l, _p, _b, _r, dst_ptr, *_rest: captured_dst_ptrs.append(
            int(dst_ptr)
        ),
    )

    local_logits = _FakeCudaTensor(torch.zeros((4, 8), dtype=torch.float32), ptr_override=0x4000)
    misaligned_raw = torch.zeros((2, 16), dtype=torch.float32)
    misaligned_out = _FakeCudaTensor(misaligned_raw, ptr_override=0x5004)
    got_out = fake_ws.return_fp32_logits(local_logits, padded=2, rows=2, out=misaligned_out)
    assert got_out is misaligned_out
    assert len(aligned_staging) == 1
    assert captured_dst_ptrs == [aligned_staging[0].data_ptr()]
    assert captured_dst_ptrs[0] != 0x5004
    assert torch.all(misaligned_raw == 7.25)


# ---------------------------------------------------------------------------
# 5. Static Hygiene: Triton 3.9+ Globals, cutlass 4.8.0 Structs, py_compile, Cross-Family
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_dep_triton_jit_kernels_have_zero_non_constexpr_module_globals() -> None:
    """Enforce Triton 3.9+ compliance: no ``@triton.jit`` kernel in ``mxfp4__sm_103__dep`` reads
    module globals (all constants must be passed as ``tl.constexpr`` parameters)."""
    triton_kernels_found = 0
    for path in sorted(_DEP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mod_globals.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_globals.add(node.target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton_jit = any(
                (
                    isinstance(d, ast.Attribute)
                    and isinstance(d.value, ast.Name)
                    and d.value.id == "triton"
                    and d.attr == "jit"
                )
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and isinstance(d.func.value, ast.Name)
                    and d.func.value.id == "triton"
                    and d.func.attr == "jit"
                )
                for d in node.decorator_list
            )
            if not is_triton_jit:
                continue
            triton_kernels_found += 1
            bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} references module globals "
                f"{leaked} (Triton 3.9+ requires passing all constants as tl.constexpr)"
            )
    assert triton_kernels_found >= 2


@pytest.mark.cpu_only
def test_dep_cutlass_480_no_class_or_module_level_cute_struct_and_py_compile() -> None:
    """Enforce cutlass 4.8.0 rule (no ``@cute.struct`` at module/class scope under
    ``from __future__ import annotations``), ``py_compile`` cleanliness, and zero cross-family imports."""
    forbidden = ("kimi_k31", "mistral_large4", "mxfp4__sm_10x__default", "qwen4_exp", "deepseek")
    dep_py_files = sorted(_DEP_DIR.rglob("*.py"))
    assert len(dep_py_files) >= 7

    for path in dep_py_files:
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))

        # Check zero cross-family imports.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path} imports from forbidden {mod}"

        # Check no @cute.struct defined directly at module scope or class body scope.
        def _has_cute_struct_decorator(cls_node: ast.ClassDef) -> bool:
            return any(
                isinstance(d, ast.Attribute)
                and isinstance(d.value, ast.Name)
                and d.value.id == "cute"
                and d.attr == "struct"
                for d in cls_node.decorator_list
            )

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                assert not _has_cute_struct_decorator(stmt), (
                    f"{path.name}:{stmt.lineno} module-level @cute.struct violates cutlass 4.8.0 rule"
                )
                for member in stmt.body:
                    if isinstance(member, ast.ClassDef):
                        assert not _has_cute_struct_decorator(member), (
                            f"{path.name}:{member.lineno} class-body @cute.struct violates cutlass 4.8.0 rule"
                        )


# ---------------------------------------------------------------------------
# 6. CUDA-Marked Kernel & FP32 Shard Parity Tests (run on GB300 / GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU kernel parity")
def test_cuda_local_fp32_argmax_pack_triton_parity_and_tie_breaking() -> None:
    """Verify Triton ``_local_fp32_argmax_pack_kernel`` matches ``torch.argmax`` bit-for-bit on GPU."""
    device = torch.device("cuda")
    torch.manual_seed(2026)
    shard = 65536  # 262144 // 4 (DEP4 exact ML5 shard size)
    rows = 32
    col_base = 2 * shard

    logits = torch.randn((rows, shard), dtype=torch.float32, device=device)
    # Inject exact ties, NaNs, +inf, -inf, and boundary columns (0 and shard - 1).
    logits[0, :] = -1.0
    logits[0, 17] = 9.5
    logits[0, 4096] = 9.5
    logits[1, 0] = 50.0
    logits[2, shard - 1] = 50.0
    logits[3, 123] = float("inf")
    logits[3, 50000] = float("nan")
    logits[4, 200] = float("nan")
    logits[4, 300] = float("nan")
    logits[5, :] = float("-inf")

    packed = adp_kernels.local_fp32_argmax_pack(logits, col_base)
    ref_packed = adp_kernels.local_fp32_argmax_pack_ref(logits, col_base)

    assert packed.shape == (rows, adp_kernels.ARGMAX_PAIR_WORDS)
    assert packed.dtype == torch.int32
    assert torch.equal(packed[:, 1], ref_packed[:, 1])
    assert torch.all(packed[:, 2:] == 0)

    got_vals = packed[:, 0].view(torch.float32)
    ref_vals = ref_packed[:, 0].view(torch.float32)
    nan_mask = torch.isnan(ref_vals)
    assert torch.equal(torch.isnan(got_vals), nan_mask)
    assert torch.equal(packed[~nan_mask, 0], ref_packed[~nan_mask, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU shard mm parity")
@pytest.mark.parametrize("world", [4, 8])
def test_cuda_fp32_shard_mm_and_argmax_parity(world: int) -> None:
    """Verify zero-copy vocab-shard ``torch.mm(..., out_dtype=float32)`` + Triton argmax pack
    + cross-rank reduction matches full replicated ``torch.mm(..., out_dtype=float32)`` on GPU."""
    device = torch.device("cuda")
    torch.manual_seed(77 + world)
    vocab = 16384  # multiple of 8 and 16B aligned
    hidden_dim = adp_ops.ML5_HIDDEN_SIZE
    rows_per_rank = [16 if r % 2 == 0 else 12 for r in range(world)]
    padded = max(rows_per_rank)

    weight = (
        torch.randn((vocab, hidden_dim), dtype=torch.bfloat16, device=device) * 0.05
    ).contiguous()
    per_rank_h = [
        torch.randn((n, hidden_dim), dtype=torch.bfloat16, device=device) for n in rows_per_rank
    ]

    gathered = torch.zeros((world * padded, hidden_dim), dtype=torch.bfloat16, device=device)
    for r, h in enumerate(per_rank_h):
        gathered[r * padded : r * padded + h.shape[0]].copy_(h)

    per_shard_logits: list[torch.Tensor] = []
    per_shard_pairs: list[torch.Tensor] = []
    for p in range(world):
        shard_w, col_base = adp_ops.slice_vocab_shard_weight(weight, p, world)
        local_l = torch.mm(gathered, shard_w.t(), out_dtype=torch.float32)
        per_shard_logits.append(local_l)
        per_shard_pairs.append(adp_kernels.local_fp32_argmax_pack(local_l, col_base))

    for owner in range(world):
        n = rows_per_rank[owner]
        ref_l = torch.mm(per_rank_h[owner], weight.t(), out_dtype=torch.float32)
        ref_tok = torch.argmax(ref_l, dim=-1).to(torch.int32)

        got_l = torch.cat(
            [per_shard_logits[p][owner * padded : owner * padded + n] for p in range(world)], dim=-1
        )
        owner_pairs = torch.stack(
            [per_shard_pairs[p][owner * padded : owner * padded + n] for p in range(world)], dim=1
        )
        got_tok = adp_kernels.reduce_packed_argmax_pairs_ref(owner_pairs)

        torch.testing.assert_close(got_l, ref_l, atol=1e-4, rtol=1e-4)
        assert torch.equal(got_tok, ref_tok)
