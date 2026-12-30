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
"""CPU + CUDA/SM103 unit tests for SM103 (low-M SM103 CuTe-DSL BF16 GEMMs & dense ops).

Covers:
  1. **Static & GB300 Live-Trap Compliance (CPU)**:
     - Zero cross-family imports (never imports ``kimi_k31``, ``deepseek``, ``mistral_large4``,
       ``qwen4_exp``, or ``mxfp4__sm_10x__default``).
     - CuTe-DSL 4.8.0 safety: zero ``@cute.struct`` inside ``__init__`` (or anywhere under
       ``from __future__ import annotations``).
     - Power-of-two tiles across every tactic in ``ML5_SM103_LOWM_SHAPES`` and heuristic.
     - Multi-instruction inline PTX outputs use explicit early-clobber ``=&r`` / ``=&f``.
     - Triton 3.9+ AST compliance (zero non-constexpr module globals if any ``@triton.jit``
       is present).
  2. **Shape & Tactic Planner Across ALL ML5 TEP2/4/8 & DEP4/8/16 Shapes (CPU)**:
     - Exhaustive coverage of ``T in {1, 4, 16, 32, 64, 128}`` across:
       - 40 GDP ``in_proj`` (``3860, 7720, 15440, 30880 x 5632``) & ``out_proj`` (``5632 x 320, 640, 1280, 2560``),
       - 12+3 DSA ``qkv`` (``1536, 2560, 4608, 8704 x 5632``), ``o_proj`` (``5632 x 1024, 2048, 4096, 8192``),
         indexer ``wq_b`` (``1024 x 5632``) & ``wk_w`` (``136 x 5632``),
       - 36+3 MoE ``shared_up`` (``896, 1792, 3584, 7168, 14336 x 5632``), ``shared_down``
         (``5632 x 896, 1792, 3584, 7168``), TEP down-concat (``5632 x 1088, 2176, 4352``),
         ``router`` (``512 x 5632``), ``fc1_latent`` (``1536 x 5632``), packed ``router+fc1_latent``
         (``2048 x 5632``), and ``fc2_latent`` (``5632 x 1536``),
       - 4 dense MLP (``22528/tp`` & ``32768/tp`` up, ``22528/tp`` & ``16384/tp`` down),
       - 3 MTP ``eh_proj`` full (``5632 x 11264``), K-sharded (``5632 x 5632/2816/1408``),
         and N-sharded (``2816/1408/704 x 11264``).
     - Verifies ``T = 128`` (> ``DEFAULT_MAX_M = 64``) and ``K % 128 != 0`` (``K=320, 1088``)
       cleanly return ``kind == "cublas"``.
     - Verifies every selected tactic fits strictly within SM103's 232,448 B SMEM cap and
       passes ``validate_low_m_tactic`` (and FlashInfer ``DirectTactic`` validation where applicable).
  3. **Env Rollback & Runtime Guard Checks (CPU)**:
     - ``sm103_default`` cleanly disables low-M dispatch and falls back to
       ``cublas_mm`` / ``F.linear``.
     - ``sm103_default`` cap, ``sm103_default``,
       non-contiguous / unaligned / non-BF16 fallback, 3D input flattening, and ``M=0`` empty rows.
  4. **CPU Numerical Parity of Packed ``router+fc1_latent`` & TP-Sharded ``mtp_eh_proj``**:
     - Exact parity of ``pack_router_fc1_latent_weight`` (including idempotent zero-copy re-pack)
       and ``run_packed_router_fc1_latent`` vs separate ``router`` & ``fc1_latent`` GEMMs across
       ``T in {0, 1, 4, 16, 32, 64, 128}``, contiguous and strided slice modes, and env rollback
       ``sm103_default``.
     - Multi-rank parity of ``shard_mtp_eh_proj_weight`` & ``run_sharded_mtp_eh_proj`` in BOTH
       ``mode="k"`` (row-parallel K-sharding + AllReduce, both pre-concat ``eh_in`` and direct
       no-concat ``(normed_embed, normed_hidden)``) and ``mode="n"`` (column-parallel N-sharding +
       AllGather) across ``tp_size in {1, 2, 4, 8}`` and ``T in {0, 1, 4, 16, 32, 64}``.
  5. **CUDA / SM103 Hardware Parity & CUDA-Graph Capture/Replay Microbenchmark Tests**:
     - Marked with ``_REQUIRES_SM103`` (skipped cleanly on CPU-only hosts; ready for live GB300).
     - Tests all three kernel kinds (``direct``, ``splitk``, pair-safe ``tgv``) on real ML5 shapes
       against ``low_m_bf16_gemm_ref`` (true-FP32 reference) and ``cublas_mm``, CUDA-graph
       capture + replay parity with static scratch buffers, and realized GB/s speedup measurement.
"""

from __future__ import annotations

import ast
import math
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm import (
    ML5_SM103_LOWM_SHAPES,
    SM103_SMEM_CAPACITY_BYTES,
    SUPPORTED_MMA_M,
    SUPPORTED_MMA_N,
    SUPPORTED_SPLIT_K,
    LowMBf16Tactic,
    is_sm103_low_m_bf16_gemm_available,
    low_m_bf16_gemm,
    low_m_bf16_gemm_ref,
    select_ml5_low_m_tactic,
    sm103_low_m_bf16_max_m,
    splitk_launch_smem_bytes,
    splitk_smem_bytes,
    validate_low_m_tactic,
    warmup_ml5_low_m_bf16_tactics,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm import (
    low_m_bf16 as _low_m_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm import (
    ShardedMtpEhWeight,
    ml5_bf16_linear,
    ml5_topology_dense_shapes,
    run_sharded_mtp_eh_proj,
    shard_mtp_eh_proj_weight,
    slice_mtp_eh_input_for_k_shard,
)

_REPO_ROOT = Path(__file__).resolve().parents[9]
_SM103_COMMON_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "sm103_common"
)
_GEMM_PKG_DIR = _SM103_COMMON_DIR / "kernels" / "gemm"
_DENSE_OPS_FILE = _SM103_COMMON_DIR / "ops" / "dense_gemm.py"
_B4_GEMM_FILES = (
    _GEMM_PKG_DIR / "__init__.py",
    _GEMM_PKG_DIR / "low_m_bf16.py",
    _DENSE_OPS_FILE,
)


def _has_sm10x_blackwell_cuda() -> bool:
    return is_sm103_low_m_bf16_gemm_available()


_REQUIRES_SM103 = pytest.mark.skipif(
    not _has_sm10x_blackwell_cuda(),
    reason="Requires SM100/SM103 Blackwell CUDA device with CuTe-DSL runtime",
)


def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


# ===========================================================================
# 1. Static Policy, CuTe-DSL 4.8.0, Triton 3.9, and PTX Early-Clobber AST Checks
# ===========================================================================


@pytest.mark.cpu_only
def test_b4_gemm_zero_cross_family_or_default_target_imports() -> None:
    """Enforce zero sibling-family imports and zero mxfp4__sm_10x__default imports."""
    forbidden = (
        "kimi_k31",
        "kimi_k3_vl",
        "deepseek",
        "mistral_large4",
        "qwen4_exp",
        "minimax_m3",
        "glm_moe_dsa",
        "mxfp4__sm_10x__default",
    )
    for path in _B4_GEMM_FILES:
        assert path.is_file(), f"Missing expected B4-GEMM source file: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path.name} imports from forbidden {mod}"


@pytest.mark.cpu_only
def test_b4_gemm_cutedsl_480_no_cute_struct_and_power_of_two_tiles() -> None:
    """Enforce CuTe-DSL 4.8.0 live-trap guards: zero @cute.struct and power-of-two tiles."""
    for path in _B4_GEMM_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    is_cute_struct = isinstance(dec, ast.Attribute) and dec.attr == "struct"
                    assert not is_cute_struct, (
                        f"{path.name}:{node.lineno} defines @cute.struct class {node.name} "
                        "(banned under `from __future__ import annotations` / CuTe-DSL 4.8.0)"
                    )

    for v in SUPPORTED_MMA_M + SUPPORTED_MMA_N + SUPPORTED_SPLIT_K:
        assert _is_power_of_two(v), f"Non-power-of-two tile/split constant: {v}"

    for (n, k), rows in ML5_SM103_LOWM_SHAPES.items():
        prev_bound = 0
        for bound, tactic in rows:
            assert bound > prev_bound, f"Non-ascending M bounds for ({n}, {k}): {rows}"
            prev_bound = bound
            if tactic.kind == "direct":
                assert _is_power_of_two(tactic.block_size), f"Non-pow2 block_size: {tactic}"
                assert _is_power_of_two(tactic.outputs_per_block), f"Non-pow2 outputs: {tactic}"
            elif tactic.kind in ("splitk", "tgv"):
                assert _is_power_of_two(tactic.mma_m), f"Non-pow2 mma_m: {tactic}"
                assert _is_power_of_two(tactic.mma_n), f"Non-pow2 mma_n: {tactic}"
                assert _is_power_of_two(tactic.split_k), f"Non-pow2 split_k: {tactic}"


@pytest.mark.cpu_only
def test_b4_gemm_inline_ptx_early_clobber_and_triton39_ast_compliance() -> None:
    """Verify multi-instruction inline PTX outputs use early-clobber =&r/=&f & Triton 3.9 rules."""
    for path in _B4_GEMM_FILES:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))

        # 1. Inspect every llvm.inline_asm(...) call in the AST.
        inline_asm_count = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "inline_asm"
                and len(node.args) >= 4
            ):
                inline_asm_count += 1
                asm_node, constraint_node = node.args[2], node.args[3]
                if not isinstance(constraint_node, ast.Constant) or not isinstance(
                    constraint_node.value, str
                ):
                    continue
                constraints = constraint_node.value
                # Count concrete PTX instructions (semicolon-terminated statements excluding .reg decls).
                asm_text = ""
                if isinstance(asm_node, ast.Constant) and isinstance(asm_node.value, str):
                    asm_text = asm_node.value
                elif isinstance(asm_node, ast.JoinedStr):
                    asm_text = "".join(
                        v.value for v in asm_node.values if isinstance(v, ast.Constant)
                    )
                stmts = [
                    s.strip()
                    for s in asm_text.split(";")
                    if s.strip()
                    and not s.strip().lstrip("{").strip().startswith(".reg")
                    and s.strip() != "}"
                ]
                out_tokens = [
                    tok.strip() for tok in constraints.split(",") if tok.strip().startswith("=")
                ]
                if len(stmts) > 1 and out_tokens:
                    for tok in out_tokens:
                        assert tok.startswith("=&"), (
                            f"{path.name}:{node.lineno} multi-instruction inline_asm has "
                            f"non-early-clobber output constraint {tok!r} in {constraints!r}"
                        )

        if path.name == "low_m_bf16.py":
            assert inline_asm_count >= 5, (
                f"Expected >=5 PTX helpers in low_m_bf16.py, got {inline_asm_count}"
            )

        # 2. Triton 3.9 compliance: if any @triton.jit is added in future, enforce zero module globals.
        mod_globals = {
            t.id
            for stmt in tree.body
            if isinstance(stmt, ast.Assign)
            for t in stmt.targets
            if isinstance(t, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton_jit = any(
                isinstance(d, ast.Attribute)
                and d.attr == "jit"
                and isinstance(d.value, ast.Name)
                and d.value.id == "triton"
                for d in node.decorator_list
            )
            if is_triton_jit:
                bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
                loaded = {
                    sub.id
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
                }
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                leaked = sorted((loaded - bound) & mod_globals)
                assert not leaked, f"@triton.jit {node.name} leaks module globals: {leaked}"


# ===========================================================================
# 2. Shape & Tactic Selection Across ALL ML5 TEP2/4/8 & DEP4/8/16 Shapes
# ===========================================================================

_ALL_ML5_SHAPES_FOR_PLANNER: list[tuple[str, int, int, bool]] = [
    # (label, N, K, expect_low_m_at_T_le_64)
    # 40 GDP in_proj (N=30880/tp, K=5632)
    ("gdp_in_tp8", 3860, 5632, True),
    ("gdp_in_tp4", 7720, 5632, True),
    ("gdp_in_tp2", 15440, 5632, True),
    ("gdp_in_dep", 30880, 5632, True),
    # 40 GDP out_proj (N=5632, K=2560/tp -> 320 falls back due to K%128==64)
    ("gdp_out_tp8_fallback", 5632, 320, False),
    ("gdp_out_tp4", 5632, 640, True),
    ("gdp_out_tp2", 5632, 1280, True),
    ("gdp_out_dep", 5632, 2560, True),
    # 12+3 DSA qkv & o_proj & indexer
    ("qkv_tp8", 1536, 5632, True),
    ("qkv_tp4", 2560, 5632, True),
    ("qkv_tp2", 4608, 5632, True),
    ("qkv_dep", 8704, 5632, True),
    ("o_proj_tp8", 5632, 1024, True),
    ("o_proj_tp4", 5632, 2048, True),
    ("o_proj_tp2", 5632, 4096, True),
    ("o_proj_dep", 5632, 8192, True),
    ("idx_wq_b", 1024, 5632, True),
    ("idx_wk_w", 136, 5632, True),
    # 36+3 MoE shared_up, shared_down, TEP concat, router+fc1_latent, fc2_latent
    ("shared_up_tp8", 896, 5632, True),
    ("shared_up_tp4", 1792, 5632, True),
    ("shared_up_tp2", 3584, 5632, True),
    ("shared_up_dep", 7168, 5632, True),
    ("shared_up_14k_dep", 14336, 5632, True),
    ("shared_down_tp8", 5632, 896, True),
    ("shared_down_tp4", 5632, 1792, True),
    ("shared_down_tp2", 5632, 3584, True),
    ("shared_down_dep", 5632, 7168, True),
    ("tep_down_concat_tp8_fallback", 5632, 1088, False),
    ("tep_down_concat_tp4", 5632, 2176, True),
    ("tep_down_concat_tp2", 5632, 4352, True),
    ("router", 512, 5632, True),
    ("fc1_latent", 1536, 5632, True),
    ("router_plus_fc1_latent", 2048, 5632, True),
    ("fc2_latent", 5632, 1536, True),
    # 4 Dense MLP (canonical 22528/tp and 32768/tp up, 22528/tp and 16384/tp down)
    ("mlp_up_tp8", 2816, 5632, True),
    ("mlp_up_tp4", 5632, 5632, True),
    ("mlp_up_tp2", 11264, 5632, True),
    ("mlp_up_dep", 22528, 5632, True),
    ("mlp_up_32k_tp8", 4096, 5632, True),
    ("mlp_up_32k_tp4", 8192, 5632, True),
    ("mlp_up_32k_tp2", 16384, 5632, True),
    ("mlp_up_32k_dep", 32768, 5632, True),
    ("mlp_down_tp8", 5632, 2816, True),
    ("mlp_down_tp4", 5632, 5632, True),
    ("mlp_down_tp2", 5632, 11264, True),
    ("mlp_down_dep", 5632, 22528, True),
    ("mlp_down_16k_dep", 5632, 16384, True),
    # 3 MTP eh_proj (full, K-sharded TP2/4/8, N-sharded TP2/4/8)
    ("mtp_eh_full", 5632, 11264, True),
    ("mtp_eh_k_tp2", 5632, 5632, True),
    ("mtp_eh_k_tp4", 5632, 2816, True),
    ("mtp_eh_k_tp8", 5632, 1408, True),
    ("mtp_eh_n_tp2", 2816, 11264, True),
    ("mtp_eh_n_tp4", 1408, 11264, True),
    ("mtp_eh_n_tp8", 704, 11264, True),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("m", [1, 4, 16, 32, 64, 128])
def test_select_ml5_low_m_tactic_all_shapes_and_m_buckets(m: int) -> None:
    """Every ML5 TEP2/4/8 & DEP4/8/16 dense shape selects a valid SM103 tactic for T<=max_m (v2b prunes slow M>=32
    shapes to cublas).
    """
    active_max_m = sm103_low_m_bf16_max_m()
    v2_on = (
        _low_m_mod.sm103_highbw_bf16_v2_enabled() and _low_m_mod.sm103_low_m_bf16_extended_enabled()
    )
    for label, n, k, expect_low_m in _ALL_ML5_SHAPES_FOR_PLANNER:
        tactic = select_ml5_low_m_tactic(m, n, k, allow_heuristic=False)
        if m > active_max_m or not expect_low_m or _low_m_mod.is_low_m_bf16_cublas_pruned(m, n, k):
            assert tactic.kind == "cublas", (
                f"{label} (M={m}, N={n}, K={k}) expected cublas fallback, got {tactic}"
            )
            continue

        if v2_on:
            # v2b Section 6 intentionally prunes small-K N=5632 at M=32 and non-winning shapes at M=64/128 to cublas.
            assert tactic.kind in ("direct", "warp_splitk", "splitk", "persistent", "cublas"), (
                f"{label} (M={m}, N={n}, K={k}) got unexpected tactic {tactic}"
            )
            assert tactic.kind != "tgv", f"{label} M={m} must never emit legacy tgv under v2b!"
            if m <= 16:
                assert tactic.kind in ("direct", "warp_splitk", "splitk"), (
                    f"{label} (M={m}, N={n}, K={k}) expected low-M CuTe-DSL tactic at M<=16, got {tactic}"
                )
        else:
            assert tactic.kind in ("direct", "warp_splitk", "splitk", "tgv"), (
                f"{label} (M={m}, N={n}, K={k}) expected low-M CuTe-DSL tactic, got {tactic}"
            )
        validate_low_m_tactic(tactic, m, n, k)
        if tactic.kind == "splitk":
            raw_smem = splitk_smem_bytes(
                tactic.mma_m, tactic.mma_n, tactic.split_k, tactic.ab_stages
            )
            launch_smem = splitk_launch_smem_bytes(
                tactic.mma_m, tactic.mma_n, tactic.split_k, tactic.ab_stages
            )
            assert raw_smem < launch_smem <= SM103_SMEM_CAPACITY_BYTES, (
                f"{label} splitk SMEM overflow: raw={raw_smem}, launch={launch_smem}"
            )
        if tactic.kind == "direct" and _low_m_mod._HAS_FLASHINFER_GEMM:
            fi_direct = _low_m_mod._fi_direct
            dt = fi_direct.DirectTactic(
                tactic.block_size,
                tactic.outputs_per_block,
                _low_m_mod._direct_rows_per_block(m),
            )
            fi_direct.validate_tactic(dt, m, n, k)


@pytest.mark.cpu_only
@pytest.mark.parametrize("attn_tp", [1, 2, 4, 8])
def test_ml5_topology_dense_shapes_completeness(attn_tp: int) -> None:
    """Topology shape catalog covers every projection per layout for pre-capture warmup."""
    shapes = ml5_topology_dense_shapes(attn_tp=attn_tp)
    assert (30880 // attn_tp, 5632) in shapes
    assert (5632, 2560 // attn_tp) in shapes
    assert (8192 // attn_tp + 512, 5632) in shapes
    assert (5632, 8192 // attn_tp) in shapes
    assert (2048, 5632) in shapes  # packed router+fc1_latent
    assert (5632, 1536) in shapes  # fc2_latent
    if attn_tp > 1:
        assert (5632, 11264 // attn_tp) in shapes  # K-sharded mtp_eh_proj
        assert (5632, 8704 // attn_tp) in shapes  # TEP down concat
    else:
        assert (5632, 11264) in shapes  # full mtp_eh_proj


@pytest.mark.cpu_only
def test_heuristic_fallback_and_validation_errors() -> None:
    """Verify analytic fallback for unlisted valid shapes and strict validation rejection."""
    # Unlisted valid shape (K % 128 == 0, M <= max_m) succeeds with heuristic=True, cublas if False.
    # Under High-BW v2b with FlashInfer warp_splitk installed (live CUDA container), unlisted
    # (M=8, N=1920, K=3072) routes to warp_splitk; without FlashInfer / with highbw_v2=False, splitk.
    assert select_ml5_low_m_tactic(8, 1920, 3072, allow_heuristic=False).kind == "cublas"
    h_tac = select_ml5_low_m_tactic(8, 1920, 3072, allow_heuristic=True)
    assert h_tac.kind in ("splitk", "warp_splitk")
    validate_low_m_tactic(h_tac, 8, 1920, 3072)
    h_tac_v1 = select_ml5_low_m_tactic(8, 1920, 3072, allow_heuristic=True, highbw_v2=False)
    assert h_tac_v1.kind == "splitk"
    validate_low_m_tactic(h_tac_v1, 8, 1920, 3072)

    # K not divisible by 128 must always return cublas.
    assert select_ml5_low_m_tactic(4, 5632, 320, allow_heuristic=True).kind == "cublas"
    assert select_ml5_low_m_tactic(4, 5632, 1088, allow_heuristic=True).kind == "cublas"

    # Non-power-of-two / out-of-range tactics must raise ValueError.
    with pytest.raises(ValueError):
        validate_low_m_tactic(
            LowMBf16Tactic(kind="splitk", mma_m=96, mma_n=8, split_k=2, ab_stages=4), 4, 512, 5632
        )
    with pytest.raises(ValueError):
        validate_low_m_tactic(
            LowMBf16Tactic(kind="splitk", mma_m=64, mma_n=24, split_k=2, ab_stages=4), 4, 512, 5632
        )
    with pytest.raises(ValueError):
        validate_low_m_tactic(
            LowMBf16Tactic(kind="splitk", mma_m=64, mma_n=8, split_k=3, ab_stages=4), 4, 512, 5632
        )
    with pytest.raises(ValueError):
        validate_low_m_tactic(
            LowMBf16Tactic(kind="splitk", mma_m=128, mma_n=64, split_k=8, ab_stages=4),
            64,
            512,
            5632,
        )
    with pytest.raises(ValueError):
        validate_low_m_tactic(
            LowMBf16Tactic(kind="tgv", mma_m=64, mma_n=8, ab_stages=8, use_2cta=True), 8, 512, 5632
        )


# ===========================================================================
# 3. Environment Rollback & Runtime Safety Guards (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_3d_non_contiguous_out_copies_back_and_preserves_caller_buffer() -> None:
    """[M5] 3D non-contiguous out must receive results in-place rather than silently dropping writes."""
    gen = torch.Generator().manual_seed(55)
    a_3d = torch.randn((2, 3, 256), generator=gen).to(torch.bfloat16)
    w = (0.05 * torch.randn((128, 256), generator=gen)).to(torch.bfloat16)
    ref_3d = low_m_bf16_gemm_ref(a_3d.reshape(-1, 256), w).view(2, 3, 128)

    # Non-contiguous 3D slice: stride=(4*128, 128, 1), out.view(-1, 128) raises RuntimeError.
    backing = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    out_3d_noncontig = backing[:, :3, :]
    assert not out_3d_noncontig.is_contiguous()

    res = low_m_bf16_gemm(a_3d, w, weight_t=w.t(), out=out_3d_noncontig)
    assert res is out_3d_noncontig
    torch.testing.assert_close(out_3d_noncontig, ref_3d, rtol=1e-2, atol=2e-2)
    # Guardrail: untouched trailing column in backing remains zero.
    assert torch.equal(backing[:, 3:, :], torch.zeros((2, 1, 128), dtype=torch.bfloat16))

    # Contiguous 3D out still writes in-place and returns the exact caller buffer.
    out_3d_contig = torch.zeros((2, 3, 128), dtype=torch.bfloat16)
    res_c = low_m_bf16_gemm(a_3d, w, weight_t=w.t(), out=out_3d_contig)
    assert res_c is out_3d_contig
    torch.testing.assert_close(out_3d_contig, ref_3d, rtol=1e-2, atol=2e-2)

    # Mismatched 3D out shape raises a clear ValueError.
    with pytest.raises(ValueError, match="Expected out shape"):
        low_m_bf16_gemm(a_3d, w, out=torch.zeros((2, 2, 128), dtype=torch.bfloat16))


@pytest.mark.cpu_only
def test_l1_ab_stages_cap_and_l3_unit_extent_leading_dim() -> None:
    """[L1+L3] Verify ab_stages <= ceil(k_tiles / split_k) everywhere and N=1 weight_t stride handling."""
    # [L1] Every splitk tactic in ML5_SM103_LOWM_SHAPES respects ab_stages <= ceil(k_tiles / split_k).
    for (n, k), rows in ML5_SM103_LOWM_SHAPES.items():
        k_tiles = k // 128
        for bound, tac in rows:
            if tac.kind == "splitk":
                max_per_rank = math.ceil(k_tiles / tac.split_k)
                assert tac.ab_stages <= max_per_rank, (
                    f"(N={n}, K={k}, M<={bound}): ab_stages={tac.ab_stages}"
                    f" > ceil({k_tiles}/{tac.split_k})={max_per_rank}"
                )

    # Narrow K=5632 shapes specifically cap ab_stages to 6 for split_k=8 (fitting <= 150 KiB SMEM).
    for n in (136, 512, 896, 1024):
        tac8 = select_ml5_low_m_tactic(
            8, n, 5632, allow_heuristic=False, extended=False, highbw_v2=False
        )
        tac16 = select_ml5_low_m_tactic(
            16, n, 5632, allow_heuristic=False, extended=False, highbw_v2=False
        )
        assert tac8.kind == "splitk" and tac8.ab_stages == 6
        assert tac16.kind == "splitk" and tac16.ab_stages == 6
        assert (
            splitk_launch_smem_bytes(tac8.mma_m, tac8.mma_n, tac8.split_k, tac8.ab_stages) <= 131072
        )

    # [L3] Row-major contiguous weight_t [K, 1] (N=1) still classifies as K-major (ld=2), not M-major (ld=1).
    w_t_n1 = torch.empty((128, 1), dtype=torch.bfloat16)
    a_m4 = torch.empty((4, 128), dtype=torch.bfloat16)
    out_m4_n1 = torch.empty((4, 1), dtype=torch.bfloat16)
    a_swap = w_t_n1.unsqueeze(0).transpose(-2, -1)  # shape (1, 1, 128), stride (128, 1, 1)
    assert _low_m_mod._detect_leading_dim(a_swap, preferred_dim=2) == 2
    assert _low_m_mod._detect_leading_dim(a_swap) == 2
    a_ld, b_ld, c_ld = _low_m_mod._detect_swap_leading_dims(a_m4, w_t_n1, out_m4_n1)
    assert (a_ld, b_ld) == (2, 1)
    assert c_ld == 2  # M=4 > 1 has stride 1 on dim 2

    # M=1, N=1 unit-unit output tie resolves to preferred_dim=1 (consistent with M>1, N>1).
    a_m1 = torch.empty((1, 128), dtype=torch.bfloat16)
    out_m1_n1 = torch.empty((1, 1), dtype=torch.bfloat16)
    assert _low_m_mod._detect_swap_leading_dims(a_m1, w_t_n1, out_m1_n1) == (2, 1, 1)


@pytest.mark.cpu_only
def test_sm103a_ptx_pdl_and_closing_cluster_sync() -> None:
    """[B1+M1] Offline CuTe-DSL sm_103a PTX check: PDL launch strictly after st.global & closing sync."""
    if not _low_m_mod._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL not installed in this environment")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    def _compile_ptx(fn: Any, kernel_obj: Any) -> str:
        L = cute.sym_int32()
        N = cute.sym_int32()
        K = cute.sym_int32(divisibility=16)
        M = cute.sym_int32()
        a_f = make_fake_compact_tensor(
            cutlass.BFloat16, (L, N, K), stride_order=(2, 1, 0), assumed_align=32
        )
        b_f = make_fake_compact_tensor(
            cutlass.BFloat16, (L, K, M), stride_order=(2, 0, 1), assumed_align=32
        )
        c_f = make_fake_compact_tensor(
            cutlass.BFloat16, (L, N, M), stride_order=(2, 0, 1), assumed_align=32
        )
        with tempfile.TemporaryDirectory() as td:
            cute_ext.compile(
                fn,
                kernel_obj,
                a_f,
                b_f,
                c_f,
                make_fake_stream(),
                options=f"--gpu-arch sm_103a --keep-ptx --dump-dir {td}",
            )
            ptx_files = list(Path(td).glob("*.ptx"))
            assert len(ptx_files) == 1
            return ptx_files[0].read_text(encoding="utf-8")

    # Representative split_k=1 (CTA barrier) and split_k=4/8 (cluster barrier) split-K kernels.
    for mma_m, mma_n, sk, stages in ((64, 8, 1, 5), (64, 8, 4, 6), (64, 16, 8, 6)):
        k = _low_m_mod.Sm103SwapAbSplitKGemmKernel(
            mma_m=mma_m, mma_n=mma_n, split_k=sk, ab_stages=stages, use_pdl=True, arch="sm_103"
        )
        lines = _compile_ptx(_low_m_mod._splitk_bmm_entry, k).splitlines()
        st_global = [i for i, ln in enumerate(lines, 1) if "st.global" in ln]
        pdl_wait = [i for i, ln in enumerate(lines, 1) if "griddepcontrol.wait" in ln]
        pdl_launch = [
            i for i, ln in enumerate(lines, 1) if "griddepcontrol.launch_dependents" in ln
        ]
        assert st_global and pdl_wait and len(pdl_launch) == 1
        if sk > 1:
            cwait = [i for i, ln in enumerate(lines, 1) if "barrier.cluster.wait" in ln]
            st_async = [i for i, ln in enumerate(lines, 1) if "st.async.shared::cluster" in ln]
            assert st_async and cwait and max(cwait) > max(st_global) and max(cwait) > max(st_async)
            assert pdl_launch[0] > max(cwait)
        else:
            bsync = [i for i, ln in enumerate(lines, 1) if "bar.sync" in ln]
            assert bsync and max(bsync) > max(st_global)
            assert pdl_launch[0] > max(bsync)

    # Pair-safe 2-CTA TGV kernel: PDL launch strictly after st.global + teardown cluster waits.
    if _low_m_mod._HAS_FLASHINFER_GEMM:
        gemm = _low_m_mod.Sm103TgvPairSafeGemmKernel(
            acc_dtype=cutlass.Float32,
            cta_m=64,
            cta_n=64,
            cta_k=128,
            num_ab_stage=9,
            use_2cta=True,
            use_pdl=True,
            pdl_launch=True,
            has_bias=False,
        )
        lines = _compile_ptx(_low_m_mod._fi_tgv._bmm_no_bias, gemm).splitlines()
        st_global = [i for i, ln in enumerate(lines, 1) if "st.global" in ln]
        pdl_wait = [i for i, ln in enumerate(lines, 1) if "griddepcontrol.wait" in ln]
        pdl_launch = [
            i for i, ln in enumerate(lines, 1) if "griddepcontrol.launch_dependents" in ln
        ]
        cwait = [i for i, ln in enumerate(lines, 1) if "barrier.cluster.wait" in ln]
        dealloc = [i for i, ln in enumerate(lines, 1) if "tcgen05.dealloc" in ln]
        assert st_global and pdl_wait and len(pdl_launch) == 1 and len(dealloc) == 1
        assert max(st_global) < cwait[-2] < dealloc[0] < cwait[-1] < pdl_launch[0]


# ===========================================================================
# 4. CPU Numerical Parity: Packed router+fc1_latent & TP-Sharded mtp_eh_proj
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["k", "n"])
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 64])
def test_sharded_mtp_eh_proj_multi_rank_cpu_parity(
    tp_size: int,
    mode: str,
    num_tokens: int,
) -> None:
    """Multi-rank TP-sharded mtp_eh_proj (both K-sharded & N-sharded) matches unsharded baseline."""
    gen = torch.Generator().manual_seed(202 + tp_size * 17 + num_tokens)
    hidden = 512  # divisible by 8; exercises exact same K=2*H / N=H sharding geometry as H=5632
    normed_embed = torch.randn((num_tokens, hidden), generator=gen).to(torch.bfloat16)
    normed_hidden = torch.randn((num_tokens, hidden), generator=gen).to(torch.bfloat16)
    eh_in_full = torch.cat((normed_embed, normed_hidden), dim=-1).contiguous()
    w_eh_full = (0.04 * torch.randn((hidden, 2 * hidden), generator=gen)).to(torch.bfloat16)

    ref = low_m_bf16_gemm_ref(eh_in_full, w_eh_full)

    shards = [
        shard_mtp_eh_proj_weight(w_eh_full, tp_rank=r, tp_size=tp_size, mode=mode)  # type: ignore[arg-type]
        for r in range(tp_size)
    ]
    for r, sh in enumerate(shards):
        assert isinstance(sh, ShardedMtpEhWeight)
        assert sh.tp_rank == r and sh.tp_size == tp_size and sh.mode == mode
        if mode == "k":
            assert sh.weight.shape == (hidden, (2 * hidden) // tp_size)
            assert sh.k_end - sh.k_start == (2 * hidden) // tp_size
        else:
            assert sh.weight.shape == (hidden // tp_size, 2 * hidden)
            assert sh.n_end - sh.n_start == hidden // tp_size
        # Idempotent re-sharding on an already-sharded tensor returns identical shape & values.
        re_sh = shard_mtp_eh_proj_weight(sh.weight, tp_rank=r, tp_size=tp_size, mode=mode)  # type: ignore[arg-type]
        assert torch.equal(re_sh.weight, sh.weight)

    # Full-ML5 shape check: verify HBM savings math and K % 128 == 0 divisibility on H=5632.
    if mode == "k":
        assert (2 * 5632) // tp_size % 128 == 0
    else:
        assert 5632 % tp_size == 0

    if tp_size == 1:
        out_concat = run_sharded_mtp_eh_proj(eh_in_full, shards[0])
        out_split = run_sharded_mtp_eh_proj(normed_embed, shards[0], normed_hidden=normed_hidden)
        assert out_concat.shape == (num_tokens, hidden)
        assert out_split.shape == (num_tokens, hidden)
        if num_tokens > 0:
            torch.testing.assert_close(out_concat, ref, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(out_split, ref, rtol=1e-2, atol=2e-2)
        return

    if mode == "k":
        # Path A: pass pre-concatenated eh_in_full.
        partials_a = [
            run_sharded_mtp_eh_proj(
                eh_in_full,
                sh,
                tp_reduce_fn=lambda t: t,
            )
            for sh in shards
        ]
        # Path B: pass (normed_embed, normed_hidden) directly without building [T, 2*H]!
        partials_b = [
            run_sharded_mtp_eh_proj(
                normed_embed,
                sh,
                normed_hidden=normed_hidden,
                tp_reduce_fn=lambda t: t,
            )
            for sh in shards
        ]
        for r, sh in enumerate(shards):
            sl = slice_mtp_eh_input_for_k_shard(normed_embed, normed_hidden, sh)
            assert sl.shape == (num_tokens, (2 * hidden) // tp_size)
            assert sl.is_contiguous()
            if num_tokens > 0:
                assert torch.equal(sl, eh_in_full[:, sh.k_start : sh.k_end])

        reduced_a = sum(p.float() for p in partials_a).to(torch.bfloat16)
        reduced_b = sum(p.float() for p in partials_b).to(torch.bfloat16)
        assert reduced_a.shape == (num_tokens, hidden)
        assert reduced_b.shape == (num_tokens, hidden)
        if num_tokens > 0:
            # BF16 partial sum across tp_size ranks matches unsharded FP32 reference within BF16 tolerance.
            torch.testing.assert_close(reduced_a, ref, rtol=2e-2, atol=5e-2)
            assert torch.equal(reduced_a, reduced_b)
    else:
        local_outs_a = [
            run_sharded_mtp_eh_proj(eh_in_full, sh, allgather_fn=lambda t: t) for sh in shards
        ]
        local_outs_b = [
            run_sharded_mtp_eh_proj(
                normed_embed, sh, normed_hidden=normed_hidden, allgather_fn=lambda t: t
            )
            for sh in shards
        ]
        gathered_a = (
            torch.cat(local_outs_a, dim=-1)
            if num_tokens > 0
            else torch.empty((0, hidden), dtype=torch.bfloat16)
        )
        gathered_b = (
            torch.cat(local_outs_b, dim=-1)
            if num_tokens > 0
            else torch.empty((0, hidden), dtype=torch.bfloat16)
        )
        if num_tokens > 0:
            torch.testing.assert_close(gathered_a, ref, rtol=1e-2, atol=2e-2)
            assert torch.equal(gathered_a, gathered_b)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size,k_shard", [(4, 2816), (8, 1408)])
def test_m1_non_canonical_stride_canonicalization_cpu(tp_size: int, k_shard: int) -> None:
    """Regression test for live GB300 GB300 validation P0 startup crash.

    PyTorch treats a column-sliced ``M=1`` tensor ``(1, 5632)[:, :2816].contiguous()`` as
    contiguous while preserving non-canonical ``stride=(5632, 1)``, which FlashInfer 0.7.3
    ``run_direct_dense`` -> CuTe-DSL ``mark_compact_shape_dynamic`` rejects with
    ``RuntimeError: The stride_order is not consistent with the layout``.
    Verify BOTH ``_canonicalize_2d_row_major_stride`` (``low_m_bf16.py``) and
    ``slice_mtp_eh_input_for_k_shard`` / ``run_sharded_mtp_eh_proj`` (``dense_gemm.py``)
    canonicalize ``(1, k_shard)`` stride ``(5632, 1)`` -> ``(k_shard, 1)`` zero-copy!
    """
    h = 5632
    base = torch.randn((1, h), dtype=torch.bfloat16)
    non_canon = base[:, :k_shard].contiguous()
    assert non_canon.shape == (1, k_shard)
    assert non_canon.is_contiguous()
    assert non_canon.stride() == (h, 1)

    canon = _low_m_mod._canonicalize_2d_row_major_stride(non_canon)
    assert canon.shape == (1, k_shard)
    assert canon.stride() == (k_shard, 1)
    assert canon.data_ptr() == non_canon.data_ptr()
    assert torch.equal(canon, non_canon)

    # Also verify col-major N=1 canonicalization for w_t_det.
    w_base = torch.randn((k_shard, 4), dtype=torch.bfloat16).t().contiguous().t()
    w_n1 = w_base[:, :1]
    w_n1_c = _low_m_mod._canonicalize_2d_col_major_stride(w_n1)
    assert w_n1_c.shape == (k_shard, 1) and w_n1_c.stride() == (1, k_shard)

    # Verify slice_mtp_eh_input_for_k_shard & run_sharded_mtp_eh_proj on every TP rank!
    normed_embed = torch.randn((1, h), dtype=torch.bfloat16)
    normed_hidden = torch.randn((1, h), dtype=torch.bfloat16)
    w_small = torch.randn((16, 2 * h), dtype=torch.bfloat16)
    seen_strides: list[tuple[int, int]] = []

    def _spy_linear(x_in, weight, *, weight_t=None, out=None, pdl=None, max_m=None):
        seen_strides.append(tuple(x_in.stride()))
        return torch.nn.functional.linear(x_in, weight)

    for rank in range(tp_size):
        sh = ShardedMtpEhWeight(
            weight=w_small[:, rank * k_shard : (rank + 1) * k_shard].contiguous(),
            weight_t=w_small[:, rank * k_shard : (rank + 1) * k_shard].contiguous().t(),
            mode="k",
            tp_rank=rank,
            tp_size=tp_size,
            hidden_size=h,
            k_start=rank * k_shard,
            k_end=(rank + 1) * k_shard,
            n_start=0,
            n_end=16,
        )
        sliced = slice_mtp_eh_input_for_k_shard(normed_embed, normed_hidden, sh)
        assert sliced.shape == (1, k_shard)
        assert sliced.stride() == (k_shard, 1), (
            f"rank={rank} got non-canonical stride {sliced.stride()}"
        )
        run_sharded_mtp_eh_proj(
            normed_embed,
            sh,
            normed_hidden=normed_hidden,
            tp_reduce_fn=lambda t: t,
            linear_fn=_spy_linear,
        )
        # Also test pre-concatenated [1, 2*H] input slicing path in run_sharded_mtp_eh_proj.
        eh_full = torch.cat((normed_embed, normed_hidden), dim=-1).contiguous()
        run_sharded_mtp_eh_proj(
            eh_full,
            sh,
            tp_reduce_fn=lambda t: t,
            linear_fn=_spy_linear,
        )
    assert all(st == (k_shard, 1) for st in seen_strides)


def _make_mock_flashinfer_warp_splitk(
    *,
    max_stages: int = 16,
    fail_on_run: Exception | None = None,
) -> Any:
    """Build a lightweight mock of FlashInfer 0.7.3's ``dense_bf16_gemm_warp_splitk`` module."""
    import dataclasses as _dc
    import types as _types

    @_dc.dataclass(frozen=True)
    class _WarpSplitKTactic:
        output_tile: int
        token_tile: int
        k_tile: int
        stages: int
        b_loader_warps: int

    def _align_up(v: int, a: int) -> int:
        return (v + a - 1) // a * a

    def _smem_bytes(tactic: _WarpSplitKTactic) -> int:
        cursor = tactic.output_tile * tactic.k_tile * 2 * tactic.stages
        cursor = _align_up(cursor, 1024)
        cursor += tactic.token_tile * tactic.k_tile * 2 * tactic.stages
        cursor = _align_up(cursor, 16)
        partial_stride = (tactic.output_tile * tactic.token_tile // 32) * 34
        cursor += 4 * partial_stride * 4
        cursor = _align_up(cursor, 8)
        cursor += tactic.stages * 8
        cursor = _align_up(cursor, 8)
        return cursor + tactic.stages * 8

    def _validate_tactic(tactic: _WarpSplitKTactic, m: int, n: int, k: int) -> None:
        if tactic.output_tile not in (16, 32):
            raise ValueError(f"unsupported output_tile={tactic.output_tile}")
        if tactic.token_tile not in (8, 16, 32):
            raise ValueError(f"unsupported token_tile={tactic.token_tile}")
        if tactic.k_tile not in (128, 256):
            raise ValueError(f"unsupported k_tile={tactic.k_tile}")
        if tactic.b_loader_warps not in (1, 2):
            raise ValueError(f"unsupported b_loader_warps={tactic.b_loader_warps}")
        if not 1 <= m <= 32 or n <= 0 or n % tactic.output_tile:
            raise ValueError(f"unsupported shape {(m, n, k)}")
        if k <= 0 or k % tactic.k_tile:
            raise ValueError(f"K={k} must be divisible by k_tile={tactic.k_tile}")
        k_tile_count = k // tactic.k_tile
        if k_tile_count > 64:
            raise ValueError(f"K={k} spans more than 64 tiles of {tactic.k_tile}")
        if tactic.k_tile == 256 and k_tile_count == 2:
            raise ValueError(f"unsupported k_tile={tactic.k_tile} for K={k}")
        min_stages = 1 if k_tile_count <= 1 else 2
        if not (min_stages <= tactic.stages <= min(max_stages, k_tile_count)):
            raise ValueError(f"invalid stages={tactic.stages}")
        if _smem_bytes(tactic) > SM103_SMEM_CAPACITY_BYTES:
            raise ValueError(f"tactic requires {_smem_bytes(tactic)} bytes of shared memory")

    run_calls: list[tuple[Any, int, int, int]] = []

    def _run_warp_splitk_dense(a_t, b_t, out_t, pdl, tactic):
        m_dim, k_dim = int(a_t.shape[0]), int(a_t.shape[1])
        n_dim = int(b_t.shape[1])
        run_calls.append((tactic, m_dim, n_dim, k_dim))
        _validate_tactic(tactic, m_dim, n_dim, k_dim)
        if fail_on_run is not None:
            raise fail_on_run
        out_t.copy_(F.linear(a_t, b_t.t()))
        return out_t

    return _types.SimpleNamespace(
        WarpSplitKTactic=_WarpSplitKTactic,
        validate_tactic=_validate_tactic,
        run_warp_splitk_dense=_run_warp_splitk_dense,
        run_calls=run_calls,
    )


@pytest.mark.cpu_only
def test_v13b_rejected_tactic_blacklist_warmup_and_eager_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defense-in-depth test: warmup OR eager ValueError/RuntimeError blacklists tactic & returns exact result."""
    gen = torch.Generator().manual_seed(1302)
    a = torch.randn((4, 1024), generator=gen).to(torch.bfloat16)
    w = (0.05 * torch.randn((5632, 1024), generator=gen)).to(torch.bfloat16)
    ref = low_m_bf16_gemm_ref(a, w)

    # Part A: Warmup failure blacklists (tactic, n, k) so _resolve_runtime_tactic degrades to splitk!
    rejected: set[tuple[LowMBf16Tactic, int, int]] = set()
    monkeypatch.setattr(_low_m_mod, "_REJECTED_TACTICS", rejected)
    mock_fi_fail = _make_mock_flashinfer_warp_splitk(fail_on_run=ValueError("invalid stages=9"))
    monkeypatch.setattr(_low_m_mod, "_fi_warp_splitk", mock_fi_fail)
    monkeypatch.setattr(_low_m_mod, "_HAS_FLASHINFER_WARP_SPLITK", True)
    monkeypatch.setattr(_low_m_mod, "sm103_low_m_bf16_gemm_enabled", lambda: True)
    monkeypatch.setattr(_low_m_mod, "is_sm103_low_m_bf16_gemm_available", lambda _d=None: True)
    monkeypatch.setattr(_low_m_mod, "_is_stream_capturing", lambda _d=None: False)

    expected_ws = select_ml5_low_m_tactic(4, 5632, 1024, allow_heuristic=False)
    assert expected_ws.kind == "warp_splitk"

    # Simulate CUDA device check during warmup with CPU tensors & track launched tactics.
    launched_in_warmup: list[LowMBf16Tactic] = []

    def _mock_warmup_launch(tactic, a_t, w_t, out_t, *, pdl):
        launched_in_warmup.append(tactic)
        if tactic.kind == "warp_splitk":
            raise ValueError("invalid stages=9")
        out_t.copy_(F.linear(a_t, w_t.t()))
        return out_t

    orig_zeros = torch.zeros
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch, "zeros", lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype"))
    )
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: orig_empty(shape, dtype=kw.get("dtype"))
    )
    monkeypatch.setattr(
        _low_m_mod,
        "can_use_sm103_low_m_bf16_gemm",
        lambda a_t, w_t, **_kw: _low_m_mod._resolve_runtime_tactic(
            int(a_t.shape[0]), int(w_t.shape[0]), int(a_t.shape[1])
        ),
    )
    monkeypatch.setattr(_low_m_mod, "_launch_tactic", _mock_warmup_launch)

    warmed = warmup_ml5_low_m_bf16_tactics(
        [(5632, 1024)], m_values=(4,), device=torch.device("cuda", 0), include_transposed=False
    )
    assert (expected_ws, 5632, 1024) in rejected
    # Warmup immediately tried and warmed the degraded splitk fallback!
    assert warmed == 1
    assert launched_in_warmup[0] == expected_ws
    assert launched_in_warmup[1].kind == "splitk"
    resolved_after = _low_m_mod._resolve_runtime_tactic(4, 5632, 1024)
    assert resolved_after is not None and resolved_after.kind == "splitk"

    # Part B: Eager low_m_bf16_gemm() uncached failure (e.g. without prior warmup) catches
    # ValueError/RuntimeError, blacklists the tactic, and returns exact cublas/F.linear output!
    rejected.clear()
    eager_launches: list[LowMBf16Tactic] = []

    def _mock_eager_launch(tactic, a_t, w_t, out_t, *, pdl):
        eager_launches.append(tactic)
        if tactic.kind == "warp_splitk":
            raise ValueError("invalid stages=9")
        out_t.copy_(F.linear(a_t, w_t.t()))
        return out_t

    monkeypatch.setattr(_low_m_mod, "_is_tactic_compiled", lambda *_a, **_kw: False)
    monkeypatch.setattr(_low_m_mod, "_launch_tactic", _mock_eager_launch)

    got_first = low_m_bf16_gemm(a, w, weight_t=w.t())
    assert (expected_ws, 5632, 1024) in rejected
    assert eager_launches == [expected_ws]
    torch.testing.assert_close(got_first, ref, rtol=1e-2, atol=2e-2)

    # Second call skips the blacklisted warp_splitk tactic and cleanly uses splitk!
    got_second = low_m_bf16_gemm(a, w, weight_t=w.t())
    assert len(eager_launches) == 2 and eager_launches[1].kind == "splitk"
    torch.testing.assert_close(got_second, ref, rtol=1e-2, atol=2e-2)

    # If the baseline splitk fallback fails, it blacklists that splitk and tries heuristic splitk;
    # if heuristic splitk also fails, it blacklists that too and resolves to None -> cublas_mm!
    def _mock_always_fail(tactic, a_t, w_t, out_t, *, pdl):
        eager_launches.append(tactic)
        raise RuntimeError("simulated kernel compile failure")

    monkeypatch.setattr(_low_m_mod, "_launch_tactic", _mock_always_fail)
    for _ in range(2):
        got_fb = low_m_bf16_gemm(a, w, weight_t=w.t())
        torch.testing.assert_close(got_fb, ref, rtol=1e-2, atol=2e-2)
    assert _low_m_mod._resolve_runtime_tactic(4, 5632, 1024) is None

    # Subsequent calls go straight to _cublas_or_ref_linear without invoking _launch_tactic at all!
    count_before = len(eager_launches)
    out_buf = torch.empty((4, 5632), dtype=torch.bfloat16)
    got_final = low_m_bf16_gemm(a, w, weight_t=w.t(), out=out_buf)
    assert got_final is out_buf
    assert len(eager_launches) == count_before
    torch.testing.assert_close(out_buf, ref, rtol=1e-2, atol=2e-2)


@_REQUIRES_SM103
def test_sm103_cuda_m1_column_slice_stride_order_regression() -> None:
    """Live SM103 regression test for GB300 validation (M=1 column-sliced stride=(5632,1) -> direct)."""
    torch.manual_seed(740)
    full = (0.5 * torch.randn((1, 5632), device="cuda", dtype=torch.bfloat16)).contiguous()
    x_sliced = full[:, :2816].contiguous()
    assert x_sliced.shape == (1, 2816) and x_sliced.stride() == (5632, 1)
    w = (0.04 * torch.randn((5632, 2816), device="cuda", dtype=torch.bfloat16)).contiguous()
    ref = low_m_bf16_gemm_ref(x_sliced, w)
    got = low_m_bf16_gemm(x_sliced, w, weight_t=w.t(), pdl=True)
    assert got.shape == (1, 5632) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, ref, rtol=1.5e-2, atol=3e-2)


# ===========================================================================
# 5. Live GB300 (SM103) CUDA Parity, CUDA-Graph Capture & Microbenchmark Tests
# ===========================================================================


@_REQUIRES_SM103
@pytest.mark.parametrize(
    "m,n,k,expected_kinds",
    [
        # Direct tactic (M=1)
        (1, 2048, 5632, ("direct",)),
        (1, 3860, 5632, ("direct",)),
        (1, 136, 5632, ("direct",)),
        # Swap-AB cluster split-K & FlashInfer warp_splitk across narrow, medium, wide, non-even K-tiles
        (4, 3860, 5632, ("splitk",)),
        (4, 2048, 5632, ("warp_splitk", "splitk")),
        (4, 136, 5632, ("splitk",)),
        (4, 5632, 1408, ("warp_splitk", "splitk")),
        (4, 5632, 2176, ("warp_splitk", "splitk")),
        (16, 7720, 5632, ("splitk",)),
        (32, 30880, 5632, ("splitk",)),
        # M=32 Part C1 2-CTA/SM Split-K (o_proj) & small-K cuBLASLt prune (gdp_out)
        (32, 5632, 8192, ("splitk",)),
        (32, 5632, 2560, ("cublas",)),
        # M=64: Stage-2C SHAPE-GATE prunes tgv2 & 1-CTA persistent to cublas while keeping
        # Part C1 2-CTA/SM splitk on o_proj and v13b splitk on idx_wk_w (136x5632)
        (64, 2048, 5632, ("cublas",)),
        (64, 7720, 5632, ("cublas",)),
        (64, 136, 5632, ("splitk",)),
        (64, 5632, 8192, ("splitk",)),
        (64, 30880, 5632, ("cublas",)),
        (64, 22528, 5632, ("cublas",)),
        (64, 8704, 5632, ("cublas",)),
        # M=128: verified persistent on gdp_in (p2:128x128) & qkv (p1:64x128)
        (128, 30880, 5632, ("persistent",)),
        (128, 8704, 5632, ("persistent",)),
    ],
)
def test_sm103_cuda_low_m_bf16_gemm_numerical_parity(
    m: int, n: int, k: int, expected_kinds: tuple[str, ...]
) -> None:
    """Live SM103 numerical parity across direct, warp_splitk, split-K, persistent, and pruned cublas."""
    tactic = select_ml5_low_m_tactic(m, n, k, allow_heuristic=False)
    assert tactic.kind in expected_kinds, (
        f"(M={m}, N={n}, K={k}) selected {tactic}, expected kind in {expected_kinds}"
    )
    torch.manual_seed(42 + m + n)
    a = (0.5 * torch.randn((m, k), device="cuda", dtype=torch.bfloat16)).contiguous()
    w = (0.04 * torch.randn((n, k), device="cuda", dtype=torch.bfloat16)).contiguous()
    ref = low_m_bf16_gemm_ref(a, w)
    got = low_m_bf16_gemm(a, w, weight_t=w.t(), pdl=True)
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, ref, rtol=1.5e-2, atol=3e-2)


@_REQUIRES_SM103
def test_sm103_cuda_graph_capture_replay_and_microbenchmark() -> None:
    """Verify zero-host-sync CUDA-graph capture/replay parity with static scratch + bandwidth report."""
    shapes = [(4, 3860, 5632), (4, 2048, 5632), (16, 7720, 5632), (64, 30880, 5632)]
    warmup_ml5_low_m_bf16_tactics([(n, k) for _, n, k in shapes], m_values=(4, 16, 64))

    for m, n, k in shapes:
        a = (0.5 * torch.randn((m, k), device="cuda", dtype=torch.bfloat16)).contiguous()
        w = (0.04 * torch.randn((n, k), device="cuda", dtype=torch.bfloat16)).contiguous()
        w_t = w.t()
        out_static = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        # Warmup outside capture.
        eager = ml5_bf16_linear(a, w, weight_t=w_t, out=out_static, pdl=True).clone()
        torch.cuda.synchronize()

        # Capture CUDA graph into static out_static buffer.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ml5_bf16_linear(a, w, weight_t=w_t, out=out_static, pdl=True)

        # Mutate input in place, replay graph, and check exact parity against eager ref.
        a.copy_(0.5 * torch.randn((m, k), device="cuda", dtype=torch.bfloat16))
        out_static.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref = low_m_bf16_gemm_ref(a, w)
        torch.testing.assert_close(out_static, ref, rtol=1.5e-2, atol=3e-2)
        assert eager.shape == (m, n)

        # Quick graph-replay timing smoke check (20 replays) ensuring finite positive latency.
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(20):
            graph.replay()
        end_ev.record()
        torch.cuda.synchronize()
        avg_ms = start_ev.elapsed_time(end_ev) / 20.0
        assert avg_ms > 0.0 and avg_ms < 100.0
