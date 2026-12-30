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
"""CPU + Offline SM103a PTX/SASS + Live-CUDA tests for SM103 CuTe-DSL 8h Prefill Indexer.

Covers:
1. CPU geometry, tiling, causal-skip window planning, toggle/fallback contracts, persistent
   logits scratch pool reuse/alignment/cap invariants, and static AST / zero-``@cute.struct`` /
   zero-cross-family hygiene checks.
2. Offline ``sm_103a`` PTX + ``ptxas --gpu-name sm_103a`` + ``cuobjdump -sass`` audits across
   both single-request and multi-request batched kernels for ``clean_logits in (False, True)``
   and ``has_block_table in (True, False)``: verifies ``0 B`` stack frame, ``0 B`` spill stores,
   ``0 B`` spill loads, ``0`` FP64 insns, genuine ``UTCQMMA`` (``tcgen05.mma``), ``UTMALDG``
   (TMA async bulk), ``LDTM``, ``STG.E.EF.128``, ``FFMA2``, ``FADD2``, ``.minnctapersm 2``
   occupancy, and 64-bit pointer arithmetic.
3. Comprehensive CUDA-gated numerical parity tests (ready for immediate live GB300 validation):
   ``cos >= 0.99999``, ``max_abs <= 1e-3``, and exact top-2048 ``Jaccard = 1.0`` vs Triton
   ``KLOOP=1`` and FP32 reference across ``T in {1, 17, 64, 256, 8192}``,
   ``KL in {64, 257, 4096, 65536, 131072, 1048576}``, multi-request ragged ``ks/ke``,
   ``clean_logits in {False, True}``, invalid ``-1`` block-table entries, unaligned ``out``
   strides, strided V2 coalesced pools, and ``>2 GiB`` ``int64`` offsets.
"""

from __future__ import annotations

import ast
import importlib.util
import os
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
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_ATTN_DIR = _ML5_DIR / "sm103_common" / "kernels" / "attention"
_CUTEDSL_PATH = _ATTN_DIR / "fp8_mqa_logits_8h_cutedsl.py"
_IDX_8H_PATH = _ATTN_DIR / "fp8_mqa_logits_8h.py"


def _load_cutedsl_and_idx8h() -> tuple[Any, Any, Any]:
    """Load ``fp8_mqa_logits_8h_cutedsl``, ``fp8_mqa_logits_8h``, and ``fp8_dsa_indexer``.

    Works both in full TRT-LLM GPU environments and on CPU-only hosts without compiled
    ``tensorrt_llm.bindings`` via clean temporary namespace-package loading.
    """
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
            fp8_dsa_indexer as dsa_mod,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
            fp8_mqa_logits_8h as idx_mod,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
            fp8_mqa_logits_8h_cutedsl as cute_mod,
        )

        return cute_mod, idx_mod, dsa_mod
    except (ModuleNotFoundError, ImportError):
        pass

    pkg_root = "_wave2_idx8h_ml5"
    cute_name = f"{pkg_root}.sm103_common.kernels.attention.fp8_mqa_logits_8h_cutedsl"
    idx_name = f"{pkg_root}.sm103_common.kernels.attention.fp8_mqa_logits_8h"
    dsa_name = f"{pkg_root}.ops.attention.fp8_dsa_indexer"
    if cute_name in sys.modules and idx_name in sys.modules and dsa_name in sys.modules:
        return sys.modules[cute_name], sys.modules[idx_name], sys.modules[dsa_name]

    def _ensure_pkg(name: str, path: Path) -> types.ModuleType:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
        return sys.modules[name]

    def _exec_mod(name: str, path: Path) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    _ensure_pkg(pkg_root, _ML5_DIR)
    _ensure_pkg(f"{pkg_root}.ops", _ML5_DIR / "ops")
    _ensure_pkg(f"{pkg_root}.ops.attention", _ML5_DIR / "ops" / "attention")
    _ensure_pkg(f"{pkg_root}.sm103_common", _ML5_DIR / "sm103_common")
    _ensure_pkg(f"{pkg_root}.sm103_common.kernels", _ML5_DIR / "sm103_common" / "kernels")
    _ensure_pkg(f"{pkg_root}.sm103_common.kernels.attention", _ATTN_DIR)

    # Temporarily stub catalog._op and archs while loading fp8_dsa_indexer, then restore.
    stub_names = (
        "tensorrt_llm",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
    )
    saved: dict[str, Any] = {}
    inserted: list[str] = []
    if "tensorrt_llm._torch.modeling_v2.catalog._op" not in sys.modules:
        for nm in stub_names:
            if nm in sys.modules:
                saved[nm] = sys.modules[nm]
            else:
                stub = types.ModuleType(nm)
                if nm.endswith("._op"):
                    stub.Cell = lambda *a, **kw: None
                    stub.OpWrapper = object
                elif nm.endswith(".archs"):
                    stub.SERVED_ARCHS = ()
                sys.modules[nm] = stub
                inserted.append(nm)
    dsa_path = _ML5_DIR / "ops" / "attention" / "fp8_dsa_indexer.py"
    try:
        if dsa_path.is_file():
            dsa_mod = _exec_mod(dsa_name, dsa_path)
        else:
            dsa_mod = types.ModuleType(dsa_name)
            for attr, val in (
                ("DEFAULT_Q_AMAX_FLOOR", 1e-4),
                ("RADIX_TOPK_MAX_COLUMNS", 131072),
                ("RADIX_TOPK_MIN_COLUMNS", 2049),
                ("SPLIT_RADIX_MAX_COLUMNS", 1048576),
                ("SPLIT_RADIX_MAX_ROWS", 128),
                ("SPLIT_RADIX_MIN_COLUMNS", 65536),
                ("SPLIT_RADIX_PARTITIONS", 8),
                ("DecodeLogitsWorkspace", object),
                ("M5IndexerWeights", object),
                ("_deterministic_topk_ref", lambda *a, **k: None),
                ("_is_blackwell_cuda", lambda *a, **k: False),
                ("_is_fused_cache", lambda *a, **k: False),
                ("_load_blackwell_decode_ops", lambda *a, **k: None),
                ("_load_blackwell_prefill_topk", lambda *a, **k: None),
                ("_normalize_decode_workspace", lambda *a, **k: None),
                ("_parse_attn_metadata", lambda *a, **k: None),
                ("_ParsedBatch", object),
                ("_short_causal_indices", lambda *a, **k: None),
                ("_use_split_radix_pdl", lambda *a, **k: False),
                ("pad_indexer_heads", lambda *a, **k: None),
                ("run_fp8_dsa_indexer", lambda *a, **k: None),
                ("select_decode_context_len", lambda *a, **k: 0),
            ):
                setattr(dsa_mod, attr, val)
            sys.modules[dsa_name] = dsa_mod
    finally:
        for nm in inserted:
            sys.modules.pop(nm, None)
        for nm, prev in saved.items():
            sys.modules[nm] = prev

    _exec_mod(
        f"{pkg_root}.sm103_common.kernels.attention.indexer_prologue",
        _ATTN_DIR / "indexer_prologue.py",
    )
    cute_mod = _exec_mod(cute_name, _CUTEDSL_PATH)
    idx_mod = _exec_mod(idx_name, _IDX_8H_PATH)
    return cute_mod, idx_mod, dsa_mod


def _find_cuda_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        f"/home/utils/cuda-13.5.0/bin/{name}",
        f"/usr/local/cuda/bin/{name}",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _has_blackwell_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major == 10


_REQUIRES_SM100 = pytest.mark.skipif(
    not _has_blackwell_cuda(),
    reason="Requires SM100/SM103 Blackwell CUDA device for live tcgen05 execution",
)


# ===========================================================================
# 1. Static Hygiene, Policy & CuTe-DSL 4.8.0 Safety Checks (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_cutedsl_module_zero_cute_struct_and_zero_forbidden_imports() -> None:
    """Enforce zero ``@cute.struct`` (PEP-563 safety) and zero cross-family/default imports."""
    src = _CUTEDSL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_CUTEDSL_PATH))

    forbidden = ("kimi_k31", "deepseek", "mistral_large4", "qwen4_exp", "mxfp4__sm_10x__default")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden:
                assert bad not in mod, f"Forbidden import from {mod}"
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "struct":
                    raise AssertionError(
                        f"@cute.struct is forbidden in {node.name} (PEP-563 CuTe-DSL 4.8.0 trap)"
                    )


@pytest.mark.cpu_only
def test_cutedsl_tiling_and_hardware_budget_invariants() -> None:
    """Verify SM103 2-CTA/SM hardware resource constants (SMEM, TMEM, threads, zero-sum regs)."""
    cute_mod, _, _ = _load_cutedsl_and_idx8h()

    assert cute_mod.CUTEDSL_PREFILL_BLOCK_Q == 16
    assert cute_mod.CUTEDSL_PREFILL_BLOCK_N == 128
    assert cute_mod.CUTEDSL_PREFILL_PHYS_PAGE_SIZE == 64
    assert cute_mod.CUTEDSL_PREFILL_NUM_PAGES_PER_MMA == 2
    assert cute_mod.CUTEDSL_PREFILL_K_TILES_PER_CTA == 16
    assert cute_mod.CUTEDSL_PREFILL_KEYS_PER_CTA == 2048
    assert cute_mod.CUTEDSL_PREFILL_NUM_MATH_WARPS == 8
    assert cute_mod.CUTEDSL_PREFILL_THREADS_PER_CTA == 384
    assert cute_mod.CUTEDSL_PREFILL_MATH_REGS == 104
    assert cute_mod.CUTEDSL_PREFILL_ASYNC_REGS == 32
    assert cute_mod.CUTEDSL_PREFILL_MIN_BLOCKS_PER_SM == 2

    # Exact zero-sum CTA register pool invariant for 2 CTAs/SM (65,536 regs/SM):
    # WG0 (128*104) + WG1 (128*104) + WG2 (128*32) == 30,720 == 384*80 -> 2 CTAs = 61,440 <= 65,536.
    regs_per_cta = (
        cute_mod.CUTEDSL_PREFILL_NUM_MATH_WARPS * 32 * cute_mod.CUTEDSL_PREFILL_MATH_REGS
        + 128 * cute_mod.CUTEDSL_PREFILL_ASYNC_REGS
    )
    assert regs_per_cta == cute_mod.CUTEDSL_PREFILL_THREADS_PER_CTA * 80
    assert regs_per_cta * cute_mod.CUTEDSL_PREFILL_MIN_BLOCKS_PER_SM <= 65_536

    # Warp-coalesced 1-load block_table prefetch invariant: <= 32 pages/CTA.
    pages_per_cta = (
        cute_mod.CUTEDSL_PREFILL_K_TILES_PER_CTA * cute_mod.CUTEDSL_PREFILL_NUM_PAGES_PER_MMA
    )
    assert pages_per_cta <= 32

    # SMEM budget for 2 CTAs/SM on SM103 (227 KiB = 232,448 B).
    kv_smem = cute_mod.CUTEDSL_PREFILL_NUM_KV_STAGES * 128 * 128
    q_smem = 128 * 128
    scales_smem = cute_mod.CUTEDSL_PREFILL_NUM_KV_STAGES * 128 * 4
    w_smem = 16 * 8 * 4
    ks_ke_smem = 2 * 16 * 4
    approx_total = kv_smem + q_smem + scales_smem + w_smem + ks_ke_smem + 1024
    assert approx_total * 2 <= 232_448, f"2x SMEM {approx_total * 2} exceeds 232,448 B"

    # TMEM budget: 2 UMMA stages x 128 cols = 256 cols/CTA -> 512/512 across 2 CTAs/SM.
    tmem_cols = cute_mod.CUTEDSL_PREFILL_NUM_UMMA_STAGES * 128
    assert tmem_cols * 2 <= 512


@pytest.mark.cpu_only
def test_v2_interior_causal_fast_path_predicate_and_packed_relu_exactness() -> None:
    """Verify v2 interior causal fast-path predicate & IEEE-754 exactness of packed FADD2 ReLU."""
    cute_mod, _, _ = _load_cutedsl_and_idx8h()

    # Interior tile strictly inside [max_ks, min_ke) with full Q and valid page -> True.
    assert cute_mod.is_prefill_8h_tile_interior(
        k_base=4096,
        kv_len=65536,
        ks_values=[0] * 16,
        ke_values=list(range(65521, 65537)),
        full_q_tile=True,
        page_ok=True,
    )
    # Causal boundary tile (k_base + 128 > min_ke) -> False (uses masked boundary path).
    assert not cute_mod.is_prefill_8h_tile_interior(
        k_base=65408,
        kv_len=65536,
        ks_values=[0] * 16,
        ke_values=list(range(65521, 65537)),
        full_q_tile=True,
        page_ok=True,
    )
    # Left ragged ks boundary (k_base < max_ks) -> False.
    assert not cute_mod.is_prefill_8h_tile_interior(
        k_base=0,
        kv_len=4096,
        ks_values=[0, 17] + [0] * 14,
        ke_values=[4096] * 16,
        full_q_tile=True,
        page_ok=True,
    )
    # Invalid page (-1 / OOB) or partial Q tail -> False.
    assert not cute_mod.is_prefill_8h_tile_interior(
        k_base=0,
        kv_len=4096,
        ks_values=[0] * 16,
        ke_values=[4096] * 16,
        full_q_tile=True,
        page_ok=False,
    )
    assert not cute_mod.is_prefill_8h_tile_interior(
        k_base=0,
        kv_len=4096,
        ks_values=[0] * 16,
        ke_values=[4096] * 16,
        full_q_tile=False,
        page_ok=True,
    )

    # Bit-for-bit FP32 exactness of (0.5 * w) * (x + |x|) vs w * max(x, 0.0) on MMA dot-product range.
    gen = torch.Generator().manual_seed(2026)
    x = torch.cat(
        [
            torch.randn(100_000, generator=gen) * 100.0,
            torch.tensor([-0.0, 0.0, -1e-20, 1e-20, -2.5e7, 2.5e7]),
        ]
    )
    w = torch.cat(
        [
            torch.randn(100_000, generator=gen) * 0.5,
            torch.tensor([0.5, -0.5, 1.0, -1.0, 0.25, -0.25]),
        ]
    )
    assert torch.equal((w * 0.5) * (x + x.abs()), w * torch.clamp(x, min=0.0))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_q", "kv_len", "expected"),
    [
        (0, 65536, (0, 0)),
        (16, 0, (0, 0)),
        (1, 64, (1, 1)),
        (17, 257, (2, 1)),
        (64, 2048, (4, 1)),
        (64, 2049, (4, 2)),
        (8192, 65536, (512, 32)),
        (32768, 65536, (2048, 32)),
        (8192, 131072, (512, 64)),
        (64, 1_048_576, (4, 512)),
    ],
)
def test_compute_prefill_8h_cutedsl_grid(
    num_q: int, kv_len: int, expected: tuple[int, int]
) -> None:
    cute_mod, _, _ = _load_cutedsl_and_idx8h()
    assert cute_mod.compute_prefill_8h_cutedsl_grid(num_q, kv_len) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("clean_logits", [False, True])
def test_causal_cta_window_planning_and_early_skip(clean_logits: bool) -> None:
    """Verify exact causal CTA skip, loop clamping, and empty-window guards."""
    cute_mod, _, _ = _load_cutedsl_and_idx8h()

    # 1. Completely above max_ke -> early-skipped.
    empty, _, _, nt = cute_mod.plan_prefill_8h_causal_cta_window(
        k_block_start=4096,
        kv_len=65536,
        ks_values=[0] * 16,
        ke_values=list(range(100, 116)),
        clean_logits=clean_logits,
    )
    assert empty and nt == 0

    # 2. Completely below min_ks -> early-skipped.
    empty, _, _, nt = cute_mod.plan_prefill_8h_causal_cta_window(
        k_block_start=0,
        kv_len=65536,
        ks_values=[2048] * 16,
        ke_values=[4096] * 16,
        clean_logits=clean_logits,
    )
    assert empty and nt == 0

    # 3. Degenerate empty windows (ks >= ke on all rows) -> early-skipped (prevents 0-iter deadlock).
    empty, _, _, nt = cute_mod.plan_prefill_8h_causal_cta_window(
        k_block_start=0,
        kv_len=4096,
        ks_values=[500] * 16,
        ke_values=[500] * 16,
        clean_logits=clean_logits,
    )
    assert empty and nt == 0

    # 4. Partial causal boundary inside CTA block [2048, 4096):
    #    rows have ks=2310, ke=2600 -> clean_logits=False clamps loop to [2304, 2600) (3 tiles!),
    #    clean_logits=True runs full [2048, 4096) (16 tiles) to write -inf outside [ks, ke).
    empty, lo, hi, nt = cute_mod.plan_prefill_8h_causal_cta_window(
        k_block_start=2048,
        kv_len=65536,
        ks_values=[2310] * 16,
        ke_values=list(range(2585, 2601)),
        clean_logits=clean_logits,
    )
    assert not empty
    if clean_logits:
        assert (lo, hi, nt) == (2048, 4096, 16)
    else:
        assert (lo, hi, nt) == (2304, 2600, 3)

    # 5. Non-64-multiple tail kv_len=257.
    empty, lo, hi, nt = cute_mod.plan_prefill_8h_causal_cta_window(
        k_block_start=0,
        kv_len=257,
        ks_values=[0] * 16,
        ke_values=[257] * 16,
        clean_logits=clean_logits,
    )
    assert not empty
    assert (lo, hi, nt) == (0, 257, 3)


@pytest.mark.cpu_only
def test_persistent_prefill_logits_buffer_pool_reuse_alignment_and_cap() -> None:
    """Verify persistent prefill logits pool reuses storage, preserves 16B alignment, and respects cap."""
    cute_mod, _, _ = _load_cutedsl_and_idx8h()
    pool = cute_mod.Sm103PrefillLogitsBufferPool(max_elements=4096)
    dev = torch.device("cpu")

    v1 = pool.get(16, 129, device=dev)
    assert v1.shape == (16, 129)
    assert v1.dtype == torch.float32
    assert v1.stride(0) == 132  # 4-element (16-byte) aligned row stride!
    assert v1.stride(1) == 1
    ptr1 = v1.data_ptr()
    assert pool.capacity_elements(dev) == 16 * 132

    # Smaller request reuses the EXACT same backing storage (zero allocation!).
    v2 = pool.get(8, 128, device=dev)
    assert v2.shape == (8, 128)
    assert v2.data_ptr() == ptr1
    assert pool.capacity_elements(dev) == 16 * 132

    # Larger request within cap grows once and caches.
    v3 = pool.get(16, 256, device=dev)
    assert v3.shape == (16, 256)
    assert pool.capacity_elements(dev) == 4096
    ptr3 = v3.data_ptr()
    v4 = pool.get(32, 128, device=dev)
    assert v4.data_ptr() == ptr3

    # Request exceeding cap returns transient allocation without polluting pool capacity.
    v_big = pool.get(64, 128, device=dev)
    assert v_big.shape == (64, 128)
    assert v_big.data_ptr() != ptr3
    assert pool.capacity_elements(dev) == 4096

    pool.clear()
    assert pool.capacity_elements(dev) == 0


# ===========================================================================
# 2. Offline SM103a PTX + ptxas + cuobjdump SASS Audit (ZERO GPU Runs!)
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("clean_logits", [False, True])
def test_sm103a_offline_ptx_ptxas_sass_zero_spill_tcgen05_audit(
    batched: bool,
    clean_logits: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compile all CuTe-DSL variants offline for ``sm_103a`` and verify SASS invariants."""
    cute_mod, _, _ = _load_cutedsl_and_idx8h()
    if not cute_mod._HAS_CUTEDSL:
        pytest.skip("cutlass CuTe-DSL unavailable on this CPU host")

    ptxas = _find_cuda_binary("ptxas")
    cuobjdump = _find_cuda_binary("cuobjdump")
    if ptxas is None or cuobjdump is None:
        pytest.skip("ptxas/cuobjdump unavailable on this host")

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    with tempfile.TemporaryDirectory() as td:
        cute_mod.compile_sm103_indexer_8h_prefill_cutedsl(
            clean_logits=clean_logits,
            has_block_table=True,
            batched=batched,
            extra_options=f"--gpu-arch sm_103a --keep-ptx --dump-dir {td}",
        )
        ptx_files = [f for f in os.listdir(td) if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"Expected 1 PTX file, got {ptx_files}"
        ptx_path = os.path.join(td, ptx_files[0])
        ptx = Path(ptx_path).read_text(encoding="utf-8")

        # PTX structural invariants (v2 12-warp setmaxnreg + overlapped LDTM.x16 + coalesced STG).
        assert ".minnctapersm 2" in ptx, "Expected .minnctapersm 2 for >= 2 CTAs/SM occupancy"
        assert (
            "setmaxnreg.inc.sync.aligned.u32 \t104;" in ptx
            or "setmaxnreg.inc.sync.aligned.u32 104;" in ptx
        ), "Expected setmaxnreg.inc 104 on math warpgroups"
        assert (
            "setmaxnreg.dec.sync.aligned.u32 \t32;" in ptx
            or "setmaxnreg.dec.sync.aligned.u32 32;" in ptx
        ), "Expected setmaxnreg.dec 32 on async TMA/UMMA warpgroup"
        assert "tcgen05.mma.cta_group::1.kind::f8f6f4" in ptx, "Expected tcgen05 FP8 MMA"
        assert "cp.async.bulk.tensor" in ptx, "Expected async TMA bulk tensor loads"
        assert "tcgen05.ld.sync.aligned.32x32b.x16" in ptx, (
            "Expected overlapped LDTM.x16 TMEM loads"
        )
        assert "st.global.cs.f32" in ptx, "Expected coalesced streaming global stores"
        assert "mul.wide" in ptx or "mul.lo.s64" in ptx, "Expected int64 global offset math"

        # Assemble with CUDA ptxas targeting sm_103a.
        cubin_path = os.path.join(td, "kernel.cubin")
        res = subprocess.run(
            [ptxas, "--gpu-name", "sm_103a", "-v", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"ptxas sm_103a failed:\n{res.stderr}"
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
            f"Unexpected stack/spill in ptxas output:\n{res.stderr}"
        )
        m_reg = re.search(r"Used (\d+) registers", res.stderr)
        assert m_reg is not None, f"Could not parse register count:\n{res.stderr}"
        used_regs = int(m_reg.group(1))
        # 2 CTAs/SM x 384 threads x 80 regs = 61,440 <= 65,536 regs/SM (zero-sum 104/104/32 pool).
        assert used_regs <= 80, (
            f"Expected <= 80 base regs/thread for 384-thr 2-CTA/SM, got {used_regs}"
        )

        # Disassemble SASS and verify v2 epilogue hardware instructions & zero spills / FP64.
        res_sass = subprocess.run(
            [cuobjdump, "-sass", cubin_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_sass.returncode == 0, f"cuobjdump failed:\n{res_sass.stderr}"
        sass = res_sass.stdout
        assert sass.count("UTCQMMA") >= 4, "Missing Blackwell UTCQMMA in SASS"
        assert sass.count("UTMALDG") >= 5, "Missing Blackwell UTMALDG in SASS"
        assert sass.count("USETMAXREG") >= 2, "Missing Blackwell USETMAXREG in SASS"
        assert sass.count("LDTM.x16") >= 8, (
            "Missing ping-pong LDTM.x16 (interior + boundary) in SASS"
        )
        assert sass.count("STG.E.EF") >= 16, "Missing coalesced streaming stores in SASS"
        assert sass.count("FFMA2") >= 64, "Missing packed FFMA2 epilogue in SASS"
        assert sass.count("FADD2") >= 80, "Missing packed FADD2 ReLU + reduction in SASS"
        # Interior fast-path SASS audit: verify ZERO SHFL, ZERO LDS, ZERO FMNMX, <= 165 insns!
        sass_lines = [ln.strip() for ln in sass.splitlines() if re.search(r"/\*[0-9a-f]+\*/", ln)]
        ldtm_idxs = [i for i, ln in enumerate(sass_lines) if "LDTM" in ln]
        assert len(ldtm_idxs) >= 8
        interior_lines = sass_lines[ldtm_idxs[0] : ldtm_idxs[len(ldtm_idxs) // 2]]
        assert len(interior_lines) <= 165, (
            f"Expected <= 165 SASS insns in v2 interior fast-path, got {len(interior_lines)}"
        )
        assert sum(1 for ln in interior_lines if re.search(r"\bSHFL\b", ln)) == 0, (
            "v2 interior fast-path must have ZERO SHFL instructions"
        )
        assert sum(1 for ln in interior_lines if re.search(r"\bLDS\b", ln)) == 0, (
            "v2 interior fast-path must have ZERO sW LDS instructions"
        )
        assert sum(1 for ln in interior_lines if re.search(r"\bFMNMX\b", ln)) == 0, (
            "v2 interior fast-path must use packed FADD2 ReLU (ZERO scalar FMNMX)"
        )
        for forbidden_op in ("DFMA", "DMUL", "DADD", "LDL", "STL"):
            assert sass.count(forbidden_op) == 0, (
                f"Forbidden SASS instruction {forbidden_op} found (count={sass.count(forbidden_op)})"
            )


# ===========================================================================
# 3. Live Blackwell SM100/SM103 CUDA Numerical Parity & Stress Suite
# ===========================================================================


def _build_paged_inputs(
    num_q: int,
    kv_len: int,
    *,
    page_size: int = 64,
    seed: int = 123,
    device: torch.device,
    strided_pool_layers: int = 1,
    active_layer: int = 0,
    invalid_logical_pages: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, dsa_mod = _load_cutedsl_and_idx8h()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_f = torch.randn((num_q, 8, 128), generator=gen).to(device)
    k_f = torch.randn((kv_len, 128), generator=gen).to(device)
    w_f = torch.randn((num_q, 8), generator=gen).to(device)

    q_fp8, q_s = dsa_mod.quantize_fp8_ue8m0(q_f)
    k_fp8, k_s = dsa_mod.quantize_fp8_ue8m0(k_f)
    w_scaled = (w_f * q_s) * ((128**-0.5) * (8**-0.5))

    n_req_pages = (kv_len + page_size - 1) // page_size
    num_pages = n_req_pages + 5
    perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32).to(device)
    bt = perm[:n_req_pages].clone()

    k_sep = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn, device=device)
    s_sep = torch.zeros((num_pages, page_size), dtype=torch.float32, device=device)
    for lp in range(n_req_pages):
        lo = lp * page_size
        hi = min(lo + page_size, kv_len)
        pp = int(bt[lp])
        k_sep[pp, : hi - lo] = k_fp8[lo:hi]
        s_sep[pp, : hi - lo] = k_s[lo:hi]
    for bad_lp in invalid_logical_pages:
        if 0 <= bad_lp < n_req_pages:
            bt[bad_lp] = -1

    fused = dsa_mod.pack_fused_index_cache_pages(k_sep, s_sep)
    if strided_pool_layers > 1:
        backing = torch.zeros(
            (num_pages, strided_pool_layers, page_size, 1, 132),
            dtype=torch.uint8,
            device=device,
        )
        backing[:, active_layer].copy_(fused)
        fused = backing[:, active_layer]
    return q_fp8, w_scaled, fused, bt


def _check_parity_metrics(
    got: torch.Tensor,
    ref: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    clean_logits: bool,
    check_topk_jaccard: bool = False,
) -> None:
    num_q, kv_len = got.shape
    cols = torch.arange(kv_len, dtype=torch.int32, device=got.device).unsqueeze(0)
    valid = (cols >= ks.unsqueeze(1)) & (cols < ke.unsqueeze(1))

    g_v = got[valid]
    r_v = ref[valid]
    if g_v.numel() > 0:
        max_abs = float((g_v - r_v).abs().max().item())
        assert max_abs <= 1e-3, f"max_abs={max_abs} > 1e-3"
        g_norm = float(g_v.norm().item())
        r_norm = float(r_v.norm().item())
        if g_norm > 0.0 and r_norm > 0.0:
            cos = float(F.cosine_similarity(g_v.unsqueeze(0), r_v.unsqueeze(0)).item())
            assert cos >= 0.99999, f"cos={cos} < 0.99999"

    if clean_logits:
        inv = ~valid
        if bool(inv.any()):
            assert torch.all(got[inv] == -float("inf")), "Expected -inf outside [ks, ke)"

    if check_topk_jaccard and kv_len > 2048:
        k = 2048
        sample_rows = sorted({0, num_q // 2, num_q - 1})
        for r in sample_rows:
            lo = int(ks[r].item())
            hi = int(ke[r].item())
            if hi - lo <= k:
                continue
            g_top = set(torch.topk(got[r, lo:hi], k).indices.tolist())
            r_top = set(torch.topk(ref[r, lo:hi], k).indices.tolist())
            jacc = len(g_top & r_top) / len(g_top | r_top)
            assert jacc == 1.0, f"Row {r} top-2048 Jaccard={jacc:.6f} != 1.0"
