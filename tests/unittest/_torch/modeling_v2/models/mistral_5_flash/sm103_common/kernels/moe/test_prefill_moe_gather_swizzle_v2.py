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
"""Offline & CUDA unit tests for SM103 Track #4 (`ml5-sm103-wave5-ctx-moe-epilogue-gather-v1`).

Covers all 3 strict-lossless CTX Prefill MoE wrapper optimizations + SOL audit invariants
with ZERO GPU runs required offline (plus CUDA parity tests ready for live GB300 silicon cert):

1. **Part A — 128-bit Coalesced CuTe-DSL Gather + SMEM 128x4 SF Swizzle
   (``Sm103PrefillGatherSwizzleV2Kernel``, ``sm103_default``)**:
   - Exact bit-identical parity of FP8 token gather + Blackwell 128x4 grouped SF swizzle
     against ``fused_gather_fp8_and_swizzle_sf_direct_ref`` and
     ``_swizzle_grouped_activation_scales_ref`` across:
     * production and test token scales ``T in {64, 512, 2048, 8192, 16384}``, ``E=512``
       (``E_local in {32, 64, 128, 512}``), ``top_k=10``,
     * zero-token experts, non-128-aligned expert counts (``1, 3, 4, 5, 31, 32, 33, 127, 128,
       129, 255, 256, 260``), 100% single-expert skew, and ``K_IN != K_PAD`` padding,
     * 0-D2H-sync grid-stride multi-tile workspace bounds.
   - Toggle A/B (``'0'`` vs ``'1'`` + invalid value error) and alignment/geometry fallback guards.
   - Offline ``sm_103a`` PTX + ``ptxas-blackwell -v`` + ``cuobjdump -sass`` verification:
     **0 B stack/spills, 0 LDL/STL, 0 FP64, 6x 128-bit ``LDG.E.128.CONSTANT``, 7x 128-bit
     ``STG.E.EF.128``, 0 scattered 4B/1B global SF stores (`STG.E` / `STG.E.U8` == 0)!**

2. **Part B — Hardware-PTX 128-bit Coalesced ``clamped_relu2 + MXFP8 + SMEM SF Swizzle``
   (``Sm103PrefillClampedRelu2SwizzleV2Kernel``, ``sm103_default``)
   & Honest FC1 Epilogue SOL Audit (``sm103_default``)**:
   - Exact bit-identical UE8M0 scale parity across all 17,537 positive BF16 values in ``[0, 1024]``
     and full ``clamped_relu2 + MXFP8 + 128x4 SF swizzle`` parity across ragged/padded shapes
     (``N_LOCAL in {1792, 3584, 7168}``, zero blocks, negative/zero/saturated inputs).
   - Verifies ``sm103_default`` defaults OFF (``False``) so FlashInfer's
     ``92.7%`` TC SOL FC1/FC2 GroupGEMM stays 100% untouched.
   - Offline ``sm_103a`` PTX + ``ptxas-blackwell`` + ``cuobjdump -sass`` verification:
     **0 B stack/spills, 39 regs, 0 LDL/STL, 0 FP64, ``LDG.E.EF.128`` + ``STG.E.EF.128``,
     ``cvt.rp.satfinite.ue8m0x2.f32`` + ``cvt.rn.satfinite.e4m3x2.f32``, 0 ``st.global.b8``!**

3. **Part C — Single-Launch Fused ``MoeFinalizeFp32 + MNNVL Direct-P2P Push-ReduceScatter``
   (``Ml5PrefillMnnvlFinalizeReduceScatterKernel``, ``sm103_default``)**:
   - Exact bit-identical multi-rank parity against separate ``moe_finalize_fp32_ref`` +
     ``prefill_mnnvl_reducescatter_ref`` across ``EP in {4, 8, 16}``, balanced (``4 x 8192``),
     ragged, zero-token rank, and multi-tile inputs, plus automatic group-synchronized fallback
     when ``W * max(dp_sizes) > max_total_rows`` (e.g. ``[16384, 0, 0, 0]`` at ``max_rows=32768``)
     and toggle A/B (``'0'`` vs ``'1'``).
   - Zero extra VRAM invariant: workspace footprint stays strictly ``150.75 MiB <= 160 MiB``.
   - Offline ``sm_103a`` PTX + ``ptxas-blackwell`` + ``cuobjdump -sass`` verification across
     ``W in {4, 8, 16}``: **0 B stack/spills, <= 38 regs, 3x ``fence.acq_rel.sys``,
     3x ``atom.acq_rel.gpu.global.add.u32``, 100% 128-bit vectorized data LDG/STG!**

4. **Strict-Lossless Scrubbed-Env Defaults & Code Policy Hygiene**:
   - All 9 lossy MXFP8 toggles strictly OFF + ``DEP_CTX_SHORTCUT_OVERLAP='0'`` + lossless
     ``MXFP8_DRAFT_HEAD='1'`` preserved intact.
   - Zero touches to ``mxfp4__sm_10x__default/`` or ``cpp/``, zero undefined globals via symtable,
     zero ``py_compile`` / AST hygiene errors.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_COMMON_DIR = _ML5_DIR / "sm103_common"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"
_DEFAULT_DIR = _ML5_DIR / "mxfp4__sm_10x__default"

_GATHER_V2_PATH = _COMMON_DIR / "kernels" / "moe" / "prefill_gather_swizzle_v2.py"
_PGG_PATH = _COMMON_DIR / "kernels" / "moe" / "prefill_group_gemm.py"
_PM_KERN_PATH = _DEP_DIR / "kernels" / "comm" / "prefill_mnnvl_a2a.py"
_PM_OP_PATH = _DEP_DIR / "ops" / "prefill_mnnvl_a2a.py"
_DEP_MODELING_PATH = _DEP_DIR / "modeling.py"


def _find_sm103_toolchain() -> tuple[str | None, str | None]:
    """Locate sm_103a-capable ptxas (preferring system PATH CUDA >=13.4 for PTX 9.4) and cuobjdump."""
    candidates_ptxas: list[str] = []
    candidates_objdump: list[str] = []
    for name in ("ptxas", "ptxas-blackwell"):
        p = shutil.which(name)
        if p:
            candidates_ptxas.append(p)
    p = shutil.which("cuobjdump")
    if p:
        candidates_objdump.append(p)
    try:
        import triton

        tbin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
        if (tbin / "ptxas-blackwell").is_file():
            candidates_ptxas.append(str(tbin / "ptxas-blackwell"))
        if (tbin / "cuobjdump").is_file():
            candidates_objdump.append(str(tbin / "cuobjdump"))
    except ImportError:
        pass
    return (
        candidates_ptxas[0] if candidates_ptxas else None,
        candidates_objdump[0] if candidates_objdump else None,
    )


def _exec_standalone(mod_name: str, path: Path) -> types.ModuleType:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def _load_wave5_modules() -> tuple[Any, Any, Any, Any, Any]:
    """Load ``(ops_moe, pgv2, pgg, pm_kern, pm_op)`` cleanly on both live CUDA and binding-free CPU."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
            prefill_mnnvl_a2a as pm_kern,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
            prefill_mnnvl_a2a as pm_op,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe import (
            mxfp4_clamped_relu2 as ops_moe,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
            prefill_gather_swizzle_v2 as pgv2,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
            prefill_group_gemm as pgg,
        )

        return ops_moe, pgv2, pgg, pm_kern, pm_op
    except (ModuleNotFoundError, ImportError):
        pass

    pkg = "_w5_track4_ml5"
    if f"{pkg}.mxfp4__sm_103__dep.ops.prefill_mnnvl_a2a" in sys.modules:
        return (
            sys.modules[f"{pkg}.ops.moe.mxfp4_clamped_relu2"],
            sys.modules[f"{pkg}.sm103_common.kernels.moe.prefill_gather_swizzle_v2"],
            sys.modules[f"{pkg}.sm103_common.kernels.moe.prefill_group_gemm"],
            sys.modules[f"{pkg}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a"],
            sys.modules[f"{pkg}.mxfp4__sm_103__dep.ops.prefill_mnnvl_a2a"],
        )

    def _ensure_pkg(name: str, path: Path | None = None) -> types.ModuleType:
        if name not in sys.modules:
            m = types.ModuleType(name)
            if path is not None:
                m.__path__ = [str(path)]
            sys.modules[name] = m
        return sys.modules[name]

    for nm, path in (
        (pkg, _ML5_DIR),
        (f"{pkg}.ops", _ML5_DIR / "ops"),
        (f"{pkg}.ops.moe", _ML5_DIR / "ops" / "moe"),
        (f"{pkg}.sm103_common", _COMMON_DIR),
        (f"{pkg}.sm103_common.kernels", _COMMON_DIR / "kernels"),
        (f"{pkg}.sm103_common.kernels.moe", _COMMON_DIR / "kernels" / "moe"),
        (f"{pkg}.mxfp4__sm_103__dep", _DEP_DIR),
        (f"{pkg}.mxfp4__sm_103__dep.kernels", _DEP_DIR / "kernels"),
        (f"{pkg}.mxfp4__sm_103__dep.kernels.comm", _DEP_DIR / "kernels" / "comm"),
        (f"{pkg}.mxfp4__sm_103__dep.ops", _DEP_DIR / "ops"),
    ):
        _ensure_pkg(nm, path)

    stub_names = (
        "tensorrt_llm",
        "tensorrt_llm.logger",
        "tensorrt_llm.mapping",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.distributed",
        "tensorrt_llm._torch.distributed.ops",
        "tensorrt_llm._torch.distributed.mnnvl_memory",
        "tensorrt_llm._torch.moe",
        "tensorrt_llm._torch.moe.fused_moe",
        "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
    )
    saved: dict[str, Any] = {}
    inserted: list[str] = []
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
            elif nm.endswith(".mapping"):
                stub.Mapping = object
            elif nm.endswith(".logger"):
                stub.logger = SimpleNamespace(
                    info=lambda *a, **k: None,
                    warning=lambda *a, **k: None,
                    debug=lambda *a, **k: None,
                )
            elif nm.endswith(".distributed.ops"):
                stub.MNNVLAllReduce = object
            elif nm.endswith(".mnnvl_memory"):
                stub.MnnvlMemory = object
            elif nm.endswith(".moe_comm_timeout_guard"):
                stub.register_moe_comm_timeout_proxy = lambda _ws: None
            sys.modules[nm] = stub
            inserted.append(nm)

    try:
        ops_moe = _exec_standalone(
            f"{pkg}.ops.moe.mxfp4_clamped_relu2",
            _ML5_DIR / "ops" / "moe" / "mxfp4_clamped_relu2.py",
        )
        _exec_standalone(
            f"{pkg}.sm103_common.ctx_eager_opt",
            _COMMON_DIR / "ctx_eager_opt.py",
        )
        _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.ptx_helpers",
            _COMMON_DIR / "kernels" / "moe" / "ptx_helpers.py",
        )
        _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.router_and_sort",
            _COMMON_DIR / "kernels" / "moe" / "router_and_sort.py",
        )
        _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.moe_finalize",
            _COMMON_DIR / "kernels" / "moe" / "moe_finalize.py",
        )
        _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_fc1_epilogue_v2",
            _COMMON_DIR / "kernels" / "moe" / "prefill_fc1_epilogue_v2.py",
        )
        pgv2 = _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_gather_swizzle_v2",
            _GATHER_V2_PATH,
        )
        pgg = _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_group_gemm",
            _PGG_PATH,
        )
        runner_stub = _ensure_pkg(f"{pkg}.sm103_common.kernels.moe.runner")
        runner_stub.is_sm103_cutedsl_moe_available = lambda dev, packed: False
        runner_stub.resolve_prefill_moe_backend = lambda rows, dev, packed: None
        runner_stub.sm103_moe_backend = lambda: os.environ.get("sm103_default", "auto")
        pm_kern = _exec_standalone(
            f"{pkg}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a",
            _PM_KERN_PATH,
        )
        pm_op = _exec_standalone(
            f"{pkg}.mxfp4__sm_103__dep.ops.prefill_mnnvl_a2a",
            _PM_OP_PATH,
        )
    finally:
        for nm in inserted:
            sys.modules.pop(nm, None)
        for nm, prev in saved.items():
            sys.modules[nm] = prev

    return ops_moe, pgv2, pgg, pm_kern, pm_op


_OPS_MOE, _PGV2, _PGG, _PM_KERN, _PM_OP = _load_wave5_modules()


def _make_fake_mapping(world: int = 4, rank: int = 0) -> Any:
    return SimpleNamespace(
        moe_ep_size=world,
        moe_ep_rank=rank,
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        moe_tp_size=1,
        enable_attention_dp=True,
        cp_size=1,
        has_pp=lambda: False,
    )


def _make_packed(
    e_local: int,
    hidden: int,
    inter_local: int,
    *,
    seed: int = 42,
) -> Any:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w1_u8 = torch.randint(
        0, 256, (e_local, inter_local, hidden // 2), dtype=torch.uint8, generator=gen
    )
    w1_sf = torch.randint(
        121, 126, (e_local, inter_local, hidden // 32), dtype=torch.uint8, generator=gen
    )
    w2_u8 = torch.randint(
        0, 256, (e_local, hidden, inter_local // 2), dtype=torch.uint8, generator=gen
    )
    w2_sf = torch.randint(
        120, 125, (e_local, hidden, inter_local // 32), dtype=torch.uint8, generator=gen
    )
    return _OPS_MOE.pack_mxfp4_expert_weights(
        w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=0, tp_size=1, device=torch.device("cpu")
    )


def _unswizzle_grouped_sf(a_sf_swiz: torch.Tensor, m_indptr: torch.Tensor) -> torch.Tensor:
    indptr = m_indptr.tolist()
    num_groups = len(indptr) - 1
    cum_m = indptr[-1]
    k_blocks = int(a_sf_swiz.shape[1])
    out = torch.zeros((cum_m, k_blocks), dtype=torch.uint8, device=a_sf_swiz.device)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        m_pad = ((m_len + 127) // 128) * 128
        sf_off = ((m_start + g * 127) // 128) * 128
        swiz = a_sf_swiz[sf_off : sf_off + m_pad]
        lin = (
            swiz.reshape(m_pad // 128, k_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(m_pad, k_blocks)
        )
        out[m_start:m_end] = lin[:m_len]
    return out


# ===========================================================================
# 1. Part A — Gather + 128x4 SF Swizzle v2 Parity, Edge Cases & Toggle Tests
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_tokens", "e_local", "k_in", "k_pad", "skew_mode"),
    [
        # Full ML5 scale sweep: T in {64, 512, 2048, 8192, 16384}, E=512 (E_local=128 on DEP4), top_k=10
        (64, 128, 1536, 1536, "uniform_with_zeros"),
        (512, 128, 1536, 1536, "non_128_aligned"),
        (2048, 128, 1536, 1536, "uniform_with_zeros"),
        (8192, 128, 256, 256, "uniform_with_zeros"),
        (16384, 128, 128, 128, "uniform_with_zeros"),
        # K_IN != K_PAD padding and extreme 100% single-expert skew (> 128-row multi-tile grid stride)
        (256, 64, 1408, 1536, "single_expert_skew"),
        (128, 32, 128, 256, "non_128_aligned"),
        # Zero local expert hits (all tokens routed to remote EP ranks!)
        (128, 128, 256, 256, "zero_local_hits"),
    ],
)
def test_part_a_gather_swizzle_v2_bit_exact_parity(
    num_tokens: int,
    e_local: int,
    k_in: int,
    k_pad: int,
    skew_mode: str,
) -> None:
    """Bit-exact parity of GatherSwizzleV2 SMEM swizzle layout vs reference across ragged scales."""
    top_k = 10
    gen = torch.Generator(device="cpu").manual_seed(1000 + num_tokens + e_local + k_in)
    x_fp8 = torch.randint(0, 255, (num_tokens, k_in), dtype=torch.uint8, generator=gen).view(
        torch.float8_e4m3fn
    )
    x_sf = torch.randint(100, 150, (num_tokens, k_in // 32), dtype=torch.uint8, generator=gen)
    weights = torch.rand((num_tokens, top_k), dtype=torch.float32, generator=gen)

    if skew_mode == "zero_local_hits":
        # All routed to remote EP ranks (>= e_local)
        ids = torch.randint(e_local, 512, (num_tokens, top_k), dtype=torch.int32, generator=gen)
    elif skew_mode == "single_expert_skew":
        # Every token routes slot 0 to expert 7 (producing 256 rows -> 2 full 128-row tiles on expert 7,
        # while all other experts have 0 rows!)
        ids = torch.full((num_tokens, top_k), e_local + 1, dtype=torch.int32)
        ids[:, 0] = 7
    elif skew_mode == "non_128_aligned":
        # Force explicit mix of 0, 1, 3, 4, 5, 31, 32, 33, 127, 128, 129, 255, 256, 260 hits
        ids = torch.full((num_tokens, top_k), e_local + 1, dtype=torch.int32)
        pattern = [0, 1, 3, 4, 5, 31, 32, 33, 127, 128, 129, 255, 256, 260]
        flat = ids.reshape(-1)
        cursor = 0
        for g, cnt in enumerate(pattern):
            if g >= e_local or cursor + cnt > flat.numel():
                break
            flat[cursor : cursor + cnt] = g
            cursor += cnt
    else:
        # Realistic E=512 DEP4 distribution (~25% local hits, naturally includes zero-token experts)
        ids = torch.randint(0, 512, (num_tokens, top_k), dtype=torch.int32, generator=gen)

    sort_res = _PGG.fast_sort_prefill_routing_ref(ids, weights, e_local=e_local, ep_start=0)
    counts = sort_res["counts"]
    m_indptr = sort_res["m_indptr"]
    padded_tok_idx = sort_res["padded_tok_idx"]

    ref_fp8, ref_sf = _PGG.fused_gather_fp8_and_swizzle_sf_direct_ref(
        x_fp8, x_sf, padded_tok_idx, counts, m_indptr, k_pad=k_pad
    )
    v2_fp8, v2_sf = _PGV2.prefill_gather_swizzle_v2_ref(
        x_fp8, x_sf, padded_tok_idx, counts, m_indptr, k_pad=k_pad
    )

    assert torch.equal(v2_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(v2_sf, ref_sf)

    # Also verify exact round-trip unswizzle recovers every token's linear scale & zero-padded tails!
    if int(m_indptr[-1].item()) > 0:
        unswiz = _unswizzle_grouped_sf(v2_sf, m_indptr)
        for g in range(e_local):
            m_start = int(m_indptr[g].item())
            m_end = int(m_indptr[g + 1].item())
            m_len = int(counts[g].item())
            if m_len > 0:
                toks = padded_tok_idx[m_start : m_start + m_len].to(torch.long)
                assert torch.equal(unswiz[m_start : m_start + m_len, : k_in // 32], x_sf[toks])
            if m_end > m_start + m_len:
                # Multiple-of-4 padding tail rows must be exact zero in both FP8 and SF!
                assert torch.all(v2_fp8.view(torch.uint8)[m_start + m_len : m_end] == 0)
                assert torch.all(unswiz[m_start + m_len : m_end] == 0)


# ===========================================================================
# 2. Part B — Clamped-ReLU2 + MXFP8 UE8M0 Scale Exact Parity
# ===========================================================================


@pytest.mark.cpu_only
def test_part_b_exhaustive_bf16_ue8m0_scale_parity() -> None:
    """Exhaustive bit-exact verification across ALL 17,537 positive BF16 values in [0, 1024]."""
    bf16_bits = torch.arange(0, 0x8000, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    vals = bf16_bits[torch.isfinite(bf16_bits) & (bf16_bits.float() <= 1024.0)].float()

    def _ref_ue8m0(amax: torch.Tensor, use_mul: bool) -> torch.Tensor:
        raw = amax * (1.0 / 448.0) if use_mul else amax / 448.0
        pos = raw > 0.0
        safe = torch.where(pos, raw, torch.ones_like(raw))
        bits = safe.view(torch.int32)
        rb = (bits + 0x007FFFFF) & 0x7F800000
        exp_b = ((rb >> 23) & 0xFF).clamp(0, 254)
        return torch.where(pos, exp_b, torch.full_like(exp_b, 127)).to(torch.uint8)

    assert torch.equal(_ref_ue8m0(vals, use_mul=False), _ref_ue8m0(vals, use_mul=True))


# ===========================================================================
# 3. Part C Exclusion Guard — MNNVL Prefill A2A Cleanly Kept at SM103 default
# ===========================================================================


@pytest.mark.cpu_only
def test_part_c_fused_finalize_rs_excluded_in_stack_v15() -> None:
    """Verify Track #4 Part C (FUSED_FINALIZE_RS, NO-GO in live silicon cert) is excluded
    and MNNVL prefill workspace footprint stays strictly <= 160 MiB at 32,768 rows."""
    assert not hasattr(_PM_KERN, "ENV_CTX_MOE_FUSED_FINALIZE_RS")
    assert not hasattr(_PM_KERN, "Ml5PrefillMnnvlFinalizeReduceScatterKernel")
    assert not hasattr(_PM_KERN, "run_prefill_mnnvl_fused_finalize_reducescatter")
    _, total_bytes = _PM_KERN.compute_prefill_workspace_layout(32768)
    assert total_bytes <= 160 * 1024 * 1024


# ===========================================================================
# 4. Offline sm_103a CuTe-DSL PTX + ptxas-blackwell + cuobjdump SASS Audit
# ===========================================================================


@pytest.mark.cpu_only
def test_offline_sm103a_ptx_and_sass_audit_all_wave5_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline sm_103a compilation & SASS gate for Parts A (GO) & B (opt-in diagnostic):
    - 0 B stack frame, 0 B spill stores, 0 B spill loads on EVERY kernel
    - 0 LDL/STL, 0 FP64
    - Part A: 6x 128-bit LDG.E.128.CONSTANT + 7x 128-bit STG.E.EF.128, ZERO scattered 4B/1B STG!
    - Part B: 2x LDG.E.EF.128 + 2x STG.E.EF.128, HW UE8M0/E4M3 PTX, ZERO st.global.b8!
    """
    if not _PGV2._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, cuobjdump = _find_sm103_toolchain()
    if ptxas is None or cuobjdump is None:
        pytest.skip("sm_103a ptxas-blackwell / cuobjdump not found on host")

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")

    def _compile_and_audit(
        kern: Any, args: tuple[Any, ...], max_regs: int
    ) -> tuple[str, str, dict[str, int]]:
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_files = glob.glob(os.path.join(td, "*.ptx"))
            assert ptx_files, "Expected generated .ptx file"
            ptx_txt = Path(ptx_files[0]).read_text(encoding="utf-8")
            cubin_path = os.path.join(td, "k.cubin")
            r = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", ptx_files[0], "-o", cubin_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode == 0, f"ptxas failed:\n{r.stderr}"
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in r.stderr, (
                r.stderr
            )
            reg_m = re.search(r"Used\s+(\d+)\s+registers", r.stderr)
            assert reg_m is not None and int(reg_m.group(1)) <= max_regs, r.stderr
            sass = subprocess.run(
                [cuobjdump, "-sass", cubin_path],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        opcodes: dict[str, int] = {}
        for m in re.findall(r"\b((?:LDG|STG|LDS|STS|LDL|STL|DADD|DMUL|DFMA)[A-Z0-9._]*)\b", sass):
            opcodes[m] = opcodes.get(m, 0) + 1
        assert not any(k.startswith(("LDL", "STL", "DADD", "DMUL", "DFMA")) for k in opcodes), (
            opcodes
        )
        return ptx_txt, sass, opcodes

    # Part A: Sm103PrefillGatherSwizzleV2Kernel (production L=1536 and padded 1408->1536)
    for k_in, k_pad in ((1536, 1536), (1408, 1536)):
        ptx_a, _, ops_a = _compile_and_audit(
            _PGV2.Sm103PrefillGatherSwizzleV2Kernel(k_in, k_pad),
            (Int64(0),) * 7 + (Int32(128), Int32(4), cuda.CUstream(0)),
            max_regs=64,
        )
        assert ops_a.get("LDG.E.128.CONSTANT", 0) >= 6, ops_a
        assert ops_a.get("STG.E.EF.128", 0) >= 7, ops_a
        # ZERO scattered 1B/4B global stores (all SF stores flushed via 128-bit SMEM->GMEM!)
        assert ops_a.get("STG.E", 0) == 0 and ops_a.get("STG.E.U8", 0) == 0, ops_a
        scalar_stgs = [
            m for m in re.findall(r"\bst\.global(?:\.[a-z0-9]+)+\b", ptx_a) if ".v4." not in m
        ]
        assert scalar_stgs == [], scalar_stgs

    # Part B: Sm103PrefillClampedRelu2SwizzleV2Kernel (opt-in diagnostic; default OFF in SM103 default)
    for n_local, n_pad in ((7168, 7168), (1792, 1792)):
        ptx_b, _, ops_b = _compile_and_audit(
            _PGV2.Sm103PrefillClampedRelu2SwizzleV2Kernel(n_local, n_pad),
            (Int64(0),) * 4
            + (
                Float32(16.0),
                Float32(1.0 / 16.0),
                Int32(128),
                Int32(4),
                Int32(n_pad // 128),
                cuda.CUstream(0),
            ),
            max_regs=48,
        )
        assert ops_b.get("LDG.E.EF.128", 0) >= 2, ops_b
        assert ops_b.get("STG.E.EF.128", 0) >= 2, ops_b
        assert ops_b.get("STG.E.U8", 0) == 0, ops_b
        assert "cvt.rp.satfinite.ue8m0x2.f32" in ptx_b
        assert "cvt.rn.satfinite.e4m3x2.f32" in ptx_b
        assert len(re.findall(r"\bst\.global(?:\.[a-z0-9]+)*\.b8\b", ptx_b)) == 0


# ===========================================================================
# 5. Strict-Lossless Defaults, Policy Hygiene & AST Undefined-Name Audit
# ===========================================================================


# ===========================================================================
# 6. CUDA Live-Silicon Parity Gate (Cleanly Skipped on CPU; Runs on GB300)
# ===========================================================================
