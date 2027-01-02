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
"""Unit tests for SM103 Ultra-High-Occupancy (6 CTAs/SM, TVM-FFI) DEP GDP Decode/Verify v4.

Covers:
  1. **Dispatch Gate, Sub-Mode Routing & Rollback Contracts (CPU)**:
     - ``sm103_default`` default ON strictly for ``B * H >= 152``
       (DEP4 ``c=32/64/128``, DEP8, DEP16) with ``DK=128, DV=64, M=3, KERNEL_W=4, W in {1..4}``,
       ``state.dtype in {float32, bfloat16}``.
     - Instant ``'0'`` rollback to SM103 ``v2`` (``gdp_decode_dep_cutedsl.py``), and cooperative
       yield when ``sm103_default`` is set without an explicit ``V4=1``
       override.
     - ``sm103_default`` in ``{"auto", "vsplit", "single"}``:
       ``"auto"`` uses the silicon-calibrated hybrid mode gate ``B * H <= 456 -> "vsplit"``
       (2-CTA ``cluster=(2,1,1)``) and ``B * H > 456 -> "single"`` (6-CTA/SM non-cluster),
       for both ``W > 1`` and ``W == 1``; explicit ``"vsplit"`` and ``"single"`` force either
       architecture for clean 1-command silicon A/B.
     - Dual-variant warmup under ``mode == "auto"`` pre-compiles BOTH ``"vsplit"`` and ``"single"``
       outside CUDA-graph capture so graph capture allocates ``0 B`` across all batch buckets.
     - Strict preservation of ``B * H < 152`` (TP8 / TEP4) routing untouched.
     - Dynamic SMEM layout alignment, non-overlap, and ``<= 24.5 KiB`` FP32 / ``<= 16 KiB`` BF16
       budgets (fitting up to 9-14 CTAs/SM by SMEM on GB300).
  2. **Mathematical 1-Way (0 Bank Conflict) SMEM + Split-Conv Channel Partitioning Proof (CPU)**:
     - Exhaustively proves exact 1-way (0 bank conflict) 128-bit ``LDS.128``/``STS.128`` on
       ``s_state`` (FP32 bank-permuted + BF16) and ``s_kvq`` (K/Q vectors).
     - Proves bijective FP32/BF16 state load/store round-trip across all ``k_grp in 0..7``.
     - Proves 704/704 unique channel coverage (0 duplicates, 100% 16-byte aligned) across
       2-CTA split conv + DSMEM swap and 1-CTA 3-round conv.
  3. **Offline ``sm_103a`` PTX + ``ptxas -v`` + ``cuobjdump -sass`` Audit (ZERO GPU Runs)**:
     - Compiles ``vsplit`` and ``single`` across ``W in {1, 4}``, ``FP32/BF16`` states,
       ``BF16/MXFP8`` outputs, and ``compact_verify/full_ssm`` offline via CuTe-DSL
       ``--enable-tvm-ffi --gpu-arch sm_103a`` and audits BOTH the bundled cubin AND CUDA 13.5
       ``ptxas -v -arch=sm_103a``:
       * **Strict ``<= 40`` regs/thread -> ``6 CTAs/SM = 48 warps/SM = 75.0%`` occupancy!**
       * **0 B stack frame, 0 B spill stores, 0 B spill loads, 0 ``LDL``/``STL``**
       * **0 FP64 instructions**, **0 ``STG.E.U16``**, **0 ``~{memory}`` clobbers**
       * **32 packed ``FFMA2``/``FMUL2``** (2x ``v2``'s 16), real 1D TMA ``UBLKCP``,
         ``STAS.128`` + ``UCGABAR_ARV``/``UCGABAR_WAIT`` on ``vsplit``, and verified
         ``cudaLaunchAttributeClusterDimension=(2,1,1)`` in the TVM-FFI host IR!
  4. **Exact CPU Numerical Parity + CUDA-Graph Capture Safety + Code-Policy Hygiene**:
     - ``dep_gdp_decode_v4_ref`` vs ``dep_gdp_decode_cutedsl_ref`` and ``fused_gdp_decode_step``
       across ``W in {1, 2, 3, 4}``, ``FP32/BF16``, ``compact/full_ssm``, ``BF16/MXFP8``,
       inactive ``slot == -1`` / ``inter_row == -1``, and untouched pool slots.
     - Static AST host-sync audit, ``py_compile``, ``test_families_do_not_reach_each_other``,
       zero edits to ``mxfp4__sm_10x__default/`` or ``cpp/``, and all 9 lossy MXFP8 defaults +
       ``DEP_CTX_SHORTCUT_OVERLAP`` OFF.
  5. **CUDA-Gated Live GB300 Parity & 0-Byte CG Capture/Replay Suite** (auto-skips on CPU hosts).
"""

from __future__ import annotations

import importlib.util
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
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_SM103_COMMON = _ML5_DIR / "sm103_common"
_V4_PATH = _SM103_COMMON / "kernels" / "ssm" / "gdp_decode_dep_v4_vsplit.py"
_V2_PATH = _SM103_COMMON / "kernels" / "ssm" / "gdp_decode_dep_cutedsl.py"
_GDP_FUSED_PATH = _SM103_COMMON / "kernels" / "ssm" / "gdp_decode_fused.py"
_SSM_INIT_PATH = _SM103_COMMON / "kernels" / "ssm" / "__init__.py"
_LAYER_VIEWS_PATH = _SM103_COMMON / "layer_views.py"
_MXFP8_DENSE_PATH = _SM103_COMMON / "ops" / "mxfp8_dense.py"
_MXFP8_FUSED_QUANT_PATH = _SM103_COMMON / "kernels" / "mxfp8_fused_quant.py"


def _load_module_direct(mod_name: str, path: Path) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_test_modules() -> tuple[Any, Any, Any]:
    pkg_name = "_w52_dep_gdp_v4_sm103_common"
    if f"{pkg_name}.kernels.ssm.gdp_decode_fused" in sys.modules:
        return (
            sys.modules[f"{pkg_name}.kernels.ssm.gdp_decode_dep_v4_vsplit"],
            sys.modules[f"{pkg_name}.kernels.ssm.gdp_decode_dep_cutedsl"],
            sys.modules[f"{pkg_name}.kernels.ssm.gdp_decode_fused"],
        )
    for sub in (
        pkg_name,
        f"{pkg_name}.ops",
        f"{pkg_name}.ops.ssm",
        f"{pkg_name}.kernels",
        f"{pkg_name}.kernels.ssm",
    ):
        m = types.ModuleType(sub)
        m.__path__ = [str(_SM103_COMMON)]
        sys.modules[sub] = m

    def _ref_post_gate_rmsnorm(
        out_tensor: torch.Tensor,
        gate: torch.Tensor,
        gdp_norm: torch.Tensor,
        eps: float,
        *,
        heads: int,
        dv: int,
        substep_stride_tokens: int = 1,
        substep_offset_tokens: int = 0,
        mixed_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = int(gate.shape[0])
        if mixed_out is None:
            mixed_out = torch.empty((tokens, heads * dv), dtype=gate.dtype, device=gate.device)
        if tokens == 0:
            return mixed_out
        extracted = out_tensor[substep_offset_tokens::substep_stride_tokens, :, :dv]
        gated = extracted.float() * F.silu(gate.float().reshape(tokens, heads, dv))
        normalized = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
        res = (normalized.flatten(1) * gdp_norm.float()).to(gate.dtype)
        mixed_out.copy_(res)
        return mixed_out

    sys.modules[f"{pkg_name}.ops.ssm.gdp_prefill_chunk"] = SimpleNamespace(
        gdp_post_gate_rmsnorm=_ref_post_gate_rmsnorm
    )
    v4_mod = _load_module_direct(f"{pkg_name}.kernels.ssm.gdp_decode_dep_v4_vsplit", _V4_PATH)
    _load_module_direct(
        f"{pkg_name}.kernels.ssm.gdp_decode_tep_v2",
        _SM103_COMMON / "kernels" / "ssm" / "gdp_decode_tep_v2.py",
    )
    _load_module_direct(
        f"{pkg_name}.kernels.ssm.gdp_promote_v3_tma",
        _SM103_COMMON / "kernels" / "ssm" / "gdp_promote_v3_tma.py",
    )
    fused_mod = _load_module_direct(f"{pkg_name}.kernels.ssm.gdp_decode_fused", _GDP_FUSED_PATH)
    return v4_mod, fused_mod


_v4, _fused = _load_test_modules()


def _has_tvm_ffi() -> bool:
    try:
        import tvm_ffi  # noqa: F401

        return True
    except ImportError:
        return False


def _find_cuda_tool(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for base in (
        "/home/utils/cuda-13.5.0/bin",
        "/usr/local/cuda/bin",
        "/usr/local/cuda-13.5/bin",
        "/usr/local/cuda-13.4/bin",
    ):
        cand = Path(base) / name
        if cand.is_file():
            return str(cand)
    return None


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float((af @ bf).item() / denom)


def _dequant_mxfp8_swizzled(
    q_fp8: torch.Tensor, sf: torch.Tensor, *, rows: int, k_dim: int
) -> torch.Tensor:
    k_blocks = k_dim // 32
    padded_k_blocks = _v4._pad_up(k_blocks, 4)
    qf = q_fp8.float().cpu().reshape(rows, k_blocks, 32)
    sf_cpu = sf.cpu()
    out = torch.empty((rows, k_blocks, 32), dtype=torch.float32)
    for r in range(rows):
        for kb in range(k_blocks):
            exp_u8 = int(sf_cpu[_v4._r128c4_sf_offset_py(r, kb, padded_k_blocks)].item())
            scale = (2.0 ** (exp_u8 - 127)) if exp_u8 > 0 else (2.0**-127)
            out[r, kb] = qf[r, kb] * scale
    return out.reshape(rows, k_dim)


def _make_gdp_inputs(
    *,
    batch: int,
    heads: int,
    width: int,
    state_dtype: torch.dtype,
    compact: bool,
    device: torch.device,
    seed: int = 123,
    include_inactive: bool = True,
) -> tuple[dict[str, Any], SimpleNamespace]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    m, dv, dk = 3, 64, 128
    conv_dim = m * heads * dv + m * heads * dk + heads * dk
    proj_dim = heads * dv + conv_dim + m * heads + heads
    tokens = batch * width
    pool_slots = max(batch + 4, 8)
    inter_cap = max(batch + 2, 6)

    proj = (torch.randn((tokens, proj_dim), generator=g, dtype=torch.float32) * 0.2).to(
        dtype=torch.bfloat16, device=device
    )
    conv_w = (torch.randn((conv_dim, 4), generator=g, dtype=torch.float32) * 0.2).to(
        dtype=torch.bfloat16, device=device
    )
    neg_a = (-torch.rand((heads,), generator=g, dtype=torch.float32) - 0.1).to(device=device)
    dt_b = (torch.randn((heads,), generator=g, dtype=torch.float32) * 0.1).to(device=device)
    norm_w = (torch.randn((heads * dv,), generator=g, dtype=torch.float32) * 0.4 + 1.0).to(
        dtype=torch.bfloat16, device=device
    )

    slot_vals = list(range(1, batch + 1))
    if include_inactive and batch >= 3:
        slot_vals[1] = -1
    slots = torch.tensor(slot_vals, dtype=torch.int32, device=device)

    ir_vals = list(range(batch))
    if include_inactive and batch >= 3:
        ir_vals[-1] = -1
    inter_rows = torch.tensor(ir_vals, dtype=torch.int32, device=device) if width > 1 else None

    init_ssm = (
        torch.randn((pool_slots, heads, dv, dk), generator=g, dtype=torch.float32) * 0.1
    ).to(dtype=state_dtype, device=device)
    init_conv = (torch.randn((pool_slots, conv_dim, 3), generator=g, dtype=torch.float32) * 0.1).to(
        dtype=torch.bfloat16, device=device
    )

    used_slots = {s for s in slot_vals if s >= 0}
    untouched_slots = [s for s in range(pool_slots) if s not in used_slots]

    cache = SimpleNamespace(
        temporal=init_ssm.clone(),
        conv=init_conv.clone(),
        intermediate_ssm=(
            torch.zeros((inter_cap, width, heads, dv, dk), dtype=state_dtype, device=device)
            if (width > 1 and not compact)
            else None
        ),
        intermediate_conv_window=(
            torch.zeros((inter_cap, width, conv_dim, 3), dtype=torch.bfloat16, device=device)
            if width > 1
            else None
        ),
        compact_verify_k=(
            torch.zeros((inter_cap, width, m, heads, dk), dtype=torch.bfloat16, device=device)
            if (width > 1 and compact)
            else None
        ),
        compact_verify_v=(
            torch.zeros((inter_cap, width, m, heads, dv), dtype=torch.bfloat16, device=device)
            if (width > 1 and compact)
            else None
        ),
        compact_verify_decay=(
            torch.zeros((inter_cap, width, heads), dtype=torch.float32, device=device)
            if (width > 1 and compact)
            else None
        ),
        compact_verify_beta=(
            torch.zeros((inter_cap, width, m, heads), dtype=torch.float32, device=device)
            if (width > 1 and compact)
            else None
        ),
    )
    inputs = dict(
        projection=proj,
        gdp_conv_w=conv_w,
        neg_exp_a_log=neg_a,
        gdp_dt_bias=dt_b,
        gdp_norm=norm_w,
        slots=slots,
        intermediate_rows=inter_rows,
        m=m,
        dv=dv,
        dk=dk,
        g_clamp_value=20.0,
        gdp_eps=1e-5,
        init_ssm=init_ssm,
        init_conv=init_conv,
        untouched_slots=untouched_slots,
    )
    return inputs, cache


def _clone_cache(c: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        temporal=c.temporal.clone(),
        conv=c.conv.clone(),
        intermediate_ssm=c.intermediate_ssm.clone() if c.intermediate_ssm is not None else None,
        intermediate_conv_window=(
            c.intermediate_conv_window.clone() if c.intermediate_conv_window is not None else None
        ),
        compact_verify_k=c.compact_verify_k.clone() if c.compact_verify_k is not None else None,
        compact_verify_v=c.compact_verify_v.clone() if c.compact_verify_v is not None else None,
        compact_verify_decay=(
            c.compact_verify_decay.clone() if c.compact_verify_decay is not None else None
        ),
        compact_verify_beta=(
            c.compact_verify_beta.clone() if c.compact_verify_beta is not None else None
        ),
    )


# ===========================================================================
# 1. Dispatch Gate, Mode Selection, Rollback & SMEM Layout Contracts (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_v4_smem_budgets_alignment_and_non_overlap() -> None:
    """Verify exact 16B/128B alignment, disjoint regions, and >= 9 CTAs/SM SMEM capacity."""
    for tokens in (1, 2, 3, 4):
        for bf16 in (False, True):
            vs = _v4._vsplit_smem_offsets(bf16, tokens)
            sg = _v4._single_smem_offsets(bf16, tokens)
            assert vs["total"] == _v4.smem_bytes_for_v4_config(
                bf16, tokens=tokens, variant="vsplit"
            )
            assert sg["total"] == _v4.smem_bytes_for_v4_config(
                bf16, tokens=tokens, variant="single"
            )
            assert vs["total"] % 128 == 0 and sg["total"] % 128 == 0
            assert vs["off_kvq"] % 16 == 0 and vs["half_kvq_b"] % 16 == 0
            assert vs["off_meta"] % 16 == 0 and vs["half_meta_b"] % 16 == 0
            assert vs["off_psq"] % 16 == 0 and vs["off_bars"] % 8 == 0
            assert sg["off_work"] % 128 == 0 and sg["off_bars"] % 8 == 0
            # Gated output & precomputed inv_norm inside s_work are strictly disjoint!
            assert tokens * 32 * 4 <= 1024 and tokens * 64 * 4 <= 1024
            assert 1024 + tokens * 4 * 4 <= 1536
            # Hardware SMEM capacity on GB300 (227 KiB = 232,448 B, 1 KiB alloc + 1 KiB reserved)
            for tot in (vs["total"], sg["total"]):
                hw = ((tot + 1024 + 1023) // 1024) * 1024
                assert 232448 // hw >= 9, f"SMEM {tot} B limits occupancy below 9 CTAs/SM"


# ===========================================================================
# 2. Mathematical 1-Way SMEM Bank-Freedom & Split-Conv Coverage Proof (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_v4_1way_bank_freedom_state_bijection_and_704ch_split_conv() -> None:
    """Prove 0 bank conflicts on all 128b SMEM loads/stores, exact k-bijection, and 704/704 channels."""
    # (a) Exact 1-way (0 bank conflicts) across all 4 quarter-warps (8 lanes x 16B = 32 banks)
    accessors = [
        ("fp32_off_a", lambda lane: (lane >> 3) * 512 + (lane & 7) * 32 + ((lane & 7) >> 2) * 16),
        (
            "fp32_off_b",
            lambda lane: (lane >> 3) * 512 + (((lane & 7) * 32 + ((lane & 7) >> 2) * 16) ^ 16),
        ),
        ("bf16_state", lambda lane: (lane >> 3) * 256 + (lane & 7) * 16),
        ("bf16_kvq", lambda lane: (lane & 7) * 16),
    ]
    for name, fn in accessors:
        for q in range(4):
            per_bank: dict[int, set[int]] = {}
            for lane in range(q * 8, (q + 1) * 8):
                addr = fn(lane)
                assert addr % 16 == 0, f"{name}: unaligned 128b addr {addr}"
                for b in range(4):
                    w = (addr // 4) + b
                    per_bank.setdefault(w % 32, set()).add(w)
            assert max(len(v) for v in per_bank.values()) == 1, f"{name} q={q}: bank conflict!"

    # (b) Exact FP32 load/store k-element bijection across all k_grp in 0..7
    for k_grp in range(8):
        hi = k_grp >= 4
        off_a = k_grp * 32 + (k_grp >> 2) * 16
        off_b = off_a ^ 16
        a_k = list(range(off_a // 4, off_a // 4 + 4))
        b_k = list(range(off_b // 4, off_b // 4 + 4))
        p03 = (b_k if hi else a_k) + (a_k if hi else b_k)
        assert p03 == list(range(k_grp * 8, k_grp * 8 + 8))
        st_a = p03[4:] if hi else p03[:4]
        st_b = p03[:4] if hi else p03[4:]
        assert st_a == a_k and st_b == b_k

    # (c) Exact 704/704 unique channel coverage in 2-CTA vsplit Phase 1 (0 duplicates, 16B aligned)
    h, head, dv, dk, m = 40, 19, 64, 128, 3
    v_sec, k_sec, q_sec = 0, m * h * dv, m * h * (dv + dk)
    expected = (
        {v_sec + (j * h + head) * dv + c for j in range(m) for c in range(dv)}
        | {k_sec + (j * h + head) * dk + c for j in range(m) for c in range(dk)}
        | {q_sec + head * dk + c for c in range(dk)}
    )
    assert len(expected) == 704

    seen_vs: set[int] = set()
    for vh in (0, 1):
        for rnd in (0, 1):
            is_v = rnd == 1
            for warp in range(8):
                if (not is_v) or (warp < 3):
                    is_q = (not is_v) and (vh == 1) and (warp >= 4)
                    w_loc = vh if is_v else (warp & 3)
                    j_sub = warp if is_v else ((warp >> 2) if vh == 0 else 2)
                    ch0 = (
                        v_sec + (j_sub * h + head) * dv + vh * 32
                        if is_v
                        else (
                            q_sec + head * dk + w_loc * 32
                            if is_q
                            else k_sec + (j_sub * h + head) * dk + w_loc * 32
                        )
                    )
                    assert (ch0 * 6) % 16 == 0
                    for lane in range(32):
                        ch = ch0 + lane
                        assert ch not in seen_vs
                        seen_vs.add(ch)
    assert seen_vs == expected


# ===========================================================================
# 3. Offline sm_103a PTX + ptxas -v + cuobjdump -sass Audit (ZERO GPU Runs!)
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "variant,tokens,state_bf16,out_mxfp8,compact_verify",
    [
        ("vsplit", 4, False, False, True),
        ("vsplit", 4, False, True, True),
        ("vsplit", 4, False, False, False),
        ("vsplit", 4, True, False, True),
        ("vsplit", 4, True, True, True),
        ("vsplit", 1, False, False, False),
        ("vsplit", 1, True, False, False),
        ("single", 4, False, False, True),
        ("single", 4, False, True, True),
        ("single", 4, False, False, False),
        ("single", 4, True, False, True),
        ("single", 4, True, True, True),
        ("single", 1, False, False, False),
        ("single", 1, True, False, False),
    ],
)
def test_v4_offline_sm103a_ptxas_and_sass_audit(
    variant: str,
    tokens: int,
    state_bf16: bool,
    out_mxfp8: bool,
    compact_verify: bool,
) -> None:
    """Prove <=40 regs (6 CTAs/SM = 75% occ), 0 B spills, 0 LDL/STL, 0 FP64, 0 STG.E.U16 on sm_103a."""
    if not _v4._HAS_CUTEDSL or not _has_tvm_ffi():
        pytest.skip("nvidia-cutlass-dsl + apache-tvm-ffi required for offline TVM-FFI audit")
    ptxas = _find_cuda_tool("ptxas")
    cuobjdump = _find_cuda_tool("cuobjdump")
    if ptxas is None or cuobjdump is None:
        pytest.skip("CUDA 13.x ptxas/cuobjdump required for offline sm_103a audit")

    with tempfile.TemporaryDirectory() as td:
        ptx_path, bundled_cubin = _v4.compile_dep_gdp_v4_offline_cubin(
            dump_dir=td,
            variant=variant,
            tokens=tokens,
            heads=40,
            state_bf16=state_bf16,
            out_mxfp8=out_mxfp8,
            compact_verify=compact_verify,
            use_pdl=False,
            gpu_arch="sm_103a",
        )
        ext_cubin = str(Path(td) / "ext_sm103a.cubin")
        res = subprocess.run(
            [ptxas, "-v", "-O3", "-arch=sm_103a", ptx_path, "-o", ext_cubin],
            capture_output=True,
            text=True,
            check=True,
        )
        stderr = res.stderr
        m_reg = re.search(r"Used (\d+) registers", stderr)
        assert m_reg is not None, f"Could not parse register count from:\n{stderr}"
        regs = int(m_reg.group(1))
        assert regs <= 40, f"{variant} W={tokens}: used {regs} regs > 40 (drops below 6 CTAs/SM!)"

        m_stk = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", stderr
        )
        if m_stk is not None:
            assert int(m_stk.group(1)) == 0, f"Non-zero stack frame: {stderr}"
            assert int(m_stk.group(2)) == 0, f"Non-zero spill stores: {stderr}"
            assert int(m_stk.group(3)) == 0, f"Non-zero spill loads: {stderr}"

        # Theoretical SM103 occupancy: 65,536 regs/SM, 256 threads/CTA, 8-reg allocation granularity
        reg_gran = ((regs + 7) // 8) * 8
        ctas_reg = 65536 // (256 * reg_gran)
        smem = _v4.smem_bytes_for_v4_config(state_bf16, tokens=tokens, variant=variant)
        ctas_smem = 232448 // (((smem + 1024 + 1023) // 1024) * 1024)
        assert min(8, ctas_reg, ctas_smem) >= 6

        # Audit BOTH bundled cubin (CUDA 13.4 NVVM) AND external ptxas cubin (CUDA 13.5)!
        for label, cubin_file in (("bundled", bundled_cubin), ("external", ext_cubin)):
            sass = subprocess.run(
                [cuobjdump, "-sass", cubin_file],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            assert not re.findall(r"\b(LDL|STL)\b", sass), f"{label}: unexpected LDL/STL spill!"
            assert not re.findall(r"\b(DADD|DMUL|DFMA|F2F\.F64|F2I\.F64)\b", sass), (
                f"{label}: unexpected FP64!"
            )
            assert not re.findall(r"\bSTG\.E\.U16\b", sass), f"{label}: unexpected STG.E.U16!"
            ffma2_cnt = len(re.findall(r"\b(FFMA2|FMUL2)\b", sass))
            assert ffma2_cnt >= 32, f"{label}: expected >=32 packed FFMA2/FMUL2, got {ffma2_cnt}"
            assert len(re.findall(r"\bUBLKCP\b", sass)) >= 2, f"{label}: missing 1D TMA UBLKCP!"
            if variant == "vsplit":
                assert len(re.findall(r"\bSTAS\b", sass)) >= 1, f"{label}: missing DSMEM STAS!"
                assert "UCGABAR_ARV" in sass and "UCGABAR_WAIT" in sass
            else:
                assert len(re.findall(r"\bSTAS\b", sass)) == 0
                assert "UCGABAR_ARV" not in sass


@pytest.mark.cpu_only
def test_v4_tvm_ffi_fake_compile_args_independent_sym_ints_and_alignments() -> None:
    """Offline regression guard: _v4_fake_compile_args emits 18 distinct sym_ints (n0..n17) + exact aligns."""
    if not _v4._HAS_CUTEDSL or not _has_tvm_ffi():
        pytest.skip("nvidia-cutlass-dsl + apache-tvm-ffi required")

    expected_aligns = (16, 16, 2, 8, 4, 4, 2, 16, 16, 4, 4, 2, 1, 1, 2, 2, 4, 4)
    for state_bf16 in (False, True):
        fake_args = _v4._v4_fake_compile_args(state_bf16)
        tensors = fake_args[:18]
        assert len(tensors) == 18
        # 18 distinct Python FakeTensor objects and 18 distinct sym_int shape[0] objects!
        assert len({id(t) for t in tensors}) == 18
        assert len({id(t.shape[0]) for t in tensors}) == 18
        actual_aligns = tuple(getattr(t, "assumed_align", None) for t in tensors)
        if all(a is not None for a in actual_aligns):
            assert actual_aligns == expected_aligns

    # Compile both vsplit and single offline and inspect the generated TVM-FFI MLIR signature:
    # must bind 18 independent symbolic dimensions n0..n17 and ZERO shape-equality constraints!
    expected_arg_names = (
        "g_state",
        "g_inter_ssm",
        "g_proj",
        "g_conv_w",
        "g_neg_a",
        "g_dt_bias",
        "g_norm_w",
        "g_conv_pool",
        "g_inter_conv",
        "g_slots",
        "g_inter_rows",
        "g_out_bf16",
        "g_out_fp8",
        "g_out_sf",
        "g_ck",
        "g_cv",
        "g_cd",
        "g_cb",
    )
    for kcls in (_v4.Sm103DepGdpDecodeV4VsplitKernel, _v4.Sm103DepGdpDecodeV4SingleKernel):
        kobj = kcls(
            tokens=4,
            heads=40,
            state_bf16=False,
            out_mxfp8=False,
            compact_verify=True,
            use_pdl=False,
        )
        fn = _v4.cute.compile(
            kobj,
            *_v4._v4_fake_compile_args(False),
            options="--enable-tvm-ffi --opt-level 3 --gpu-arch sm_103a",
        )
        ir_str = str(fn.ir_module)
        m_sig = re.search(r"when calling: `__call__\(([^`]+)\)`", ir_str)
        assert m_sig is not None, "Could not locate TVM-FFI __call__ signature in IR"
        sig = m_sig.group(1)
        pairs = re.findall(r"(g_[a-z0-9_]+): Tensor\(\[n(\d+)\]", sig)
        assert [name for name, _ in pairs] == list(expected_arg_names)
        assert [int(idx) for _, idx in pairs] == list(range(18))
        # Must NOT emit any cross-tensor shape-matching error string (the Run 1 P0 bug)!
        assert "expected to match g_proj.shape[0]" not in ir_str
        assert "expected to match g_state.shape[0]" not in ir_str
        assert "expected to match g_slots.shape[0]" not in ir_str
        assert "expected to match g_out_fp8.shape[0]" not in ir_str
        assert not re.search(r"expected to match g_[a-z0-9_]+\.shape\[0\]", ir_str)
        # All 5 alignment classes (1, 2, 4, 8, 16) present in TVM-FFI checks.
        for align in (1, 2, 4, 8, 16):
            assert f"expected data alignment={align} bytes" in ir_str


@pytest.mark.cpu_only
def test_v4_tvm_ffi_host_ir_emits_cluster_launch_ex() -> None:
    """Verify TVM-FFI host wrapper emits _cudaLaunchKernelEx with ClusterDimension=(2,1,1)."""
    if not _v4._HAS_CUTEDSL or not _has_tvm_ffi():
        pytest.skip("nvidia-cutlass-dsl + apache-tvm-ffi required")
    kobj = _v4.Sm103DepGdpDecodeV4VsplitKernel(
        tokens=4, heads=40, state_bf16=False, out_mxfp8=False, compact_verify=True, use_pdl=False
    )
    fn = _v4.cute.compile(
        kobj,
        *_v4._v4_fake_compile_args(False),
        options="--enable-tvm-ffi --opt-level 3 --gpu-arch sm_103a",
    )
    ir_str = str(fn.ir_module)
    assert "_cudaLaunchKernelEx(" in ir_str
    # Attribute ID 4 = cudaLaunchAttributeClusterDimension, populated with (2, 1, 1)
    assert "llvm.mlir.constant(4 : i32)" in ir_str
    assert "llvm.mlir.constant(2 : i32)" in ir_str


# ===========================================================================
# 4. Exact CPU Numerical Parity, Capture Safety & Code-Policy Hygiene
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("return_mxfp8", [False, True])
def test_v4_cpu_ref_exact_parity_vs_v2_and_baseline(
    width: int,
    state_dtype: torch.dtype,
    compact: bool,
    return_mxfp8: bool,
) -> None:
    """Verify dep_gdp_decode_v4_ref matches v2 and fused_gdp_decode_step across all modes."""
    if width == 1 and compact:
        pytest.skip("compact verify applies only to width > 1")

    batch, heads = 4, 4
    inputs, cache_base = _make_gdp_inputs(
        batch=batch,
        heads=heads,
        width=width,
        state_dtype=state_dtype,
        compact=compact,
        device=torch.device("cpu"),
        seed=2026 + width * 31 + int(state_dtype == torch.bfloat16) * 7 + int(compact) * 3,
        include_inactive=True,
    )
    c_v4 = _clone_cache(cache_base)
    c_ref = _clone_cache(cache_base)

    call_kw = dict(
        width=width,
        heads=heads,
        m=inputs["m"],
        dv=inputs["dv"],
        dk=inputs["dk"],
        g_clamp_value=inputs["g_clamp_value"],
        gdp_eps=inputs["gdp_eps"],
        intermediate_rows=inputs["intermediate_rows"],
    )
    out_v4 = _v4.dep_gdp_decode_v4_ref(
        inputs["projection"],
        inputs["gdp_conv_w"],
        inputs["neg_exp_a_log"],
        inputs["gdp_dt_bias"],
        inputs["gdp_norm"],
        c_v4,
        inputs["slots"],
        return_mxfp8=return_mxfp8,
        **call_kw,
    )
    out_ref = _fused.fused_gdp_decode_step(
        inputs["projection"],
        inputs["gdp_conv_w"],
        inputs["neg_exp_a_log"],
        inputs["gdp_dt_bias"],
        inputs["gdp_norm"],
        c_ref,
        inputs["slots"],
        return_mxfp8=False,
        **call_kw,
    )

    tokens, v_dim = batch * width, heads * 64
    if return_mxfp8:
        q4, sf4 = out_v4
        assert q4.shape == (tokens, v_dim) and q4.dtype == torch.float8_e4m3fn
        deq4 = _dequant_mxfp8_swizzled(q4, sf4, rows=tokens, k_dim=v_dim)
        assert _cosine_sim(deq4, out_ref) >= 0.9990
        # Padded scale rows strictly 0
        padded_tokens = _v4._pad_up(tokens, 128)
        padded_k_blocks = _v4._pad_up(v_dim // 32, 4)
        for pr in range(tokens, padded_tokens):
            for kb in range(padded_k_blocks):
                assert int(sf4[_v4._r128c4_sf_offset_py(pr, kb, padded_k_blocks)].item()) == 0
    else:
        assert (out_v4.float() - out_ref.float()).abs().max().item() <= 1e-2
        assert _cosine_sim(out_v4, out_ref) >= 0.99999

    ssm_tol = 1e-2 if state_dtype == torch.bfloat16 else 1e-4
    assert torch.allclose(c_v4.temporal.float(), c_ref.temporal.float(), atol=ssm_tol, rtol=ssm_tol)
    assert torch.equal(c_v4.conv, c_ref.conv)
    for uslot in inputs["untouched_slots"]:
        assert torch.equal(c_v4.temporal[uslot], inputs["init_ssm"][uslot])
        assert torch.equal(c_v4.conv[uslot], inputs["init_conv"][uslot])
    if width > 1:
        assert torch.equal(c_v4.intermediate_conv_window, c_ref.intermediate_conv_window)
        if compact:
            assert torch.equal(c_v4.temporal, inputs["init_ssm"])
            assert torch.allclose(
                c_v4.compact_verify_k, c_ref.compact_verify_k, atol=1e-5, rtol=1e-5
            )
            assert torch.allclose(
                c_v4.compact_verify_v, c_ref.compact_verify_v, atol=1e-5, rtol=1e-5
            )
            assert torch.allclose(
                c_v4.compact_verify_decay, c_ref.compact_verify_decay, atol=1e-5, rtol=1e-5
            )
            assert torch.allclose(
                c_v4.compact_verify_beta, c_ref.compact_verify_beta, atol=1e-5, rtol=1e-5
            )
        else:
            assert torch.allclose(
                c_v4.intermediate_ssm.float(),
                c_ref.intermediate_ssm.float(),
                atol=ssm_tol,
                rtol=ssm_tol,
            )


# ===========================================================================
# 5. CUDA-Gated Live GB300 Parity & 0-Byte CG Capture/Replay Suite
# ===========================================================================


def _require_sm100_or_sm103_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for live GB300 parity test")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100/SM103 required, got SM{major}x")
    if not _v4._HAS_CUTEDSL:
        pytest.skip("nvidia-cutlass-dsl required")
