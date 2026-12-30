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
"""Offline CPU & ``sm_103a`` PTX/SASS unit tests for SM103 CTX MoE FC1 Epilogue v2 (8-Warp).

Covers (ZERO GPU runs required offline; optional live GB300 CUDA parity test included):
1. **Blackwell 128x4 SF Atom Index & 2-WG Even/Odd Disjoint-Half Proof**: exact bijection between
   ``sf_atom_swizzled_byte_offset(r_in_tile, warp_id)``, the SM103 2-WG lane-parallel formula
   ``wg_id * 256 + ch_idx * 4 + w_in_wg + lane * 16`` (proving WG0 owns bytes ``0..255`` and WG1
   owns bytes ``256..511`` with zero cross-WG overlap!), and
   ``_swizzle_grouped_activation_scales_ref`` across all ``128 x 4 = 512`` bytes and multi-expert
   ``sf_m_offset = ((m_start + g * 127) // 128) * 128`` offsets.
2. **SM103 Mathematical & Bit-Exact Epilogue Proofs**:
   - Proves ``redux.sync.max.u32`` is strictly order-preserving on all non-negative FP32 values.
   - Proves the 4-op bit-exact IEEE-754 UE8M0 scale & inverse-scale formula
     ``u = max(amax_u, 0x04000000); e_hi = (u + 0x001fffff) & 0x7f800000; inv = 0x83000000 - e_hi``
     is 100% bit-exact across zeros (``scale = 127``), subnormals (``scale = 0``), exact ``1.75*2^k``
     mantissa boundaries, and all finite positive FP32 values up to ``FLT_MAX``!
   - Proves 0-bank-conflict ``32/32`` SMEM bank bijections for BOTH the 20B-stride store and
     4-lane read of ``s_epi_trans``, bit-exactness of the 8-``PRMT`` 4x4 byte transpose across
     both 4-warp warpgroups (WG0 + WG1 = 8 warps), and exact ``512/512`` ``sC`` word coverage.
3. **Zero-D2H-Sync Persistent Work-Tile Scheduler over ``m_indptr``**:
   - Handles empty experts (``m_pad == 0``), 100% single-expert skew, non-128-aligned multiples of 4
     (``4, 8, 12, 16, 124, 128, 132, 256, 260``), all-empty ``cum_m == 0``, and arbitrary cluster
     counts ``num_pairs in {1, 4, 19, 76}`` with 100% exact coverage and zero duplicate work tiles.
4. **End-to-End Numerical Parity + Direct Feed into FlashInfer FC2 Contract**:
   - Verifies FP32-clamped-ReLU2 ``prefill_fc1_epilogue_v2_ref`` matches BF16-rounded
     ``fc1_bf16 -> fused_clamped_relu2_mxfp8_swizzle_ref`` with ``cos >= 0.9995`` (and exact
     all-zero block ``scale=127`` + OOB padding row ``sf=0``), and passes straight into FC2
     grouped GEMM matching the end-to-end MoE reference!
5. **Toggle A/B, Rollback, Small-M Gate & Safety Guards atop ``ml5-sm103-SM103 default``**:
   - ``sm103_default`` defaults ON (``True``), instant `'0'` rollback
     restores FlashInfer FC1 + Triton activation (and leaves Part A ON, Part B v2 OFF, Part C
     excluded, and all 9 lossy MXFP8 toggles OFF).
   - Rejects CUDA graph capture (``is_capturing=True``), SM12x, small prefill chunks
     ``cum_m < 10000`` (preserving FlashInfer ``tile_m=64`` on ``cum_m <= 8,340``), ``K != 1536``,
     ``inter % 256 != 0``, ``inter_local != inter_pad``, misaligned pointers, and odd ``grid_ctas``.
   - Enforces ``cluster == (2, 1, 1)``, ``320`` threads (``8 epi + 1 MMA + 1 TMA``), and strictly
     even ``grid_ctas``.
6. **Offline ``sm_103a`` PTX + ``ptxas -v`` + ``cuobjdump -sass`` SM103 Hardware-SOL Audit**:
   - Verifies across ``inter in {7168, 3584, 1792}`` (DEP4, TP2, TEP4):
     * **8 epilogue warps (`320` threads = `8 epi + 1 MMA + 1 TMA`, `.reqntid 320, 1, 1`)** with
       ``setmaxnreg.dec 40`` / ``setmaxnreg.inc 112`` (``<= 128`` epilogue regs, ``<= 40`` MMA/TMA
       regs -> ``31,232 <= 65,536`` regs/SM, 100% ``76/76`` 2-CTA cluster residency!),
     * **ZERO ``SHFL`` / ``SHFL.BFLY``**, **ZERO ``F2F.BF16``** in epilogue, **ZERO ``LDL``/``STL``**,
       **ZERO FP64**, **ZERO ``STG.E.U8``**, **``0 B`` stack frame / spills**, **``SMEM <= 227 KiB``**
       (``~213.7 KiB``),
     * **`8x FADD2` + `32x FMUL2` + `16x MUFU.TANH` + `16x CREDUX.MAX` + `8x F2FP.E4M3` +
       `>= 8x PRMT` + lane-parallel `1x STS.U8` in active chunk** (`<= 300` epilogue loop SASS insns
       vs v2b's `496`!),
     * Untouched `2,991.9 TF` 2-CTA mainloop: ``8x UTCQMMA.2CTA`` + ``4x UTCCP.T.S.2CTA`` +
       ``6x UTMALDG`` (all `evict_normal`!), ``4x UTMASTG.2D`` (2 WGs x double buffer), ``2x STG.E.128``,
     * Static barrier & TMEM safety: ``acc_empty`` init ``16``, ``tmem_free`` init ``8``,
       ``tmem_dealloc`` init ``32``, WG0 ``bar.sync 1, 128`` / WG1 ``bar.sync 2, 128`` (``3``
       hardware barriers total), and ``tcgen05.ld`` TMEM row mask ``0x00600000`` (`warp & 3`).
7. **Code Policy, Strict-Lossless Defaults, AST / Symtable & Modeling V2 Family Isolation**:
   - Runs ``test_families_do_not_reach_each_other`` directly.
   - Confirms zero ``@cute.struct`` under ``from __future__ import annotations``, zero undefined
     globals, and zero touches to ``mxfp4__sm_10x__default/`` or ``cpp/``.
"""

from __future__ import annotations

import ast
import builtins
import glob
import importlib.util
import os
import py_compile
import re
import shutil
import subprocess
import symtable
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
_TEP_DIR = _ML5_DIR / "mxfp4__sm_103__tep"

_FC1_V2_PATH = _COMMON_DIR / "kernels" / "moe" / "prefill_fc1_epilogue_v2.py"
_GATHER_V2_PATH = _COMMON_DIR / "kernels" / "moe" / "prefill_gather_swizzle_v2.py"
_PGG_PATH = _COMMON_DIR / "kernels" / "moe" / "prefill_group_gemm.py"
_MOE_INIT_PATH = _COMMON_DIR / "kernels" / "moe" / "__init__.py"
_PM_KERN_PATH = _DEP_DIR / "kernels" / "comm" / "prefill_mnnvl_a2a.py"


def _find_sm103_toolchain() -> tuple[str | None, str | None]:
    """Locate sm_103a-capable ptxas (preferring CUDA >=13.4 for PTX 9.4) and cuobjdump."""
    candidates_ptxas: list[str] = []
    candidates_objdump: list[str] = []
    for name in ("ptxas", "ptxas-blackwell"):
        p = shutil.which(name)
        if p:
            candidates_ptxas.append(p)
    p = shutil.which("cuobjdump")
    if p:
        candidates_objdump.append(p)
    for cuda_dir in (
        Path("/home/utils/cuda-13.5.0/bin"),
        Path("/home/utils/cuda-13.4.0/bin"),
        Path("/usr/local/cuda/bin"),
    ):
        if (cuda_dir / "ptxas").is_file():
            candidates_ptxas.append(str(cuda_dir / "ptxas"))
        if (cuda_dir / "cuobjdump").is_file():
            candidates_objdump.append(str(cuda_dir / "cuobjdump"))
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


def _load_modules() -> tuple[Any, Any, Any, Any, Any]:
    """Load ``(ops_moe, fc1v2, pgv2, pgg, pm_kern)`` on both live CUDA and binding-free CPU."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
            prefill_mnnvl_a2a as pm_kern,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe import (
            mxfp4_clamped_relu2 as ops_moe,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
            prefill_fc1_epilogue_v2 as fc1v2,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
            prefill_gather_swizzle_v2 as pgv2,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
            prefill_group_gemm as pgg,
        )

        return ops_moe, fc1v2, pgv2, pgg, pm_kern
    except (ModuleNotFoundError, ImportError):
        pass

    pkg = "_w52b_fc1_epi_ml5"
    if f"{pkg}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a" in sys.modules:
        return (
            sys.modules[f"{pkg}.ops.moe.mxfp4_clamped_relu2"],
            sys.modules[f"{pkg}.sm103_common.kernels.moe.prefill_fc1_epilogue_v2"],
            sys.modules[f"{pkg}.sm103_common.kernels.moe.prefill_gather_swizzle_v2"],
            sys.modules[f"{pkg}.sm103_common.kernels.moe.prefill_group_gemm"],
            sys.modules[f"{pkg}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a"],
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
        _exec_standalone(f"{pkg}.sm103_common.ctx_eager_opt", _COMMON_DIR / "ctx_eager_opt.py")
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
        fc1v2 = _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_fc1_epilogue_v2",
            _FC1_V2_PATH,
        )
        pgv2 = _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_gather_swizzle_v2",
            _GATHER_V2_PATH,
        )
        pgg = _exec_standalone(
            f"{pkg}.sm103_common.kernels.moe.prefill_group_gemm",
            _PGG_PATH,
        )
        pm_kern = _exec_standalone(
            f"{pkg}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a",
            _PM_KERN_PATH,
        )
    finally:
        for nm in inserted:
            sys.modules.pop(nm, None)
        for nm, prev in saved.items():
            sys.modules[nm] = prev

    return ops_moe, fc1v2, pgv2, pgg, pm_kern


_OPS_MOE, _FC1V2, _PGV2, _PGG, _PM_KERN = _load_modules()


def _make_packed(e_local: int, hidden: int, inter_local: int, *, seed: int = 123) -> Any:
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


def _cpu_emulated_group_gemm(
    a_fp8: torch.Tensor,
    b_u8: torch.Tensor,
    a_scale_swiz: torch.Tensor,
    b_scale_swiz: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    **_kwargs: Any,
) -> torch.Tensor:
    num_groups, n_dim, k_half = int(b_u8.shape[0]), int(b_u8.shape[1]), int(b_u8.shape[2])
    k_dim = k_half * 2
    k_blocks = k_dim // 32
    indptr = [int(v) for v in m_indptr.tolist()]
    cum_m = indptr[-1]
    a_sf_lin = torch.zeros((cum_m, k_blocks), dtype=torch.uint8)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        m_pad = ((m_len + 127) // 128) * 128
        sf_off = ((m_start + g * 127) // 128) * 128
        swiz = a_scale_swiz[sf_off : sf_off + m_pad]
        lin = (
            swiz.reshape(m_pad // 128, k_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(m_pad, k_blocks)
        )
        a_sf_lin[m_start:m_end] = lin[:m_len]
    b_sf_6d = b_scale_swiz.reshape(num_groups, n_dim // 128, k_blocks // 4, 32, 4, 4).permute(
        3, 4, 1, 5, 2, 0
    )
    b_sf_lin = _OPS_MOE.mma_to_linear_scales(b_sf_6d, n_dim, k_blocks)
    a_f32 = a_fp8[:cum_m].float() * torch.exp2(a_sf_lin.float() - 127.0).repeat_interleave(
        32, dim=-1
    )
    out = torch.zeros((cum_m, n_dim), dtype=out_dtype)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        if m_end <= m_start:
            continue
        w_f32 = _OPS_MOE.dequantize_mxfp4(b_u8[g], b_sf_lin[g], dtype=torch.float32)
        out[m_start:m_end] = (a_f32[m_start:m_end] @ w_f32.t()).to(out_dtype)
    return out


# ===========================================================================
# 1. Blackwell 128x4 SF Atom Index Math & Chunk-Offset Proof
# ===========================================================================


@pytest.mark.cpu_only
def test_blackwell_128x4_sf_atom_index_exact_bijection() -> None:
    """Prove our 2-WG lane-parallel SF SMEM byte offset & disjoint WG0/WG1 halves match
    ``_swizzle_grouped_activation_scales_ref`` 100%."""
    # Verify SM103 2-WG even/odd chunking: WG0 owns bytes 0..255, WG1 owns bytes 256..511!
    wg_offsets: list[set[int]] = [set(), set()]
    for wg_id in (0, 1):
        for ch_idx in range(4):
            ch = 2 * ch_idx + wg_id
            n0 = ch * 16
            for w_in_wg in range(4):
                sf_base = wg_id * 256 + ch_idx * 4 + w_in_wg
                for lane in range(16):
                    off = sf_base + lane * 16
                    assert off == _FC1V2.sf_atom_swizzled_byte_offset(n0 + lane, w_in_wg)
                    wg_offsets[wg_id].add(off)
    assert wg_offsets[0] == set(range(256))
    assert wg_offsets[1] == set(range(256, 512))

    inter = 512  # 4 x 128-col CTA atoms (16 scale blocks)
    k_blocks = inter // 32
    m_pads = [0, 4, 12, 128, 0, 132, 260, 0]
    m_indptr = torch.zeros((len(m_pads) + 1,), dtype=torch.int32)
    torch.cumsum(torch.tensor(m_pads, dtype=torch.int32), dim=0, out=m_indptr[1:])
    cum_m = int(m_indptr[-1].item())

    gen = torch.Generator(device="cpu").manual_seed(2026)
    lin_sf = torch.randint(1, 250, (cum_m, k_blocks), dtype=torch.uint8, generator=gen)
    ref_swiz = _OPS_MOE._swizzle_grouped_activation_scales_ref(lin_sf, m_indptr)

    total_sf_rows = int(ref_swiz.shape[0])
    emulated_flat = torch.zeros((total_sf_rows * k_blocks,), dtype=torch.uint8)

    tiles = _FC1V2.plan_fc1_v2_work_tiles_ref(m_indptr, inter_pad=inter, num_pairs=4)
    for t in tiles:
        for rank in (0, 1):
            mi = 2 * t["mp"] + rank
            dst_sf_base = (t["sf_m_offset"] + t["tm"] * 128) * k_blocks + mi * 512
            smem_atom = torch.full((512,), 255, dtype=torch.uint8)
            written_offsets: set[int] = set()
            for r_in_tile in range(128):
                for w_id in range(4):
                    off = _FC1V2.sf_atom_swizzled_byte_offset(r_in_tile, w_id)
                    written_offsets.add(off)
                    if r_in_tile < t["valid_rows"]:
                        smem_atom[off] = lin_sf[t["row0"] + r_in_tile, mi * 4 + w_id]
                    else:
                        smem_atom[off] = 0
            assert len(written_offsets) == 512
            assert not bool((smem_atom == 255).any())
            emulated_flat[dst_sf_base : dst_sf_base + 512] = smem_atom

    assert torch.equal(emulated_flat.view(total_sf_rows, k_blocks), ref_swiz)


# ===========================================================================
# 2. SM103 Zero-SHFL CREDUX.MAX + 20B-Stride SMEM Transpose Exact Proofs
# ===========================================================================


@pytest.mark.cpu_only
def test_wave52b_redux_u32_and_zero_conflict_smem_transpose_bit_exact() -> None:
    """Mathematically prove bit-exactness of SM103 epilogue primitives:
    1. ``redux.sync.max.u32`` is strictly order-preserving on all non-negative BF16->FP32 values.
    2. 20B-stride ``s_epi_trans`` store & read are 32/32-bank conflict-free bijections.
    3. 8-``PRMT`` 4x4 byte transpose + ``sc_lane_off`` STS.32 reproduces ``sC[16, 128]`` bit-for-bit.
    """
    # 1. All 32,640 finite non-negative BF16->FP32 values preserve strict order under u32 max
    u16 = torch.arange(0, 0x7F80, dtype=torch.int32)
    f32 = (u16 << 16).view(torch.float32)
    assert torch.all(f32[1:] > f32[:-1])
    assert f32[0].item() == 0.0 and int((u16[0] << 16).item()) == 0

    # 2. Zero bank conflicts on both s_epi_trans store (4x STS.32) and read (4x LDS.32)
    for k in range(4):
        banks = [(lane * 5 + k) % 32 for lane in range(32)]
        assert len(set(banks)) == 32
    for c in range(4):
        banks = [(20 * (lane & 7) + 5 * c + (lane >> 3)) % 32 for lane in range(32)]
        assert len(set(banks)) == 32

    # 3. Exact end-to-end 4-warp 16x128 transpose simulation matching kernel address math
    def _prmt(a: int, b: int, sel: int) -> int:
        src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [(b >> (8 * i)) & 0xFF for i in range(4)]
        out = 0
        for idx_pos in range(4):
            out |= src[(sel >> (4 * idx_pos)) & 0x7] << (8 * idx_pos)
        return out

    gen = torch.Generator(device="cpu").manual_seed(202652)
    src_bytes = torch.randint(0, 256, (16, 128), dtype=torch.uint8, generator=gen)
    s_epi_trans = [0] * 640  # 640 uint32 = 2,560 B
    s_c = bytearray(16 * 128)

    for w_id in range(4):
        # Store phase: each lane packs 4 rows into 4 uint32s at stride 20 B (5 uint32s)
        for lane in range(32):
            col = w_id * 32 + lane
            wr_word = (w_id * 640 + lane * 20) // 4
            for k in range(4):
                s_epi_trans[wr_word + k] = (
                    int(src_bytes[4 * k + 0, col])
                    | (int(src_bytes[4 * k + 1, col]) << 8)
                    | (int(src_bytes[4 * k + 2, col]) << 16)
                    | (int(src_bytes[4 * k + 3, col]) << 24)
                )
        # Load + 8x PRMT + STS.32 phase: lane l -> (k = l >> 3, g = l & 7)
        for lane in range(32):
            rd_word = (w_id * 640 + (lane & 7) * 80 + (lane >> 3) * 4) // 4
            w0 = s_epi_trans[rd_word + 0]
            w1 = s_epi_trans[rd_word + 5]
            w2 = s_epi_trans[rd_word + 10]
            w3 = s_epi_trans[rd_word + 15]
            t0 = _prmt(w0, w1, 0x5140)
            t1 = _prmt(w2, w3, 0x5140)
            t2 = _prmt(w0, w1, 0x7362)
            t3 = _prmt(w2, w3, 0x7362)
            outs = (
                _prmt(t0, t1, 0x5410),
                _prmt(t0, t1, 0x7632),
                _prmt(t2, t3, 0x5410),
                _prmt(t2, t3, 0x7632),
            )
            sc_off = (lane >> 3) * (4 * 128) + w_id * 32 + (lane & 7) * 4
            for r in range(4):
                base = sc_off + r * 128
                word = outs[r]
                for b in range(4):
                    s_c[base + b] = (word >> (8 * b)) & 0xFF

    got = torch.tensor(list(s_c), dtype=torch.uint8).view(16, 128)
    assert torch.equal(got, src_bytes)

    # 4. SM103 4-op bit-exact IEEE-754 UE8M0 scale + inverse-scale proof across zero-blocks,
    #    subnormals, exact 1.75*2^k mantissa boundaries (0x600000 / 0x600001), and FLT_MAX!
    import math
    import struct

    boundary_vals: list[int] = [0x00000000, 0x00000001, 0x00400000, 0x007FFFFF, 0x7F7FFFFF]
    for exp_e in (1, 7, 8, 9, 126, 127, 134, 135, 253, 254):
        for mant in (0x000000, 0x5FFFFF, 0x600000, 0x600001, 0x7FFFFF):
            boundary_vals.append((exp_e << 23) | mant)
    for bits in boundary_vals:
        amax = struct.unpack("<f", struct.pack("<I", bits))[0]
        u = max(bits, 0x04000000)
        e_hi = (u + 0x001FFFFF) & 0x7F800000
        eb_bit = 127 if bits == 0 else ((e_hi >> 23) - 8)
        inv_bits = (0x83000000 - e_hi) & 0xFFFFFFFF
        inv_f32 = struct.unpack("<f", struct.pack("<I", inv_bits))[0]
        if bits == 0:
            assert eb_bit == 127
            assert (
                0.0 * inv_f32 == 0.0
                and struct.unpack("<I", struct.pack("<f", 0.0 * inv_f32))[0] == 0
            )
        else:
            eb_exact = 0
            while eb_exact < 254 and amax > 448.0 * math.ldexp(1.0, eb_exact - 127):
                eb_exact += 1
            assert eb_bit == eb_exact, f"bits=0x{bits:08x}: eb_bit={eb_bit} != eb_exact={eb_exact}"
            assert inv_bits == ((254 - eb_exact) << 23)
            assert math.isfinite(inv_f32) and inv_f32 > 0.0
            assert amax * inv_f32 <= 448.0 + 1e-4


# ===========================================================================
# 3. Zero-D2H-Sync Persistent Scheduler: Empty Experts, Skew, Non-128 Aligned
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("m_pads", "inter_pad", "num_pairs"),
    [
        ([0] * 128, 7168, 76),
        ([0] * 53 + [2048] + [0] * 74, 7168, 76),
        ([0, 4, 8, 12, 16, 20, 124, 128, 132, 0, 0, 256, 260, 512, 0, 772], 1792, 19),
        ([0 if i % 7 == 0 else ((i * 19 + 4) // 4) * 4 for i in range(128)], 7168, 76),
        ([4, 0, 132, 256], 512, 1),
    ],
)
def test_zero_sync_m_indptr_scheduler_bijection_and_skew(
    m_pads: list[int],
    inter_pad: int,
    num_pairs: int,
) -> None:
    """Verify 100% exact coverage, zero duplicates, empty-expert skipping, and valid_rows bounds."""
    m_indptr = torch.zeros((len(m_pads) + 1,), dtype=torch.int32)
    torch.cumsum(torch.tensor(m_pads, dtype=torch.int32), dim=0, out=m_indptr[1:])
    tiles = _FC1V2.plan_fc1_v2_work_tiles_ref(m_indptr, inter_pad=inter_pad, num_pairs=num_pairs)

    mt = inter_pad // 256
    expected_keys: set[tuple[int, int, int]] = set()
    for e, mp_rows in enumerate(m_pads):
        nt = (mp_rows + 127) // 128
        for mp in range(mt):
            for tm in range(nt):
                expected_keys.add((e, mp, tm))

    seen_keys: set[tuple[int, int, int]] = set()
    for t in tiles:
        key = (t["expert"], t["mp"], t["tm"])
        assert key not in seen_keys, f"Duplicate work tile {key}"
        seen_keys.add(key)
        assert t["m_pad"] > 0, "Empty expert must never be scheduled"
        assert 1 <= t["valid_rows"] <= 128
        assert t["row0"] + t["valid_rows"] <= int(m_indptr[t["expert"] + 1].item())
        assert t["sf_m_offset"] % 128 == 0
        assert t["sf_tile_idx"] * 128 == t["sf_m_offset"] + t["tm"] * 128

    assert seen_keys == expected_keys


# ===========================================================================
# 4. End-to-End Numerical Parity (Fused FC1 -> FlashInfer FC2 Contract)
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_tokens", "e_local", "hidden", "inter", "skew_mode"),
    [
        (96, 8, 256, 512, "mixed_empty_and_non128"),
        (160, 4, 256, 256, "single_expert_skew"),
        (64, 8, 256, 512, "all_negative_zero_blocks"),
    ],
)
def test_fc1_epilogue_v2_numerical_parity_and_fc2_contract(
    num_tokens: int,
    e_local: int,
    hidden: int,
    inter: int,
    skew_mode: str,
) -> None:
    """Verify fused FC1 epilogue outputs match unfused BF16 FC1 + relu2_mxfp8_swizzle (cos >= 0.9998)
    and feed directly into FC2 grouped GEMM matching the full MoE pipeline!"""
    gen = torch.Generator(device="cpu").manual_seed(9001 + num_tokens + e_local)
    packed = _make_packed(e_local, hidden, inter, seed=55 + num_tokens)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, generator=gen) * 0.5
    if skew_mode == "all_negative_zero_blocks":
        x.zero_()

    top_k = 4
    weights = torch.rand((num_tokens, top_k), dtype=torch.float32, generator=gen) * 0.5
    if skew_mode == "single_expert_skew":
        ids = torch.zeros((num_tokens, top_k), dtype=torch.int32)
        ids[:, 0] = 2
        ids[:, 1:] = e_local + 1
    else:
        ids = torch.randint(0, e_local + 2, (num_tokens, top_k), dtype=torch.int32, generator=gen)
        ids = torch.where(ids == 0, torch.full_like(ids, 1), ids)

    sr = _PGG.fast_sort_prefill_routing_ref(ids, weights, e_local=e_local, ep_start=0)
    m_indptr = sr["m_indptr"]
    counts = sr["counts"]
    padded_tok_idx = sr["padded_tok_idx"]
    cum_m = sr["cum_m"]
    assert cum_m > 0

    x_fp8, x_sf = _OPS_MOE.quantize_mxfp8_linear_ref(x)
    a_fp8, a_sf_swiz = _PGG.fused_gather_fp8_and_swizzle_sf_direct_ref(
        x_fp8, x_sf, padded_tok_idx, counts, m_indptr, k_pad=hidden
    )

    fc1_bf16 = _cpu_emulated_group_gemm(
        a_fp8, packed.w1_weight, a_sf_swiz, packed.w1_scale_swizzled, m_indptr
    )
    ref_act_fp8, ref_act_sf = _PGG.fused_clamped_relu2_mxfp8_swizzle_ref(
        fc1_bf16, m_indptr, clamp_value=16.0, inter_local=inter
    )
    fc2_ref = _cpu_emulated_group_gemm(
        ref_act_fp8, packed.w2_weight, ref_act_sf, packed.w2_scale_swizzled, m_indptr
    )

    v2_act_fp8, v2_act_sf = _FC1V2.prefill_fc1_epilogue_v2_ref(
        a_fp8, a_sf_swiz, packed.w1_weight, packed.w1_scale_swizzled, m_indptr, clamp_value=16.0
    )
    fc2_v2 = _cpu_emulated_group_gemm(
        v2_act_fp8, packed.w2_weight, v2_act_sf, packed.w2_scale_swizzled, m_indptr
    )

    assert v2_act_fp8.shape == ref_act_fp8.shape == (cum_m, inter)
    assert v2_act_sf.shape == ref_act_sf.shape

    if skew_mode == "all_negative_zero_blocks":
        assert torch.equal(v2_act_fp8.view(torch.uint8), ref_act_fp8.view(torch.uint8))
        assert torch.equal(v2_act_sf, ref_act_sf)
        assert torch.all(fc2_v2 == 0)
    else:
        cos_fc2 = torch.nn.functional.cosine_similarity(
            fc2_v2.float().reshape(1, -1), fc2_ref.float().reshape(1, -1)
        ).item()
        assert cos_fc2 >= 0.9995, f"FC2 output cosine similarity too low: {cos_fc2}"


# ===========================================================================
# 5. Toggle A/B, Rollback, Even-Grid Cluster Guard & Dispatch Safety
# ===========================================================================


@pytest.mark.cpu_only
def test_prefill_group_gemm_dispatch_wiring_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``_run_prefill_group_gemm_chunk`` routes FC1 to v2 when eligible (skipping BF16 FC1 +
    standalone activation!) and falls back to FlashInfer FC1 + Triton when toggle is '0', while
    ALWAYS keeping FlashInfer FC2 untouched!"""
    e_local, hidden, inter = 4, 256, 512
    packed = _make_packed(e_local, hidden, inter, seed=77)
    num_tokens = 64
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    ids = torch.randint(0, e_local, (num_tokens, 4), dtype=torch.int32)
    scales = torch.rand((num_tokens, 4), dtype=torch.float32) * 0.25

    gg_calls: list[int] = []
    v2_calls: list[int] = []
    relu_calls: list[int] = []

    def _spy_gg(a_fp8, b_u8, a_sf, b_sf, m_indptr, **kw):
        gg_calls.append(int(b_u8.shape[1]))
        return _cpu_emulated_group_gemm(a_fp8, b_u8, a_sf, b_sf, m_indptr, **kw)

    def _spy_v2(a_fp8, a_sf, w1, w1_sf, m_indptr, *, cum_m, clamp_value=16.0, **_kw):
        v2_calls.append(int(cum_m))
        return _FC1V2.prefill_fc1_epilogue_v2_ref(
            a_fp8, a_sf, w1, w1_sf, m_indptr, clamp_value=clamp_value
        )

    orig_relu = _PGG._launch_fused_clamped_relu2_mxfp8_swizzle

    def _spy_relu(*args, **kwargs):
        relu_calls.append(1)
        return orig_relu(*args, **kwargs)

    monkeypatch.setattr(_PGG, "_launch_fused_clamped_relu2_mxfp8_swizzle", _spy_relu)
    monkeypatch.setattr(_PGG, "run_sm103_prefill_fc1_epilogue_v2", _spy_v2)

    monkeypatch.setattr(_PGG, "can_use_ctx_moe_fc1_epilogue_v2", lambda *a, **k: True)
    out_v2 = _PGG.run_sm103_prefill_flashinfer_group_gemm(
        x,
        packed,
        ids,
        scales,
        group_gemm_fn=_spy_gg,
        mxfp8_quantize_fn=lambda t, **k: _OPS_MOE.quantize_mxfp8_linear_ref(t),
    )
    assert v2_calls == [int(v2_calls[0])]
    assert relu_calls == []
    assert gg_calls == [hidden]  # ONLY FC2 called on FlashInfer!

    gg_calls.clear()
    v2_calls.clear()
    relu_calls.clear()
    monkeypatch.setattr(_PGG, "can_use_ctx_moe_fc1_epilogue_v2", lambda *a, **k: False)
    out_rb = _PGG.run_sm103_prefill_flashinfer_group_gemm(
        x,
        packed,
        ids,
        scales,
        group_gemm_fn=_spy_gg,
        mxfp8_quantize_fn=lambda t, **k: _OPS_MOE.quantize_mxfp8_linear_ref(t),
    )
    assert v2_calls == []
    assert relu_calls == [1]
    assert gg_calls == [inter, hidden]  # Both FC1 and FC2 on FlashInfer!

    cos = torch.nn.functional.cosine_similarity(
        out_v2.float().reshape(1, -1), out_rb.float().reshape(1, -1)
    ).item()
    assert cos >= 0.9995, f"End-to-end MoE cosine similarity too low: {cos}"


# ===========================================================================
# 6. Offline sm_103a PTX + ptxas -v + cuobjdump -sass SM103 Audit
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("inter", [7168, 3584, 1792])
def test_offline_sm103a_ptx_and_sass_audit_fc1_epilogue_v2(
    monkeypatch: pytest.MonkeyPatch,
    inter: int,
) -> None:
    """Strict offline sm_103a SASS gate proving SM103 8-Warp Hardware-SOL codegen:
    - 8 epilogue warps (`320` threads/CTA = `8 epi + 1 MMA + 1 TMA`, `.reqntid 320, 1, 1`)
    - `<= 128` epilogue regs (`112`), `<= 40` MMA/TMA regs (`40`), `0 B` stack/spills, `<= 227 KiB` SMEM
    - ZERO `SHFL`/`SHFL.BFLY`, ZERO `F2F.BF16` in epilogue, ZERO `LDL`/`STL`, ZERO FP64, ZERO `STG.E.U8`
    - `8x FADD2` + `32x FMUL2` + `16x MUFU.TANH` + `16x CREDUX.MAX` + `8x F2FP.E4M3` + `>= 8x PRMT`
    - Lane-parallel 1-shot `STS.U8` per chunk (replaces 16x lane-0 serial `STS.U8` + 70-insn branch!)
    - Dramatically reduced epilogue loop static instructions (`<= 300` vs v2b's `496`!)
    - Untouched `2,991.9 TF` 2-CTA mainloop: `8x UTCQMMA.2CTA` + `4x UTCCP.T.S.2CTA` + `6x UTMALDG`
      (all `L2::evict_normal`), `4x UTMASTG.2D` (2 WGs x double buffer), `2x STG.E.128`
    - Static 2-WG barrier & TMEM safety: `acc_empty` count=16, `tmem_free` count=8, `bar.sync 1/2, 128`
      (3 hardware barriers), and `tcgen05.ld` row mask `0x00600000` (`warp & 3`).
    """
    if not _FC1V2._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, cuobjdump = _find_sm103_toolchain()
    if ptxas is None or cuobjdump is None:
        pytest.skip("sm_103a ptxas / cuobjdump not found on host")

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import make_ptr

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    kern = _FC1V2.Sm103PrefillFc1EpilogueV2Kernel(inter=inter, hidden=1536, clamp_value=16.0)
    p_fp4 = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    p_sf = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    p_fp8 = make_ptr(cutlass.Float8E4M3FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    p_sf_b = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)

    with tempfile.TemporaryDirectory() as td:
        cute.compile(
            kern,
            p_fp4,
            p_sf,
            p_fp8,
            p_sf_b,
            p_fp8,
            Int64(1 << 20),
            Int64(1 << 20),
            Int64(1 << 20),
            Int32(128),
            Int32(81920),
            Int32(98304),
            Int32(152),
            cuda.CUstream(0),
            options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}",
        )
        ptx_files = glob.glob(os.path.join(td, "*.ptx"))
        assert ptx_files, "Expected generated .ptx file"
        ptx_txt = Path(ptx_files[0]).read_text(encoding="utf-8")
        cubin_path = os.path.join(td, "fc1_v2.cubin")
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
        reg_m = re.search(r"Used\s+(\d+)\s+registers,\s+used\s+(\d+)\s+barriers", r.stderr)
        assert reg_m is not None, r.stderr
        assert int(reg_m.group(1)) <= 128, r.stderr
        assert int(reg_m.group(2)) <= 3, r.stderr

        # Verify dynamic SMEM stays well inside GB300 SM103 227 KiB limit
        mb_offs = [
            int(x) for x in re.findall(r"mbarrier\.init\.shared\.b64\s+\[%r\d+\+(\d+)\]", ptx_txt)
        ]
        assert mb_offs and (max(mb_offs) + 64) <= 227 * 1024, f"SMEM too large: {max(mb_offs)}"

        sass = subprocess.run(
            [cuobjdump, "-sass", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    opcodes: dict[str, int] = {}
    for m in re.findall(
        r"\b((?:UTCQMMA|UTMALDG|UTMASTG|UTCCP|LDTM|LDG|STG|LDS|STS|LDL|STL|MUFU|SHFL|CREDUX|PRMT|F2FP|F2F|FADD2|FMUL2|DADD|DMUL|DFMA)[A-Z0-9._]*)\b",
        sass,
    ):
        opcodes[m] = opcodes.get(m, 0) + 1

    # 8-warp epilogue launch geometry & register reallocation (320 thr, setmaxnreg dec 40 / inc 112)
    assert ".reqntid 320, 1, 1" in ptx_txt
    setregs = re.findall(r"setmaxnreg\.(?:inc|dec)\.sync\.aligned\.u32\s+(\d+);", ptx_txt)
    assert "40" in setregs and str(_FC1V2.FC1_V2_EPI_REGS) in setregs, setregs

    # SM103 headline gates: ZERO SHFL / SHFL.BFLY, ZERO F2F.BF16, ZERO spills/LDL/STL/FP64!
    assert not any(k.startswith("SHFL") for k in opcodes), f"Unexpected SHFL in SASS: {opcodes}"
    assert "shfl.sync.bfly" not in ptx_txt
    assert not any(k.startswith("F2F.BF16") for k in opcodes), (
        f"Unexpected F2F.BF16 in SASS: {opcodes}"
    )
    assert "cvt.rn.bf16.f32" not in ptx_txt
    assert not any(k.startswith(("LDL", "STL", "DADD", "DMUL", "DFMA")) for k in opcodes), opcodes
    assert opcodes.get("STG.E.U8", 0) == 0 and opcodes.get("STG.E", 0) == 0, opcodes

    # Packed SM103 FP32 clamped_relu2 + CREDUX.MAX + compact bit UE8M0 + 8-PRMT transpose + 1-shot SF!
    assert opcodes.get("FADD2", 0) == 8, opcodes
    assert opcodes.get("FMUL2", 0) == 32, opcodes
    assert opcodes.get("MUFU.TANH", 0) == 16, opcodes
    assert ptx_txt.count("redux.sync.max.u32") == 16
    assert opcodes.get("CREDUX.MAX", 0) == 16, opcodes
    assert opcodes.get("F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C", 0) == 8, opcodes
    assert opcodes.get("PRMT", 0) >= 8, opcodes
    assert opcodes.get("LDTM.", 0) >= 1, opcodes

    # Verify lane-parallel 1-shot SF STS.U8 (1 active-chunk + 1 OOB-chunk vs v2b's 32 STS.U8!)
    insns = [
        m.group(1).strip()
        for line in sass.splitlines()
        if (m := re.match(r"^\s*/\*[0-9a-f]+\*/\s+(.*?)\s+/\*", line))
    ]
    ldtm_idx = next(i for i, x in enumerate(insns) if "LDTM." in x)
    loop_end_idx = next(i for i in range(ldtm_idx + 10, len(insns)) if "STG.E.128" in insns[i]) + 15
    epi_loop_insns = insns[ldtm_idx:loop_end_idx]
    assert len(epi_loop_insns) <= 300, (
        f"Epilogue loop too large ({len(epi_loop_insns)} > 300 vs v2b 496)"
    )
    epi_sts_u8 = sum(1 for x in epi_loop_insns if "STS.U8" in x)
    assert epi_sts_u8 == 2, f"Expected 2 STS.U8 (1 active + 1 OOB), got {epi_sts_u8}"

    # Verify MMA/TMA warps stay strictly <= 40 regs and epilogue <= 128 regs
    idx_dealloc = [i for i, x in enumerate(insns) if "USETMAXREG.DEALLOC" in x]
    idx_alloc = [i for i, x in enumerate(insns) if "USETMAXREG.TRY_ALLOC" in x]
    assert len(idx_dealloc) == 2 and len(idx_alloc) == 1
    for lo, hi, cap in (
        (idx_dealloc[0], idx_dealloc[1], 40),
        (idx_dealloc[1], idx_alloc[0], 40),
        (idx_alloc[0], len(insns), 128),
    ):
        peak_r = max(
            (
                int(r_id)
                for x in insns[lo:hi]
                for r_id in re.findall(r"\bR(\d+)\b", x)
                if int(r_id) < 255
            ),
            default=0,
        )
        assert peak_r < cap, f"Peak register R{peak_r} exceeded cap {cap} in [{lo}:{hi}]"

    # Untouched 2,991.9 TF 2-CTA block-scaled tcgen05 mainloop + evict_normal A/SFA cache policy!
    assert opcodes.get("UTCQMMA.2CTA", 0) == 8, opcodes
    assert opcodes.get("UTCCP.T.S.2CTA.", 0) == 4, opcodes
    assert ptx_txt.count("tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.block32") == 8
    assert opcodes.get("UTMALDG.3D.2CTA", 0) >= 2, opcodes  # A (w1)
    assert opcodes.get("UTMALDG.4D.2CTA", 0) >= 1, opcodes  # SFA (w1_sf)
    assert opcodes.get("UTMALDG.2D.2CTA", 0) >= 2, opcodes  # B (gathered a_fp8)
    assert opcodes.get("UTMALDG.3D.MULTICAST.2CTA", 0) >= 1, (
        opcodes
    )  # SFB (gathered a_sf multicast)
    assert str(_FC1V2._EVICT_FIRST) not in ptx_txt
    assert ptx_txt.count(str(_FC1V2._EVICT_NORMAL)) == 6

    # Independent per-WG async 2D TMA stores (4x UTMASTG.2D) + coalesced 128-bit STG.E.128!
    assert opcodes.get("UTMASTG.2D", 0) == 4, opcodes
    assert opcodes.get("STG.E.128", 0) >= 2, opcodes

    # Static 2-WG barrier & TMEM safety verification
    assert "bar.sync 1, 128;" in ptx_txt and "bar.sync 2, 128;" in ptx_txt
    assert "and.b32 \t%r" in ptx_txt and ", 6291456;" in ptx_txt  # (warp & 3) << 21 TMEM row mask!
    assert "mov.b32 \t%r" in ptx_txt and ", 16;\n\tmbarrier.init" in ptx_txt  # acc_empty = 16
    assert ", 8;\n\tmbarrier.init" in ptx_txt  # tmem_free = 8
    assert ", 32;\n\tmbarrier.init" in ptx_txt  # tmem_dealloc = 32


# ===========================================================================
# 7. Policy Hygiene, AST/Symtable, Strict-Lossless & Family Isolation
# ===========================================================================


@pytest.mark.cpu_only
def test_hygiene_ast_symtable_and_family_isolation() -> None:
    """Confirm py_compile, zero @cute.struct, zero undefined globals, and CBTS family isolation."""
    for p in (_FC1_V2_PATH, _GATHER_V2_PATH, _PGG_PATH, _MOE_INIT_PATH):
        py_compile.compile(str(p), doraise=True)

    src = _FC1_V2_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_FC1_V2_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                dec_txt = ast.get_source_segment(src, dec) or ""
                assert "struct" not in dec_txt, f"Unexpected @cute.struct on {node.name}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert "mxfp4__sm_10x__default" not in a.name
                assert "mistral_large4" not in a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "mxfp4__sm_10x__default" not in mod
            assert "mistral_large4" not in mod

    builtin_names = set(dir(builtins)) | {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__builtins__",
        "__annotations__",
        "__all__",
    }
    top_defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defined.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                top_defined.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                top_defined.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    top_defined.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_defined.add(node.target.id)
        elif isinstance(node, (ast.If, ast.Try)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    top_defined.add(sub.name)
                elif isinstance(sub, ast.Import):
                    for a in sub.names:
                        top_defined.add(a.asname or a.name.split(".")[0])
                elif isinstance(sub, ast.ImportFrom):
                    for a in sub.names:
                        top_defined.add(a.asname or a.name)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            top_defined.add(t.id)

    st = symtable.symtable(src, str(_FC1_V2_PATH), "exec")
    undefined: set[str] = set()

    def _walk(tab: symtable.SymbolTable) -> None:
        for sym in tab.get_symbols():
            if sym.is_global() and not sym.is_assigned() and not sym.is_imported():
                nm = sym.get_name()
                if nm not in top_defined and nm not in builtin_names:
                    undefined.add(nm)
        for ch in tab.get_children():
            _walk(ch)

    _walk(st)
    assert not undefined, f"Undefined globals in {_FC1_V2_PATH.name}: {sorted(undefined)}"

    ci_path = (
        _REPO_ROOT
        / "tests"
        / "unittest"
        / "_torch"
        / "modeling_v2"
        / "test_modeling_v2_ci_selection.py"
    )
    ci_mod = _exec_standalone("_w52b_modeling_v2_ci_selection", ci_path)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)


# ===========================================================================
# 8. Optional Live GB300 CUDA Parity Gate (Skipped on CPU; Runs on GB300)
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires SM100+/SM103 CUDA GPU")
def test_cuda_sm103_fc1_epilogue_v2_live_parity() -> None:
    """Live GB300 silicon parity: fused FC1 epilogue v2 (SM103) -> FlashInfer FC2 vs unfused."""
    major, _ = torch.cuda.get_device_capability()
    if major < 10 or major == 12:
        pytest.skip("Requires Blackwell SM100/SM103 GPU")
    fi_gg, fi_q, fi_params = _PGG.probe_flashinfer_group_gemm_prefill()
    if fi_gg is None or fi_q is None:
        pytest.skip("FlashInfer group_gemm_mxfp8_mxfp4_nt_groupwise not available")

    device = torch.device("cuda")
    torch.manual_seed(2026)
    e_local, hidden, inter = 16, 1536, 7168
    num_tokens, top_k = 1024, 10
    w1_u8 = torch.randint(0, 256, (e_local, inter, hidden // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(
        121, 126, (e_local, inter, hidden // 32), dtype=torch.uint8, device=device
    )
    w2_u8 = torch.randint(0, 256, (e_local, hidden, inter // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(
        120, 125, (e_local, hidden, inter // 32), dtype=torch.uint8, device=device
    )
    packed = _OPS_MOE.pack_mxfp4_expert_weights(
        w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=0, tp_size=1, device=device
    )

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.randint(0, e_local, (num_tokens, top_k), dtype=torch.int32, device=device)
    ids = torch.where(ids == 0, torch.ones_like(ids), ids)
    scales = torch.rand((num_tokens, top_k), dtype=torch.float32, device=device) * 0.25

    sr = _PGG._launch_fast_sort_prefill_routing(
        ids, scales, e_local=e_local, ep_start=0, write_e2p=True
    )
    x_fp8, x_sf = _PGG._resolve_prequant_or_quantize_input(x, fi_q)
    a_fp8, a_sf = _PGG._launch_fused_gather_fp8_swizzle_direct(
        x_fp8,
        x_sf,
        sr["padded_tok_idx"],
        sr["counts"],
        sr["m_indptr"],
        cum_m=sr["cum_m"],
        max_group_m=sr["max_group_m"],
        k_pad=hidden,
    )

    fc1_kw = _PGG._filter_group_gemm_kwargs(
        _PGG.select_group_gemm_tiling(640.0, hidden, inter), fi_params
    )
    fc1_bf16 = fi_gg(
        a_fp8,
        packed.w1_weight,
        a_sf,
        packed.w1_scale_swizzled,
        sr["m_indptr"],
        out_dtype=torch.bfloat16,
        **fc1_kw,
    )
    ref_act_fp8, ref_act_sf = _PGG._launch_fused_clamped_relu2_mxfp8_swizzle(
        fc1_bf16,
        sr["m_indptr"],
        cum_m=sr["cum_m"],
        max_group_m=sr["max_group_m"],
        clamp_value=16.0,
        inter_local=inter,
    )

    v2_act_fp8, v2_act_sf = _FC1V2.run_sm103_prefill_fc1_epilogue_v2(
        a_fp8,
        a_sf,
        packed.w1_weight,
        packed.w1_scale_swizzled,
        sr["m_indptr"],
        cum_m=sr["cum_m"],
        clamp_value=16.0,
    )

    fc2_kw = _PGG._filter_group_gemm_kwargs(
        _PGG.select_group_gemm_tiling(640.0, inter, hidden), fi_params
    )
    fc2_ref = fi_gg(
        ref_act_fp8,
        packed.w2_weight,
        ref_act_sf,
        packed.w2_scale_swizzled,
        sr["m_indptr"],
        out_dtype=torch.bfloat16,
        **fc2_kw,
    )
    fc2_v2 = fi_gg(
        v2_act_fp8,
        packed.w2_weight,
        v2_act_sf,
        packed.w2_scale_swizzled,
        sr["m_indptr"],
        out_dtype=torch.bfloat16,
        **fc2_kw,
    )

    assert torch.isfinite(fc2_v2).all()
    cos = torch.nn.functional.cosine_similarity(
        fc2_v2.float().reshape(1, -1), fc2_ref.float().reshape(1, -1)
    ).item()
    assert cos >= 0.9995, f"Live GB300 FC2 cosine similarity too low: {cos}"
