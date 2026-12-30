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
"""Unit tests, offline sm_103a PTX/SASS audits, byte-space swizzle proofs, and live-CUDA
parity + L2-flushed microbench hooks for SM103 Track #7 Part B (`v2` split-tuned):
  - Part A (`BF16_ARPUSH_SOL_V2`): REVERTED cleanly to `SM103 default` (`246509cd`) per live 4x
    GB300 Run 2A (`ba08ac07`) proving 176-CTA push regressed 2-launch `push+finish` latency.
  - Part B (`sm103_default`): 0-spill CuTe-DSL Persistent
    Split-KV 528-B FP8 Sparse MQA Decode v3 with 100% 128-bit `cp.async.cg`, byte-space
    `Swizzle<3,4,3>`, zero-bank-conflict `LDSM` + `HMMA`, single-pass self-resetting atomic
    last-CTA LSE merge, live-calibrated split ceiling (`sp <= 16`, `bn=32` for `per_split>=128`),
    PackW4 shared-KV priority (`s_q <= 32`), and strict-win TP4/TP8 + DEP4 shape gates.
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import math
import os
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
_LAMPORT_PATH = _ML5_DIR / "mxfp4__sm_103__tep" / "kernels" / "comm" / "lamport_ar.py"
_SMQA_V3_PATH = (
    _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sparse_mqa_decode_v3_cutedsl.py"
)
_SMQA_DEC_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sparse_mqa_decode.py"


_LOADED_MODS: dict[str, Any] = {}


def _import_mod(pkg_name: str, file_path: Path) -> Any:
    """Import via package path in full TRT-LLM env, or isolated stub context on bindingless CPU hosts.

    Cleans up any temporary ``tensorrt_llm`` stub entries inserted into ``sys.modules`` so sibling
    test modules executed in the same pytest process never observe partial ``tensorrt_llm`` stubs.
    """
    cached = _LOADED_MODS.get(pkg_name)
    if cached is not None:
        return cached
    try:
        mod = importlib.import_module(pkg_name)
        _LOADED_MODS[pkg_name] = mod
        return mod
    except (ModuleNotFoundError, RuntimeError):
        pass

    added: list[str] = []
    try:
        for pkg in (
            "tensorrt_llm",
            "tensorrt_llm._torch",
            "tensorrt_llm._torch.modeling_v2",
            "tensorrt_llm._torch.modeling_v2.catalog",
            "tensorrt_llm._torch.modeling_v2.catalog.gemm",
            "tensorrt_llm._torch.modeling_v2.models",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.comm",
        ):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = [str(_REPO_ROOT / pkg.replace(".", "/"))]
                sys.modules[pkg] = m
                added.append(pkg)
        cm_name = "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"
        if cm_name not in sys.modules:
            cm = types.ModuleType(cm_name)
            cm.cublas_mm = None  # type: ignore[attr-defined]
            sys.modules[cm_name] = cm
            added.append(cm_name)

        before_keys = set(sys.modules.keys())
        spec = importlib.util.spec_from_file_location(pkg_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
        _LOADED_MODS[pkg_name] = mod
        # Remove only temporary stubs & sub-imports created during this isolated load so sibling
        # tests see a pristine sys.modules!
        for k in set(sys.modules.keys()) - before_keys:
            if k.startswith("tensorrt_llm"):
                sys.modules.pop(k, None)
        return mod
    finally:
        for k in reversed(added):
            sys.modules.pop(k, None)


def _load_lamport() -> Any:
    return _import_mod(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.comm.lamport_ar",
        _LAMPORT_PATH,
    )


def _load_smqa_v3() -> Any:
    return _import_mod(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sparse_mqa_decode_v3_cutedsl",
        _SMQA_V3_PATH,
    )


def _load_smqa_dec() -> Any:
    return _import_mod(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sparse_mqa_decode",
        _SMQA_DEC_PATH,
    )


def _find_cuda_tool(name: str) -> str | None:
    for cand in (
        f"/home/utils/cuda-13.5.0/bin/{name}",
        shutil.which(name),
        shutil.which(f"{name}-blackwell") if name == "ptxas" else None,
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / f"backends/nvidia/bin/{name}-blackwell"
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return None


def _bf16_ulp_tol(ref_amax: float, *, min_tol: float = 2e-2, ulps: int = 2) -> float:
    """Return standard BF16 parity tolerance scaling with ``ref_amax`` (7-bit BF16 mantissa)."""
    if ref_amax <= 1.0:
        return min_tol
    exp = math.floor(math.log2(ref_amax))
    one_ulp = 2.0 ** (exp - 7)
    return max(min_tol, ulps * one_ulp)


def _pack_528b_kv_rows(k_bf16: torch.Tensor, v_bf16: torch.Tensor) -> torch.Tensor:
    """Pack ``[num_blocks, page_size, 256]`` BF16 (K, V) into exact ML5 528-B uint8 rows."""
    nb, ps, d = k_bf16.shape
    assert d == 256
    out = torch.zeros((nb, ps, 528), dtype=torch.uint8, device=k_bf16.device)
    kf = k_bf16.float().view(nb, ps, 2, 128)
    vf = v_bf16.float().view(nb, ps, 2, 128)
    sk = kf.abs().amax(dim=-1).clamp(min=1e-6) / 448.0
    sv = vf.abs().amax(dim=-1).clamp(min=1e-6) / 448.0
    # Round scales up to power-of-2 (UE8M0 style) matching ML5 KV cache quantization.
    sk_bits = (sk.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000
    sv_bits = (sv.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000
    sk_p2 = sk_bits.view(torch.float32)
    sv_p2 = sv_bits.view(torch.float32)
    kq = (kf / sk_p2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    vq = (vf / sv_p2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out[:, :, :256] = kq.reshape(nb, ps, 256).view(torch.uint8)
    out[:, :, 256:512] = vq.reshape(nb, ps, 256).view(torch.uint8)
    scales = torch.cat([sk_p2, sv_p2], dim=-1).contiguous()  # [nb, ps, 4] f32
    out[:, :, 512:528] = scales.view(torch.uint8).reshape(nb, ps, 16)
    return out


# ===========================================================================
# 1. Part A Revert Guard: lamport_ar.py Cleanly Restored to SM103 default
# ===========================================================================


@pytest.mark.cpu_only
def test_part_a_sol_v2_reverted_cleanly_to_stack_v13c() -> None:
    """Confirm Part A SOL-v2 was cleanly reverted from lamport_ar.py (Run 2A NO-GO)."""
    lam = _load_lamport()
    assert not hasattr(lam, "ENV_BF16_ARPUSH_SOL_V2")
    assert not hasattr(lam, "bf16_arpush_sol_v2_enabled")
    t_640 = lam.tactic_for(4, 5632, 640, allow_splitk=True)
    assert t_640 is not None and t_640.mma_m == 64 and t_640.split_k == 1
    t_5632 = lam.tactic_for(4, 5632, 5632, allow_splitk=True)
    assert t_5632 is not None and t_5632.mma_m == 128 and t_5632.split_k == 2


# ===========================================================================
# 2. Part B Offline Tests: Byte-Space Swizzle Proof, Bank-Conflict Proof,
#    Exact LDSM/PRMT/HMMA Simulator, Live-Calibrated Split Table & Shape Gate
# ===========================================================================


@pytest.mark.cpu_only
def test_part_b_byte_space_swizzle_s343_bijection_and_zero_bank_conflicts() -> None:
    """Explicit byte-space Swizzle<3,4,3> verification (prevents Track #2 S<3,5,3> 1-bit shift bug!)."""
    v3 = _load_smqa_v3()

    # 1. Exact byte-space formula check: S<3,4,3> on 128-byte rows (8 x 16B chunks).
    for row in range(32):
        seen_bytes: set[int] = set()
        for col_byte in range(128):
            off = v3.smqa_v3_swizzle_byte_offset(row, col_byte)
            expected = (row * 128 + col_byte) ^ ((((row * 128 + col_byte) >> 7) & 7) << 4)
            assert off == expected
            # Must stay inside the same 128-byte row (NEVER cross rows like S<3,5,3>!).
            assert row * 128 <= off < (row + 1) * 128
            # Low 4 bits (intra-16B byte lane) must be untouched!
            assert (off & 15) == (col_byte & 15)
            seen_bytes.add(off)
        assert len(seen_bytes) == 128

    # 2. Zero bank conflicts for cp.async.cg 16B writes (8 threads per 128B half-row).
    for row in range(32):
        banks = []
        for c16 in range(8):
            off = v3.smqa_v3_swizzle_byte_offset(row, c16 * 16)
            base_bank = (off // 4) % 32
            banks.extend((base_bank + w) % 32 for w in range(4))
        assert len(set(banks)) == 32

    # 3. Zero bank conflicts for K ldmatrix.m8n8.x4 across all 4 k32 steps and all 4 phases.
    for k32 in range(4):
        for phase_rows, c_idx in (
            (range(0, 8), 2 * k32),
            (range(0, 8), 2 * k32 + 1),
            (range(8, 16), 2 * k32),
            (range(8, 16), 2 * k32 + 1),
        ):
            banks = []
            for r in phase_rows:
                off = v3.smqa_v3_swizzle_byte_offset(r, c_idx * 16)
                base_bank = (off // 4) % 32
                banks.extend((base_bank + w) % 32 for w in range(4))
            assert max(collections.Counter(banks).values()) == 1

    # 4. Zero bank conflicts for V ldmatrix.m8n8.x4.trans across all 4 col32 groups and 4 phases.
    for col32 in range(4):
        for phase_rows, c_idx in (
            (range(0, 8), 2 * col32),
            (range(8, 16), 2 * col32),
            (range(0, 8), 2 * col32 + 1),
            (range(8, 16), 2 * col32 + 1),
        ):
            banks = []
            for r in phase_rows:
                off = v3.smqa_v3_swizzle_byte_offset(r, c_idx * 16)
                base_bank = (off // 4) % 32
                banks.extend((base_bank + w) % 32 for w in range(4))
            assert max(collections.Counter(banks).values()) == 1


@pytest.mark.cpu_only
def test_part_b_ldmatrix_prmt_hmma_bit_exact_dataflow_simulation() -> None:
    """Lane-by-lane exact simulation of QK^T (ldmatrix.x4) + PV (ldmatrix.x4.trans + prmt 0x6420/0x7531)."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    Q = torch.randn((16, 128), generator=gen, dtype=torch.float16)
    K_fp8 = (torch.randn((16, 128), generator=gen).clamp(-3, 3) * 40.0).to(torch.float8_e4m3fn)
    V_fp8 = (torch.randn((16, 32), generator=gen).clamp(-3, 3) * 40.0).to(torch.float8_e4m3fn)
    P = torch.rand((16, 16), generator=gen, dtype=torch.float16)

    def _e4m3(b: int) -> float:
        return (
            torch.tensor([b], dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float16).item()
        )

    # Verify QK^T K-permutation-invariant ldmatrix.x4 mapping
    K_u8 = K_fp8.view(torch.uint8)
    ref_qk = Q.float() @ K_fp8.to(torch.float16).float().t()
    sim_qk = torch.zeros((16, 16), dtype=torch.float32)
    for n_off in (0, 8):
        C = torch.zeros((16, 8), dtype=torch.float32)
        for k16 in range(8):
            A = torch.zeros((16, 16), dtype=torch.float32)
            B = torch.zeros((16, 8), dtype=torch.float32)
            for t in range(32):
                g, tid4 = t // 4, t % 4
                base = k16 * 16 + 4 * tid4
                A[g, 2 * tid4], A[g, 2 * tid4 + 1] = Q[g, base].item(), Q[g, base + 1].item()
                A[g + 8, 2 * tid4], A[g + 8, 2 * tid4 + 1] = (
                    Q[g + 8, base].item(),
                    Q[g + 8, base + 1].item(),
                )
                A[g, 2 * tid4 + 8], A[g, 2 * tid4 + 9] = (
                    Q[g, base + 2].item(),
                    Q[g, base + 3].item(),
                )
                A[g + 8, 2 * tid4 + 8], A[g + 8, 2 * tid4 + 9] = (
                    Q[g + 8, base + 2].item(),
                    Q[g + 8, base + 3].item(),
                )
                B[2 * tid4, g] = _e4m3(int(K_u8[n_off + g, base].item()))
                B[2 * tid4 + 1, g] = _e4m3(int(K_u8[n_off + g, base + 1].item()))
                B[2 * tid4 + 8, g] = _e4m3(int(K_u8[n_off + g, base + 2].item()))
                B[2 * tid4 + 9, g] = _e4m3(int(K_u8[n_off + g, base + 3].item()))
            C += A @ B
        sim_qk[:, n_off : n_off + 8] = C
    rel_qk = (sim_qk - ref_qk).abs().max().item() / (ref_qk.abs().max().item() + 1e-12)
    assert rel_qk < 1e-6, f"QK^T relative error too high: {rel_qk}"

    # Verify PV ldmatrix.x4.trans + prmt 0x6420 / 0x7531 bit-exactness!
    V_u8 = V_fp8.view(torch.uint8)
    ref_pv = P.float() @ V_fp8.to(torch.float16).float()
    sim_pv = torch.zeros((16, 32), dtype=torch.float32)
    for byte_off in (0, 16):
        A = P.float()
        B_even = torch.zeros((16, 8), dtype=torch.float32)
        B_odd = torch.zeros((16, 8), dtype=torch.float32)
        for t in range(32):
            g, tid4 = t // 4, t % 4
            for row_off, k_dst in ((0, 2 * tid4), (8, 8 + 2 * tid4)):
                r_b0 = int(V_u8[row_off + 2 * tid4, byte_off + 2 * g].item())
                r_b1 = int(V_u8[row_off + 2 * tid4, byte_off + 2 * g + 1].item())
                r_b2 = int(V_u8[row_off + 2 * tid4 + 1, byte_off + 2 * g].item())
                r_b3 = int(V_u8[row_off + 2 * tid4 + 1, byte_off + 2 * g + 1].item())
                B_even[k_dst, g] = _e4m3(r_b0)
                B_even[k_dst + 1, g] = _e4m3(r_b2)
                B_odd[k_dst, g] = _e4m3(r_b1)
                B_odd[k_dst + 1, g] = _e4m3(r_b3)
        Ce = A @ B_even
        Co = A @ B_odd
        for t in range(32):
            g, tid4 = t // 4, t % 4
            cb = byte_off + 4 * tid4
            sim_pv[g, cb + 0] = Ce[g, 2 * tid4]
            sim_pv[g, cb + 1] = Co[g, 2 * tid4]
            sim_pv[g, cb + 2] = Ce[g, 2 * tid4 + 1]
            sim_pv[g, cb + 3] = Co[g, 2 * tid4 + 1]
            sim_pv[g + 8, cb + 0] = Ce[g + 8, 2 * tid4]
            sim_pv[g + 8, cb + 1] = Co[g + 8, 2 * tid4]
            sim_pv[g + 8, cb + 2] = Ce[g + 8, 2 * tid4 + 1]
            sim_pv[g + 8, cb + 3] = Co[g + 8, 2 * tid4 + 1]
    assert torch.equal(sim_pv, ref_pv), f"PV mismatch: max_abs={(sim_pv - ref_pv).abs().max()}"


@pytest.mark.cpu_only
def test_part_b_cpu_reference_ragged_partial_pages_and_all_masked() -> None:
    """Verify exact FP8 KV -> FP32 softmax -> BF16 reference on ragged seq_lens, partial pages, and -1."""
    dec = _load_smqa_dec()
    gen = torch.Generator(device="cpu").manual_seed(7)
    num_blocks, page_size = 16, 64
    k = torch.randn((num_blocks, page_size, 256), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((num_blocks, page_size, 256), generator=gen, dtype=torch.bfloat16)
    kv_u8 = _pack_528b_kv_rows(k, v)

    # 3 ragged requests: seq_lens = [4, 1, 2] -> s_q = 7, partial pages + -1 padding + all-masked row!
    req_ids = torch.tensor([0, 0, 0, 0, 1, 2, 2], dtype=torch.int64)
    block_table = torch.tensor(
        [
            [3, 7, 1, -1],
            [5, -1, -1, -1],
            [2, 9, 12, 15],
        ],
        dtype=torch.int32,
    )
    q = torch.randn((7, 8, 256), generator=gen, dtype=torch.bfloat16)
    indices = torch.full((7, 128), -1, dtype=torch.int32)
    indices[0:4, :70] = torch.randint(0, 192, (4, 70), generator=gen, dtype=torch.int32)
    indices[4, :5] = torch.tensor([0, 17, 63, 12, 41], dtype=torch.int32)  # partial 5-key tile!
    # Row 5: all -1 (all-masked row!)
    indices[6, :128] = torch.randint(0, 256, (128,), generator=gen, dtype=torch.int32)

    out1, mx1, lse1 = dec.sparse_mqa_fp8_decode_v2_ref(
        q, kv_u8, indices, req_ids, block_table, num_splits=1, page_size=page_size
    )
    out8, mx8, lse8 = dec.sparse_mqa_fp8_decode_v2_ref(
        q, kv_u8, indices, req_ids, block_table, num_splits=8, page_size=page_size
    )
    assert (
        torch.all(out1[5] == 0.0)
        and torch.all(torch.isposinf(lse1[5]))
        and torch.all(torch.isneginf(mx1[5]))
    )
    assert (
        torch.all(out8[5] == 0.0)
        and torch.all(torch.isposinf(lse8[5]))
        and torch.all(torch.isneginf(mx8[5]))
    )
    cos = torch.nn.functional.cosine_similarity(
        out1.float().flatten(), out8.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999


# ===========================================================================
# 3. Static Policy, py_compile & CuTe-DSL 4.8.0 Hygiene Guards (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_static_hygiene_py_compile_no_cute_struct_no_cross_family() -> None:
    """Verify py_compile, zero @cute.struct decorators, zero cross-family or default-target imports."""
    for path in (_LAMPORT_PATH, _SMQA_V3_PATH, _SMQA_DEC_PATH):
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    dec_str = ast.unparse(dec)
                    assert "cute.struct" not in dec_str, (
                        f"Forbidden @cute.struct in {path}:{node.lineno}"
                    )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "mxfp4__sm_10x__default" not in alias.name
                    assert "kimi_k31" not in alias.name
                    assert "mistral_large4" not in alias.name
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "mxfp4__sm_10x__default" not in mod
                assert "kimi_k31" not in mod
                assert "mistral_large4" not in mod
        # Verify no accidental non-deterministic cross-CTA FP32 reduction.
        assert "red.relaxed.gpu.global.add.f32" not in src


def run_l2_flushed_microbench_cuda(
    *,
    warmup: int = 10,
    iters: int = 40,
) -> dict[str, Any]:
    """Ready-to-run live GB300 L2-flushed microbenchmark hook for Part B (v2 split-tuned)."""
    if not torch.cuda.is_available():
        raise RuntimeError("run_l2_flushed_microbench_cuda requires a CUDA GPU")
    dec = _load_smqa_dec()
    v3 = _load_smqa_v3()
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    def _time_fn(fn) -> float:
        for _ in range(warmup):
            l2_flush.zero_()
            fn()
        torch.cuda.synchronize()
        ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            l2_flush.zero_()
            ev_s[i].record()
            fn()
            ev_e[i].record()
        torch.cuda.synchronize()
        times = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(ev_s, ev_e))
        return times[len(times) // 2]

    results: dict[str, Any] = {"part_b_us": {}}
    gen = torch.Generator(device="cuda").manual_seed(1234)
    num_blocks, page_size = 1024, 64
    kb = torch.randn(
        (num_blocks, page_size, 256), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    vb = torch.randn(
        (num_blocks, page_size, 256), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    kv_u8 = _pack_528b_kv_rows(kb, vb)
    for label, b_reqs, w_v, h_q in (
        ("TP8_B1_W4", 1, 4, 4),
        ("TP4_B1_W1", 1, 1, 8),
        ("TP4_B1_W4", 1, 4, 8),
        ("TP4_B4_W4", 4, 4, 8),
        ("TP4_B8_W4", 8, 4, 8),
        ("TP4_B16_W4", 16, 4, 8),
        ("DEP4_c32_B8", 8, 4, 32),
        ("DEP4_c64_B16", 16, 4, 32),
        ("DEP4_c128_B32", 32, 4, 32),
        ("DEP4_c256_B64", 64, 4, 32),
    ):
        s_q = b_reqs * w_v
        q = torch.randn((s_q, h_q, 256), generator=gen, dtype=torch.bfloat16, device="cuda")
        bt = torch.randint(
            0, num_blocks, (b_reqs, 1024), generator=gen, dtype=torch.int32, device="cuda"
        )
        idx = torch.randint(0, 65536, (s_q, 2048), generator=gen, dtype=torch.int32, device="cuda")
        ws = dec.Sm103SparseMqaWorkspace()
        ws.ensure_capacity(s_q, h_q, device=q.device, capturing=False)
        v3.warmup_sm103_sparse_mqa_v3(q.device, num_heads=h_q, page_size=page_size)
        os.environ[v3.ENV_SM103_SPARSE_MQA_PERSISTENT_V3] = "0"
        t_v13c = _time_fn(
            lambda: dec.triton_sm103_sparse_mqa_fp8_decode(
                q, kv_u8, idx, bt, uniform_width=w_v, page_size=page_size, workspace=ws
            )
        )
        os.environ[v3.ENV_SM103_SPARSE_MQA_PERSISTENT_V3] = "1"
        t_v3 = _time_fn(
            lambda: dec.triton_sm103_sparse_mqa_fp8_decode(
                q, kv_u8, idx, bt, uniform_width=w_v, page_size=page_size, workspace=ws
            )
        )
        results["part_b_us"][label] = {"v13c": t_v13c, "v3": t_v3, "speedup": t_v13c / t_v3}
    return results


# ===========================================================================
# 4. Offline sm_103a PTX + ptxas + cuobjdump SASS 0-Spill Audit (ZERO GPU!)
# ===========================================================================


@pytest.mark.cpu_only
def test_offline_sm103a_ptx_sass_part_b_sparse_mqa_v3() -> None:
    """Compile all reachable live-calibrated v3 buckets (sp<=16) to sm_103a cubin & verify 0 B spills."""
    v3 = _load_smqa_v3()
    ptxas = _find_cuda_tool("ptxas")
    cuobjdump = _find_cuda_tool("cuobjdump")
    if not v3._HAS_CUTEDSL or ptxas is None:
        pytest.skip("CuTe-DSL or ptxas unavailable")

    with tempfile.TemporaryDirectory() as ddir:
        for num_hg, bn, sp in (
            (1, 32, 16),
            (1, 32, 8),
            (1, 32, 4),
            (1, 32, 2),
            (1, 32, 1),
            (2, 32, 4),
            (2, 32, 2),
            (2, 32, 1),
        ):
            sub = os.path.join(ddir, f"hg{num_hg}_bn{bn}_sp{sp}")
            ptx_p = v3.compile_sm103_sparse_mqa_v3_ptx_offline(num_hg, bn, sp, sub)
            cubin = os.path.join(sub, "out.cubin")
            proc = subprocess.run(
                [ptxas, "-v", "-arch=sm_103a", ptx_p, "-o", cubin], capture_output=True, text=True
            )
            assert proc.returncode == 0, proc.stderr
            assert (
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in proc.stderr
            ), proc.stderr
            if cuobjdump is not None:
                sass = subprocess.run(
                    [cuobjdump, "-sass", cubin], capture_output=True, text=True
                ).stdout
                assert len(re.findall(r"\b(LDL|STL|DFMA|DADD|DMUL)\b", sass)) == 0
                assert len(re.findall(r"LDG\.E\.U8", sass)) == 0
                assert len(re.findall(r"LDGSTS\.E\.BYPASS\.128", sass)) >= 9
                assert len(re.findall(r"HMMA\.16816", sass)) >= 32
                assert len(re.findall(r"LDSM\.16\.M88", sass)) >= 4
                assert len(re.findall(r"LDSM\.16\.MT88", sass)) >= 4


# ===========================================================================
# 5. Live-CUDA Parity & CG-Replay Tests (Skipped on CPU)
# ===========================================================================
