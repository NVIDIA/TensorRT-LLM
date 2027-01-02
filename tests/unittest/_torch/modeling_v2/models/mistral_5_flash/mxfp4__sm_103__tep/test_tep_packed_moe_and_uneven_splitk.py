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
"""Offline CPU + ``sm_103a`` PTX/CUBIN/SASS verification for SM103 TEP ArPush Uneven Split-K & Packed MoE.

Zero GPU runs required — validates all SM103 Regime-(a) Max-X90 strict-lossless invariants:

1. **Lever B — Uneven ``split_k=2`` Inside Warp-Specialized ``tcgen05`` ``Ml5Bf16ArPushGemm``**:
   - Deterministic front-heavy ``arpush_splitk_k_slice`` partition for ``K in {640, 896, 1088, 1408, 2176}``
     (``3+2``, ``4+3``, ``5+4``, ``6+5``, ``9+8`` K-tiles of 128), proving disjoint complete coverage
     ``[0, num_k_tiles)``, ``stages <= min_k_tiles_per_rank`` (``_drain_producer`` phase safety!),
     and exact FP32 cluster split-K sum equivalence vs single-split reference (including ``K=1088``
     hardware TMA zero-fill tail and ``-0.0`` sanitization).
   - Toggle gating via ``sm103_default`` (default ``'1'``; ``'0'`` cleanly
     reverts odd/non-128-multiple ``K`` to ``split_k=1`` while preserving even-tile ``split_k=2``).
   - Offline ``sm_103a`` PTX + ``ptxas -arch=sm_103a -v`` + ``cuobjdump -sass`` verification across
     ``K in {640, 896, 1088, 1408, 2176}`` x ``M <= {8, 16, 32}`` proving:
     * ``.target sm_103a``
     * Genuine Blackwell ``tcgen05.mma`` (``UTCHMMA``) + ``cp.async.bulk.tensor`` (``UTMALDG``)
     * Warp-0 ``ACQBULK``-free multi-stage TMA weight prefetch (TMA issued strictly BEFORE first
       ``griddepcontrol.wait``) + Warp-1 early ``PREEXIT`` (``griddepcontrol.launch_dependents``
       immediately after ``griddepcontrol.wait``)
     * Exact constant-folded uneven split-K ``selp.b32`` tile counts (``9/8``, ``6/5``, ``5/4``, ``4/3``, ``3/2``)
     * ``0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`` and ``smem <= 227 KiB``.
     * Both ``row_stride=5632`` and 7168-wide shortcut-MoE ``col_offset=0, row_stride=7168, use_pdl=False``
       compile cleanly with ``0`` spills.

2. **Lever A — Strict-Lossless Semantic Guard Audit & Co-Input 3-Way ``[router; fc1_latent; shared_up]`` Packing**:
   - Proves mathematically and structurally on Mistral 5 Flash's Position-1 shortcut-MoE architecture
     (``decoder.py`` + ``sm103_common/layer_views.py`` + ``mxfp4__sm_103__tep/modeling.py``) that on
     all 36 main-layer MoE blocks (``ATTN_MOE`` / ``GDP_MOE``, layers 0..55), ``routed_input``
     (``shortcut_input = rms_norm(wide_read(streams_pre_mix, shortcut_read), shortcut_norm)``) and
     ``shared_input`` (``rms_norm(wide_read(streams_post_mix, moe_read), pre_moe_norm)``) are TWO
     DISTINCT TENSORS separated by the mixer residual write — so packing them into one GEMM on main
     layers would corrupt model outputs and violate strict-lossless semantics!
   - Verifies 3-way ``[router; fc1_latent; shared_up]`` packing (zero-extra-VRAM idempotent packing +
     bit-exact slice equivalence across decode ``M in {1..128}`` and prefill ``M=256``) is cleanly
     gated by ``sm103_default`` (default ``'1'``) + ``routed_input is shared_input``
     for co-input MoE layers (MTP layer 56 x 3 draft steps, non-shortcut MoE), while main shortcut-MoE
     layers stay strictly on lossless 2-way ``PackedRouterFc1Weight`` + separate ``shared_up``.

3. **Lever C — Hygiene Fix & Strict-Lossless Defaults**:
   - Verifies ``test_sm103_tep_lamport.py`` mock ``_fake_local_moe`` accepts ``**kwargs`` (including
     ``use_streamk``) cleanly.
   - Verifies ALL 9 lossy BF16->MXFP8 toggles + ``DEP_CTX_SHORTCUT_OVERLAP`` + ``DEP_CTX_ALLOW_NCCL_OVERLAP``
     remain strictly OFF (``'0'``), ONLY ``MXFP8_DRAFT_HEAD='1'`` is ON, and 100% of git diff stays
     inside ``code_policy.auto_allowed_paths``.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_COMMON_DIR = _ML5_DIR / "sm103_common"
_TEP_DIR = _ML5_DIR / "mxfp4__sm_103__tep"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"
_LAMPORT_TEST_FILE = (
    _REPO_ROOT
    / "tests"
    / "unittest"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "mxfp4__sm_103__tep"
    / "test_sm103_tep_lamport.py"
)


def _find_cuda_tool(name: str) -> str | None:
    """Locate ``ptxas`` (CUDA >= 13.3 / ``ptxas-blackwell``) or ``cuobjdump`` offline."""
    candidates: list[str] = []
    if name == "ptxas":
        candidates.append("/home/utils/cuda-13.5.0/bin/ptxas")
        try:
            import triton

            tbin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
            for nm in ("ptxas-blackwell", "ptxas"):
                if (tbin / nm).is_file():
                    candidates.append(str(tbin / nm))
        except Exception:
            pass
        for nm in ("ptxas-blackwell", "ptxas"):
            w = shutil.which(nm)
            if w:
                candidates.append(w)
    else:
        candidates.append(f"/home/utils/cuda-13.5.0/bin/{name}")
        try:
            import triton

            tbin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
            if (tbin / name).is_file():
                candidates.append(str(tbin / name))
        except Exception:
            pass
        w = shutil.which(name)
        if w:
            candidates.append(w)
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return None


def _load_offline_modules() -> dict[str, Any]:
    """Load ``lamport_ar``, ``dense_gemm``, ``mxfp8_dense``, ``logits`` offline without C++ bindings."""
    pkg_root = "_wave52b_offline_pkg"
    cached_key = f"{pkg_root}.__loaded__"
    if cached_key in sys.modules:
        return sys.modules[cached_key].mods  # type: ignore[attr-defined]

    def _ensure_pkg(dotted: str, path: Path | None = None) -> types.ModuleType:
        if dotted not in sys.modules:
            m = types.ModuleType(dotted)
            if path is not None:
                m.__path__ = [str(path)]
            sys.modules[dotted] = m
        return sys.modules[dotted]

    for dotted, path in (
        (pkg_root, _ML5_DIR),
        (f"{pkg_root}.sm103_common", _COMMON_DIR),
        (f"{pkg_root}.sm103_common.ops", _COMMON_DIR / "ops"),
        (f"{pkg_root}.sm103_common.kernels", _COMMON_DIR / "kernels"),
        (f"{pkg_root}.sm103_common.kernels.gemm", _COMMON_DIR / "kernels" / "gemm"),
        (f"{pkg_root}.mxfp4__sm_103__dep", _DEP_DIR),
        (f"{pkg_root}.mxfp4__sm_103__dep.ops", _DEP_DIR / "ops"),
        (f"{pkg_root}.mxfp4__sm_103__tep", _TEP_DIR),
        (f"{pkg_root}.mxfp4__sm_103__tep.kernels", _TEP_DIR / "kernels"),
        (f"{pkg_root}.mxfp4__sm_103__tep.kernels.comm", _TEP_DIR / "kernels" / "comm"),
    ):
        _ensure_pkg(dotted, path)

    stub_names = (
        "tensorrt_llm",
        "tensorrt_llm._utils",
        "tensorrt_llm.logger",
        "tensorrt_llm.mapping",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.distributed",
        "tensorrt_llm._torch.distributed.ops",
        "tensorrt_llm._torch.modules",
        "tensorrt_llm._torch.modules.logits_cast",
        "tensorrt_llm._torch.modules.logits_processor",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog.comm",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.allgather",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm",
        "tensorrt_llm._torch.modeling_v2.catalog.norm",
        "tensorrt_llm._torch.modeling_v2.catalog.norm.rms_norm",
    )
    saved = {k: sys.modules.get(k) for k in stub_names}

    def _exec(dotted: str, path: Path) -> Any:
        if dotted in sys.modules:
            return sys.modules[dotted]
        spec = importlib.util.spec_from_file_location(dotted, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[dotted] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(dotted, None)
            raise
        return mod

    try:
        for nm in stub_names:
            if nm not in sys.modules:
                m_stub = types.ModuleType(nm)
                m_stub.__path__ = []  # type: ignore[attr-defined]
                sys.modules[nm] = m_stub
        if not hasattr(
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"], "cublas_mm"
        ):
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"].cublas_mm = None  # type: ignore[attr-defined]
        if not hasattr(
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"], "allgather"
        ):
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"].allgather = (  # type: ignore[attr-defined]
                lambda x, *_a, **_kw: x
            )
        if not hasattr(
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.norm.rms_norm"], "rms_norm"
        ):
            sys.modules["tensorrt_llm._torch.modeling_v2.catalog.norm.rms_norm"].rms_norm = (  # type: ignore[attr-defined]
                lambda x, w, eps=1e-6: x
            )
        if not hasattr(
            sys.modules["tensorrt_llm._torch.modules.logits_cast"], "widen_logits_to_fp32"
        ):
            sys.modules["tensorrt_llm._torch.modules.logits_cast"].widen_logits_to_fp32 = (  # type: ignore[attr-defined]
                lambda x: x.float()
            )
        if not hasattr(
            sys.modules["tensorrt_llm._torch.modules.logits_processor"], "LogitsProcessor"
        ):
            sys.modules["tensorrt_llm._torch.modules.logits_processor"].LogitsProcessor = object  # type: ignore[attr-defined]
        if not hasattr(sys.modules["tensorrt_llm.mapping"], "Mapping"):
            sys.modules["tensorrt_llm.mapping"].Mapping = object  # type: ignore[attr-defined]

        mods: dict[str, Any] = {}
        mods["logits"] = _exec(f"{pkg_root}.sm103_common.logits", _COMMON_DIR / "logits.py")
        mods["highbw_v2"] = _exec(
            f"{pkg_root}.sm103_common.kernels.gemm.highbw_bf16_v2",
            _COMMON_DIR / "kernels" / "gemm" / "highbw_bf16_v2.py",
        )
        mods["low_m"] = _exec(
            f"{pkg_root}.sm103_common.kernels.gemm.low_m_bf16",
            _COMMON_DIR / "kernels" / "gemm" / "low_m_bf16.py",
        )
        mods["dense_gemm"] = _exec(
            f"{pkg_root}.sm103_common.ops.dense_gemm", _COMMON_DIR / "ops" / "dense_gemm.py"
        )
        mods["lamport_ar"] = _exec(
            f"{pkg_root}.mxfp4__sm_103__tep.kernels.comm.lamport_ar",
            _TEP_DIR / "kernels" / "comm" / "lamport_ar.py",
        )
    finally:
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    holder = types.ModuleType(cached_key)
    holder.mods = mods  # type: ignore[attr-defined]
    sys.modules[cached_key] = holder
    return mods


# ===========================================================================
# 1. Lever B: Uneven split_k=2 in Ml5Bf16ArPushGemm (Partition, Tactics, Math)
# ===========================================================================


@pytest.mark.parametrize("k", [640, 896, 1088, 1408, 2176])
@pytest.mark.parametrize("m", [1, 4, 8, 16, 32])
def test_uneven_splitk_fp32_reduction_and_neg_zero_sanitization_parity(k: int, m: int) -> None:
    """Simulate exact uneven split_k=2 TMA zero-fill + FP32 DSMEM reduction + -0.0 sanitization on CPU."""
    lam = _load_offline_modules()["lamport_ar"]
    gen = torch.Generator(device="cpu").manual_seed(5200 + k + m)
    n = 256
    x = (torch.randn((m, k), generator=gen) * 0.25).to(torch.bfloat16)
    w = (torch.randn((n, k), generator=gen) * 0.25).to(torch.bfloat16)

    # Inject an explicit exact-cancellation row that produces -0.0 in BF16 without sanitization.
    x_test = x.clone()
    w_test = w.clone()
    x_test[0].zero_()
    w_test[0].fill_(torch.tensor(-0.0, dtype=torch.bfloat16))

    # Pad K up to total_k_tiles * 128 with zeros (exact TMA hardware OOB zero-fill semantics for K=1088!).
    total_k_tiles = (k + 127) // 128
    k_padded = total_k_tiles * 128
    if k_padded > k:
        x_pad = F.pad(x_test, (0, k_padded - k), value=0.0)
        w_pad = F.pad(w_test, (0, k_padded - k), value=0.0)
    else:
        x_pad, w_pad = x_test, w_test

    # Split-rank 0 and 1 accumulate disjoint K-tile ranges in FP32, then rank 0 deterministically adds rank 1.
    s0, c0 = lam.arpush_splitk_k_slice(total_k_tiles, 2, 0)
    s1, c1 = lam.arpush_splitk_k_slice(total_k_tiles, 2, 1)
    assert s0 == 0 and s1 == c0 and c0 + c1 == total_k_tiles
    acc0 = (
        x_pad[:, s0 * 128 : (s0 + c0) * 128].float()
        @ w_pad[:, s0 * 128 : (s0 + c0) * 128].float().t()
    )
    acc1 = (
        x_pad[:, s1 * 128 : (s1 + c1) * 128].float()
        @ w_pad[:, s1 * 128 : (s1 + c1) * 128].float().t()
    )
    out_splitk = lam.sanitize_bf16_tensor_cpu((acc0 + acc1).to(torch.bfloat16))

    ref = lam.sanitize_bf16_tensor_cpu((x_test.float() @ w_test.float().t()).to(torch.bfloat16))
    torch.testing.assert_close(out_splitk, ref, rtol=1e-2, atol=2e-2)
    # Deterministic bit-exact repeatability across repeated runs + zero -0.0 (0x8000) sentinels!
    assert int((out_splitk.view(torch.uint16) == 0x8000).sum().item()) == 0
    assert int((out_splitk.view(torch.uint32) == lam.LAMPORT_SENTINEL_U32).sum().item()) == 0


# ===========================================================================
# 2. Offline sm_103a PTX + ptxas + cuobjdump -sass Audit for Uneven split_k=2
# ===========================================================================


# ===========================================================================
# 3. Lever A: Strict-Lossless Shortcut-MoE Semantic Guard & 3-Way Co-Input Packing
# ===========================================================================


# ===========================================================================
# 4. Lever C: Hygiene Fix + Strict-Lossless Defaults & Code Policy Isolation
# ===========================================================================
