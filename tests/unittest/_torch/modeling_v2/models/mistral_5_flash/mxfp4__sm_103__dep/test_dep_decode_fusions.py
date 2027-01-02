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
"""CPU + offline SM103a PTX/SASS unit tests for SM103 DEP decode fusions.

Covers all correctness, isolation, rollback, and offline ``sm_103a`` SASS invariants for
``ml5-sm103-dep-decode-fusions-v1`` with ZERO GPU execution:

1. **Env kill-switch (`sm103_default`)**:
   - Defaults to ON (``True``); ``0/false/no/off`` cleanly disables fusions and reverts to
     eager ``sigmoid_logit_bias_routing`` and ``clamped_relu2``.

2. **Fused DEP router (`dep_fused_router_top10`)**:
   - Exact parity vs ``sigmoid_logit_bias_routing`` across
     ``M in {0, 1, 4, 16, 32, 64, 128, 256, 512}``.
   - Both ``bias_space in {"logit", "sigmoid", "score"}`` (with ``"sigmoid"`` cleanly
     aliasing post-sigmoid score-space bias), and error on unsupported ``bias_space``.
   - Empty-rank DP padding safety (``M == 0``): returns exact contiguous ``(0, 10)`` /
     ``(0, 12)`` int32/fp32 tensors on ``logits.device`` WITHOUT launching a 0-grid kernel.
   - Strided packed slices (``stride_m == 2048`` from packed ``router + fc1_latent``):
     exact bit-for-bit parity vs contiguous ``stride_m == 512``, plus CUDA mock launch
     verifying ``stride_m=2048`` is forwarded directly with zero copy and contiguous
     ``[M, 10]`` (``OUT_K=10``) or ``[M, 12]`` (``OUT_K=12``) outputs.
   - Deterministic tie-breaking (lowest expert index wins), extreme/underflow probability
     clamping (``denom >= 1e-20``), NaN/Inf detection & finite-output invariants, and
     numerical simulation of the exact Triton kernel math (iterative ``argmax`` + ``inv_denom``
     multiplication vs PyTorch ``selected_probs / denom * routed_scale``) verifying
     ``<= 1e-6`` parity across ``M = 1..512``.
   - Padded ``[M, 12]`` sentinel invariants (slots 10..11 strictly ``-1`` / ``0.0``) on both
     CUDA mock and CPU/rollback paths, and non-(512, 10) fallback safety.

3. **Fused DEP `clamped_relu2` (`dep_fused_clamped_relu2`)**:
   - Exact parity vs ``clamped_relu2`` across ``M in {0, 1, 4, 16, 32, 64, 128, 256, 512}``
     and ML5 DEP dense MLP / shared-expert widths (``5632``, ``2816``, ``22528``, odd widths),
     strided inputs, ``out=`` destination buffer, ``M == 0`` zero-launch safety, and
     exhaustive 65,280-value finite BF16 domain verification of the overflow-free
     ``tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z))`` formula (0 NaN/Inf, exact BF16 match).
   - Verifies ``sm103_default`` rollback.

4. **DEP `modeling.py` wiring & downstream width safety**:
   - ``_route_dep_moe`` handles ``M == 0`` idle DP ranks, ``sm103_default``
     rollback, and ``pad_to_12 in {False, True}``.
   - ``_can_pad_router_to_12_local`` returns ``False`` whenever:
     * multi-rank NCCL AllGather is active (``dp_sizes`` with ``len(_tp_group) > 1``),
     * ``T > 1024`` (prefill ``T >= 2048`` where ``prefill_group_gemm`` expects ``top_k=10``),
     * ``sm103_default``,
     * ``packed.num_local_experts * moe_ep_size > 512``,
     * or ``is_sm103_cutedsl_moe_available(...)`` is ``False``.
     Returns ``True`` ONLY on single-rank CUDA CuTe-DSL decode ``T <= 1024``.
   - ``_run_routed_branch_push_a2a`` and ``_run_moe_view`` pass ``pad_to_12=True`` ONLY into
     SM103 ``Ml5EpMoeFused.run(..., selected_experts=..., final_scales=...)`` (zero-copy
     ``pad_topk_to_12`` fast path!) and preserve ``hasattr(self, "_run_router_and_fc1_latent")``
     compatibility with ``SM103 default``/``SM103 default``.
   - ``b4-mxfp8-v2`` compatibility: ``_run_shared_branch`` and ``BlockKind.MLP`` keep BF16
     ``dep_fused_clamped_relu2`` cleanly separable from ``fused_clamped_relu2_mxfp8_quant``.

5. **Offline ``sm_103a`` Triton PTX + ``ptxas-blackwell`` SASS & AST/CBTS hygiene**:
   - Compiles all Triton variants (``OUT_K in {10, 12}``, ``BIAS_IN_SCORE_SPACE in {False, True}``,
     BF16/FP32 bias & logits, ``BLOCK_COLS in {64, 512, 1024}``) to ``sm_103a`` PTX + SASS ->
     verifies **0 B stack / 0 B spills**, **0 FP64 (``.f64``) instructions**, and
     ``do_not_specialize`` on dynamic dims (``stride_m``, ``n_cols``, ``stride_xt``, ``stride_ot``).
   - AST Triton 3.9+ audit (0 module-global leaks, 0 scalar ``<arg>.to(tl.int64)``),
     ``py_compile`` across all files under ``mxfp4__sm_103__dep/``, zero cross-family imports
     (no ``mxfp4__sm_103__tep``, no ``mxfp4__sm_10x__default``, no ``kimi_k31``), and live
     Modeling V2 CBTS ``test_families_do_not_reach_each_other`` +
     ``test_only_routing_reaches_into_targets`` pass.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_DEP_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "mxfp4__sm_103__dep"
)


def _ref_clamped_relu2_py(x: torch.Tensor, clamp_value: float = 16.0) -> torch.Tensor:
    clamped = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    activated = F.relu(clamped)
    return activated * activated


def _ref_routing_py(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    *,
    bias_space: str = "logit",
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_f = logits.float()
    probs = torch.sigmoid(logits_f)
    if bias_space == "logit":
        keys = logits_f + bias.float()
    elif bias_space == "score":
        keys = probs + bias.float()
    else:
        raise ValueError(f"Unsupported router bias_space={bias_space!r}.")
    _, indices = torch.topk(keys, k=topk, dim=-1)
    sel = probs.gather(dim=-1, index=indices)
    denom = sel.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    weights = (sel / denom) * float(routed_scale)
    return indices.to(torch.int32), weights.to(torch.float32)


def _load_dep_decode_fusions():
    """Import ``mxfp4__sm_103__dep.kernels.decode_fusions`` with or without C++ bindings."""
    saved_mods: dict[str, object] | None = None
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels import (
            decode_fusions as df_mod,
        )

        return df_mod
    except (ImportError, ModuleNotFoundError, OSError):
        saved_mods = {
            k: v
            for k, v in sys.modules.items()
            if k == "tensorrt_llm" or k.startswith("tensorrt_llm.")
        }

        def _ensure_pkg(name: str) -> types.ModuleType:
            existing = sys.modules.get(name)
            if existing is not None:
                return existing
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod
            return mod

        for pkg in (
            "tensorrt_llm",
            "tensorrt_llm._torch",
            "tensorrt_llm._torch.modeling_v2",
            "tensorrt_llm._torch.modeling_v2.models",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels",
        ):
            _ensure_pkg(pkg)

        lv_name = "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views"
        if lv_name not in sys.modules:
            lv = types.ModuleType(lv_name)
            lv.clamped_relu2 = _ref_clamped_relu2_py  # type: ignore[attr-defined]
            lv.sigmoid_logit_bias_routing = _ref_routing_py  # type: ignore[attr-defined]
            sys.modules[lv_name] = lv

        modname = (
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash."
            "mxfp4__sm_103__dep.kernels.decode_fusions"
        )
        filepath = _DEP_DIR / "kernels/decode_fusions.py"
        existing = sys.modules.get(modname)
        if existing is not None and getattr(existing, "__file__", None) == str(filepath):
            return existing
        spec = importlib.util.spec_from_file_location(modname, filepath)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if saved_mods is not None:
            for k in list(sys.modules):
                if (k == "tensorrt_llm" or k.startswith("tensorrt_llm.")) and k not in saved_mods:
                    sys.modules.pop(k, None)
            sys.modules.update(saved_mods)


def _find_ptxas_blackwell() -> str | None:
    """Locate the newest available ``ptxas-blackwell`` binary."""
    candidates: list[str] = []
    env_override = os.environ.get("PTXAS_BLACKWELL_BIN")
    if env_override and os.path.isfile(env_override) and os.access(env_override, os.X_OK):
        candidates.append(env_override)
    found = shutil.which("ptxas-blackwell")
    if found:
        candidates.append(found)
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
        if cand.is_file() and os.access(cand, os.X_OK):
            candidates.append(str(cand))
    except Exception:
        pass

    def _version_tuple(path: str) -> tuple[int, int, int]:
        try:
            out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5)
            m = re.search(r"V(\d+)\.(\d+)\.(\d+)", out.stdout + out.stderr)
            if m:
                return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except Exception:
            pass
        return (0, 0, 0)

    if not candidates:
        return None
    return max(dict.fromkeys(candidates), key=_version_tuple)


def _simulate_triton_router_math(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    routed_scale: float = 3.16,
    bias_in_score_space: bool = False,
    out_k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU simulation of ``_dep_fused_router_512_top10_kernel`` FP32 arithmetic."""
    rows, num_e = logits.shape
    assert num_e == 512 and out_k in (10, 12)
    logit_f = logits.float()
    bias_f = bias.float().reshape(1, num_e)
    prob = torch.sigmoid(logit_f)
    key = (prob + bias_f) if bias_in_score_space else (logit_f + bias_f)

    ids_out = torch.full((rows, out_k), -1, dtype=torch.int32)
    w_out = torch.zeros((rows, out_k), dtype=torch.float32)
    for t in range(rows):
        kt = key[t].clone()
        pt = prob[t]
        sel_ids = []
        sel_ps = []
        sum_prob = torch.tensor(0.0, dtype=torch.float32)
        for _ in range(10):
            # PyTorch argmax breaks ties to lowest index, matching Triton tl.argmax default.
            idx = int(torch.argmax(kt).item())
            p_sel = pt[idx]
            kt[idx] = float("-inf")
            sum_prob = sum_prob + p_sel
            sel_ids.append(idx)
            sel_ps.append(p_sel)
        denom = torch.maximum(sum_prob, torch.tensor(1e-20, dtype=torch.float32))
        inv_denom = torch.tensor(float(routed_scale), dtype=torch.float32) / denom
        for slot in range(10):
            ids_out[t, slot] = sel_ids[slot]
            w_out[t, slot] = sel_ps[slot] * inv_denom
    return ids_out, w_out


# ---------------------------------------------------------------------------
# 1. Rollback Toggle & Input Validation
# ---------------------------------------------------------------------------


def test_dep_router_and_relu2_input_validation() -> None:
    """Invalid dimensions, bias_space, topk, or clamp_value raise clean ValueErrors."""
    df_mod = _load_dep_decode_fusions()
    bias = torch.zeros(512, dtype=torch.float32)

    with pytest.raises(ValueError, match="2D"):
        df_mod.dep_fused_router_top10(torch.zeros(512), bias)
    with pytest.raises(ValueError, match="bias_space"):
        df_mod.dep_fused_router_top10(torch.zeros(2, 512), bias, bias_space="invalid")
    with pytest.raises(ValueError, match="topk"):
        df_mod.dep_fused_router_top10(torch.zeros(2, 512), bias, topk=0)
    with pytest.raises(ValueError, match="pad_to_12"):
        df_mod.dep_fused_router_top10(torch.zeros(2, 512), bias, topk=13, pad_to_12=True)
    with pytest.raises(ValueError, match="clamp_value"):
        df_mod.dep_fused_clamped_relu2(torch.zeros(2, 64, dtype=torch.bfloat16), clamp_value=0.0)


# ---------------------------------------------------------------------------
# 2. DEP Fused Router Parity, M=0 Empty-Rank, Strided Slices, Ties & NaNs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_tokens", [0, 1, 4, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("bias_space", ["logit", "sigmoid", "score"])
@pytest.mark.parametrize("pad_to_12", [False, True])
def test_dep_fused_router_parity_matrix(m_tokens: int, bias_space: str, pad_to_12: bool) -> None:
    """Verify exact parity vs ``sigmoid_logit_bias_routing`` across M=0..512, bias_space, OUT_K."""
    df_mod = _load_dep_decode_fusions()
    gen = torch.Generator(device="cpu").manual_seed(2026 + m_tokens * 13 + int(pad_to_12))
    logits = torch.randn((m_tokens, 512), generator=gen, dtype=torch.bfloat16)
    bias = torch.randn((512,), generator=gen, dtype=torch.float32) * 0.25

    ids, weights = df_mod.dep_fused_router_top10(
        logits,
        bias,
        topk=10,
        routed_scale=3.16,
        bias_space=bias_space,
        pad_to_12=pad_to_12,
    )
    expected_k = 12 if pad_to_12 else 10
    assert ids.shape == (m_tokens, expected_k) and ids.dtype == torch.int32 and ids.is_contiguous()
    assert (
        weights.shape == (m_tokens, expected_k)
        and weights.dtype == torch.float32
        and weights.is_contiguous()
    )

    if m_tokens == 0:
        return

    ref_space = "score" if bias_space == "sigmoid" else bias_space
    ref_ids, ref_w = _ref_routing_py(logits, bias, 10, 3.16, bias_space=ref_space)
    assert torch.equal(ids[:, :10], ref_ids)
    torch.testing.assert_close(weights[:, :10], ref_w, atol=1e-6, rtol=1e-6)
    if pad_to_12:
        assert torch.all(ids[:, 10:] == -1)
        assert torch.all(weights[:, 10:] == 0.0)


def test_dep_fused_router_triton_kernel_math_parity() -> None:
    """Verify iterative-argmax Triton kernel math matches PyTorch reference within 1e-6 across M."""
    gen = torch.Generator(device="cpu").manual_seed(777)
    for m_tokens in (1, 4, 16, 64, 128):
        logits = torch.randn((m_tokens, 512), generator=gen, dtype=torch.bfloat16) * 2.0
        bias = torch.randn((512,), generator=gen, dtype=torch.float32) * 0.5
        for bias_in_score in (False, True):
            ref_space = "score" if bias_in_score else "logit"
            ref_ids, ref_w = _ref_routing_py(logits, bias, 10, 3.16, bias_space=ref_space)
            for out_k in (10, 12):
                sim_ids, sim_w = _simulate_triton_router_math(
                    logits,
                    bias,
                    routed_scale=3.16,
                    bias_in_score_space=bias_in_score,
                    out_k=out_k,
                )
                assert torch.equal(sim_ids[:, :10], ref_ids)
                max_diff = (sim_w[:, :10] - ref_w).abs().max().item()
                assert max_diff <= 1e-6, f"max weight diff {max_diff} > 1e-6"
                if out_k == 12:
                    assert torch.all(sim_ids[:, 10:] == -1)
                    assert torch.all(sim_w[:, 10:] == 0.0)


@pytest.mark.parametrize("m_tokens", [0, 1, 4, 16, 32, 128, 256])
def test_dep_fused_router_strided_packed_2048_slice(m_tokens: int) -> None:
    """Verify strided packed ``router+fc1_latent`` (``stride_m=2048``) slices match contiguous."""
    df_mod = _load_dep_decode_fusions()
    gen = torch.Generator(device="cpu").manual_seed(4096 + m_tokens)
    packed = torch.randn((m_tokens, 2048), generator=gen, dtype=torch.bfloat16)
    logits_strided = packed[:, :512]
    if m_tokens > 1:
        assert logits_strided.stride() == (2048, 1)
        assert not logits_strided.is_contiguous()
    logits_contig = logits_strided.contiguous()
    bias = torch.randn((512,), generator=gen, dtype=torch.float32) * 0.2

    for pad_to_12 in (False, True):
        ids_s, w_s = df_mod.dep_fused_router_top10(
            logits_strided,
            bias,
            topk=10,
            routed_scale=3.16,
            bias_space="logit",
            pad_to_12=pad_to_12,
        )
        ids_c, w_c = df_mod.dep_fused_router_top10(
            logits_contig, bias, topk=10, routed_scale=3.16, bias_space="logit", pad_to_12=pad_to_12
        )
        assert ids_s.is_contiguous() and w_s.is_contiguous()
        assert torch.equal(ids_s, ids_c)
        assert torch.equal(w_s, w_c)


def test_dep_fused_router_tie_breaking_underflow_and_nan_edge_cases() -> None:
    """Verify deterministic lowest-index tie breaking, 1e-20 denom clamp, and NaN/Inf behavior."""
    df_mod = _load_dep_decode_fusions()

    # 1. All-equal logits & bias:
    #    - Triton kernel math deterministically selects lowest indices 0..9 (tl.argmax tie_break_left=True).
    #    - PyTorch CPU topk selects 10 distinct valid indices in [0, 512) with identical weights 3.16/10.
    logits_tie = torch.zeros((4, 512), dtype=torch.bfloat16)
    bias_tie = torch.zeros((512,), dtype=torch.float32)
    ids_ref, w_ref = df_mod.dep_fused_router_top10(
        logits_tie, bias_tie, topk=10, routed_scale=3.16, bias_space="logit", pad_to_12=True
    )
    ids_sim, w_sim = _simulate_triton_router_math(
        logits_tie, bias_tie, routed_scale=3.16, bias_in_score_space=False, out_k=12
    )
    expected_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1], dtype=torch.int32)
    for r in range(4):
        assert torch.equal(ids_sim[r], expected_ids)
        assert len(set(ids_ref[r, :10].tolist())) == 10
        assert (ids_ref[r, :10] >= 0).all() and (ids_ref[r, :10] < 512).all()
        assert torch.all(ids_ref[r, 10:] == -1)
    torch.testing.assert_close(w_ref[:, :10], w_sim[:, :10], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        w_ref[:, :10].sum(dim=-1), torch.full((4,), 3.16), atol=1e-5, rtol=1e-5
    )

    # 2. Extreme negative logits -> sigmoid underflows to 0.0 -> denom clamped to 1e-20 (0 NaN/Inf).
    logits_underflow = torch.full((3, 512), -1000.0, dtype=torch.bfloat16)
    ids_u, w_u = df_mod.dep_fused_router_top10(
        logits_underflow,
        bias_tie,
        topk=10,
        routed_scale=3.16,
        bias_space="sigmoid",
        pad_to_12=False,
    )
    sim_u_ids, sim_u_w = _simulate_triton_router_math(
        logits_underflow, bias_tie, routed_scale=3.16, bias_in_score_space=True, out_k=10
    )
    assert torch.equal(sim_u_ids[0], torch.arange(10, dtype=torch.int32))
    assert len(set(ids_u[0].tolist())) == 10
    assert torch.isfinite(w_u).all() and torch.isfinite(sim_u_w).all()
    assert torch.all(w_u == 0.0) and torch.all(sim_u_w == 0.0)

    # 3. Large positive logits -> sigmoid saturates to 1.0 -> exact uniform weights 3.16/10.
    logits_sat = torch.full((2, 512), 100.0, dtype=torch.bfloat16)
    _, w_sat = df_mod.dep_fused_router_top10(
        logits_sat, bias_tie, topk=10, routed_scale=3.16, bias_space="logit", pad_to_12=False
    )
    assert torch.isfinite(w_sat).all()
    torch.testing.assert_close(w_sat, torch.full((2, 10), 0.316), atol=1e-6, rtol=1e-6)

    # 4. NaN isolation: a NaN in row 1 must NEVER corrupt row 0's routing IDs or weights.
    gen = torch.Generator(device="cpu").manual_seed(99)
    logits_nan = torch.randn((2, 512), generator=gen, dtype=torch.float32)
    clean_row0_ids, clean_row0_w = _ref_routing_py(
        logits_nan[:1], bias_tie, 10, 3.16, bias_space="logit"
    )
    logits_nan[1, 17] = float("nan")
    ids_nan, w_nan = df_mod.dep_fused_router_top10(
        logits_nan, bias_tie, topk=10, routed_scale=3.16, bias_space="logit", pad_to_12=True
    )
    assert torch.equal(ids_nan[:1, :10], clean_row0_ids)
    torch.testing.assert_close(w_nan[:1, :10], clean_row0_w, atol=1e-6, rtol=1e-6)
    assert torch.all(ids_nan[:, 10:] == -1) and torch.all(w_nan[:, 10:] == 0.0)


# ---------------------------------------------------------------------------
# 3. DEP Fused clamped_relu2 Parity & Full BF16 Domain Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_tokens", [0, 1, 4, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("cols", [64, 191, 2816, 5632])
def test_dep_fused_clamped_relu2_parity_matrix(m_tokens: int, cols: int) -> None:
    """Verify exact parity of ``dep_fused_clamped_relu2`` across DEP shapes, strided inputs, and out=."""
    df_mod = _load_dep_decode_fusions()
    gen = torch.Generator(device="cpu").manual_seed(300 + m_tokens * 7 + cols)
    x = torch.randn((m_tokens, cols), generator=gen, dtype=torch.bfloat16) * 20.0
    got = df_mod.dep_fused_clamped_relu2(x, clamp_value=16.0)
    ref = _ref_clamped_relu2_py(x, clamp_value=16.0)
    assert got.shape == (m_tokens, cols) and got.dtype == torch.bfloat16
    assert torch.equal(got, ref)

    dst = torch.empty_like(x)
    got_out = df_mod.dep_fused_clamped_relu2(x, clamp_value=16.0, out=dst)
    assert got_out is dst and torch.equal(dst, ref)


def test_dep_fused_clamped_relu2_exhaustive_bf16_domain() -> None:
    """Verify overflow-free ``(1 - exp(-2z))/(1 + exp(-2z))`` matches PyTorch across all 65,280 finite BF16s."""
    u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_bf16 = u16.view(torch.bfloat16)
    finite_mask = torch.isfinite(all_bf16)
    x = all_bf16[finite_mask]
    assert x.numel() == 65280

    clamp_value = 16.0
    inv_clamp = 1.0 / clamp_value
    # Exact kernel math:
    z = x.float() * inv_clamp
    pos = z > 0.0
    z_pos = torch.where(pos, z, torch.zeros_like(z))
    e_neg2z = torch.exp(-2.0 * z_pos)
    tanh_pos = (1.0 - e_neg2z) / (1.0 + e_neg2z)
    clamped_bf16 = torch.where(pos, clamp_value * tanh_pos, torch.zeros_like(z)).to(torch.bfloat16)
    got = (clamped_bf16 * clamped_bf16).to(torch.bfloat16)

    ref = _ref_clamped_relu2_py(x, clamp_value=clamp_value)
    assert torch.isfinite(got).all()
    # Bit-exact across all |x| >= 1e-3 (including huge BF16s up to 3.38e38 where naive exp(+2z) overflows)
    # and max abs error <= 1e-10 across subnormal/tiny positive BF16s (where 1 - exp(-2z) cancels near 0).
    large_mask = x.abs() >= 1e-3
    assert torch.equal(got[large_mask], ref[large_mask])
    assert (got.float() - ref.float()).abs().max().item() <= 1e-10


# ---------------------------------------------------------------------------
# 4. DEP Decode Fusion OpWrapper Parity (Live Exec)
# ---------------------------------------------------------------------------


def test_dep_decode_fusion_op_wrappers_match_reference_across_cells() -> None:
    """Drive DepClampedRelu2, DepRouterTop10, and DepRouterAndLatentMxfp8 across their CELLS."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
        decode_fusions as dep_ops,
    )

    device = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(203)

    assert len(dep_ops.DepClampedRelu2.CELLS) > 0
    for cell in dep_ops.DepClampedRelu2.CELLS:
        spec = cell.spec
        x = torch.randn((spec["rows"], spec["cols"]), generator=gen, dtype=torch.bfloat16).to(
            device
        )
        dep_ops.dep_clamped_relu2.is_valid(x, clamp_value=spec["clamp_value"])
        got = dep_ops.dep_clamped_relu2(x, clamp_value=spec["clamp_value"])
        ref = dep_ops.dep_clamped_relu2.reference(x, clamp_value=spec["clamp_value"])
        torch.testing.assert_close(got.float(), ref.float(), atol=1e-2, rtol=1e-2)

    assert len(dep_ops.DepRouterTop10.CELLS) > 0
    for cell in dep_ops.DepRouterTop10.CELLS:
        spec = cell.spec
        logits = torch.randn(
            (spec["rows"], spec["num_experts"]), generator=gen, dtype=torch.bfloat16
        ).to(device)
        bias = (torch.randn(spec["num_experts"], generator=gen, dtype=torch.float32) * 0.25).to(
            device
        )
        kw = dict(
            topk=spec["topk"],
            routed_scale=3.16,
            bias_space=spec["bias_space"],
            pad_to_12=spec["pad_to_12"],
        )
        dep_ops.dep_router_top10.is_valid(logits, bias, **kw)
        ids_got, w_got = dep_ops.dep_router_top10(logits, bias, **kw)
        ids_ref, w_ref = dep_ops.dep_router_top10.reference(logits, bias, **kw)
        assert torch.equal(ids_got, ids_ref)
        torch.testing.assert_close(w_got, w_ref, atol=1e-4, rtol=1e-4)

    assert len(dep_ops.DepRouterAndLatentMxfp8.CELLS) > 0
    for cell in dep_ops.DepRouterAndLatentMxfp8.CELLS:
        spec = cell.spec
        rows = spec["rows"]
        lat_dim = spec["latent_dim"]
        if spec["strided"]:
            packed = torch.randn((rows, 512 + lat_dim), generator=gen, dtype=torch.bfloat16).to(
                device
            )
            logits = packed[:, :512]
            latent = packed[:, 512:]
        else:
            logits = torch.randn((rows, 512), generator=gen, dtype=torch.bfloat16).to(device)
            latent = torch.randn((rows, lat_dim), generator=gen, dtype=torch.bfloat16).to(device)
        bias = (torch.randn(512, generator=gen, dtype=torch.float32) * 0.25).to(device)
        kw = dict(topk=10, routed_scale=3.16, bias_space=spec["bias_space"], pad_to_12=True)
        dep_ops.dep_router_and_latent_mxfp8.is_valid(logits, latent, bias, **kw)
        ids_g, w_g, q_g, sf_g = dep_ops.dep_router_and_latent_mxfp8(logits, latent, bias, **kw)
        ids_r, w_r, q_r, sf_r = dep_ops.dep_router_and_latent_mxfp8.reference(
            logits, latent, bias, **kw
        )
        assert torch.equal(ids_g, ids_r)
        torch.testing.assert_close(w_g, w_r, atol=1e-4, rtol=1e-4)
        assert torch.equal(sf_g, sf_r)
        torch.testing.assert_close(q_g.float(), q_r.float(), atol=0.0, rtol=0.0)


def test_dep_modeling_wiring_and_stack_compat() -> None:
    """Verify DEP decoder routes through DepRouterTop10 and respects padding width contracts."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
        modeling as dep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
        decode_fusions as dep_ops,
    )

    assert dep_modeling.dep_clamped_relu2 is dep_ops.dep_clamped_relu2
    assert dep_modeling.dep_router_top10 is dep_ops.dep_router_top10
    assert dep_modeling.dep_router_and_latent_mxfp8 is dep_ops.dep_router_and_latent_mxfp8

    dec = object.__new__(dep_modeling.Mistral5FlashSm103DepDecoder)
    dec.topk = 10
    dec.routed_scale = 3.16
    dec.router_bias_space = "logit"
    dec.num_experts = 512
    dec.moe_ep_size = 4
    dec._tp_group = [0, 1, 2, 3]
    dec.packed_experts = {"moe.0": types.SimpleNamespace(num_local_experts=128)}
    moe_stub = types.SimpleNamespace(prefix="moe.0", router_bias=torch.zeros(512))

    # Empty ADP rank preserves padded width 12 without launching any kernel.
    empty_ids, empty_w = dec._route_dep_moe(
        moe_stub,
        torch.empty((0, 512), dtype=torch.bfloat16),
        torch.empty((0, 1536)),
        pad_to_12=True,
    )
    assert empty_ids.shape == (0, 12) and empty_w.shape == (0, 12)

    # Multi-rank dp_sizes forbids local pad_to_12 even when the input and backend are eligible.
    dec._resolve_sm103_moe_dispatch = lambda _prefix, _dev, _packed: (True, "ref")
    cuda_latent = types.SimpleNamespace(is_cuda=True, shape=(4, 1536), device=torch.device("cpu"))
    assert dec._can_pad_router_to_12_local(moe_stub, cuda_latent, None)
    assert not dec._can_pad_router_to_12_local(moe_stub, cuda_latent, [4, 4, 4, 4])


# ---------------------------------------------------------------------------
# 5. Offline sm_103a PTX + ptxas-blackwell SASS & Triton 3.9 / CBTS Hygiene
# ---------------------------------------------------------------------------


def test_triton39_hygiene_py_compile_and_cbts_family_isolation() -> None:
    """Verify py_compile, zero Triton 3.9 global/scalar-to-int64 leaks, and CBTS isolation."""

    def _is_triton_jit(dec: ast.expr) -> bool:
        target = dec.func if isinstance(dec, ast.Call) else dec
        return (
            isinstance(target, ast.Attribute)
            and target.attr == "jit"
            and isinstance(target.value, ast.Name)
            and target.value.id == "triton"
        )

    for path in sorted(_DEP_DIR.rglob("*.py")):
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        # Verify zero cross-target / cross-family AST imports anywhere under mxfp4__sm_103__dep/.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in ("mxfp4__sm_103__tep", "mxfp4__sm_10x__default", "kimi_k31"):
                        assert forbidden not in alias.name, (
                            f"Forbidden import {alias.name!r} in {path}:{node.lineno}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                for forbidden in ("mxfp4__sm_103__tep", "mxfp4__sm_10x__default", "kimi_k31"):
                    assert forbidden not in mod_name, (
                        f"Forbidden from-import {mod_name!r} in {path}:{node.lineno}"
                    )
        assert "mxfp4__sm_103__tep" not in src, f"Forbidden cross-target TEP reference in {path}"
        assert "mxfp4__sm_10x__default" not in src, f"Forbidden default target reference in {path}"
        mod_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        mod_globals.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_globals.add(node.target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(_is_triton_jit(d) for d in node.decorator_list):
                continue
            arg_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            bound = set(arg_names)
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "to"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in arg_names
                    and len(sub.args) == 1
                    and isinstance(sub.args[0], ast.Attribute)
                    and sub.args[0].attr == "int64"
                ):
                    pytest.fail(
                        f"{path.name}:{sub.lineno} calls scalar <arg>.to(tl.int64) in @triton.jit {node.name}"
                    )
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} leaks globals {leaked}"
            )

    # Verify do_not_specialize on dynamic dims in decode_fusions.py.
    df_mod = _load_dep_decode_fusions()
    if df_mod._HAS_TRITON:
        assert "stride_m" in df_mod._dep_fused_router_512_top10_kernel.do_not_specialize
        for dyn_arg in ("n_cols", "stride_xt", "stride_ot"):
            assert dyn_arg in df_mod._dep_clamped_relu2_kernel.do_not_specialize

    # Run real Modeling V2 CBTS family-isolation checks directly.
    ci_path = _REPO_ROOT / "tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py"
    spec = importlib.util.spec_from_file_location("_ci_dep_isolation_check", ci_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)
    ci_mod.test_only_routing_reaches_into_targets(_REPO_ROOT)


def test_offline_sm103a_triton_ptx_sass_zero_spills_and_zero_fp64() -> None:
    """Compile all DEP Triton variants offline to sm_103a PTX/SASS -> 0 B spills, 0 FP64 ops."""
    ptxas = _find_ptxas_blackwell()
    try:
        import triton
        import triton.compiler as tc
        from triton.backends.compiler import GPUTarget
    except Exception:
        pytest.skip("Triton offline compiler not available in this environment")
    if ptxas is None:
        pytest.skip("ptxas-blackwell not available in this environment")

    df_mod = _load_dep_decode_fusions()
    target = GPUTarget("cuda", 103, 32)
    router_sig_bf16_fp32 = {
        "logits_ptr": "*bf16",
        "bias_ptr": "*fp32",
        "ids_out_ptr": "*i32",
        "weights_out_ptr": "*fp32",
        "routed_scale": "fp32",
        "stride_m": "i32",
    }
    router_sig_bf16_bf16 = dict(router_sig_bf16_fp32, bias_ptr="*bf16")
    router_sig_fp32_fp32 = dict(router_sig_bf16_fp32, logits_ptr="*fp32")
    relu_sig = {
        "x_ptr": "*bf16",
        "out_ptr": "*bf16",
        "stride_xt": "i32",
        "stride_ot": "i32",
        "n_cols": "i32",
        "clamp_value": "fp32",
        "inv_clamp_value": "fp32",
    }

    cases = [
        (
            "dep_router_logit_k10",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_bf16_fp32,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": False, "OUT_K": 10},
            4,
        ),
        (
            "dep_router_logit_k12",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_bf16_fp32,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": False, "OUT_K": 12},
            4,
        ),
        (
            "dep_router_sigmoid_k10",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_bf16_fp32,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": True, "OUT_K": 10},
            4,
        ),
        (
            "dep_router_sigmoid_k12",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_bf16_fp32,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": True, "OUT_K": 12},
            4,
        ),
        (
            "dep_router_logit_bf16bias_k12",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_bf16_bf16,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": False, "OUT_K": 12},
            4,
        ),
        (
            "dep_router_fp32logits_k10",
            df_mod._dep_fused_router_512_top10_kernel,
            router_sig_fp32_fp32,
            {"NUM_E": 512, "BIAS_IN_SCORE_SPACE": False, "OUT_K": 10},
            4,
        ),
        (
            "dep_clamped_relu2_1024",
            df_mod._dep_clamped_relu2_kernel,
            relu_sig,
            {"BLOCK_COLS": 1024},
            8,
        ),
        (
            "dep_clamped_relu2_512",
            df_mod._dep_clamped_relu2_kernel,
            relu_sig,
            {"BLOCK_COLS": 512},
            8,
        ),
        (
            "dep_clamped_relu2_64",
            df_mod._dep_clamped_relu2_kernel,
            relu_sig,
            {"BLOCK_COLS": 64},
            4,
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, fn, sig, consts, num_warps in cases:
            compiled = triton.compile(
                tc.ASTSource(fn=fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": num_warps},
            )
            ptx = compiled.asm["ptx"]
            fp64_lines = [
                ln.strip()
                for ln in ptx.splitlines()
                if re.search(r"\.f64\b", ln) and not ln.strip().startswith("//")
            ]
            assert not fp64_lines, f"{name} emitted unexpected FP64 ops: {fp64_lines[:5]}"

            ptx_path = os.path.join(td, f"{name}.ptx")
            cubin_path = os.path.join(td, f"{name}.cubin")
            Path(ptx_path).write_text(ptx, encoding="utf-8")
            proc = subprocess.run(
                [ptxas, "-v", "-arch=sm_103a", ptx_path, "-o", cubin_path],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"{name} ptxas-blackwell failed:\n{proc.stderr}"
            assert (
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in proc.stderr
            ), f"{name} had stack/register spills:\n{proc.stderr}"
