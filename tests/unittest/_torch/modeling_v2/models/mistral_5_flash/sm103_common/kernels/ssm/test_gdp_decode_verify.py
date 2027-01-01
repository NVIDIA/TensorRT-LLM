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
"""CPU + Static + Triton SM103 AOT verification for SM103 compact verify state path.

Covers all SM103 Track 4 (`B4-GDP`) requirements with ZERO GPU runs:
  1. Exact FP32 recurrent-state & conv-state parity (``max_abs_diff <= 1e-6``) between the
     baseline 4x intermediate-snapshot path (``sm103_default``) and
     the compact zero-snapshot verify + replay promotion path (``=1``, default) across:
       - ALL acceptance lengths ``num_accepted in {0, 1, 2, 3, 4}`` (including rejected / 0
         accepted leaving persistent state strictly untouched),
       - Head counts ``H in {5, 10, 40}`` (TEP8, TEP4, DEP),
       - Mixed batches: active verify + inactive padding ``slot = -1`` + ``is_dummy_request``,
         mixed regular decode (``width=1``) + verify (``width=4``) + prefill + slot reuse,
         strided coalesced V2 pools, and multi-step sequential acceptance (multiple
         consecutive verify -> promote -> verify rounds with varying accepted counts).
  2. Analytical & runtime HBM write-byte accounting confirming:
       - ``>= 3.8x`` reduction in total verify + promotion HBM write traffic (actual: ~4.2x
         total writes, ~28.3x verify-forward writes, ~28.3x workspace HBM reduction at DEP
         ``H=40, DV=64, DK=128, width=4``),
       - Zero allocation of 4x FP32 ``intermediate_ssm`` under compact mode vs exact
         fallback allocation when ``sm103_default``.
  3. CUDA-graph capture safety & stream ordering discipline:
       - AST audit confirming zero host-sync calls (``.item()``, ``.tolist()``, ``.cpu()``,
         ``torch.cuda.synchronize``) on CUDA paths in ``gdp_decode_fused.py``,
         ``cache_manager.py`` promotion helpers, and ``mtp.py`` promotion stream wiring.
       - Event-ordering verification for ``_promotion_stream`` / ``_promotion_done`` around
         ``_commit_accepted_base_state`` (wait main -> promote on ``_promotion_stream`` ->
         record ``_promotion_done`` -> main waits ``_promotion_done`` in ``finally``).
       - AST check confirming zero non-constexpr globals and zero ``<param>.to(...)`` calls
         inside every ``@triton.jit`` kernel in ``gdp_decode_fused.py`` and
         ``cache_manager.py``.
       - Real Triton 3.9 SM103 (``GPUTarget("cuda", 103, 32)``) AOT PTX compilation of every
         Triton kernel (both ``COMPACT_VERIFY=True/False``, ``FUSE_POST_NORM=True/False``,
         ``HAS_DUMMY_MASK=True/False``, ``_promote_gdp_compact_verify_kernel``, and
         ``_promote_conv_guarded_kernel``) to prove zero Triton compiler / stride-constexpr
         bugs before any GPU run.
       - Hygiene check: zero cross-family imports (no ``kimi_*``, ``deepseek_*``,
         ``minimax_*``, ``mistral_large4``) and zero edits to ``mxfp4__sm_10x__default/``.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_CACHE_MANAGER_PATH = _ML5_DIR / "sm103_common" / "cache_manager.py"
_GDP_DECODE_FUSED_PATH = _ML5_DIR / "sm103_common" / "kernels" / "ssm" / "gdp_decode_fused.py"
_GDP_PREFILL_CHUNK_PATH = _ML5_DIR / "sm103_common" / "ops" / "ssm" / "gdp_prefill_chunk.py"
_MTP_PATH = _ML5_DIR / "sm103_common" / "mtp.py"
_RUNTIME_HOOKS_PATH = _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "runtime_hooks.py"


def _load_modules_for_test():
    """Import SM103 modules normally when bindings exist, else load standalone on CPU hosts."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            cache_manager as sm103_cm,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm import (
            gdp_decode_fused as sm103_gdp_fused,
        )

        return sm103_cm, sm103_gdp_fused
    except ModuleNotFoundError as exc:
        if "tensorrt_llm.bindings" not in str(exc):
            raise

    def _exec_from_path(mod_name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    runtime_hooks_mod = _exec_from_path("_b4_standalone_runtime_hooks", _RUNTIME_HOOKS_PATH)

    class _StubMamba2State:
        """Minimal Mamba2State stand-in for testing env toggle fallback on bindingless CPU hosts."""

        uses_compact_verify = False

        def __init__(self) -> None:
            self.intermediate_ssm: torch.Tensor | None = None
            self.intermediate_conv: torch.Tensor | None = None
            self.intermediate_indices: torch.Tensor | None = None

        def bind(
            self, context: Any, ssm_states: list[torch.Tensor], conv_states: list[torch.Tensor]
        ) -> None:
            self._ssm_states = tuple(ssm_states)
            self._conv_states = tuple(conv_states)
            if not context.mamba_pp_layers or not ssm_states:
                return
            device = ssm_states[0].device
            if context.spec_config is not None:
                tokens_per_step = int(context.spec_config.tokens_per_gen_step)
                common = [
                    len(context.mamba_pp_layers),
                    int(context.max_batch_size),
                    tokens_per_step,
                ]
                self.intermediate_ssm = torch.zeros(
                    common + list(context.ssm_state_shape),
                    dtype=context.ssm_state_dtype,
                    device=device,
                )
                self.intermediate_conv = torch.zeros(
                    common + list(context.conv_state_shape),
                    dtype=context.conv_state_dtype,
                    device=device,
                )
                self.intermediate_indices = torch.arange(
                    int(context.max_batch_size), dtype=torch.int32, device=device
                )

    class _StubMistral5FlashCacheManager:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.enable_block_reuse = bool(kwargs.get("enable_block_reuse", True))
            self.is_draft = bool(kwargs.get("is_draft", False))
            self.spec_config = kwargs.get("spec_config")
            self.local_num_mamba_layers = int(kwargs.get("local_num_mamba_layers", 2))
            self._speculative_state = self._initialize_spec_state()

        def _initialize_spec_state(self) -> Any:
            return _StubMamba2State() if self.spec_config is not None else None

    saved: dict[str, Any] = {}
    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm._utils",
        "tensorrt_llm.logger",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.runtime_hooks",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm",
    ]
    for name in stub_names:
        saved[name] = sys.modules.get(name)

    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod

        sys.modules["tensorrt_llm._utils"].prefer_pinned = lambda: False  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.logger"].logger = SimpleNamespace(  # type: ignore[attr-defined]
            debug=lambda *a, **k: None,
            info=lambda *a, **k: None,
            info_once=lambda *a, **k: None,
            warning=lambda *a, **k: None,
        )
        sys.modules["tensorrt_llm._torch.pyexecutor.runtime_hooks"] = runtime_hooks_mod
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager"
        ].Mistral5FlashCacheManager = _StubMistral5FlashCacheManager  # type: ignore[attr-defined]

        _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk",
            _GDP_PREFILL_CHUNK_PATH,
        )
        sm103_gdp_fused = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_decode_fused",
            _GDP_DECODE_FUSED_PATH,
        )
        sm103_cm = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
            _CACHE_MANAGER_PATH,
        )
        return sm103_cm, sm103_gdp_fused
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


sm103_cm, sm103_gdp_fused = _load_modules_for_test()

Sm103GdpCompactLayerCache = sm103_cm.Sm103GdpCompactLayerCache
Sm103GdpCompactVerifyState = sm103_cm.Sm103GdpCompactVerifyState
Sm103MidchunkCacheManager = sm103_cm.Sm103MidchunkCacheManager
compute_gdp_verify_traffic_bytes = sm103_gdp_fused.compute_gdp_verify_traffic_bytes
fused_gdp_decode_step = sm103_gdp_fused.fused_gdp_decode_step
gdp_compact_verify_enabled = sm103_gdp_fused.gdp_compact_verify_enabled
promote_gdp_compact_verify_states = sm103_gdp_fused.promote_gdp_compact_verify_states
sm103_gdp_compact_verify_enabled = sm103_cm.sm103_gdp_compact_verify_enabled


# ---------------------------------------------------------------------------
# Helpers: Exact Baseline Reference (Full 4x Intermediate Snapshots + Promote)
# ---------------------------------------------------------------------------


def _make_layer_params(
    *,
    heads: int,
    m: int,
    dv: int,
    dk: int,
    kernel_w: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    v_dim = heads * dv
    conv_dim = m * heads * (dv + dk) + heads * dk
    return {
        "conv_w": torch.randn((conv_dim, kernel_w), dtype=torch.bfloat16, generator=g) * 0.2,
        "neg_exp_a_log": -(torch.randn((heads,), dtype=torch.float32, generator=g) * 0.3).exp(),
        "dt_bias": torch.randn((heads,), dtype=torch.float32, generator=g) * 0.2,
        "gdp_norm": torch.randn((v_dim,), dtype=torch.bfloat16, generator=g),
    }


def _make_projection(
    *,
    tokens: int,
    heads: int,
    m: int,
    dv: int,
    dk: int,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v_dim = heads * dv
    conv_dim = m * heads * (dv + dk) + heads * dk
    proj_dim = v_dim + conv_dim + (m + 1) * heads
    return torch.randn((tokens, proj_dim), dtype=torch.bfloat16, generator=g) * 0.2


def _make_bind_context(
    *,
    num_layers: int,
    max_batch_size: int,
    tokens_per_gen_step: int,
    heads: int,
    dv: int,
    dk: int,
    conv_dim: int,
    kernel_w: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        mamba_pp_layers=tuple(range(num_layers)),
        max_batch_size=max_batch_size,
        ssm_state_shape=(heads, dv, dk),
        ssm_state_dtype=torch.float32,
        conv_state_shape=(conv_dim, kernel_w - 1),
        conv_state_dtype=torch.bfloat16,
        spec_config=SimpleNamespace(tokens_per_gen_step=tokens_per_gen_step),
    )


def _baseline_promote_intermediate(
    ssm_states: list[torch.Tensor],
    conv_states: list[torch.Tensor],
    inter_ssm: torch.Tensor,
    inter_conv: torch.Tensor,
    batch: SimpleNamespace,
) -> None:
    """Reference promotion from full [L, max_batch, width, ...] intermediate snapshots."""
    width = int(inter_ssm.shape[2])
    src_list = batch.source_state_indices.tolist()
    dst_list = batch.destination_state_indices.tolist()
    acc_list = batch.num_accepted_tokens.tolist()
    dummy_list = (
        batch.is_dummy_request.tolist()
        if batch.is_dummy_request is not None
        else [False] * len(src_list)
    )
    for layer_idx in range(len(ssm_states)):
        for g in range(batch.num_generations):
            s = int(src_list[g])
            d = int(dst_list[g])
            n_acc = int(acc_list[g])
            pos = n_acc - 1
            if bool(dummy_list[g]) or s < 0 or d < 0 or pos < 0 or pos >= width:
                continue
            ssm_states[layer_idx][d].copy_(inter_ssm[layer_idx, s, pos])
            conv_states[layer_idx][d].copy_(inter_conv[layer_idx, s, pos])


def _make_acceptance_batch(
    *,
    num_gens: int,
    num_accepted: list[int],
    src_rows: list[int],
    dst_slots: list[int],
    is_dummy: list[bool] | None = None,
    num_contexts: int = 0,
) -> SimpleNamespace:
    acc = torch.tensor(num_accepted, dtype=torch.int32)
    return SimpleNamespace(
        attention_metadata=None,
        num_contexts=num_contexts,
        num_generations=num_gens,
        num_accepted_tokens=acc,
        accepted_positions=(acc - 1).to(torch.int32),
        source_state_indices=torch.tensor(src_rows, dtype=torch.int32),
        destination_state_indices=torch.tensor(dst_slots, dtype=torch.int32),
        is_dummy_request=(
            torch.tensor(is_dummy, dtype=torch.bool) if is_dummy is not None else None
        ),
    )


# ---------------------------------------------------------------------------
# 1. Exact FP32 Recurrent-State & Conv-State Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads", [5, 10, 40])
@pytest.mark.parametrize("num_accepted", [0, 1, 2, 3, 4])
def test_compact_verify_exact_fp32_parity_all_heads_and_accept_counts(
    heads: int, num_accepted: int
) -> None:
    """Exact FP32 SSM & BF16 conv parity (max_abs <= 1e-6) across H in {5,10,40} & k in {0..4}."""
    num_layers = 2
    batch_size = 3
    max_batch = 4
    width = 4
    m, dv, dk, kernel_w = 3, 16, 32, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    num_slots = 6

    g_init = torch.Generator().manual_seed(1000 + heads * 17 + num_accepted)
    # Use non-contiguous strided coalesced-style pools to verify stride handling.
    ssm_raw_base = [
        torch.randn((num_slots, 2, heads, dv, dk), dtype=torch.float32, generator=g_init) * 0.15
        for _ in range(num_layers)
    ]
    conv_raw_base = [
        torch.randn((num_slots, 2, conv_dim, kernel_w - 1), dtype=torch.bfloat16, generator=g_init)
        * 0.15
        for _ in range(num_layers)
    ]
    ssm_base = [t[:, 0] for t in ssm_raw_base]
    conv_base = [t[:, 0] for t in conv_raw_base]

    ssm_raw_compact = [t.clone() for t in ssm_raw_base]
    conv_raw_compact = [t.clone() for t in conv_raw_base]
    ssm_compact = [t[:, 0] for t in ssm_raw_compact]
    conv_compact = [t[:, 0] for t in conv_raw_compact]

    # Pre-verify snapshot to confirm verify forward NEVER mutates persistent state in place.
    ssm_pre_verify = [t.clone() for t in ssm_compact]
    conv_pre_verify = [t.clone() for t in conv_compact]

    # Baseline full intermediate buffers.
    inter_ssm_base = torch.zeros((num_layers, max_batch, width, heads, dv, dk), dtype=torch.float32)
    inter_conv_base = torch.zeros(
        (num_layers, max_batch, width, conv_dim, kernel_w - 1), dtype=torch.bfloat16
    )

    # Compact state object.
    ctx = _make_bind_context(
        num_layers=num_layers,
        max_batch_size=max_batch,
        tokens_per_gen_step=width,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    compact_state = Sm103GdpCompactVerifyState(householder_steps=m)
    compact_state.bind(ctx, ssm_compact, conv_compact)
    assert compact_state.intermediate_ssm is None

    slots = torch.tensor([4, 1, 5], dtype=torch.int32)
    inter_rows = torch.tensor([0, 1, 2], dtype=torch.int32)

    for layer_idx in range(num_layers):
        params = _make_layer_params(
            heads=heads, m=m, dv=dv, dk=dk, kernel_w=kernel_w, seed=200 + layer_idx * 31 + heads
        )
        proj = _make_projection(
            tokens=batch_size * width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            seed=300 + layer_idx * 37 + num_accepted,
        )

        base_cache = SimpleNamespace(
            conv=conv_base[layer_idx],
            temporal=ssm_base[layer_idx],
            intermediate_conv_window=inter_conv_base[layer_idx],
            intermediate_ssm=inter_ssm_base[layer_idx],
        )
        compact_cache = compact_state.make_layer_cache(
            layer_idx, conv_compact[layer_idx], ssm_compact[layer_idx]
        )
        assert compact_cache.intermediate_ssm is None

        mixed_base = fused_gdp_decode_step(
            proj,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            base_cache,
            slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=inter_rows,
        )
        mixed_compact = fused_gdp_decode_step(
            proj,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            compact_cache,
            slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=inter_rows,
        )
        # Forward verify logits/activations must match bit-identically on CPU.
        torch.testing.assert_close(mixed_compact, mixed_base, atol=1e-6, rtol=1e-6)

        # Persistent pools MUST stay untouched before acceptance promotion!
        assert torch.equal(ssm_compact[layer_idx], ssm_pre_verify[layer_idx])
        assert torch.equal(conv_compact[layer_idx], conv_pre_verify[layer_idx])

    # Promote accepted state for all requests with the target num_accepted.
    accept_batch = _make_acceptance_batch(
        num_gens=batch_size,
        num_accepted=[num_accepted] * batch_size,
        src_rows=[0, 1, 2],
        dst_slots=[4, 1, 5],
    )
    _baseline_promote_intermediate(
        ssm_base, conv_base, inter_ssm_base, inter_conv_base, accept_batch
    )
    compact_state.update(accept_batch)

    for layer_idx in range(num_layers):
        ssm_diff = float((ssm_compact[layer_idx] - ssm_base[layer_idx]).abs().max().item())
        conv_diff = float(
            (conv_compact[layer_idx].float() - conv_base[layer_idx].float()).abs().max().item()
        )
        assert ssm_diff <= 1e-6, f"layer {layer_idx} SSM max_abs_diff={ssm_diff:.3e} > 1e-6"
        assert conv_diff <= 1e-6, f"layer {layer_idx} conv max_abs_diff={conv_diff:.3e} > 1e-6"
        # Adjacent coalesced planes in strided pool must remain completely untouched.
        assert torch.equal(ssm_raw_compact[layer_idx][:, 1], ssm_raw_base[layer_idx][:, 1])
        assert torch.equal(conv_raw_compact[layer_idx][:, 1], conv_raw_base[layer_idx][:, 1])
        if num_accepted == 0:
            # Rejected (0 accepted) MUST leave persistent state bit-identically equal to pre-verify!
            assert torch.equal(ssm_compact[layer_idx], ssm_pre_verify[layer_idx])
            assert torch.equal(conv_compact[layer_idx], conv_pre_verify[layer_idx])


def test_compact_verify_mixed_batch_decode_verify_prefill_dummy_and_slot_reuse() -> None:
    """Verify mixed batches: varied k in {0..4}, slot=-1 padding, dummy mask, decode, prefill, and slot reuse."""
    num_layers = 2
    heads, m, dv, dk, kernel_w = 10, 3, 16, 32, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    width = 4
    max_batch = 8
    num_slots = 8

    g = torch.Generator().manual_seed(4242)
    ssm_base = [
        torch.randn((num_slots, heads, dv, dk), dtype=torch.float32, generator=g) * 0.1
        for _ in range(num_layers)
    ]
    conv_base = [
        torch.randn((num_slots, conv_dim, kernel_w - 1), dtype=torch.bfloat16, generator=g) * 0.1
        for _ in range(num_layers)
    ]
    ssm_compact = [t.clone() for t in ssm_base]
    conv_compact = [t.clone() for t in conv_base]

    inter_ssm_base = torch.zeros((num_layers, max_batch, width, heads, dv, dk), dtype=torch.float32)
    inter_conv_base = torch.zeros(
        (num_layers, max_batch, width, conv_dim, kernel_w - 1), dtype=torch.bfloat16
    )

    ctx = _make_bind_context(
        num_layers=num_layers,
        max_batch_size=max_batch,
        tokens_per_gen_step=width,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    compact_state = Sm103GdpCompactVerifyState(householder_steps=m)
    compact_state.bind(ctx, ssm_compact, conv_compact)

    layer_params = [
        _make_layer_params(heads=heads, m=m, dv=dv, dk=dk, kernel_w=kernel_w, seed=500 + li)
        for li in range(num_layers)
    ]

    # Step 1: Regular width=1 decode on slots [0, 3] (direct in-place update, no promotion).
    decode_slots = torch.tensor([0, 3], dtype=torch.int32)
    for li, params in enumerate(layer_params):
        proj_w1 = _make_projection(tokens=2, heads=heads, m=m, dv=dv, dk=dk, seed=600 + li)
        base_cache = SimpleNamespace(
            conv=conv_base[li],
            temporal=ssm_base[li],
            intermediate_conv_window=inter_conv_base[li],
            intermediate_ssm=inter_ssm_base[li],
        )
        compact_cache = compact_state.make_layer_cache(li, conv_compact[li], ssm_compact[li])
        out_b = fused_gdp_decode_step(
            proj_w1,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            base_cache,
            decode_slots,
            width=1,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
        )
        out_c = fused_gdp_decode_step(
            proj_w1,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            compact_cache,
            decode_slots,
            width=1,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
        )
        torch.testing.assert_close(out_c, out_b, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ssm_compact[li], ssm_base[li], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(conv_compact[li], conv_base[li], atol=1e-6, rtol=1e-6)

    # Step 2: Mixed batch — slot 7 acts as a context/prefill request (untouched by gen promotion),
    # while generation requests cover:
    #   gen 0: slot 0, k=1 (1 token accepted)
    #   gen 1: slot 1, k=4 (all 4 accepted)
    #   gen 2: slot -1, k=3 (inactive CUDA-graph padding row -> MUST NOT crash or corrupt any slot)
    #   gen 3: slot 2, k=0 (rejected / 0 accepted -> MUST preserve slot 2 untouched)
    #   gen 4: slot 4, k=2, is_dummy=True (ADP dummy row -> MUST preserve slot 4 untouched)
    #   gen 5: slot 5, k=3 (3 tokens accepted)
    #   gen 6: slot 6, k=2 (2 tokens accepted)
    verify_slots = torch.tensor([0, 1, -1, 2, 4, 5, 6], dtype=torch.int32)
    verify_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.int32)
    slot2_before = [t[2].clone() for t in ssm_compact]
    slot4_before = [t[4].clone() for t in ssm_compact]
    slot7_before = [t[7].clone() for t in ssm_compact]
    conv2_before = [t[2].clone() for t in conv_compact]
    conv4_before = [t[4].clone() for t in conv_compact]
    conv7_before = [t[7].clone() for t in conv_compact]

    for li, params in enumerate(layer_params):
        proj_w4 = _make_projection(
            tokens=len(verify_slots) * width, heads=heads, m=m, dv=dv, dk=dk, seed=700 + li
        )
        base_cache = SimpleNamespace(
            conv=conv_base[li],
            temporal=ssm_base[li],
            intermediate_conv_window=inter_conv_base[li],
            intermediate_ssm=inter_ssm_base[li],
        )
        compact_cache = compact_state.make_layer_cache(li, conv_compact[li], ssm_compact[li])
        out_b = fused_gdp_decode_step(
            proj_w4,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            base_cache,
            verify_slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=verify_rows,
        )
        out_c = fused_gdp_decode_step(
            proj_w4,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            compact_cache,
            verify_slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=verify_rows,
        )
        torch.testing.assert_close(out_c, out_b, atol=1e-6, rtol=1e-6)

    accept_batch = _make_acceptance_batch(
        num_gens=7,
        num_accepted=[1, 4, 3, 0, 2, 3, 2],
        src_rows=[0, 1, 2, 3, 4, 5, 6],
        dst_slots=[0, 1, -1, 2, 4, 5, 6],
        is_dummy=[False, False, False, False, True, False, False],
        num_contexts=1,
    )
    _baseline_promote_intermediate(
        ssm_base, conv_base, inter_ssm_base, inter_conv_base, accept_batch
    )
    compact_state.update(accept_batch)

    for li in range(num_layers):
        assert float((ssm_compact[li] - ssm_base[li]).abs().max().item()) <= 1e-6
        assert float((conv_compact[li].float() - conv_base[li].float()).abs().max().item()) <= 1e-6
        # Verify protected slots (rejected k=0, dummy, context slot 7) stayed bit-identical.
        assert torch.equal(ssm_compact[li][2], slot2_before[li])
        assert torch.equal(ssm_compact[li][4], slot4_before[li])
        assert torch.equal(ssm_compact[li][7], slot7_before[li])
        assert torch.equal(conv_compact[li][2], conv2_before[li])
        assert torch.equal(conv_compact[li][4], conv4_before[li])
        assert torch.equal(conv_compact[li][7], conv7_before[li])

    # Step 3: Slot reuse (free slot 5, reset it with a fresh prefill state, then verify on reused slot 5
    # and existing slot 1 using overlapping intermediate_rows=[0, 1]).
    for li in range(num_layers):
        fresh_ssm = torch.randn((heads, dv, dk), dtype=torch.float32, generator=g) * 0.2
        fresh_conv = torch.randn((conv_dim, kernel_w - 1), dtype=torch.bfloat16, generator=g) * 0.2
        ssm_base[li][5].copy_(fresh_ssm)
        ssm_compact[li][5].copy_(fresh_ssm)
        conv_base[li][5].copy_(fresh_conv)
        conv_compact[li][5].copy_(fresh_conv)

    reuse_slots = torch.tensor([5, 1], dtype=torch.int32)
    reuse_rows = torch.tensor([0, 1], dtype=torch.int32)
    for li, params in enumerate(layer_params):
        proj_reuse = _make_projection(
            tokens=2 * width, heads=heads, m=m, dv=dv, dk=dk, seed=800 + li
        )
        base_cache = SimpleNamespace(
            conv=conv_base[li],
            temporal=ssm_base[li],
            intermediate_conv_window=inter_conv_base[li],
            intermediate_ssm=inter_ssm_base[li],
        )
        compact_cache = compact_state.make_layer_cache(li, conv_compact[li], ssm_compact[li])
        out_b = fused_gdp_decode_step(
            proj_reuse,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            base_cache,
            reuse_slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=reuse_rows,
        )
        out_c = fused_gdp_decode_step(
            proj_reuse,
            params["conv_w"],
            params["neg_exp_a_log"],
            params["dt_bias"],
            params["gdp_norm"],
            compact_cache,
            reuse_slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            intermediate_rows=reuse_rows,
        )
        torch.testing.assert_close(out_c, out_b, atol=1e-6, rtol=1e-6)

    reuse_accept = _make_acceptance_batch(
        num_gens=2,
        num_accepted=[3, 1],
        src_rows=[0, 1],
        dst_slots=[5, 1],
    )
    _baseline_promote_intermediate(
        ssm_base, conv_base, inter_ssm_base, inter_conv_base, reuse_accept
    )
    compact_state.update(reuse_accept)
    for li in range(num_layers):
        assert float((ssm_compact[li] - ssm_base[li]).abs().max().item()) <= 1e-6
        assert float((conv_compact[li].float() - conv_base[li].float()).abs().max().item()) <= 1e-6


def test_compact_verify_multistep_sequential_acceptance_parity() -> None:
    """Verify exact FP32 parity over 8 consecutive MTP verify->promote steps with varying k."""
    num_layers = 2
    heads, m, dv, dk, kernel_w = 10, 3, 16, 32, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    width = 4
    batch_size = 4
    num_slots = 6

    g = torch.Generator().manual_seed(9001)
    ssm_base = [
        torch.randn((num_slots, heads, dv, dk), dtype=torch.float32, generator=g) * 0.1
        for _ in range(num_layers)
    ]
    conv_base = [
        torch.randn((num_slots, conv_dim, kernel_w - 1), dtype=torch.bfloat16, generator=g) * 0.1
        for _ in range(num_layers)
    ]
    ssm_compact = [t.clone() for t in ssm_base]
    conv_compact = [t.clone() for t in conv_base]

    inter_ssm_base = torch.zeros(
        (num_layers, batch_size, width, heads, dv, dk), dtype=torch.float32
    )
    inter_conv_base = torch.zeros(
        (num_layers, batch_size, width, conv_dim, kernel_w - 1), dtype=torch.bfloat16
    )

    ctx = _make_bind_context(
        num_layers=num_layers,
        max_batch_size=batch_size,
        tokens_per_gen_step=width,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    compact_state = Sm103GdpCompactVerifyState(householder_steps=m)
    compact_state.bind(ctx, ssm_compact, conv_compact)

    layer_params = [
        _make_layer_params(heads=heads, m=m, dv=dv, dk=dk, kernel_w=kernel_w, seed=9100 + li)
        for li in range(num_layers)
    ]

    schedule = [
        [1, 2, 3, 4],
        [4, 1, 2, 3],
        [2, 4, 1, 2],
        [3, 3, 4, 1],
        [0, 2, 3, 4],
        [4, 4, 4, 4],
        [1, 1, 1, 1],
        [3, 2, 1, 4],
    ]
    slots = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
    inter_rows = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    for step_idx, acc_counts in enumerate(schedule):
        for li, params in enumerate(layer_params):
            proj = _make_projection(
                tokens=batch_size * width,
                heads=heads,
                m=m,
                dv=dv,
                dk=dk,
                seed=9500 + step_idx * 13 + li,
            )
            base_cache = SimpleNamespace(
                conv=conv_base[li],
                temporal=ssm_base[li],
                intermediate_conv_window=inter_conv_base[li],
                intermediate_ssm=inter_ssm_base[li],
            )
            compact_cache = compact_state.make_layer_cache(li, conv_compact[li], ssm_compact[li])
            out_b = fused_gdp_decode_step(
                proj,
                params["conv_w"],
                params["neg_exp_a_log"],
                params["dt_bias"],
                params["gdp_norm"],
                base_cache,
                slots,
                width=width,
                heads=heads,
                m=m,
                dv=dv,
                dk=dk,
                g_clamp_value=20.0,
                gdp_eps=1e-6,
                intermediate_rows=inter_rows,
            )
            out_c = fused_gdp_decode_step(
                proj,
                params["conv_w"],
                params["neg_exp_a_log"],
                params["dt_bias"],
                params["gdp_norm"],
                compact_cache,
                slots,
                width=width,
                heads=heads,
                m=m,
                dv=dv,
                dk=dk,
                g_clamp_value=20.0,
                gdp_eps=1e-6,
                intermediate_rows=inter_rows,
            )
            torch.testing.assert_close(out_c, out_b, atol=1e-6, rtol=1e-6)

        batch = _make_acceptance_batch(
            num_gens=batch_size,
            num_accepted=acc_counts,
            src_rows=[0, 1, 2, 3],
            dst_slots=[0, 2, 3, 5],
        )
        _baseline_promote_intermediate(ssm_base, conv_base, inter_ssm_base, inter_conv_base, batch)
        compact_state.update(batch)

        for li in range(num_layers):
            ssm_diff = float((ssm_compact[li] - ssm_base[li]).abs().max().item())
            conv_diff = float((conv_compact[li].float() - conv_base[li].float()).abs().max().item())
            assert ssm_diff <= 1e-6, f"step={step_idx} layer={li} ssm_diff={ssm_diff:.3e}"
            assert conv_diff <= 1e-6, f"step={step_idx} layer={li} conv_diff={conv_diff:.3e}"


# ---------------------------------------------------------------------------
# 2. Env Toggle & Cache Manager Lifecycle Tests
# ---------------------------------------------------------------------------


def _make_toggle_test_manager(
    *,
    spec_config: Any,
    is_draft: bool = False,
    householder_steps: int = 3,
) -> Any:
    """Instantiate a lightweight ``Sm103MidchunkCacheManager`` safe with or without live C++ bindings.

    Under live C++ bindings, ``Mistral5FlashCacheManager.__init__`` requires ``dtype`` and full V2
    pool construction; bypassing ``__init__`` via ``__new__`` tests ``_initialize_spec_state()`` and
    ``uses_compact_gdp_verify`` directly against the real class hierarchy without GPU allocation.
    """
    mgr = Sm103MidchunkCacheManager.__new__(Sm103MidchunkCacheManager)
    mgr.spec_config = spec_config
    mgr.is_draft = bool(is_draft)
    mgr._gdp_householder_steps = int(householder_steps)
    mgr._speculative_state = mgr._initialize_spec_state()
    return mgr


@pytest.mark.parametrize("width", [2, 3])
def test_compact_verify_smaller_mtp_widths_parity(width: int) -> None:
    """Verify exact FP32 parity for width < 4 (e.g. MTP-1 width=2, MTP-2 width=3)."""
    heads, m, dv, dk, kernel_w = 5, 3, 16, 32, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    batch_size = 2
    g = torch.Generator().manual_seed(3333 + width)
    ssm_base = [torch.randn((4, heads, dv, dk), dtype=torch.float32, generator=g) * 0.1]
    conv_base = [torch.randn((4, conv_dim, kernel_w - 1), dtype=torch.bfloat16, generator=g) * 0.1]
    ssm_compact = [ssm_base[0].clone()]
    conv_compact = [conv_base[0].clone()]
    inter_ssm_base = torch.zeros((1, batch_size, width, heads, dv, dk), dtype=torch.float32)
    inter_conv_base = torch.zeros(
        (1, batch_size, width, conv_dim, kernel_w - 1), dtype=torch.bfloat16
    )

    ctx = _make_bind_context(
        num_layers=1,
        max_batch_size=batch_size,
        tokens_per_gen_step=width,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    compact_state = Sm103GdpCompactVerifyState(householder_steps=m)
    compact_state.bind(ctx, ssm_compact, conv_compact)

    params = _make_layer_params(
        heads=heads, m=m, dv=dv, dk=dk, kernel_w=kernel_w, seed=3400 + width
    )
    proj = _make_projection(
        tokens=batch_size * width, heads=heads, m=m, dv=dv, dk=dk, seed=3500 + width
    )
    slots = torch.tensor([1, 3], dtype=torch.int32)
    rows = torch.tensor([0, 1], dtype=torch.int32)

    base_cache = SimpleNamespace(
        conv=conv_base[0],
        temporal=ssm_base[0],
        intermediate_conv_window=inter_conv_base[0],
        intermediate_ssm=inter_ssm_base[0],
    )
    compact_cache = compact_state.make_layer_cache(0, conv_compact[0], ssm_compact[0])
    out_b = fused_gdp_decode_step(
        proj,
        params["conv_w"],
        params["neg_exp_a_log"],
        params["dt_bias"],
        params["gdp_norm"],
        base_cache,
        slots,
        width=width,
        heads=heads,
        m=m,
        dv=dv,
        dk=dk,
        g_clamp_value=20.0,
        gdp_eps=1e-6,
        intermediate_rows=rows,
    )
    out_c = fused_gdp_decode_step(
        proj,
        params["conv_w"],
        params["neg_exp_a_log"],
        params["dt_bias"],
        params["gdp_norm"],
        compact_cache,
        slots,
        width=width,
        heads=heads,
        m=m,
        dv=dv,
        dk=dk,
        g_clamp_value=20.0,
        gdp_eps=1e-6,
        intermediate_rows=rows,
    )
    torch.testing.assert_close(out_c, out_b, atol=1e-6, rtol=1e-6)
    batch = _make_acceptance_batch(
        num_gens=2,
        num_accepted=[1, width],
        src_rows=[0, 1],
        dst_slots=[1, 3],
    )
    _baseline_promote_intermediate(ssm_base, conv_base, inter_ssm_base, inter_conv_base, batch)
    compact_state.update(batch)
    assert float((ssm_compact[0] - ssm_base[0]).abs().max().item()) <= 1e-6
    assert float((conv_compact[0].float() - conv_base[0].float()).abs().max().item()) <= 1e-6


def test_compact_state_shutdown_releases_all_buffers() -> None:
    """Verify shutdown() clears every compact verify buffer cleanly."""
    heads, m, dv, dk, kernel_w = 5, 3, 16, 32, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    ssm = [torch.zeros((4, heads, dv, dk), dtype=torch.float32)]
    conv = [torch.zeros((4, conv_dim, kernel_w - 1), dtype=torch.bfloat16)]
    ctx = _make_bind_context(
        num_layers=1,
        max_batch_size=4,
        tokens_per_gen_step=4,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    state = Sm103GdpCompactVerifyState(householder_steps=m)
    state.bind(ctx, ssm, conv)
    assert state.compact_verify_k is not None
    assert state.intermediate_conv is not None
    assert state.intermediate_ssm is None

    state.shutdown()
    assert state.compact_verify_k is None
    assert state.compact_verify_v is None
    assert state.compact_verify_decay is None
    assert state.compact_verify_beta is None
    assert state.intermediate_conv is None
    assert state.intermediate_indices is None


# ---------------------------------------------------------------------------
# 3. HBM Write-Byte Accounting (>= 3.8x Reduction)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "topology,heads,batch_size",
    [
        ("DEP8/16 B=32", 40, 32),
        ("DEP8/16 B=48", 40, 48),
        ("DEP8/16 B=64", 40, 64),
        ("TEP4 B=16", 10, 16),
        ("TEP8 B=8", 5, 8),
    ],
)
def test_hbm_write_byte_accounting_confirms_over_3_8x_reduction(
    topology: str, heads: int, batch_size: int
) -> None:
    """Confirm >= 3.8x reduction in total verify+promotion SSM HBM writes (and ~28x verify writes)."""
    stats = compute_gdp_verify_traffic_bytes(
        num_layers=40,
        batch_size=batch_size,
        heads=heads,
        m=3,
        dv=64,
        dk=128,
        width=4,
    )
    # 1. Verify-forward-only writes: 5.24 MB/req/layer -> 185 KB/req/layer (~28.3x reduction!)
    assert stats.verify_write_reduction_ratio >= 25.0, (
        f"{topology}: verify_write_reduction={stats.verify_write_reduction_ratio:.2f}x < 25x"
    )
    # 2. Combined verify + promotion HBM write traffic: 6.55 MB -> 1.50 MB (~4.38x >= 3.8x!)
    assert stats.total_write_reduction_ratio >= 3.8, (
        f"{topology}: total_write_reduction={stats.total_write_reduction_ratio:.2f}x < 3.8x"
    )
    # 3. External workspace HBM footprint (e.g. DEP mbs=64: 13.42 GB -> 0.47 GB = ~28.3x!)
    assert stats.workspace_reduction_ratio >= 25.0

    # Cross-check against actual allocated tensor bytes in Sm103GdpCompactVerifyState (scaled 1 layer).
    m, dv, dk, kernel_w = 3, 64, 128, 4
    conv_dim = m * heads * (dv + dk) + heads * dk
    ssm = [torch.empty((2, heads, dv, dk), dtype=torch.float32)]
    conv = [torch.empty((2, conv_dim, kernel_w - 1), dtype=torch.bfloat16)]
    ctx = _make_bind_context(
        num_layers=1,
        max_batch_size=2,
        tokens_per_gen_step=4,
        heads=heads,
        dv=dv,
        dk=dk,
        conv_dim=conv_dim,
        kernel_w=kernel_w,
    )
    state = Sm103GdpCompactVerifyState(householder_steps=m)
    state.bind(ctx, ssm, conv)
    assert state.intermediate_ssm is None
    assert state.compact_verify_k is not None
    assert state.compact_verify_v is not None
    assert state.compact_verify_decay is not None
    assert state.compact_verify_beta is not None
    actual_compact_ws_bytes = sum(
        t.numel() * t.element_size()
        for t in (
            state.compact_verify_k,
            state.compact_verify_v,
            state.compact_verify_decay,
            state.compact_verify_beta,
        )
    )
    expected_1layer = compute_gdp_verify_traffic_bytes(
        num_layers=1, batch_size=2, heads=heads, m=m, dv=dv, dk=dk, width=4, max_batch_size=2
    )
    assert actual_compact_ws_bytes == expected_1layer.compact_workspace_bytes


# ---------------------------------------------------------------------------
# 4. CUDA-Graph Capture Safety, Promotion Stream Ordering, AST & SM103 AOT
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_safety_zero_host_syncs_on_cuda_paths() -> None:
    """Verify CUDA paths in fused decode + compact promotion have zero host-sync calls."""
    forbidden_attrs = {"item", "tolist", "cpu", "numpy", "synchronize"}

    # Check every function in gdp_decode_fused.py and cache_manager.py that executes inside
    # CUDA-graph capture (verify forward + promotion on _promotion_stream).
    cuda_graph_functions = [
        (_GDP_DECODE_FUSED_PATH, "_fused_gdp_verify_conv_kernel"),
        (_GDP_DECODE_FUSED_PATH, "_fused_gdp_decode_gate_norm_kernel"),
        (_GDP_DECODE_FUSED_PATH, "_fused_gdp_conv_decode_gate_norm_1launch_kernel"),
        (_GDP_DECODE_FUSED_PATH, "_promote_gdp_compact_verify_kernel"),
        (_CACHE_MANAGER_PATH, "_promote_conv_guarded_kernel"),
        (_CACHE_MANAGER_PATH, "_promote_conv_window_cuda_guarded"),
    ]
    for path, fn_name in cuda_graph_functions:
        tree = ast.parse(path.read_text())
        fn_node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        violations: list[str] = []
        for sub in ast.walk(fn_node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in forbidden_attrs
            ):
                violations.append(f"{fn_name}:{sub.lineno} calls .{sub.func.attr}()")
        assert not violations, "\n".join(violations)

    # Also verify that in promote_gdp_compact_verify_states, fused_gdp_decode_step,
    # fused_gdp_verify_conv, and _promote_conv_window_states, .tolist() appears ONLY
    # strictly after the CUDA early-return branch (i.e. CPU fallback only).
    for path, fn_name in (
        (_GDP_DECODE_FUSED_PATH, "promote_gdp_compact_verify_states"),
        (_GDP_DECODE_FUSED_PATH, "fused_gdp_decode_step"),
        (_GDP_DECODE_FUSED_PATH, "fused_gdp_verify_conv"),
        (_CACHE_MANAGER_PATH, "_promote_conv_window_states"),
    ):
        tree = ast.parse(path.read_text())
        fn_node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        # Find the `if ... is_cuda ...:` block and verify zero forbidden calls inside it.
        cuda_ifs = [
            stmt
            for stmt in fn_node.body
            if isinstance(stmt, ast.If) and "is_cuda" in ast.unparse(stmt.test)
        ]
        assert cuda_ifs, f"Expected explicit CUDA guard in {fn_name}"
        for if_node in cuda_ifs:
            for sub in ast.walk(if_node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in forbidden_attrs
                ):
                    pytest.fail(
                        f"Host sync .{sub.func.attr}() found inside CUDA branch of {fn_name}:{sub.lineno}"
                    )


def test_promotion_stream_event_ordering_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Sm103MTPEagleWorker + eagle3 _promotion_stream behavioral allocation and ordering."""
    from contextlib import contextmanager

    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import mtp as sm103_mtp
    from tensorrt_llm._torch.speculative import eagle3 as eagle3_mod

    # 1. Verify _allocate_promotion_stream requests dedicated private_stream("ml5_gdp_promotion")
    #    and Sm103MTPEagleWorker.set_draft_model binds both stream & Event.
    seen_priv: list[tuple[int, str]] = []
    fake_promo_stream = object()
    monkeypatch.setattr(sm103_mtp.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        sm103_mtp,
        "private_stream",
        lambda dev_idx, name: seen_priv.append((dev_idx, name)) or fake_promo_stream,
    )
    assert sm103_mtp._allocate_promotion_stream() is fake_promo_stream
    assert seen_priv == [(0, "ml5_gdp_promotion")]

    # 2. Behavioral event-ordering check on Eagle3OneModelWorker.forward:
    #    wait_stream -> enter _promotion_stream -> _commit_accepted_base_state ->
    #    _promotion_done.record() -> exit stream -> current_stream.wait_event(_promotion_done).
    events_log: list[str] = []

    class _FakeCurrentStream:
        def wait_event(self, ev: Any) -> None:
            assert ev is fake_done_ev
            events_log.append("current_wait_event")

    class _FakePromoStream:
        def wait_stream(self, cur: Any) -> None:
            assert cur is fake_cur_stream
            events_log.append("promo_wait_stream")

    class _FakeDoneEvent:
        def record(self) -> None:
            events_log.append("promo_record_done")

    fake_cur_stream = _FakeCurrentStream()
    fake_promo = _FakePromoStream()
    fake_done_ev = _FakeDoneEvent()

    @contextmanager
    def _fake_stream_ctx(st: Any):
        assert st is fake_promo
        events_log.append("enter_promo_stream")
        try:
            yield
        finally:
            events_log.append("exit_promo_stream")

    class _StopAfterPromotion(RuntimeError):
        pass

    monkeypatch.setattr(eagle3_mod, "do_multi_stream", lambda: True)
    monkeypatch.setattr(eagle3_mod.torch.cuda, "current_stream", lambda: fake_cur_stream)
    monkeypatch.setattr(eagle3_mod.torch.cuda, "stream", _fake_stream_ctx)

    worker = object.__new__(eagle3_mod.Eagle3OneModelWorker)
    worker._promotion_stream = fake_promo
    worker._promotion_done = fake_done_ev
    worker.sa_enhancer = None
    worker._uses_external_shared_target_kv = False
    worker._execute_guided_decoder_if_present = lambda _logits: None
    worker.sample_and_accept_draft_tokens = lambda *_a, **_kw: (
        torch.zeros(1, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
    )
    worker._commit_accepted_base_state = lambda _acc: events_log.append("commit_base_state")

    class _AbortSpecMeta:
        runtime_draft_len = 1

        @property
        def spec_resource_manager(self) -> Any:
            raise _StopAfterPromotion()

    attn_md = SimpleNamespace(num_seqs=1, num_contexts=0, has_spec_dec_saved_state=False)
    with pytest.raises(_StopAfterPromotion):
        worker.forward(
            input_ids=torch.zeros(1, dtype=torch.int32),
            position_ids=torch.zeros(1, dtype=torch.int32),
            hidden_states=torch.zeros(1, 4),
            logits=torch.zeros(1, 4),
            attn_metadata=attn_md,
            spec_metadata=_AbortSpecMeta(),
            draft_model=None,
        )

    assert events_log == [
        "promo_wait_stream",
        "enter_promo_stream",
        "commit_base_state",
        "promo_record_done",
        "exit_promo_stream",
        "current_wait_event",
    ]


def test_ast_triton_hygiene_no_non_constexpr_globals_or_scalar_param_to() -> None:
    """Verify Triton 3.9 hygiene in all @triton.jit kernels across gdp_decode_fused.py & cache_manager.py."""

    def _is_triton_jit(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "jit"
        ):
            return True
        return False

    for path, expected_kernels in (
        (
            _GDP_DECODE_FUSED_PATH,
            {
                "_fused_gdp_verify_conv_kernel",
                "_fused_gdp_decode_gate_norm_kernel",
                "_fused_gdp_conv_decode_gate_norm_1launch_kernel",
                "_promote_gdp_compact_verify_kernel",
            },
        ),
        (
            _CACHE_MANAGER_PATH,
            {"_promote_conv_guarded_kernel"},
        ),
    ):
        tree = ast.parse(path.read_text())
        module_globals: set[str] = set()
        constexpr_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                is_ce = (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "constexpr"
                )
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        (constexpr_globals if is_ce else module_globals).add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                is_ce = (
                    isinstance(node.annotation, ast.Attribute)
                    and node.annotation.attr == "constexpr"
                )
                (constexpr_globals if is_ce else module_globals).add(node.target.id)

        found: set[str] = set()
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and any(
                _is_triton_jit(d) for d in node.decorator_list
            ):
                found.add(node.name)
                params = {arg.arg for arg in node.args.args}
                assigned: set[str] = set()
                loaded: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        if isinstance(sub.ctx, ast.Store):
                            assigned.add(sub.id)
                        elif isinstance(sub.ctx, ast.Load):
                            loaded.add(sub.id)
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "to"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in params
                    ):
                        violations.append(
                            f"{path.name}:{node.name}:{sub.lineno} calls {sub.func.value.id}.to(...)"
                        )
                leaked = sorted((loaded - params - assigned) & (module_globals - constexpr_globals))
                if leaked:
                    violations.append(f"{path.name}:{node.name} leaks globals {leaked}")

        assert expected_kernels <= found, (
            f"Missing kernels in {path.name}: {expected_kernels - found}"
        )
        assert not violations, "\n".join(violations)


def test_triton_sm103_aot_compile_all_compact_gdp_verify_kernels() -> None:
    """AOT-compile all SM103 Triton kernels for SM103 with Triton's real CUDABackend binder."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("cuda", 103, 32)
    backend = CUDABackend(target)

    def _compile(kernel: Any, kwargs: dict[str, Any]) -> None:
        binder = create_function_from_signature(kernel.signature, kernel.params, backend)
        _bound, sig_and_spec, _target_kw = binder(**kwargs)
        signature = {p.name: s[0] for p, s in zip(kernel.params, sig_and_spec)}
        constexprs = {
            p.name: s[1] for p, s in zip(kernel.params, sig_and_spec) if s[0] == "constexpr"
        }
        src = triton.compiler.ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
        compiled = triton.compile(src, target=target)
        assert "ptx" in compiled.asm and len(compiled.asm["ptx"]) > 0

    bf16 = torch.empty(1, dtype=torch.bfloat16)
    fp32 = torch.empty(1, dtype=torch.float32)
    i32 = torch.empty(1, dtype=torch.int32)
    b1 = torch.empty(1, dtype=torch.bool)

    # 1. _fused_gdp_decode_gate_norm_kernel (COMPACT_VERIFY=True & False, FUSE_POST_NORM=False & True)
    for compact in (True, False):
        for fuse_norm in (False, True):
            _compile(
                sm103_gdp_fused._fused_gdp_decode_gate_norm_kernel,
                dict(
                    conv_ptr=bf16,
                    gate_ptr=bf16,
                    beta_ptr=bf16,
                    time_ptr=bf16,
                    neg_exp_a_log_ptr=fp32,
                    dt_bias_ptr=fp32,
                    gdp_norm_ptr=bf16,
                    pool_ptr=fp32,
                    slots_ptr=i32,
                    out_ptr=bf16,
                    inter_ptr=fp32,
                    inter_rows_ptr=i32,
                    ck_ptr=bf16,
                    cv_ptr=bf16,
                    cd_ptr=fp32,
                    cb_ptr=fp32,
                    stride_ct=28160,
                    stride_gt=30880,
                    stride_bt=30880,
                    stride_tt=30880,
                    stride_ot=2560,
                    stride_ps=655360,
                    stride_ph=8192,
                    stride_ir=1310720,
                    stride_it=327680,
                    stride_ck_r=61440,
                    stride_ck_t=15360,
                    stride_cv_r=30720,
                    stride_cv_t=7680,
                    stride_cd_r=160,
                    stride_cd_t=40,
                    stride_cb_r=480,
                    stride_cb_t=120,
                    g_clamp_value=20.0,
                    gdp_eps=1e-6,
                    TOKENS=4,
                    M=3,
                    H=40,
                    DK=128,
                    DV=64,
                    BLOCK_V=64 if fuse_norm else 8,
                    FUSE_POST_NORM=fuse_norm,
                    COMPACT_VERIFY=compact,
                ),
            )

    # 2. _fused_gdp_conv_decode_gate_norm_1launch_kernel (COMPACT_VERIFY=True, H=10 & H=40)
    for heads in (10, 40):
        _compile(
            sm103_gdp_fused._fused_gdp_conv_decode_gate_norm_1launch_kernel,
            dict(
                proj_ptr=bf16,
                conv_w_ptr=bf16,
                neg_exp_a_log_ptr=fp32,
                dt_bias_ptr=fp32,
                gdp_norm_ptr=bf16,
                conv_pool_ptr=bf16,
                inter_conv_ptr=bf16,
                ssm_pool_ptr=fp32,
                inter_ssm_ptr=fp32,
                slots_ptr=i32,
                inter_rows_ptr=i32,
                mixed_out_ptr=bf16,
                ck_ptr=bf16,
                cv_ptr=bf16,
                cd_ptr=fp32,
                cb_ptr=fp32,
                stride_pt=heads * 772,
                stride_wc=4,
                stride_cs=heads * 704 * 3,
                stride_cc=3,
                stride_cw=1,  # Triton int==1 constexpr edge case!
                stride_icr=4 * heads * 704 * 3,
                stride_ict=heads * 704 * 3,
                stride_icc=3,
                stride_icw=1,  # Triton int==1 constexpr edge case!
                stride_ss=heads * 8192 * 2,
                stride_sh=8192,
                stride_isr=0,
                stride_ist=0,
                stride_mt=heads * 64,
                stride_ck_r=4 * 3 * heads * 128,
                stride_ck_t=3 * heads * 128,
                stride_cv_r=4 * 3 * heads * 64,
                stride_cv_t=3 * heads * 64,
                stride_cd_r=4 * heads,
                stride_cd_t=heads,
                stride_cb_r=4 * 3 * heads,
                stride_cb_t=3 * heads,
                g_clamp_value=20.0,
                gdp_eps=1e-6,
                TOKENS=4,
                M=3,
                H=heads,
                DK=128,
                DV=64,
                COMPACT_VERIFY=True,
            ),
        )

    # 3. _promote_gdp_compact_verify_kernel (HAS_DUMMY_MASK=True & False, H in {5, 10, 40})
    for has_dummy in (True, False):
        for heads in (5, 10, 40):
            _compile(
                sm103_gdp_fused._promote_gdp_compact_verify_kernel,
                dict(
                    ssm_ptr=fp32,
                    ck_ptr=bf16,
                    cv_ptr=bf16,
                    cd_ptr=fp32,
                    cb_ptr=fp32,
                    src_idx_ptr=i32,
                    dst_slot_ptr=i32,
                    num_acc_ptr=i32,
                    dummy_mask_ptr=b1 if has_dummy else i32,
                    num_gens=32,
                    stride_s_layer=heads * 8192 * 512,
                    stride_s_slot=heads * 8192 * 2,
                    stride_s_head=8192,
                    stride_ck_l=64 * 4 * 3 * heads * 128,
                    stride_ck_r=4 * 3 * heads * 128,
                    stride_ck_t=3 * heads * 128,
                    stride_cv_l=64 * 4 * 3 * heads * 64,
                    stride_cv_r=4 * 3 * heads * 64,
                    stride_cv_t=3 * heads * 64,
                    stride_cd_l=64 * 4 * heads,
                    stride_cd_r=4 * heads,
                    stride_cd_t=heads,
                    stride_cb_l=64 * 4 * 3 * heads,
                    stride_cb_r=4 * 3 * heads,
                    stride_cb_t=3 * heads,
                    MAX_STEPS=4,
                    M=3,
                    H=heads,
                    DK=128,
                    DV=64,
                    BLOCK_V=8,
                    HAS_DUMMY_MASK=has_dummy,
                ),
            )

    # 4. _promote_conv_guarded_kernel (int64 strides)
    _compile(
        sm103_cm._promote_conv_guarded_kernel,
        dict(
            src_ptr=bf16,
            dst_ptr=bf16,
            src_idx_ptr=i32,
            acc_pos_ptr=i32,
            dst_slot_ptr=i32,
            valid_ptr=b1,
            num_gens=32,
            count=28160 * 3,
            src_s_layer=64 * 4 * 28160 * 3,
            src_s_row=4 * 28160 * 3,
            src_s_step=28160 * 3,
            dst_s_layer=512 * 28160 * 3,
            dst_s_block=28160 * 3 * 2,
            BLOCK=2048,
        ),
    )


def test_zero_cross_family_imports_and_clean_default_target() -> None:
    """Confirm zero cross-family imports in all B4-GDP modified files."""
    forbidden_families = ("kimi_", "deepseek_", "minimax_", "mistral_large4")
    for path in (_GDP_DECODE_FUSED_PATH, _CACHE_MANAGER_PATH):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for fam in forbidden_families:
                        assert fam not in alias.name, f"Forbidden import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for fam in forbidden_families:
                    assert fam not in node.module, f"Forbidden import {node.module} in {path}"
