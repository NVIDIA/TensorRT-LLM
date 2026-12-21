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
"""Unit tests for GDNKernelDispatch and FlashInfer compatibility fallbacks."""

from __future__ import annotations

import types
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.modules.fla import (
    _device,
    flashinfer_cached_replay,
    flashinfer_chunk,
    fused_recurrent,
    fused_sigmoid_gating_recurrent,
    gdn_dispatch,
)
from tensorrt_llm._torch.modules.fla import _flashinfer_compat as fi_compat
from tensorrt_llm._torch.modules.fla.chunk import chunk_gated_delta_rule as triton_chunk_fn
from tensorrt_llm._utils import is_flashinfer_gdn_decode_supported_arch, is_sm_100f


def _reset_compat_caches() -> None:
    _device._for_index.cache_clear()
    _device._cute_dsl_arch.cache_clear()
    fi_compat.get_flashinfer_module.cache_clear()
    fi_compat._get_flashinfer_gdn_prefill_module.cache_clear()
    fi_compat.get_sm100_prefill_direct_launcher.cache_clear()
    fi_compat._bf16_state_decode_compat = None
    fi_compat._ring_replay_compat = None
    fi_compat._wide_vec_entries.clear()
    fi_compat._cu_streams.clear()


@pytest.fixture
def _clean_compat_caches():
    _reset_compat_caches()
    yield
    _reset_compat_caches()


def _mock_device(monkeypatch: pytest.MonkeyPatch, sm: int) -> None:
    worker = _device.RecurrentDevice(sm, sm)
    monkeypatch.setattr(_device, "current", lambda device=None: worker)


def _make_dispatch(**overrides) -> gdn_dispatch.GDNKernelDispatch:
    params = dict(
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads_per_tp=4,
        num_v_heads_per_tp=8,
        conv_dim_per_tp=2048,
        conv_kernel_size=4,
        activation="silu",
        fused_prefill=False,
    )
    params.update(overrides)
    return gdn_dispatch.GDNKernelDispatch(**params)


@pytest.mark.cpu_only
def test_gdn_dispatch_single_point_env_resolution_and_gate_convention(monkeypatch):
    """All 7 GDN env vars resolve once at init and expose explicit prefill_g_is_linear."""
    _mock_device(monkeypatch, 90)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_prefill_available", lambda *_args, **_kw: True)
    monkeypatch.setattr(
        gdn_dispatch,
        "get_bf16_state_decode_compat",
        lambda: fi_compat.FlashInferGdnDecodeCompat(
            available=True,
            gated_delta_rule=lambda **k: None,
            gated_delta_rule_mtp=lambda **k: None,
            wide_vec_available=True,
        ),
    )

    # Unset prefill env defaults to FlashInfer when arch and availability pass.
    monkeypatch.delenv("TLLM_USE_FLASHINFER_GDN_PREFILL", raising=False)
    d_default = _make_dispatch()
    assert d_default.prefill_chunk_fn is flashinfer_chunk.chunk_gated_delta_rule
    assert d_default.prefill_g_is_linear is True

    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0")
    monkeypatch.setenv("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1")
    monkeypatch.setenv("TRTLLM_GDN_FUSED_CONV", "1")
    monkeypatch.setenv("TLLM_GDN_PREFILL_INDEXED_STATE_IO", "1")

    d_fi = _make_dispatch()
    assert d_fi.use_flashinfer_prefill is True
    assert d_fi.prefill_chunk_fn is flashinfer_chunk.chunk_gated_delta_rule
    assert d_fi.prefill_g_is_linear is True
    assert d_fi.prefill_graphable is True
    assert d_fi.prefill_needs_state_workspace is True
    assert d_fi.prefill_indexed_state_io is True
    assert d_fi.flashinfer_decode_eligible is True
    assert d_fi.flashinfer_verify_eligible is True
    assert d_fi.token_major_conv is True
    assert d_fi.fused_conv_post_conv is True
    assert d_fi.force_deterministic is False

    # Mutating env vars after construction must not alter the resolved dispatch state.
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "1")
    monkeypatch.setenv("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "0")
    monkeypatch.setenv("TRTLLM_GDN_FUSED_CONV", "0")
    monkeypatch.setenv("TLLM_GDN_PREFILL_INDEXED_STATE_IO", "0")

    assert d_fi.use_flashinfer_prefill is True
    assert d_fi.prefill_g_is_linear is True
    assert d_fi.flashinfer_decode_eligible is True
    assert d_fi.flashinfer_verify_eligible is True
    assert d_fi.force_deterministic is False

    # A new dispatch instance reflects the updated env vars.
    d_triton = _make_dispatch()
    assert d_triton.use_flashinfer_prefill is False
    assert d_triton.prefill_chunk_fn is triton_chunk_fn
    assert d_triton.prefill_g_is_linear is False
    assert d_triton.prefill_graphable is False
    assert d_triton.prefill_needs_state_workspace is False
    assert d_triton.prefill_indexed_state_io is False
    assert d_triton.flashinfer_decode_eligible is False
    assert d_triton.flashinfer_verify_eligible is False
    assert d_triton.token_major_conv is False
    assert d_triton.fused_conv_post_conv is False
    assert d_triton.force_deterministic is True


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
def test_compat_missing_prefill_direct_launcher_falls_back_to_public(monkeypatch):
    """Missing chunk_gated_delta_rule_sm100 degrades cleanly to public flashinfer wrapper."""
    fake_blackwell_mod = types.SimpleNamespace()  # lacks chunk_gated_delta_rule_sm100
    public_calls = []

    def fake_public(**kwargs):
        public_calls.append(kwargs)
        return kwargs["output"], None

    fake_fi = types.SimpleNamespace(chunk_gated_delta_rule=fake_public)

    def fake_import(name: str, package: str | None = None):
        if name == "flashinfer.gdn_kernels.blackwell.gdn_prefill":
            return fake_blackwell_mod
        if name == "flashinfer":
            return fake_fi
        raise ImportError(name)

    monkeypatch.setattr(fi_compat, "importlib", SimpleNamespace(import_module=fake_import))
    _mock_device(monkeypatch, 100)

    assert fi_compat.get_sm100_prefill_direct_launcher() is None
    q = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
    k = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
    v = torch.zeros(1, 4, 4, 16, dtype=torch.bfloat16)
    g = torch.ones(1, 4, 4, dtype=torch.float32)
    beta = torch.ones(1, 4, 4, dtype=torch.float32)
    cu = torch.tensor([0, 4], dtype=torch.int64)
    pool = torch.zeros(4, 4, 16, 16, dtype=torch.bfloat16)
    indices = torch.tensor([1], dtype=torch.int32)
    out = torch.empty(1, 4, 4, 16, dtype=torch.bfloat16)

    # Indexed direct returns False when private launcher is absent.
    assert (
        flashinfer_chunk.chunk_gated_delta_rule_indexed_direct(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            g.squeeze(0),
            beta.squeeze(0),
            out.squeeze(0),
            cu,
            pool,
            indices,
            indexed_state_io=True,
        )
        is False
    )

    # Public chunk_gated_delta_rule falls back to flashinfer.chunk_gated_delta_rule.
    res_out, res_state = flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        output_final_state=False,
        cu_seqlens=cu,
        use_cp=False,
        g_is_linear=True,
        output=out,
        indexed_state_io=True,
    )
    assert res_state is None
    assert res_out.shape == out.shape
    assert len(public_calls) == 1
    assert public_calls[0]["use_cp"] is False
    assert public_calls[0]["state_indices"] is indices


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
def test_compat_missing_wide_vec_symbols_falls_back_to_public_decode(monkeypatch):
    """Missing private wide-vec symbols keep FlashInfer decode on gated_delta_rule."""
    calls = []

    def fake_public_t1(**kwargs):
        calls.append(("public_t1", kwargs))
        return kwargs["output"]

    def fake_mtp(**kwargs):
        calls.append(("mtp", kwargs))
        return kwargs["output"]

    # Module exposes gated_delta_rule and gated_delta_rule_mtp, but none of the private wide-vec symbols.
    fake_mod = types.SimpleNamespace(
        gated_delta_rule=fake_public_t1,
        gated_delta_rule_mtp=fake_mtp,
    )

    def fake_import(name: str, package: str | None = None):
        if name == "flashinfer.gdn_kernels.gdn_decode_bf16_state":
            return fake_mod
        raise ImportError(name)

    monkeypatch.setattr(fi_compat, "importlib", SimpleNamespace(import_module=fake_import))

    compat = fi_compat.get_bf16_state_decode_compat()
    assert compat.available is True
    assert compat.wide_vec_available is False
    assert compat.wide_vec_compiled_cache is None

    q = torch.zeros(2, 1, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros(2, 1, 2, 128, dtype=torch.bfloat16)
    v = torch.zeros(2, 1, 4, 128, dtype=torch.bfloat16)
    a = torch.zeros(2, 1, 4, dtype=torch.bfloat16)
    b = torch.zeros(2, 1, 4, dtype=torch.bfloat16)
    A_log = torch.zeros(4, dtype=torch.float32)
    dt_bias = torch.zeros(4, dtype=torch.float32)
    pool = torch.zeros(4, 4, 128, 128, dtype=torch.bfloat16)
    indices = torch.tensor([0, 1], dtype=torch.int32)
    out = torch.empty(2, 1, 4, 128, dtype=torch.bfloat16)

    res = fused_sigmoid_gating_recurrent.flashinfer_gdn_decode_t1(
        A_log, dt_bias, q, k, v, a, b, pool, indices, out, 128**-0.5
    )
    assert res is out
    assert len(calls) == 1 and calls[0][0] == "public_t1"


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize(
    "attrs",
    [
        {
            "gated_delta_rule_mtp_ucache_flush": lambda **k: None,
            "RING_SLOTS": 32,
        },  # missing _STRIDED_QKV
        {
            "gated_delta_rule_mtp_ucache_flush": lambda **k: None,
            "_STRIDED_QKV": False,
            "RING_SLOTS": 64,  # mismatched RING_SLOTS
        },
    ],
    ids=["missing_strided_flag", "mismatched_ring_slots"],
)
def test_compat_ring_replay_incompatibility_disables_ring_cleanly(monkeypatch, attrs):
    """Incompatible FlashInfer ring symbols mark ring replay unavailable for clean fallback."""
    fake_mod = types.SimpleNamespace(**attrs)
    monkeypatch.setattr(
        fi_compat,
        "importlib",
        SimpleNamespace(
            import_module=lambda name, package=None: (
                fake_mod if name.endswith("gdn_decode_bf16_wy_ucache_flush") else None
            )
        ),
    )
    _mock_device(monkeypatch, 100)
    assert fi_compat.get_ring_replay_compat().available is False
    assert flashinfer_cached_replay.is_flashinfer_cached_replay_available() is False


@pytest.mark.cpu_only
def test_gdn_dispatch_short_circuits_flashinfer_probes(monkeypatch):
    """Disabled, unsupported-arch, or non-128-head init skips FlashInfer module probes."""
    monkeypatch.setattr(
        fi_compat,
        "get_flashinfer_module",
        lambda: pytest.fail("prefill probe must short-circuit"),
    )
    monkeypatch.setattr(
        gdn_dispatch,
        "get_bf16_state_decode_compat",
        lambda: pytest.fail("decode probe must short-circuit"),
    )

    _mock_device(monkeypatch, 90)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    d_disabled = _make_dispatch()
    assert d_disabled.use_flashinfer_prefill is False
    assert d_disabled.flashinfer_decode_eligible is False

    _mock_device(monkeypatch, 80)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    d_arch = _make_dispatch()
    assert d_arch.use_flashinfer_prefill is False
    assert d_arch.flashinfer_decode_eligible is False

    for sm in (90, 120):
        _mock_device(monkeypatch, sm)
        d_head64 = _make_dispatch(head_k_dim=64, head_v_dim=64, conv_dim_per_tp=1024)
        assert d_head64.prefill_chunk_fn is triton_chunk_fn
        assert not d_head64.prefill_g_is_linear
        assert not d_head64.prefill_graphable
        assert not d_head64.prefill_needs_state_workspace
        assert not d_head64.flashinfer_decode_eligible


@pytest.mark.cpu_only
def test_gdn_dispatch_isolates_blackwell_kernel_imports(monkeypatch):
    """A failing optional Blackwell module does not disable sibling kernel loaders."""
    loaders = (
        gdn_dispatch._get_gdn_verify_tcgen05_mod,
        gdn_dispatch._get_resident_fp8_gemm_mod,
        gdn_dispatch._get_inproj_ba_splitk_mod,
    )
    for loader in loaders:
        loader.cache_clear()

    fake_tcgen05 = SimpleNamespace(
        gdn_verify_tcgen05_supported=lambda tokens, hv, hk, fp8_out=True: True,
        gdn_verify_tcgen05="tcgen05_fn",
    )
    fake_splitk = SimpleNamespace(name="splitk")

    def fake_import(name: str, package: str | None = None):
        if name.endswith(".resident_fp8_gemm"):
            raise ImportError("resident_fp8_gemm unavailable")
        if name.endswith(".gdn_verify_tcgen05"):
            return fake_tcgen05
        if name.endswith(".inproj_ba_splitk"):
            return fake_splitk
        raise ImportError(name)

    monkeypatch.setattr(gdn_dispatch, "importlib", SimpleNamespace(import_module=fake_import))
    try:
        assert gdn_dispatch.GDNKernelDispatch.get_resident_fp8_gemm_mod() is None
        assert gdn_dispatch.GDNKernelDispatch.verify_tcgen05_supported(4, 8, 4) is True
        assert gdn_dispatch.GDNKernelDispatch.get_verify_tcgen05_fn() == "tcgen05_fn"
        assert gdn_dispatch.GDNKernelDispatch.get_inproj_ba_splitk_mod() is fake_splitk
    finally:
        for loader in loaders:
            loader.cache_clear()


@pytest.mark.cpu_only
def test_gdn_dispatch_decode_direct_launch_guards_multitoken_batches(monkeypatch):
    """Multi-token or missing-cu_seqlens decode calls fall back to Triton instead of T=1 direct launch."""
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    _mock_device(monkeypatch, 100)
    monkeypatch.setattr(
        gdn_dispatch,
        "get_bf16_state_decode_compat",
        lambda: fi_compat.FlashInferGdnDecodeCompat(
            available=True,
            gated_delta_rule=lambda **k: None,
            gated_delta_rule_mtp=lambda **k: None,
        ),
    )
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")

    hk, hv, dk, dv = 2, 4, 128, 128
    conv_dim = 2 * hk * dk + hv * dv
    dispatch = _make_dispatch(
        head_k_dim=dk,
        head_v_dim=dv,
        num_k_heads_per_tp=hk,
        num_v_heads_per_tp=hv,
        conv_dim_per_tp=conv_dim,
    )
    assert dispatch.flashinfer_decode_direct_eligible is True

    monkeypatch.setattr(
        gdn_dispatch,
        "flashinfer_gdn_decode_t1",
        lambda *a, **k: pytest.fail("direct T=1 launcher must not run on multi-token batches"),
    )
    monkeypatch.setattr(
        gdn_dispatch,
        "_flashinfer_gdn_decode",
        lambda *a, **k: pytest.fail("FlashInfer T=1 wrapper must not run on multi-token batches"),
    )
    triton_calls = []
    monkeypatch.setattr(
        gdn_dispatch,
        "triton_fused_sigmoid_gating_delta_rule_update",
        lambda **kwargs: (triton_calls.append(kwargs), kwargs["output"])[1],
    )

    n_tokens = 4
    mixed_qkv = torch.zeros(n_tokens, conv_dim, dtype=torch.bfloat16)
    a = torch.zeros(n_tokens, hv, dtype=torch.bfloat16)
    b = torch.zeros(n_tokens, hv, dtype=torch.bfloat16)
    a_log = torch.zeros(hv)
    dt_bias = torch.zeros(hv)
    ssm_states = torch.zeros(4, hv, dv, dk, dtype=torch.bfloat16)
    state_indices = torch.tensor([0, 1], dtype=torch.int32)
    output = torch.empty(1, n_tokens, hv, dv, dtype=torch.bfloat16)
    assert a.data_ptr() % 32 == 0 and b.data_ptr() % 32 == 0 and state_indices.data_ptr() % 32 == 0

    offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
    for cu_seqlens_long in (offsets, None):
        out = dispatch.decode_recurrent(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            state_indices=state_indices,
            cu_seqlens_long=cu_seqlens_long,
            output=output,
            prefer_direct_launch=True,
        )
        assert out is output
    assert len(triton_calls) == 2
    assert triton_calls[0]["cu_seqlens"] is offsets
    assert triton_calls[1]["cu_seqlens"] is None


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize(
    "case",
    ["missing_public_api", "missing_sm100_plain_binding", "cuda12_sm100", "rectangular_kv"],
)
def test_prefill_fallback_on_missing_api_plain_kernel_cuda_or_shape(monkeypatch, case):
    """Incompatible FlashInfer prefill module, plain binding, CUDA version, or K!=V selects Triton."""
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    _mock_device(monkeypatch, 100)
    monkeypatch.setattr(
        fi_compat, "_cuda_major_version", lambda: 12 if case == "cuda12_sm100" else 13
    )

    if case == "missing_public_api":
        fake_fi = types.SimpleNamespace()
        fake_prefill = types.SimpleNamespace(chunk_gated_delta_rule_sm100=lambda *a, **k: None)
    elif case == "missing_sm100_plain_binding":
        fake_fi = types.SimpleNamespace(chunk_gated_delta_rule=lambda *a, **k: None)
        fake_prefill = types.SimpleNamespace(chunk_gated_delta_rule_sm100=None)
    else:
        fake_fi = types.SimpleNamespace(chunk_gated_delta_rule=lambda *a, **k: None)
        fake_prefill = types.SimpleNamespace(chunk_gated_delta_rule_sm100=lambda *a, **k: None)

    def fake_import(name: str, package: str | None = None):
        if name == "flashinfer":
            return fake_fi
        if name == "flashinfer.gdn_prefill":
            return fake_prefill
        raise ImportError(name)

    monkeypatch.setattr(fi_compat, "importlib", SimpleNamespace(import_module=fake_import))
    dims = (
        dict(head_k_dim=128, head_v_dim=64, conv_dim_per_tp=1536)
        if case == "rectangular_kv"
        else {}
    )
    dispatch = _make_dispatch(**dims)
    assert dispatch.use_flashinfer_prefill is False
    assert dispatch.prefill_chunk_fn is triton_chunk_fn
    assert dispatch.prefill_g_is_linear is False
    assert dispatch.prefill_needs_state_workspace is False
    assert dispatch.prefill_graphable is False


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize("exc_cls", [ImportError, RuntimeError])
def test_decode_fallback_when_compat_import_raises(monkeypatch, exc_cls):
    """ImportError or RuntimeError loading FlashInfer BF16 decode degrades cleanly to Triton."""
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0")
    _mock_device(monkeypatch, 100)

    def fake_import(name: str, package: str | None = None):
        if name == "flashinfer.gdn_kernels.gdn_decode_bf16_state":
            raise exc_cls("incompatible flashinfer decode build")
        raise ImportError(name)

    monkeypatch.setattr(fi_compat, "importlib", SimpleNamespace(import_module=fake_import))
    dispatch = _make_dispatch()
    assert dispatch.flashinfer_decode_eligible is False
    assert dispatch.flashinfer_verify_eligible is False


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
def test_indexed_state_io_override_beats_module_default(monkeypatch):
    """Explicit indexed_state_io overrides _INDEXED_STATE_IO in both directions."""
    direct_calls: list[dict[str, object]] = []
    public_calls: list[dict[str, object]] = []
    gather_calls: list[int] = []
    scatter_calls: list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []

    def fake_direct(*args, **kwargs):
        for actual, expected in zip(args[3:5], (g, beta)):
            assert actual.data_ptr() % 16 == 0
            assert torch.equal(actual, expected.squeeze(0))
        direct_calls.append(kwargs)

    def fake_public(**kwargs):
        public_calls.append(kwargs)
        sentinel = torch.full_like(kwargs["output_state"], 7.5)
        return kwargs["output"], sentinel

    def fake_scatter(src, dst, idx):
        scatter_calls.append((src, dst, idx))
        if idx is None:
            dst.copy_(src.to(dst.dtype))
        else:
            dst[idx] = src.to(dst.dtype)

    _mock_device(monkeypatch, 100)
    monkeypatch.setattr(flashinfer_chunk, "get_sm100_prefill_direct_launcher", lambda: fake_direct)
    monkeypatch.setattr(
        flashinfer_chunk,
        "get_flashinfer_module",
        lambda: types.SimpleNamespace(chunk_gated_delta_rule=fake_public),
    )
    monkeypatch.setattr(
        flashinfer_chunk,
        "gather_cast_vk_to_fp32_vk",
        lambda pool, indices, **kw: (
            gather_calls.append(len(indices)),
            torch.zeros(len(indices), *pool.shape[1:], dtype=kw.get("out_dtype", torch.float32)),
        )[1],
    )
    monkeypatch.setattr(flashinfer_chunk, "cast_scatter_fp32_vk_to_vk", fake_scatter)

    q = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
    k = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
    v = torch.zeros(1, 4, 4, 16, dtype=torch.bfloat16)
    g = torch.linspace(0, 1, 17, dtype=torch.float32)[1:].view(1, 4, 4)
    beta = torch.linspace(1, 0, 17, dtype=torch.float32)[1:].view(1, 4, 4)
    cu = torch.tensor([0, 4], dtype=torch.int64)
    pool = torch.zeros(4, 4, 16, 16, dtype=torch.bfloat16)
    indices = torch.tensor([1], dtype=torch.int32)
    out = torch.empty(1, 4, 4, 16, dtype=torch.bfloat16)

    # Module default True overridden to False -> direct returns False, generic gathers/scatters.
    monkeypatch.setattr(flashinfer_chunk, "_INDEXED_STATE_IO", True)
    assert (
        flashinfer_chunk.chunk_gated_delta_rule_indexed_direct(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            g.squeeze(0),
            beta.squeeze(0),
            out.squeeze(0),
            cu,
            pool,
            indices,
            indexed_state_io=False,
        )
        is False
    )
    flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        output_final_state=False,
        cu_seqlens=cu,
        use_cp=False,
        g_is_linear=True,
        output=out,
        indexed_state_io=False,
    )
    assert len(direct_calls) == 0
    assert len(gather_calls) == 1
    assert len(public_calls) == 1 and "state_indices" not in public_calls[0]
    assert len(scatter_calls) == 1
    assert scatter_calls[0][1] is pool
    assert torch.equal(scatter_calls[0][2], indices)
    assert torch.all(pool[1] == 7.5)
    assert torch.all(pool[[0, 2, 3]] == 0.0)

    # Module default False overridden to True -> both direct and generic use indexed launch.
    monkeypatch.setattr(flashinfer_chunk, "_INDEXED_STATE_IO", False)
    assert (
        flashinfer_chunk.chunk_gated_delta_rule_indexed_direct(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            g.squeeze(0).clone(),
            beta.squeeze(0).clone(),
            out.squeeze(0),
            cu,
            pool,
            indices,
            indexed_state_io=True,
        )
        is True
    )
    flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        output_final_state=False,
        cu_seqlens=cu,
        use_cp=False,
        g_is_linear=True,
        output=out,
        indexed_state_io=True,
    )
    assert len(direct_calls) == 2
    assert len(gather_calls) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("options", [{"scratch": False}, {"beta_dtype": torch.bfloat16}])
def test_fused_prefill_rejects_incompatible_output_options(options):
    dispatch = _make_dispatch(fused_prefill=True)
    with pytest.raises(ValueError, match="scratch=True and FP32 beta"):
        dispatch.conv_prefill(
            mixed_qkv=torch.empty(1, 2048, dtype=torch.bfloat16),
            conv_weight=torch.empty(2048, 4, dtype=torch.bfloat16),
            conv_bias=None,
            conv_states=torch.zeros(1, 2048, 3, dtype=torch.bfloat16),
            has_initial_state=torch.tensor([False]),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            a=torch.empty(1, 8, dtype=torch.bfloat16),
            b=torch.empty(1, 8, dtype=torch.bfloat16),
            A_log=torch.empty(8),
            dt_bias=torch.empty(8),
            g_linear=True,
            use_fused_prefill_conv=True,
            **options,
        )


@pytest.mark.cpu_only
def test_resident_fp8_unavailable_falls_through_to_next_verify_path(monkeypatch):
    """When resident_fp8_gemm is unavailable, mixer verify falls through to the next path."""
    from tensorrt_llm._torch.modules.linear import FP8QDQLinearMethod
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import FusedVerifyPlan, Qwen3NextGatedDeltaNet

    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.resident_min_rows = 1
    layer.in_proj_qkvz = SimpleNamespace(
        quant_method=FP8QDQLinearMethod(),
        bias=None,
        weight=torch.empty(4, 4, dtype=torch.float8_e4m3fn),
    )
    layer.out_proj = lambda x, all_reduce_params=None: x + 1.0

    plan = FusedVerifyPlan(
        kv_cache_manager=object(),
        num_decodes=1,
        draft_token_num=2,
        replay_metadata=object(),
        layer_cache=object(),
        state_indices=torch.zeros(1, dtype=torch.int32),
        replay_indices=torch.zeros(1, dtype=torch.int32),
        conv_weight=torch.zeros(4, 4),
    )
    expected_fused = torch.full((2, 4), 3.0)
    monkeypatch.setattr(gdn_dispatch.GDNKernelDispatch, "get_resident_fp8_gemm_mod", lambda: None)
    monkeypatch.setattr(layer, "_fused_verify_plan", lambda *a, **k: plan)
    monkeypatch.setattr(layer, "_fused_verify_inproj", lambda *a, **k: expected_fused)

    hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
    h_fp8 = torch.zeros(2, 4, dtype=torch.float8_e4m3fn)
    out = layer.forward(hidden, attn_metadata=object(), mamba_metadata=object(), h_fp8=h_fp8)
    assert torch.equal(out, expected_fused + 1.0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("input_dtype", "output_dtype"),
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
    ids=["fp16_in_bf16_out", "bf16_in_fp16_out"],
)
def test_fp16_activation_with_bf16_state_falls_back_to_triton(
    monkeypatch, input_dtype, output_dtype
):
    """FP16 activations or outputs with a BF16 state pool route to Triton instead of FlashInfer."""
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    _mock_device(monkeypatch, 100)
    monkeypatch.setattr(
        gdn_dispatch,
        "get_bf16_state_decode_compat",
        lambda: fi_compat.FlashInferGdnDecodeCompat(
            available=True,
            gated_delta_rule=lambda **k: None,
            gated_delta_rule_mtp=lambda **k: None,
        ),
    )
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0")

    hk, hv, dk, dv = 2, 4, 128, 128
    conv_dim = 2 * hk * dk + hv * dv
    dispatch = _make_dispatch(
        head_k_dim=dk,
        head_v_dim=dv,
        num_k_heads_per_tp=hk,
        num_v_heads_per_tp=hv,
        conv_dim_per_tp=conv_dim,
    )
    monkeypatch.setattr(
        gdn_dispatch,
        "flashinfer_gdn_decode_t1",
        lambda *a, **k: pytest.fail("FlashInfer BF16 direct decode must not run on FP16"),
    )
    monkeypatch.setattr(
        gdn_dispatch,
        "_flashinfer_gdn_decode",
        lambda *a, **k: pytest.fail("FlashInfer BF16 decode must not run on FP16"),
    )
    triton_calls: list[tuple[torch.dtype, torch.dtype]] = []
    monkeypatch.setattr(
        gdn_dispatch,
        "triton_fused_sigmoid_gating_delta_rule_update",
        lambda **kw: (triton_calls.append((kw["q"].dtype, kw["output"].dtype)), kw["output"])[1],
    )

    ssm_states = torch.zeros(4, hv, dv, dk, dtype=torch.bfloat16)
    output_buf = torch.empty(1, 2, hv, dv, dtype=output_dtype)
    dispatch.decode_recurrent(
        mixed_qkv=torch.zeros(2, conv_dim, dtype=input_dtype),
        a=torch.zeros(2, hv, dtype=input_dtype),
        b=torch.zeros(2, hv, dtype=input_dtype),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv),
        ssm_states=ssm_states,
        state_indices=torch.tensor([0, 1], dtype=torch.int32),
        cu_seqlens_long=torch.tensor([0, 1, 2], dtype=torch.int64),
        output=output_buf,
        prefer_direct_launch=True,
    )
    assert triton_calls == [(input_dtype, output_dtype)]
    assert (
        dispatch._can_use_flashinfer_verify(
            ssm_states, 2, input_dtype=input_dtype, output_dtype=output_dtype
        )
        is False
    )
    assert dispatch._can_use_flashinfer_verify(ssm_states, 2, input_dtype=torch.bfloat16) is True


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
def test_ring_replay_probe_is_readonly_until_strided_launch(monkeypatch):
    """Probing ring replay availability does not mutate _STRIDED_QKV before a strided launch."""
    calls: list[bool] = []
    fake_mod = types.SimpleNamespace(
        _STRIDED_QKV=False,
        RING_SLOTS=fi_compat.FLASHINFER_REPLAY_RING_SIZE,
        gated_delta_rule_mtp_ucache_flush=lambda **kw: calls.append(fake_mod._STRIDED_QKV),
    )
    monkeypatch.setattr(
        fi_compat,
        "importlib",
        SimpleNamespace(
            import_module=lambda name, package=None: (
                fake_mod if name.endswith("gdn_decode_bf16_wy_ucache_flush") else None
            )
        ),
    )
    _mock_device(monkeypatch, 100)

    assert flashinfer_cached_replay.is_flashinfer_cached_replay_available() is True
    assert fake_mod._STRIDED_QKV is False

    # Shared-stride Q/K/V views activate _STRIDED_QKV on actual launch.
    n, t, hk, hv, d = 2, 2, 2, 4, 8
    conv_dim = (2 * hk + hv) * d
    buf = torch.zeros(n, t, conv_dim, dtype=torch.bfloat16)
    q = buf[..., : hk * d].view(n, t, hk, d)
    k = buf[..., hk * d : 2 * hk * d].view(n, t, hk, d)
    v = buf[..., 2 * hk * d :].view(n, t, hv, d)
    flashinfer_cached_replay.flashinfer_cached_replay_update(
        q=q,
        k=k,
        v=v,
        a=torch.zeros(n, t, hv, dtype=torch.bfloat16),
        b=torch.zeros(n, t, hv, dtype=torch.bfloat16),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv),
        ssm_states=torch.zeros(4, hv, d, d, dtype=torch.bfloat16),
        state_indices=torch.tensor([0, 1], dtype=torch.int32),
        k_ring=torch.zeros(4, hk, 32, d),
        u_ring=torch.zeros(4, hv, 32, d),
        g_ring=torch.zeros(4, hv, 32),
        hist_len=torch.zeros(n, dtype=torch.int32),
        cache_base=torch.zeros(n, dtype=torch.int32),
        history_size=16,
    )
    assert fake_mod._STRIDED_QKV is True
    assert calls == [True]


@pytest.mark.cpu_only
def test_prefill_graph_key_skips_batches_exceeding_state_workspace(monkeypatch):
    """Multi-context batches exceeding workspace capacity stay eager instead of sharing one key."""
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = 0
    layer.prefill_graphable = True
    layer._dispatch = SimpleNamespace(prefill_graphable=True, prefill_needs_state_workspace=True)
    monkeypatch.setattr(
        gdn_dispatch.GDNKernelDispatch,
        "prefill_state_workspace_capacity",
        staticmethod(lambda _tail: 1),
    )

    t = torch.zeros(2, dtype=torch.int32)
    layer_cache = SimpleNamespace(conv=torch.zeros(4, 8, 3), temporal=torch.zeros(4, 4, 8, 8))
    mamba_md = SimpleNamespace(
        query_start_loc=t,
        query_start_loc_long=t.long(),
        state_indices=t,
        has_initial_states=torch.zeros(2, dtype=torch.bool),
        inforward_split=None,
    )

    def _attn(num_ctx: int) -> SimpleNamespace:
        return SimpleNamespace(
            num_contexts=num_ctx,
            seq_lens=torch.ones(num_ctx, dtype=torch.int32),
            mamba_metadata=mamba_md,
            kv_cache_manager=SimpleNamespace(mamba_layer_cache=lambda _idx: layer_cache),
        )

    assert layer.prefill_graph_key(_attn(1)) is not None
    assert layer.prefill_graph_key(_attn(2)) is None


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize("fi07_target", [False, True], ids=["fi06_key18", "fi07_key20"])
def test_wide_vec_entry_cache_keys_by_pool_device(monkeypatch, fi07_target):
    """Wide-vec cache keeps separate dummy intermediate tensors per CUDA device."""
    H, HV, K, V, tile_v = 2, 4, 128, 128, 64
    scale = K**-0.5
    a_log = torch.zeros(HV, dtype=torch.float32)
    dt_bias = torch.zeros(HV, dtype=torch.float32)
    indices = torch.zeros(2, dtype=torch.int32)

    if fi07_target:
        cache_key = (
            "v3_mtp_bf16_tiled_dynB",
            1,
            1,
            H,
            HV,
            K,
            V,
            -1,
            (-1,),
            tile_v,
            False,
            False,
            True,
            scale,
            1.0,
            20.0,
            True,
            True,
            ("fp32", "fp32", "i32"),
            ("sm_100",),
        )
        compat = fi_compat.FlashInferGdnDecodeCompat(
            available=True,
            wide_vec_available=True,
            wide_vec_compiled_cache={cache_key: {"compiled": "compiled_kernel"}},
            dtype_key=lambda *_args: ("fp32", "fp32", "i32"),
            device_target_fn=lambda _dev: SimpleNamespace(
                use_packed_fma=True, compile_key=("sm_100",)
            ),
        )
    else:
        cache_key = (
            "v3_mtp_bf16_tiled_dynB",
            1,
            H,
            HV,
            K,
            V,
            -1,
            (-1,),
            tile_v,
            False,
            False,
            True,
            scale,
            1.0,
            20.0,
            True,
            True,
            ("fp32", "fp32", "i32"),
        )
        compat = fi_compat.FlashInferGdnDecodeCompat(
            available=True,
            wide_vec_available=True,
            wide_vec_compiled_cache={cache_key: {"compiled": "compiled_kernel"}},
            dtype_key=lambda *_args: ("fp32", "fp32", "i32"),
            use_packed_fma=True,
        )
    monkeypatch.setattr(fi_compat, "get_bf16_state_decode_compat", lambda: compat)

    class _FakePool:
        shape = (4, HV, V, K)
        dtype = torch.bfloat16

        def __init__(self, dev: torch.device) -> None:
            self.device = dev

        def stride(self) -> tuple[int, int, int, int]:
            return (HV * V * K, V * K, K, 1)

        def is_contiguous(self) -> bool:
            return True

        def __getitem__(self, _idx):
            dev = self.device
            return SimpleNamespace(clone=lambda: SimpleNamespace(device=dev))

    entry_dev0 = fi_compat.get_wide_vec_compiled_entry(
        H, HV, _FakePool(torch.device("cuda", 0)), a_log, dt_bias, indices, scale, tile_v
    )
    entry_dev1 = fi_compat.get_wide_vec_compiled_entry(
        H, HV, _FakePool(torch.device("cuda", 1)), a_log, dt_bias, indices, scale, tile_v
    )
    assert entry_dev0 is not None and entry_dev1 is not None
    assert entry_dev0[1].device == torch.device("cuda", 0)
    assert entry_dev1[1].device == torch.device("cuda", 1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="Requires SM100-family CUDA GPU with FlashInfer direct prefill launcher",
)
def test_gpu_prefill_fallback_parity_when_private_launcher_missing(monkeypatch):
    """Mocking missing chunk_gated_delta_rule_sm100 matches direct launch numerically on GPU."""
    real_direct = fi_compat.get_sm100_prefill_direct_launcher()
    real_fi = fi_compat.get_flashinfer_module()
    if real_direct is None or not fi_compat.is_flashinfer_prefill_available() or real_fi is None:
        pytest.skip("FlashInfer SM100 direct prefill launcher is not installed")

    routes: list[str] = []

    def _spy_direct(*args, **kwargs):
        routes.append("private_direct")
        return real_direct(*args, **kwargs)

    real_public = real_fi.chunk_gated_delta_rule

    def _spy_public(*args, **kwargs):
        routes.append("public_wrapper")
        assert kwargs["g"].data_ptr() % 16 == 0
        assert kwargs["beta"].data_ptr() % 16 == 0
        return real_public(*args, **kwargs)

    monkeypatch.setattr(flashinfer_chunk, "get_sm100_prefill_direct_launcher", lambda: _spy_direct)
    monkeypatch.setattr(real_fi, "chunk_gated_delta_rule", _spy_public)

    torch.manual_seed(0)
    dev = "cuda"
    T, H, HV, K, V = 64, 4, 8, 128, 128
    q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, T, HV, V, device=dev, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, T, HV, device=dev, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn(1, T, HV, device=dev, dtype=torch.float32))
    cu = torch.tensor([0, T], device=dev, dtype=torch.int64)
    pool_ref = torch.randn(4, HV, V, K, device=dev, dtype=torch.bfloat16) * 0.05
    pool_fb = pool_ref.clone()
    indices = torch.tensor([2], device=dev, dtype=torch.int32)

    out_ref, _ = flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool_ref,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_cp=False,
        indexed_state_io=True,
    )

    monkeypatch.setattr(flashinfer_chunk, "get_sm100_prefill_direct_launcher", lambda: None)
    # Offset both inputs by one float to exercise alignment in the public fallback.
    gates = torch.empty(2 * T * HV + 1, device=dev, dtype=torch.float32)[1:].view(2, 1, T, HV)
    gates[0].copy_(g.exp())
    gates[1].copy_(beta)
    out_fb, _ = flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=gates[0],
        beta=gates[1],
        g_is_linear=True,
        initial_state=pool_fb,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_cp=False,
        indexed_state_io=True,
    )
    assert routes == ["private_direct", "public_wrapper"]
    torch.testing.assert_close(out_fb, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pool_fb, pool_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_flashinfer_gdn_decode_supported_arch(),
    reason="Requires CUDA GPU supporting FlashInfer GDN decode",
)
def test_gpu_decode_fallback_parity_when_wide_vec_private_symbols_missing(monkeypatch):
    """Mocking missing wide-vec private symbols matches full FlashInfer decode numerically on GPU."""
    real_compat = fi_compat.get_bf16_state_decode_compat()
    if not (real_compat.available and real_compat.wide_vec_available):
        pytest.skip("FlashInfer BF16-state GDN decode wide-vec symbols are not installed")

    routes: list[str] = []
    assert real_compat.gated_delta_rule_t1_wide_vec is not None
    assert real_compat.gated_delta_rule is not None
    real_wide_vec = real_compat.gated_delta_rule_t1_wide_vec
    real_public_decode = real_compat.gated_delta_rule
    real_launch_compiled = fused_sigmoid_gating_recurrent.launch_wide_vec_compiled

    def _spy_wide_vec(*args, **kwargs):
        routes.append("wide_vec")
        return real_wide_vec(*args, **kwargs)

    def _spy_launch_compiled(*args, **kwargs):
        routes.append("wide_vec")
        return real_launch_compiled(*args, **kwargs)

    def _spy_public_decode(*args, **kwargs):
        routes.append("public_decode")
        return real_public_decode(*args, **kwargs)

    spied_full = fi_compat.FlashInferGdnDecodeCompat(
        available=real_compat.available,
        gated_delta_rule=_spy_public_decode,
        gated_delta_rule_mtp=real_compat.gated_delta_rule_mtp,
        wide_vec_available=True,
        select_wide_vec_tile_v=real_compat.select_wide_vec_tile_v,
        gated_delta_rule_t1_wide_vec=_spy_wide_vec,
        wide_vec_compiled_cache=real_compat.wide_vec_compiled_cache,
        dtype_key=real_compat.dtype_key,
        use_packed_fma=real_compat.use_packed_fma,
        device_target_fn=real_compat.device_target_fn,
        cuda_driver=real_compat.cuda_driver,
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent, "get_bf16_state_decode_compat", lambda: spied_full
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent, "launch_wide_vec_compiled", _spy_launch_compiled
    )

    torch.manual_seed(1)
    dev = "cuda"
    N, H, HV, K, V = 16, 4, 32, 128, 128
    q = torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(N, 1, HV, V, device=dev, dtype=torch.bfloat16) * 0.1
    a = torch.randn(N, 1, HV, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(N, 1, HV, device=dev, dtype=torch.bfloat16) * 0.1
    a_log = torch.empty(HV, device=dev).uniform_(0.5, 2.0).log()
    dt_bias = torch.randn(HV, device=dev) * 0.1
    pool_ref = torch.randn(N + 2, HV, V, K, device=dev, dtype=torch.bfloat16) * 0.05
    pool_fb = pool_ref.clone()
    indices = torch.arange(N, device=dev, dtype=torch.int32)
    out_ref = torch.empty(N, 1, HV, V, device=dev, dtype=torch.bfloat16)
    out_fb = torch.empty_like(out_ref)

    fused_sigmoid_gating_recurrent.flashinfer_gdn_decode_t1(
        a_log, dt_bias, q, k, v, a, b, pool_ref, indices, out_ref, K**-0.5
    )

    degraded = fi_compat.FlashInferGdnDecodeCompat(
        available=True,
        gated_delta_rule=_spy_public_decode,
        gated_delta_rule_mtp=real_compat.gated_delta_rule_mtp,
        wide_vec_available=False,
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent, "get_bf16_state_decode_compat", lambda: degraded
    )
    fused_sigmoid_gating_recurrent.flashinfer_gdn_decode_t1(
        a_log, dt_bias, q, k, v, a, b, pool_fb, indices, out_fb, K**-0.5
    )

    assert routes == ["wide_vec", "public_decode"]
    torch.testing.assert_close(out_fb, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pool_fb, pool_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize(
    "first_sm,target,eligible",
    [(90, "sm_100a", True), (80, "sm_80", False), (80, "sm_100f", False), (80, None, False)],
)
def test_flashinfer_on_mixed_devices_requires_native_worker_target(
    monkeypatch, first_sm, target, eligible
):
    """The SM100 worker needs its own binding and a native CuTe target."""
    monkeypatch.setattr(_device, "get_sm_version", lambda: first_sm)
    cuda = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 1,
        get_device_properties=lambda idx: SimpleNamespace(major=(first_sm // 10, 10)[idx], minor=0),
    )
    monkeypatch.setattr(_device, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(fi_compat, "_cuda_major_version", lambda: 13)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0")
    monkeypatch.setattr(fused_sigmoid_gating_recurrent, "_DISABLE_FLASHINFER_GDN", False)

    def fake_import(name: str, package: str | None = None):
        if name == "flashinfer":
            return SimpleNamespace(chunk_gated_delta_rule=lambda **kw: None)
        if name == "flashinfer.gdn_prefill":
            return SimpleNamespace(
                chunk_gated_delta_rule_sm90=None, chunk_gated_delta_rule_sm100=lambda **kw: None
            )
        if name == "cutlass.cutlass_dsl" and target is not None:
            dsl = SimpleNamespace(envar=SimpleNamespace(arch=target))
            return SimpleNamespace(CuTeDSL=SimpleNamespace(_get_dsl=lambda: dsl))
        raise ImportError(name)

    monkeypatch.setattr(fi_compat, "importlib", SimpleNamespace(import_module=fake_import))
    fi_compat._bf16_state_decode_compat = fi_compat.FlashInferGdnDecodeCompat(available=True)
    fi_compat._ring_replay_compat = fi_compat.FlashInferRingReplayCompat(available=True)
    monkeypatch.setattr(_device, "importlib", SimpleNamespace(import_module=fake_import))
    assert _device.current().sm == 100
    dispatch = _make_dispatch()
    assert dispatch.use_flashinfer_prefill is eligible
    assert dispatch.prefill_g_is_linear is eligible
    assert dispatch.prefill_graphable is eligible
    assert dispatch.prefill_needs_state_workspace is False
    assert dispatch.flashinfer_decode_eligible is eligible
    assert dispatch.flashinfer_verify_eligible is eligible
    assert flashinfer_cached_replay.is_flashinfer_cached_replay_available() is eligible
    pool = torch.empty(1, dtype=torch.bfloat16)
    assert (
        fused_sigmoid_gating_recurrent._can_use_flashinfer_gdn_decode(pool, 128, 128, 1, 1)
        is eligible
    )


@pytest.mark.cpu_only
def test_deterministic_mode_pins_plain_prefill_and_fp32_mixed_beta(monkeypatch):
    """Deterministic mode pins use_cp=False across prefill paths and keeps FP32 mixed prompt beta."""
    from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNVerifyMode, InforwardSnapshotSplit
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    _mock_device(monkeypatch, 100)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_prefill_available", lambda *_args, **_kw: True)

    dispatch = _make_dispatch()
    captured_use_cp: list[object] = []

    def fake_chunk(**kwargs):
        captured_use_cp.append(kwargs.get("use_cp"))
        out_t = kwargs.get("output")
        if out_t is None:
            out_t = torch.zeros_like(kwargs["v"])
        return out_t, torch.zeros_like(kwargs["initial_state"])

    dispatch.prefill_chunk_fn = fake_chunk
    q = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 2, 8, 128, dtype=torch.bfloat16)
    g = torch.ones(1, 2, 8, dtype=torch.float32)
    beta = torch.ones(1, 2, 8, dtype=torch.float32)
    ssm = torch.zeros(4, 8, 128, 128, dtype=torch.bfloat16)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 2], dtype=torch.int64)

    # Both >4096-token and mixed-verify (pin_plain_kernel=False) calls stay pinned to use_cp=False.
    dispatch.prefill_scan(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        ssm_states=ssm,
        state_indices=idx,
        cu_seqlens=cu,
        num_prefill_tokens=4097,
        output=None,
        g_linear=True,
        pin_plain_kernel=True,
    )
    dispatch.prefill_scan(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        ssm_states=ssm,
        state_indices=idx,
        cu_seqlens=cu,
        num_prefill_tokens=16,
        output=None,
        g_linear=True,
        pin_plain_kernel=False,
    )
    split = InforwardSnapshotSplit(
        k=1,
        num_tail_tokens=1,
        cu=torch.tensor([0, 1], dtype=torch.int64),
        gather=torch.tensor([0], dtype=torch.int64),
        live=torch.tensor([0], dtype=torch.int64),
        main_rows=torch.tensor([0], dtype=torch.int64),
        split_rows=torch.tensor([0], dtype=torch.int64),
        stage_rows=torch.tensor([0], dtype=torch.int64),
        tail_tok=torch.tensor([1], dtype=torch.int64),
        cu_tail=torch.tensor([0, 1], dtype=torch.int64),
        tail_slots=torch.tensor([0], dtype=torch.int64),
        conv_win=torch.tensor([0], dtype=torch.int64),
    )
    dispatch.prefill_scan(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        ssm_states=ssm,
        state_indices=idx,
        cu_seqlens=cu,
        num_prefill_tokens=2,
        output=torch.zeros_like(v),
        g_linear=True,
        inforward_split=split,
        stage_ssm=torch.zeros(1, 8, 128, 128, dtype=torch.bfloat16),
    )
    assert captured_use_cp == [False, False, False, False]

    # Mixed prefill + verify keeps FP32 beta for deterministic prompt rows.
    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.conv1d = SimpleNamespace(weight=torch.zeros(8, 4), bias=None)
    layer.A_log = torch.zeros(8)
    layer.dt_bias = torch.zeros(8)
    seen_beta_dtypes: list[torch.dtype] = []

    def spy_conv_prefill(**kw):
        seen_beta_dtypes.append(kw["beta_dtype"])
        return q, k, v, g, beta, None

    layer._dispatch = SimpleNamespace(
        force_deterministic=dispatch.force_deterministic,
        prefill_g_is_linear=dispatch.prefill_g_is_linear,
        can_use_fused_prefill_conv=lambda **kw: False,
        conv_prefill=spy_conv_prefill,
        prefill_scan=lambda **kw: torch.zeros(1, 2, 8, 128),
        verify=lambda **kw: torch.zeros(1, 2, 8, 128),
    )

    layer.forward_extend(
        conv_states=torch.zeros(4, 8, 3),
        ssm_states=ssm,
        spec_metadata=SimpleNamespace(runtime_draft_len=1),
        intermediate_conv_states=torch.zeros(1, 2, 8, 3),
        intermediate_ssm_states=torch.zeros(1, 2, 8, 128, 128),
        is_target_verify=True,
        mixed_qkv=torch.zeros(4, 8, dtype=torch.float16),
        a=torch.zeros(4, 8, dtype=torch.float16),
        b=torch.zeros(4, 8, dtype=torch.float16),
        batch_size=2,
        has_initial_states=torch.zeros(2, dtype=torch.bool),
        cache_indices=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        query_start_loc_long=torch.tensor([0, 2, 4], dtype=torch.int64),
        num_prefill_tokens=2,
        num_decode_tokens=2,
        state_indices_p=torch.tensor([0], dtype=torch.int32),
        state_indices_d=torch.tensor([1], dtype=torch.int32),
        num_prefill=1,
        num_decodes=1,
        verify_mode=GDNVerifyMode.INTERMEDIATE,
    )
    assert seen_beta_dtypes == [torch.float32]


@pytest.mark.cpu_only
def test_prefill_graph_key_skips_capacity_calculation_for_single_context(monkeypatch):
    """Single-context batches satisfy the one-state floor without recomputing workspace capacity."""
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = 0
    layer.prefill_graphable = True
    layer._dispatch = SimpleNamespace(prefill_needs_state_workspace=True)

    monkeypatch.setattr(
        gdn_dispatch.GDNKernelDispatch,
        "prefill_state_workspace_capacity",
        staticmethod(lambda _shape: pytest.fail("single-context must skip capacity calculation")),
    )

    t = torch.zeros(2, dtype=torch.int32)
    layer_cache = SimpleNamespace(conv=torch.zeros(2, 8, 3), temporal=torch.zeros(2, 8, 16, 16))
    attn_metadata = SimpleNamespace(
        num_contexts=1,
        seq_lens=torch.tensor([4]),
        mamba_metadata=SimpleNamespace(
            inforward_split=None,
            query_start_loc=t,
            query_start_loc_long=t,
            state_indices=t,
            has_initial_states=t,
        ),
        kv_cache_manager=SimpleNamespace(mamba_layer_cache=lambda _idx: layer_cache),
    )
    assert layer.prefill_graph_key(attn_metadata) is not None


@pytest.mark.cpu_only
def test_gdn_verify_rejects_branching_trees_before_state_work(monkeypatch):
    """Branching speculative trees raise NotImplementedError; linear and single-child pass."""
    from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNVerifyMode
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import (
        Qwen3NextGatedDeltaNet,
        _reject_branching_verify_tree,
    )

    # Linear chains, single-child trees (topK == 1), and 1-draft trees are allowed.
    _reject_branching_verify_tree(SimpleNamespace(is_spec_dec_tree=False), draft_token_num=4)
    _reject_branching_verify_tree(
        SimpleNamespace(
            is_spec_dec_tree=True,
            is_spec_dec_dynamic_tree=True,
            max_total_draft_tokens=3,
            spec_resource_manager=SimpleNamespace(
                spec_tree_manager=SimpleNamespace(dynamic_tree_max_topK=1)
            ),
        ),
        draft_token_num=4,
    )
    _reject_branching_verify_tree(
        SimpleNamespace(
            is_spec_dec_tree=True,
            is_spec_dec_dynamic_tree=True,
            max_total_draft_tokens=1,
            spec_resource_manager=SimpleNamespace(
                spec_tree_manager=SimpleNamespace(dynamic_tree_max_topK=2)
            ),
        ),
        draft_token_num=2,
    )

    # Branching tree (fanout > 1 and > 1 draft token) fails before any prefill conv runs.
    branching_meta = SimpleNamespace(
        runtime_draft_len=2,
        is_spec_dec_tree=True,
        is_spec_dec_dynamic_tree=True,
        max_total_draft_tokens=4,
        spec_resource_manager=SimpleNamespace(
            spec_tree_manager=SimpleNamespace(dynamic_tree_max_topK=2)
        ),
    )
    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.conv1d = SimpleNamespace(weight=torch.zeros(8, 4), bias=None)
    layer.A_log = torch.zeros(8)
    layer.dt_bias = torch.zeros(8)
    layer._dispatch = SimpleNamespace(
        prefill_g_is_linear=False,
        can_use_fused_prefill_conv=lambda **kw: False,
        conv_prefill=lambda **kw: pytest.fail("branching tree must fail before prefill conv"),
        verify=lambda **kw: pytest.fail("branching tree must fail before verify"),
    )
    with pytest.raises(NotImplementedError, match="branching speculative decoding trees"):
        layer.forward_extend(
            conv_states=torch.zeros(4, 8, 3),
            ssm_states=torch.zeros(4, 2, 4, 4),
            spec_metadata=branching_meta,
            intermediate_conv_states=torch.zeros(1, 3, 8, 3),
            intermediate_ssm_states=torch.zeros(1, 3, 2, 4, 4),
            is_target_verify=True,
            mixed_qkv=torch.zeros(5, 8),
            a=torch.zeros(5, 2),
            b=torch.zeros(5, 2),
            batch_size=2,
            has_initial_states=torch.zeros(2, dtype=torch.bool),
            cache_indices=torch.tensor([0, 1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
            query_start_loc_long=torch.tensor([0, 2, 5], dtype=torch.int64),
            num_prefill_tokens=2,
            num_decode_tokens=3,
            state_indices_p=torch.tensor([0], dtype=torch.int32),
            state_indices_d=torch.tensor([1], dtype=torch.int32),
            num_prefill=1,
            num_decodes=1,
            verify_mode=GDNVerifyMode.INTERMEDIATE,
        )


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
@pytest.mark.parametrize("first_sm,worker_sm,pdl", [(100, 80, False), (80, 90, True)])
def test_cached_verify_launches_follow_worker(monkeypatch, first_sm, worker_sm, pdl):
    """Both sides of the convolution-to-replay dependency must run on the worker."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.modules.fla import cached_replay, utils
    from tensorrt_llm._torch.modules.mamba import causal_conv1d_triton

    cuda = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 1,
        get_device_properties=lambda i: SimpleNamespace(
            major=(first_sm, worker_sm)[i] // 10, minor=0
        ),
    )
    monkeypatch.setattr(_device, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(_device, "get_sm_version", lambda: first_sm)
    monkeypatch.setattr(utils, "custom_device_ctx", nullcontext)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    conv, replay = MagicMock(), MagicMock()
    monkeypatch.setattr(causal_conv1d_triton, "_causal_conv1d_update_kernel", conv)
    monkeypatch.setattr(cached_replay, "_cached_replay_kernel", replay)

    # Prime device zero before dispatching on the second device.
    assert _device.current(torch.device("cuda:0")).sm == first_sm
    indices = torch.zeros(1, dtype=torch.int32)
    history = SimpleNamespace(
        old_x=torch.empty(1, 2, 16, 8, 128),
        old_B=torch.empty(1, 2, 16, 4, 128),
        old_dt=torch.empty(1, 2, 8, 16),
        old_dA_cumsum=None,
        cache_buf_idx=indices,
        prev_num_accepted_tokens=indices,
    )
    _make_dispatch().verify(
        verify_mode=gdn_dispatch.GDNVerifyMode.CACHED_REPLAY,
        mixed_qkv=torch.empty(4, 2048),
        a=torch.empty(4, 8),
        b=torch.empty(4, 8),
        conv_weight=torch.empty(2048, 4),
        conv_bias=None,
        conv_states=torch.empty(1, 2048, 3),
        ssm_states=torch.empty(1, 8, 128, 128),
        A_log=torch.empty(8),
        dt_bias=torch.empty(8),
        state_indices=indices,
        num_decodes=1,
        draft_token_num=4,
        intermediate_conv_states=torch.empty(1, 4, 2048, 3),
        intermediate_ssm_states=None,
        intermediate_state_indices=indices,
        replay_metadata=SimpleNamespace(replay_step_width=4, replay_history_size=16),
        layer_cache=history,
        pdl_wait=True,
    )
    producer = conv.__getitem__.return_value.call_args.kwargs
    consumer = replay.__getitem__.return_value.call_args.kwargs
    assert producer["LAUNCH_DEPENDENT_KERNELS"] is pdl
    assert producer.get("WAIT_PRODUCER", False) is pdl
    assert producer.get("launch_pdl", False) is pdl
    assert consumer["LAUNCH_WITH_PDL"] is pdl
    assert consumer["launch_pdl"] is pdl


@pytest.mark.cpu_only
def test_fused_recurrent_grid_x_and_physical_stride_validation(monkeypatch):
    """Fused recurrent maps N*HV to grid X (>65535 safe) and validates physical state strides."""
    launched: list[tuple[tuple[int, int, int], dict[str, object]]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(**kwargs):
                launched.append((grid, kwargs))

            return _launch

    monkeypatch.setattr(
        fused_recurrent, "fused_recurrent_gated_delta_rule_update_fwd_kernel", _FakeKernel()
    )

    N, T, H, HV, K, V = 1024, 2, 16, 64, 16, 16
    q = torch.empty(N, T, H, K, device="meta")
    k = torch.empty(N, T, H, K, device="meta")
    v = torch.empty(N, T, HV, V, device="meta")
    g = torch.empty(N, T, HV, device="meta")
    beta = torch.empty(N, T, HV, device="meta")
    h0 = torch.empty(N, HV, V, K, device="meta")
    idx = torch.empty(N, dtype=torch.int32, device="meta")
    inter = torch.empty(N, 4, HV, V, K, device="meta")
    out = torch.empty(N, T, HV, V, device="meta")

    fused_recurrent.fused_recurrent_gated_delta_rule_update_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state_source=h0,
        initial_state_indices=idx,
        disable_state_update=True,
        intermediate_states_buffer=inter,
        cache_steps=2,
        output=out,
    )
    assert len(launched) == 1
    grid, kw = launched[0]
    assert grid == (N * HV, 2, 1)
    assert grid[2] <= 65535
    assert kw["stride_h0_slot"] == h0.stride(0)
    assert kw["stride_inter_slot"] == inter.stride(0)
    assert kw["stride_inter_step"] == inter.stride(1)

    # Non-packed inner state layout and under-sized step capacity are rejected before launch.
    bad_inner = torch.empty(2, 4, HV, K, V, device="meta").transpose(-1, -2)
    with pytest.raises(ValueError, match="packed inner"):
        fused_recurrent._resolve_state_strides(
            initial_state_source=None,
            intermediate_states_buffer=bad_inner,
            cache_steps=None,
            cu_seqlens=None,
            T=2,
            HV=HV,
            V=V,
            K=K,
        )
    too_short = torch.empty(2, 1, HV, V, K, device="meta")
    with pytest.raises(ValueError, match="step capacity"):
        fused_recurrent._resolve_state_strides(
            initial_state_source=None,
            intermediate_states_buffer=too_short,
            cache_steps=None,
            cu_seqlens=None,
            T=2,
            HV=HV,
            V=V,
            K=K,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_gpu_fused_recurrent_shortened_step_and_strided_views():
    """Fused recurrent writes shortened draft steps and strided state views by physical strides."""
    torch.manual_seed(0)
    dev = "cuda"
    B, T, alloc_steps, H, HV, K, V = 2, 2, 4, 2, 4, 16, 16
    scale = K**-0.5

    q = torch.randn(B, T, H, K, device=dev, dtype=torch.float16) * 0.2
    k = torch.randn(B, T, H, K, device=dev, dtype=torch.float16) * 0.2
    v = torch.randn(B, T, HV, V, device=dev, dtype=torch.float16) * 0.2
    g = -torch.rand(B, T, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(B, T, HV, device=dev, dtype=torch.float16))

    # Non-contiguous outer slot stride on h0 and step-strided backing view on intermediate buffer.
    h0_backing = torch.randn(6, HV, V, K, device=dev, dtype=torch.bfloat16) * 0.1
    h0_view = h0_backing[::2]  # shape [3, HV, V, K], outer stride = 2 * HV * V * K
    h0_ref = h0_view.clone()

    indices = torch.tensor([2, 0], device=dev, dtype=torch.int32)

    # Compute exact FP32 reference for the two active steps.
    ref_out = torch.empty(B, T, HV, V, device=dev, dtype=torch.float32)
    ref_inter = torch.empty(B, T, HV, V, K, device=dev, dtype=torch.float32)
    for b_idx in range(B):
        slot = int(indices[b_idx].item())
        state = h0_ref[slot].float().transpose(-1, -2).clone()  # [HV, K, V]
        for t_idx in range(T):
            q_t = q[b_idx, t_idx].float().repeat_interleave(HV // H, dim=0)
            k_t = k[b_idx, t_idx].float().repeat_interleave(HV // H, dim=0)
            q_t = q_t / torch.sqrt((q_t * q_t).sum(dim=-1, keepdim=True) + 1e-6)
            k_t = k_t / torch.sqrt((k_t * k_t).sum(dim=-1, keepdim=True) + 1e-6)
            v_t = v[b_idx, t_idx].float()
            g_t = torch.exp(g[b_idx, t_idx]).unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[b_idx, t_idx].float().unsqueeze(-1)
            state = state * g_t
            delta = (v_t - (state * k_t.unsqueeze(-1)).sum(dim=1)) * beta_t
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(1)
            ref_out[b_idx, t_idx] = (state * (q_t * scale).unsqueeze(-1)).sum(dim=1)
            ref_inter[b_idx, t_idx] = state.transpose(-1, -2)
        h0_ref[slot] = state.transpose(-1, -2).to(h0_ref.dtype)

    # K-strided input is legal for reads. A write must never disappear into a temporary.
    state = torch.stack((h0_view, torch.zeros_like(h0_view)), dim=-1)[..., 0]
    inputs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state_source=state,
        initial_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
    )
    read_out = fused_recurrent.fused_recurrent_gated_delta_rule_update(
        **inputs, disable_state_update=True
    )
    torch.testing.assert_close(read_out.float(), ref_out, rtol=1e-2, atol=1e-2)
    with pytest.raises(ValueError, match="packed inner"):
        fused_recurrent.fused_recurrent_gated_delta_rule_update(**inputs)
    assert torch.equal(state, h0_view)

    # A single padding element per step breaks the alignment of the vectorized stores.
    row_size = HV * V * K
    for cache_steps, padding in ((T, 0), (None, 1)):
        h0_case_backing = h0_backing.clone()
        h0_case = h0_case_backing[::2]
        inter_case_backing = torch.full(
            (4, alloc_steps * 2, row_size + padding), -9.0, device=dev, dtype=torch.bfloat16
        )
        inter_case = inter_case_backing[:3, ::2, :row_size].view(3, alloc_steps, HV, V, K)

        actual_out = fused_recurrent.fused_recurrent_gated_delta_rule_update(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state_source=h0_case,
            initial_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
            disable_state_update=False,
            intermediate_states_buffer=inter_case,
            cache_steps=cache_steps,
        )
        torch.testing.assert_close(actual_out.float(), ref_out, rtol=1e-2, atol=1e-2)
        for b_idx in range(B):
            slot = int(indices[b_idx].item())
            torch.testing.assert_close(
                inter_case[slot, :T].float(), ref_inter[b_idx], rtol=1e-2, atol=1e-2
            )
            assert torch.all(inter_case[slot, T:] == -9.0)
            torch.testing.assert_close(
                h0_case[slot].float(), h0_ref[slot].float(), rtol=1e-2, atol=1e-2
            )
        # Untouched slot 1 and interleaved backing rows stay intact (no input_guard copy loss).
        assert torch.all(inter_case[1] == -9.0)
        assert torch.all(inter_case_backing[:, 1::2] == -9.0)
        assert torch.all(inter_case_backing[:, :, row_size:] == -9.0)
        assert torch.equal(h0_case_backing[1::2], h0_backing[1::2])
