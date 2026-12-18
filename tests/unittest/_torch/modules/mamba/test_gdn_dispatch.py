# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GDNKernelDispatch and FlashInfer compatibility fallbacks."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.fla import _flashinfer_compat as fi_compat
from tensorrt_llm._torch.modules.fla import (
    flashinfer_cached_replay,
    flashinfer_chunk,
    fused_sigmoid_gating_recurrent,
    gdn_dispatch,
)
from tensorrt_llm._utils import (
    is_flashinfer_gdn_decode_supported_arch,
    is_flashinfer_gdn_prefill_supported_arch,
)


@pytest.fixture
def _clean_compat_caches():
    fi_compat.clear_compat_caches()
    yield
    fi_compat.clear_compat_caches()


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
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_prefill_supported_arch", lambda: True)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_decode_supported_arch", lambda: True)
    monkeypatch.setattr(gdn_dispatch, "is_sm_100f", lambda: False)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_prefill_available", lambda: True)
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

    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0")
    monkeypatch.setenv("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1")
    monkeypatch.setenv("TRTLLM_GDN_FUSED_CONV", "1")
    monkeypatch.setenv("TLLM_GDN_PREFILL_INDEXED_STATE_IO", "1")

    d_fi = _make_dispatch()
    assert d_fi.use_flashinfer_prefill is True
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

    def fake_import(name: str):
        if name == "flashinfer.gdn_kernels.blackwell.gdn_prefill":
            return fake_blackwell_mod
        if name == "flashinfer":
            return fake_fi
        raise ImportError(name)

    monkeypatch.setattr(fi_compat.importlib, "import_module", fake_import)
    monkeypatch.setattr(flashinfer_chunk, "is_sm_100f", lambda: True)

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

    def fake_import(name: str):
        if name == "flashinfer.gdn_kernels.gdn_decode_bf16_state":
            return fake_mod
        raise ImportError(name)

    monkeypatch.setattr(fi_compat.importlib, "import_module", fake_import)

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
        fi_compat.importlib,
        "import_module",
        lambda name: fake_mod if name.endswith("gdn_decode_bf16_wy_ucache_flush") else None,
    )
    monkeypatch.setattr(
        flashinfer_cached_replay, "is_flashinfer_gdn_decode_supported_arch", lambda: True
    )
    assert fi_compat.get_ring_replay_compat().available is False
    assert flashinfer_cached_replay.is_flashinfer_cached_replay_available() is False


@pytest.mark.cpu_only
def test_gdn_dispatch_short_circuits_flashinfer_probes(monkeypatch):
    """Disabled, unsupported-arch, or non-128-head init skips FlashInfer module probes."""
    monkeypatch.setattr(
        gdn_dispatch,
        "is_flashinfer_prefill_available",
        lambda: pytest.fail("prefill probe must short-circuit"),
    )
    monkeypatch.setattr(
        gdn_dispatch,
        "get_bf16_state_decode_compat",
        lambda: pytest.fail("decode probe must short-circuit"),
    )
    monkeypatch.setattr(gdn_dispatch, "is_sm_100f", lambda: False)

    # Case 1: Disabled via environment variables on supported arch.
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_prefill_supported_arch", lambda: True)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_decode_supported_arch", lambda: True)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "1")
    d_disabled = _make_dispatch()
    assert d_disabled.use_flashinfer_prefill is False
    assert d_disabled.flashinfer_decode_eligible is False

    # Case 2: Unsupported arch with env vars enabled.
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_prefill_supported_arch", lambda: False)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_decode_supported_arch", lambda: False)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setenv("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0")
    d_arch = _make_dispatch()
    assert d_arch.use_flashinfer_prefill is False
    assert d_arch.flashinfer_decode_eligible is False

    # Case 3: Non-128 head dim on supported decode arch skips decode probe.
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_decode_supported_arch", lambda: True)
    d_head64 = _make_dispatch(head_k_dim=64, head_v_dim=64, conv_dim_per_tp=1024)
    assert d_head64.flashinfer_decode_eligible is False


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

    def fake_import(name: str):
        if name.endswith(".resident_fp8_gemm"):
            raise ImportError("resident_fp8_gemm unavailable")
        if name.endswith(".gdn_verify_tcgen05"):
            return fake_tcgen05
        if name.endswith(".inproj_ba_splitk"):
            return fake_splitk
        raise ImportError(name)

    monkeypatch.setattr(gdn_dispatch.importlib, "import_module", fake_import)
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
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_prefill_supported_arch", lambda: False)
    monkeypatch.setattr(gdn_dispatch, "is_flashinfer_gdn_decode_supported_arch", lambda: True)
    monkeypatch.setattr(gdn_dispatch, "is_sm_100f", lambda: True)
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
    A_log = torch.zeros(hv)
    dt_bias = torch.zeros(hv)
    ssm_states = torch.zeros(4, hv, dv, dk, dtype=torch.bfloat16)
    state_indices = torch.tensor([0, 1], dtype=torch.int32)
    output = torch.empty(1, n_tokens, hv, dv, dtype=torch.bfloat16)
    assert a.data_ptr() % 32 == 0 and b.data_ptr() % 32 == 0 and state_indices.data_ptr() % 32 == 0

    for cu_seqlens_long in (torch.tensor([0, 2, 4], dtype=torch.int64), None):
        out = dispatch.decode_recurrent(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            state_indices=state_indices,
            cu_seqlens_long=cu_seqlens_long,
            output=output,
            prefer_direct_launch=True,
        )
        assert out is output
    assert len(triton_calls) == 2


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_clean_compat_caches")
def test_wide_vec_entry_cache_keys_by_pool_device(monkeypatch):
    """Wide-vec cache keeps separate dummy intermediate tensors per CUDA device."""
    H, HV, K, V, tile_v = 2, 4, 128, 128, 64
    scale = K**-0.5
    A_log = torch.zeros(HV, dtype=torch.float32)
    dt_bias = torch.zeros(HV, dtype=torch.float32)
    indices = torch.zeros(2, dtype=torch.int32)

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
        H, HV, _FakePool(torch.device("cuda", 0)), A_log, dt_bias, indices, scale, tile_v
    )
    entry_dev1 = fi_compat.get_wide_vec_compiled_entry(
        H, HV, _FakePool(torch.device("cuda", 1)), A_log, dt_bias, indices, scale, tile_v
    )
    assert entry_dev0 is not None and entry_dev1 is not None
    assert entry_dev0[1].device == torch.device("cuda", 0)
    assert entry_dev1[1].device == torch.device("cuda", 1)


@pytest.mark.cpu_only
def test_fused_sigmoid_gating_disable_flashinfer_override(monkeypatch):
    """Direct callers can override the import-time FlashInfer decode flag per call."""
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent,
        "get_bf16_state_decode_compat",
        lambda: fi_compat.FlashInferGdnDecodeCompat(available=True),
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent, "is_flashinfer_gdn_decode_supported_arch", lambda: True
    )
    calls: list[str] = []
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent,
        "_flashinfer_gdn_decode",
        lambda **kwargs: (calls.append("flashinfer"), kwargs["output"])[1],
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent,
        "triton_fused_sigmoid_gating_delta_rule_update",
        lambda **kwargs: (calls.append("triton"), kwargs["output"])[1],
    )

    N, H, HV, K, V = 2, 2, 4, 128, 128
    out = torch.empty(1, N, HV, V, dtype=torch.bfloat16)
    kwargs = dict(
        A_log=torch.zeros(HV),
        a=torch.zeros(N, HV, dtype=torch.bfloat16),
        dt_bias=torch.zeros(HV),
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=torch.zeros(1, N, H, K, dtype=torch.bfloat16),
        k=torch.zeros(1, N, H, K, dtype=torch.bfloat16),
        v=torch.zeros(1, N, HV, V, dtype=torch.bfloat16),
        b=torch.zeros(N, HV, dtype=torch.bfloat16),
        initial_state_source=torch.zeros(4, HV, V, K, dtype=torch.bfloat16),
        initial_state_indices=torch.tensor([0, 1], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int64),
        output=out,
    )

    monkeypatch.setattr(fused_sigmoid_gating_recurrent, "_DISABLE_FLASHINFER_GDN", False)
    fused_sigmoid_gating_recurrent.fused_sigmoid_gating_delta_rule_update(
        **kwargs, disable_flashinfer=True
    )
    monkeypatch.setattr(fused_sigmoid_gating_recurrent, "_DISABLE_FLASHINFER_GDN", True)
    fused_sigmoid_gating_recurrent.fused_sigmoid_gating_delta_rule_update(
        **kwargs, disable_flashinfer=False
    )
    assert calls == ["triton", "flashinfer"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_flashinfer_gdn_prefill_supported_arch(),
    reason="Requires CUDA GPU supporting FlashInfer GDN prefill",
)
def test_gpu_prefill_fallback_parity_when_private_launcher_missing(monkeypatch):
    """Mocking missing chunk_gated_delta_rule_sm100 matches direct launch numerically on GPU."""
    if not fi_compat.is_flashinfer_prefill_available():
        pytest.skip("FlashInfer prefill is not installed")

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
    )

    monkeypatch.setattr(flashinfer_chunk, "get_sm100_prefill_direct_launcher", lambda: None)
    out_fb, _ = flashinfer_chunk.chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool_fb,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_cp=False,
    )
    torch.testing.assert_close(out_fb, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pool_fb, pool_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_flashinfer_gdn_decode_supported_arch(),
    reason="Requires CUDA GPU supporting FlashInfer GDN decode",
)
def test_gpu_decode_fallback_parity_when_wide_vec_private_symbols_missing(monkeypatch):
    """Mocking missing wide-vec private symbols matches full FlashInfer decode numerically on GPU."""
    real_compat = fi_compat.get_bf16_state_decode_compat()
    if not real_compat.available:
        pytest.skip("FlashInfer BF16-state GDN decode is not installed")

    torch.manual_seed(1)
    dev = "cuda"
    N, H, HV, K, V = 16, 4, 32, 128, 128
    q = torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(N, 1, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(N, 1, HV, V, device=dev, dtype=torch.bfloat16) * 0.1
    a = torch.randn(N, 1, HV, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(N, 1, HV, device=dev, dtype=torch.bfloat16) * 0.1
    A_log = torch.empty(HV, device=dev).uniform_(0.5, 2.0).log()
    dt_bias = torch.randn(HV, device=dev) * 0.1
    pool_ref = torch.randn(N + 2, HV, V, K, device=dev, dtype=torch.bfloat16) * 0.05
    pool_fb = pool_ref.clone()
    indices = torch.arange(N, device=dev, dtype=torch.int32)
    out_ref = torch.empty(N, 1, HV, V, device=dev, dtype=torch.bfloat16)
    out_fb = torch.empty_like(out_ref)

    fused_sigmoid_gating_recurrent.flashinfer_gdn_decode_t1(
        A_log, dt_bias, q, k, v, a, b, pool_ref, indices, out_ref, K**-0.5
    )

    degraded = fi_compat.FlashInferGdnDecodeCompat(
        available=True,
        gated_delta_rule=real_compat.gated_delta_rule,
        gated_delta_rule_mtp=real_compat.gated_delta_rule_mtp,
        wide_vec_available=False,
    )
    monkeypatch.setattr(
        fused_sigmoid_gating_recurrent, "get_bf16_state_decode_compat", lambda: degraded
    )
    fused_sigmoid_gating_recurrent.flashinfer_gdn_decode_t1(
        A_log, dt_bias, q, k, v, a, b, pool_fb, indices, out_fb, K**-0.5
    )

    torch.testing.assert_close(out_fb, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(pool_fb, pool_ref, rtol=1e-2, atol=1e-2)
