# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tests in this module use mocks for GPU operations and run on any platform.
# Apply ``_skip_no_cuda`` / ``_skip_non_sm10x`` to tests that actually
# invoke the kernel hardware rather than the Python dispatch logic.

import dataclasses
import functools
import gc
import sys
import threading
import time
import weakref
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import pytest
import torch

import tensorrt_llm._torch.modules.low_m_gemm as _mod
from tensorrt_llm._torch.autotuner import AutoTuner, TunableRunner, autotune
from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture
from tensorrt_llm._torch.modules.low_m_gemm import (
    _BACKEND_ENV,
    LOW_M_GEMM_OPT_IN_ATTR,
    LowMGemmDispatcher,
    _parse_enabled,
    bf16_lowm_linear,
    fp8_grouped_lowm,
    lowm_fp8_supported,
    lowm_tiles,
    mxfp8_lowm_index_query,
    mxfp8_lowm_linear,
)
from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f

# ---------------------------------------------------------------------------
# Skip helpers — apply to tests that need hardware, not to mocked unit tests.
# ---------------------------------------------------------------------------

_skip_no_cuda = pytest.mark.skipif(
    torch.cuda.device_count() == 0,
    reason="requires at least one CUDA GPU",
)
_skip_non_sm10x = pytest.mark.skipif(
    torch.cuda.device_count() == 0 or not is_sm_100f(),
    reason="requires SM10x GPU (SM100/SM103)",
)
_skip_no_lowm_fp8 = pytest.mark.skipif(
    not torch.cuda.is_available() or not lowm_fp8_supported(),
    reason="needs SM100/SM103",
)

# ---------------------------------------------------------------------------
# Backend env-var parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("off", False),  # canonical disabled value
        ("auto", True),  # canonical enabled value
        ("flashinfer", True),  # legacy enabled alias
        ("cublaslt", False),  # legacy disabled alias
    ],
)
def test_parse_enabled(value: str, expected: bool, monkeypatch) -> None:
    monkeypatch.setenv(_BACKEND_ENV, value)
    assert _parse_enabled() is expected


def test_parse_enabled_rejects_unknown_value(monkeypatch) -> None:
    monkeypatch.setenv(_BACKEND_ENV, "split-all-shapes")
    with pytest.raises(ValueError, match=_BACKEND_ENV):
        _parse_enabled()


# ---------------------------------------------------------------------------
# Dispatcher prepare()
# ---------------------------------------------------------------------------


def test_prepare_labels_modules(monkeypatch) -> None:
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)

    module = torch.nn.Linear(8, 8)
    dispatcher = LowMGemmDispatcher()
    dispatcher.prepare(module)

    assert dispatcher._prepared
    assert module._low_m_gemm_name == ""
    # apply_low_m_gemm reads _low_m_gemm_dispatcher to reach the per-engine instance;
    # a missing binding silently falls back to the shared global _DISPATCHER.
    assert module._low_m_gemm_dispatcher is dispatcher


def test_attach_reaches_the_router_gate(monkeypatch) -> None:
    """The gate sets the attribute literally; attach() reads it by constant."""
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextGate

    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    root = torch.nn.Module()
    root.gate = Qwen3NextGate(hidden_size=8, num_experts=4, top_k=2, dtype=torch.bfloat16)
    dispatcher = LowMGemmDispatcher()
    dispatcher.attach(root)

    assert getattr(Qwen3NextGate, LOW_M_GEMM_OPT_IN_ATTR, False)
    assert root.gate._low_m_gemm_dispatcher is dispatcher
    assert root.gate._low_m_gemm_name == "gate"


def test_a_later_attach_keeps_the_models_own_dispatcher(monkeypatch) -> None:
    """The loader's prepare_low_m_gemm after load must not replace a dispatcher the model attached itself
    (Qwen3.5: limit_rows, whole_bucket_direct_tiles, per_rank_tuning); new modules still get the later one."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    root = torch.nn.Module()
    root.own = torch.nn.Linear(8, 8)
    model_dispatcher = _mod.prepare_low_m_gemm(root, force=True, whole_bucket_direct_tiles=True)
    root.later = torch.nn.Linear(8, 8)
    loader_dispatcher = _mod.prepare_low_m_gemm(root)

    assert root.own._low_m_gemm_dispatcher is model_dispatcher
    assert root.later._low_m_gemm_dispatcher is loader_dispatcher


# ---------------------------------------------------------------------------
# linear.py fast pre-filter
# ---------------------------------------------------------------------------


def test_linear_fast_rejects_m_above_max_m(monkeypatch) -> None:
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)

    assert _mod._should_apply_low_m_gemm(torch.empty((32, 128)))
    assert not _mod._should_apply_low_m_gemm(torch.empty((33, 128)))


def test_takes_rows_follows_the_module_ceiling(monkeypatch) -> None:
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", False)
    dispatcher = LowMGemmDispatcher()
    plain, limited = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
    for module in (plain, limited):
        module._low_m_gemm_dispatcher = dispatcher
    dispatcher.limit_rows(limited, 14)

    assert not _mod.low_m_gemm_takes_rows(torch.nn.Linear(8, 8), 4)
    assert _mod.low_m_gemm_takes_rows(plain, _mod._MAX_M)
    assert not _mod.low_m_gemm_takes_rows(plain, _mod._MAX_M + 1)
    assert _mod.low_m_gemm_takes_rows(limited, 14)
    assert not _mod.low_m_gemm_takes_rows(limited, 15)


def test_static_fp8_input_scale_is_one_decision(monkeypatch) -> None:
    """Linear.static_fp8_input_scale: the scale where an FP8 QDQ layer takes an E4M3 input at these rows, else
    None (another quantization, LoRA, bias, a non-scalar scale, or rows on the low-M path)."""
    from tensorrt_llm._torch.modules.linear import FP8QDQLinearMethod, Linear, W8A16FP8LinearMethod

    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    scale = torch.tensor([0.5], dtype=torch.float32)

    def layer(**overrides):
        fields = dict(
            quant_method=FP8QDQLinearMethod(),
            lora=None,
            bias=None,
            input_scale=scale,
            force_dynamic_quantization=False,
        )
        fields.update(overrides)
        return MagicMock(
            spec=[*fields, "_low_m_gemm_dispatcher"], _low_m_gemm_dispatcher=None, **fields
        )

    rows = _mod._MAX_M + 1
    assert Linear.static_fp8_input_scale(layer(), rows) is scale
    assert Linear.static_fp8_input_scale(layer(), _mod._MAX_M) is None
    assert Linear.static_fp8_input_scale(layer(quant_method=W8A16FP8LinearMethod()), rows) is None
    assert Linear.static_fp8_input_scale(layer(lora=object()), rows) is None
    assert Linear.static_fp8_input_scale(layer(bias=torch.zeros(4)), rows) is None
    assert Linear.static_fp8_input_scale(layer(force_dynamic_quantization=True), rows) is None
    assert Linear.static_fp8_input_scale(layer(input_scale=scale.half()), rows) is None


# ---------------------------------------------------------------------------
# apply() — shape routing and weight transpose
# ---------------------------------------------------------------------------


def test_apply_routes_correct_shapes(monkeypatch) -> None:
    """apply() must flatten input, transpose weight, and restore the batch shape."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")

    dispatcher = LowMGemmDispatcher()
    dispatcher._prepared = True
    monkeypatch.setattr(LowMGemmDispatcher, "_is_candidate_shape", staticmethod(lambda *_: True))

    from tensorrt_llm._torch.modules.low_m_gemm import _SplitKGemmRunner

    captured: dict = {}

    def fake_run_splitk_dense(a, b_t, bias, out, pdl, tactic):
        captured.update(a_shape=a.shape, b_t_shape=b_t.shape, out_shape=out.shape)
        out.fill_(1.0)
        return out

    splitk_module = MagicMock()
    splitk_module.run_splitk_dense = fake_run_splitk_dense
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk",
        splitk_module,
    )

    fake_runner = _SplitKGemmRunner(has_bias=True, pdl=False)
    mock_at = MagicMock()
    mock_at.choose_one.return_value = (fake_runner, (64, 8, 4, 6))
    monkeypatch.setattr(_mod, "AutoTuner", MagicMock(get=staticmethod(lambda: mock_at)))

    dispatcher._runner_no_bias = _SplitKGemmRunner(has_bias=False, pdl=False)
    dispatcher._runner_with_bias = fake_runner
    from tensorrt_llm._torch.autotuner import TuningConfig
    from tensorrt_llm._torch.modules.low_m_gemm import _M_DIM_SPEC

    dispatcher._tuning_config = TuningConfig(
        dynamic_tensor_specs=(_M_DIM_SPEC,), use_cold_l2_cache=True, use_cuda_graph=False
    )

    input_tensor = torch.empty((2, 2, 128), dtype=torch.bfloat16)
    weight = torch.empty((256, 128), dtype=torch.bfloat16)
    bias = torch.empty((256,), dtype=torch.bfloat16)

    # Give the module a stable name so the buffer-key assertion is deterministic.
    test_linear = torch.nn.Linear(1, 1)
    test_linear._low_m_gemm_name = "test_linear"

    with torch.inference_mode():
        output = dispatcher.apply(test_linear, input_tensor, weight, bias)

    assert output.shape == (2, 2, 256)
    assert captured["a_shape"] == torch.Size([4, 128])  # flattened [M, K]
    assert captured["b_t_shape"] == torch.Size([128, 256])  # transposed [K, N]
    assert captured["out_shape"] == torch.Size([4, 256])
    splitk_module.SplitKTactic.assert_called_with(64, 8, 4, 6)
    # Verify the pre-allocated output buffer was cached for (module, m_bucket=4, n=256).
    # The key now includes the module name to prevent aliasing across modules with
    # identical output shapes (e.g. gate_proj / up_proj in a SwiGLU MLP).
    buf_key = ("test_linear", 4, 256)
    assert buf_key in dispatcher._output_buffers
    assert dispatcher._output_buffers[buf_key].shape == torch.Size([4, 256])


# ---------------------------------------------------------------------------
# Force-active path (implicit activation via use_cute_dsl_bf16_gemm)
# ---------------------------------------------------------------------------


def test_prepare_force_initialises_without_env_var(monkeypatch) -> None:
    """prepare(force=True) must initialise runners even with LOW_M_GEMM_ACTIVE=False."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", False)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")

    dispatcher = LowMGemmDispatcher()
    dispatcher.prepare(torch.nn.Linear(8, 8), force=True)

    assert dispatcher._prepared
    # Runners must be populated even without the env var.
    assert dispatcher._runner_no_bias is not None
    assert dispatcher._runner_with_bias is not None


def test_apply_force_active_bypasses_low_m_gemm_active(monkeypatch) -> None:
    """apply(force_active=True) must execute split-K even when LOW_M_GEMM_ACTIVE=False."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", False)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")

    dispatcher = LowMGemmDispatcher()
    dispatcher._prepared = True
    monkeypatch.setattr(LowMGemmDispatcher, "_is_candidate_shape", staticmethod(lambda *_: True))

    from tensorrt_llm._torch.modules.low_m_gemm import _SplitKGemmRunner

    reached: dict = {}

    def fake_run(a, b_t, bias, out, pdl, tactic):
        reached["called"] = True
        out.fill_(1.0)
        return out

    splitk_module = MagicMock()
    splitk_module.run_splitk_dense = fake_run
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk",
        splitk_module,
    )

    fake_runner = _SplitKGemmRunner(has_bias=False, pdl=False)
    mock_at = MagicMock()
    mock_at.choose_one.return_value = (fake_runner, (64, 8, 4, 6))
    monkeypatch.setattr(_mod, "AutoTuner", MagicMock(get=staticmethod(lambda: mock_at)))

    dispatcher._runner_no_bias = fake_runner
    dispatcher._runner_with_bias = fake_runner
    from tensorrt_llm._torch.autotuner import TuningConfig
    from tensorrt_llm._torch.modules.low_m_gemm import _M_DIM_SPEC

    dispatcher._tuning_config = TuningConfig(
        dynamic_tensor_specs=(_M_DIM_SPEC,), use_cold_l2_cache=True, use_cuda_graph=False
    )

    input_tensor = torch.empty((4, 128), dtype=torch.bfloat16)
    weight = torch.empty((256, 128), dtype=torch.bfloat16)

    with torch.inference_mode():
        output = dispatcher.apply(
            torch.nn.Linear(1, 1), input_tensor, weight, None, force_active=True
        )

    assert output is not None, "force_active=True should bypass LOW_M_GEMM_ACTIVE=False"
    assert reached.get("called"), "split-K kernel was not invoked"


def test_attach_force_survives_a_lazy_init_by_an_ordinary_apply(monkeypatch) -> None:
    """attach(force=True), then a first apply() without force_active (a BF16 Linear call): the
    lazy init keeps the force and builds the runners and the tuning config the race reads."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", False)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    monkeypatch.setattr(LowMGemmDispatcher, "_is_candidate_shape", staticmethod(lambda *_: True))

    module = torch.nn.Linear(128, 256, bias=False)
    dispatcher = LowMGemmDispatcher()
    dispatcher.attach(module, force=True)
    assert not dispatcher._prepared

    def fake_runner(inputs, tactic, bias, out):
        return out.fill_(1.0)

    def choose_one(op, runners, tuning_config, inputs, **kwargs):
        assert tuning_config is not None
        assert all(runner is not None for runner in runners)
        return fake_runner, -1

    mock_at = MagicMock()
    mock_at.choose_one.side_effect = choose_one
    monkeypatch.setattr(_mod, "AutoTuner", MagicMock(get=staticmethod(lambda: mock_at)))

    with torch.inference_mode():
        output = _mod.apply_low_m_gemm(
            module, torch.empty((4, 128), dtype=torch.bfloat16), module.weight, None
        )

    assert dispatcher._force and dispatcher._prepared
    assert output is not None and mock_at.choose_one.call_count == 1


@torch.inference_mode()
def test_single_cta_k_fp8_race(monkeypatch) -> None:
    """single_cta_k races the warp-MMA tactics without split-K alone (own runner id); an untuned shape takes the
    heuristic tactic, so the fused user always gets one."""
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    monkeypatch.setattr(_mod.low_m_mma_gemm, "warp_mma_supported", lambda: True)
    dispatcher = LowMGemmDispatcher()
    dispatcher._init_runners()
    plain, single = dispatcher._fp8_runners[True][1], dispatcher._fp8_runners_single_cta_k[True][0]
    assert dispatcher._fp8_runners_single_cta_k[True] == [single]
    assert single.unique_id() != plain.unique_id()

    tactics = [(16, 2, 1, 0, 1), (8, 4, 2, 0, 1), (8, 2, 4, 1, 1)]
    monkeypatch.setattr(_mod, "_warp_mma_tactics", lambda *args, **kwargs: tactics)
    x = torch.empty((7, 4096), dtype=torch.bfloat16)
    w = torch.empty((1024, 4096), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1,), dtype=torch.float32)
    assert single.get_valid_tactics([x, w], None) == [(16, 2, 1, 0, 1)]
    assert plain.get_valid_tactics([x, w], None) == tactics

    mock_at = MagicMock(is_tuning_mode=False)
    mock_at.choose_one.return_value = (single, (16, 2, 1, 0, 1))
    mock_at.profiling_cache.search_cache.return_value = (False, 0, -1, None)
    monkeypatch.setattr(_mod, "AutoTuner", MagicMock(get=staticmethod(lambda: mock_at)))
    runner, tactic, _ = dispatcher._fp8_choice(
        x, w, scale, scale, torch.bfloat16, single_cta_k=True
    )
    assert mock_at.choose_one.call_args[0][1] == [single] and runner is single
    assert dispatcher.warp_mma_tactic(
        7, w, scale, scale, single_cta_k=True
    ) == _mod.low_m_mma_gemm.default_tactic(7, 1024, 4096)
    assert dispatcher.warp_mma_tactic(7, w, scale, scale) is None


# ---------------------------------------------------------------------------
# _SplitKGemmRunner
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _DirectGemmRunner
# ---------------------------------------------------------------------------


def test_direct_runner_no_tactics_when_bias_present(monkeypatch) -> None:
    """_DirectGemmRunner must return [] when bias is provided."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    from tensorrt_llm._torch.modules.low_m_gemm import _DirectGemmRunner

    direct_module = MagicMock()
    direct_module.default_tactic = MagicMock(return_value=MagicMock())
    direct_module.autotune_tactics = MagicMock(return_value=[])
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_direct",
        direct_module,
    )

    runner = _DirectGemmRunner(pdl=False)
    bias = torch.empty((256,), dtype=torch.bfloat16)
    tactics = runner.get_valid_tactics(
        [torch.empty((4, 128)), torch.empty((128, 256))],
        MagicMock(),
        bias=bias,
    )
    assert tactics == [], "direct runner must return [] for biased calls"
    direct_module.default_tactic.assert_not_called()


def test_direct_runner_tactics_serialisable(monkeypatch) -> None:
    """_DirectGemmRunner tactics are JSON-serialisable (block, outputs, rows) 3-tuples."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    import dataclasses as _dc

    from tensorrt_llm._torch.modules.low_m_gemm import _DirectGemmRunner

    direct_module = MagicMock()
    direct_module.autotune_tactics = lambda m, n, k: []

    @_dc.dataclass(frozen=True)
    class FakeTactic:
        block_size: int = 256
        outputs_per_block: int = 2
        rows_per_block: int = 4

    direct_module.default_tactic = lambda m, n, k: FakeTactic()
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_direct",
        direct_module,
    )

    runner = _DirectGemmRunner(pdl=False)
    tactics = runner.get_valid_tactics(
        [torch.empty((4, 128)), torch.empty((128, 256))],
        MagicMock(),
    )

    assert isinstance(tactics, list) and len(tactics) >= 1
    for t in tactics:
        assert isinstance(t, tuple) and len(t) == 3
        assert all(isinstance(v, int) for v in t)


@_skip_non_sm10x
@torch.inference_mode()
def test_cached_direct_tactic_uses_exact_small_m_and_validates_large_m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-trip exact M=3 and reject an incompatible M=16-bucket tactic."""
    from tensorrt_llm._torch.autotuner import TuningConfig
    from tensorrt_llm._torch.modules.low_m_gemm import (
        _M_DIM_SPEC,
        _M_TUNING_BUCKETS,
        _CuBLASGemmRunner,
        _DirectGemmRunner,
        _SplitKGemmRunner,
    )

    n, k = 256, 8192
    tactics = {3: (256, 2, 3), 10: (256, 2, 8)}
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
    direct = _DirectGemmRunner(pdl=False)
    splitk = _SplitKGemmRunner(has_bias=False, pdl=False)
    cublas = _CuBLASGemmRunner(has_bias=False)
    direct.forward = MagicMock(wraps=direct.forward)
    splitk.forward = MagicMock(wraps=splitk.forward)
    cublas.forward = MagicMock(wraps=cublas.forward)

    tuning_config = TuningConfig(dynamic_tensor_specs=(_M_DIM_SPEC,))
    tuner = _mod.AutoTuner()
    profiles = tuner._optimization_profiles(
        tuning_config,
        [torch.empty((1, k), dtype=torch.bfloat16, device="cuda"), weight.t()],
    )
    assert tuple(int(profile.get_opt_shapes()[0][0]) for profile in profiles) == _M_TUNING_BUCKETS

    custom_op = "test::low_m_exact_cache_round_trip"
    input_shapes = (torch.Size((3, k)), torch.Size((k, n)))
    cache_key = tuner.profiling_cache.get_cache_key(
        custom_op,
        direct,
        input_shapes,
        tuning_config,
        apply_map_to_tuning_buckets=False,
    )
    tuner.profiling_cache[cache_key] = (2, tactics[3], 0.0)
    cache_hit, runner_id, cached_tactic, _ = tuner.profiling_cache.search_cache(
        custom_op,
        [cublas, splitk, direct],
        input_shapes,
        tuning_config,
    )
    assert (cache_hit, runner_id, cached_tactic) == (True, 2, tactics[3])

    dispatcher = LowMGemmDispatcher()
    dispatcher._prepared = True
    dispatcher._direct = direct
    dispatcher._runner_no_bias = splitk
    dispatcher._runner_with_bias = _SplitKGemmRunner(has_bias=True, pdl=False)
    dispatcher._cublas_no_bias = cublas
    dispatcher._cublas_with_bias = _CuBLASGemmRunner(has_bias=True)
    dispatcher._tuning_config = tuning_config

    mock_at = MagicMock()
    mock_at.choose_one.side_effect = lambda _op, _runners, _config, inputs, **_: (
        direct,
        tactics[int(inputs[0].shape[0])],
    )
    monkeypatch.setattr(_mod, "AutoTuner", MagicMock(get=staticmethod(lambda: mock_at)))

    assert all(_M_DIM_SPEC.map_to_tuning_buckets(m) == m for m in range(1, 9))
    assert _M_DIM_SPEC.map_to_tuning_buckets(10) == 16

    module = torch.nn.Linear(1, 1)
    module._low_m_gemm_name = "direct_tactic_cache"
    # M=3 retrieves its exact tactic. M=10 shares the M=16 cache bucket and
    # must reject that bucket's incompatible row-8 direct tactic.
    for m in (3, 10):
        a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        actual = dispatcher.apply(module, a, weight, None, force_active=True)
        torch.testing.assert_close(actual, torch.mm(a, weight.t()), rtol=1e-2, atol=5e-3)

    assert direct.forward.call_args.kwargs["tactic"] == tactics[3]
    assert direct.forward.call_count == 1
    assert cublas.forward.call_args.kwargs["tactic"] == -1
    assert cublas.forward.call_count == 1
    splitk.forward.assert_not_called()


# ---------------------------------------------------------------------------
# _SplitKGemmRunner
# ---------------------------------------------------------------------------


def test_runner_get_valid_tactics_returns_serialisable_tuples(monkeypatch) -> None:
    from tensorrt_llm._torch.modules.low_m_gemm import _SplitKGemmRunner

    runner = _SplitKGemmRunner(has_bias=False, pdl=False)

    splitk_module = MagicMock()
    splitk_module.default_tactic = lambda m, n, k: object()
    splitk_module.autotune_tactics = lambda m, n, k: []
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk",
        splitk_module,
    )

    import dataclasses as _dc

    monkeypatch.setattr(_dc, "astuple", lambda _: (64, 8, 4, 6))

    tactics = runner.get_valid_tactics(
        [torch.empty((4, 128)), torch.empty((128, 256))], MagicMock()
    )

    assert isinstance(tactics, list) and len(tactics) >= 1
    for t in tactics:
        assert isinstance(t, tuple) and len(t) == 4
        assert all(isinstance(v, int) for v in t)


# Small-M FP8 warp-MMA GEMM (CuTe DSL) against a dequantized reference. Its split-output, grouped and
# RoPE variants serve DSpark's TP attention, which test_dspark_cute_dsl_attention.py covers.


@_skip_no_lowm_fp8
@pytest.mark.parametrize("m", [1, 64])
def test_fp8_lowm_matches_dequant_reference(m):
    n, k = 1792, 5120
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(115, 128, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ dequant_mxfp8_weight(w, s).t()
    # BF16 output rounding only: the kernel accumulates the exact dequantized products in FP32.
    output = mxfp8_lowm_linear(x, w, s)
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output.float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())


@_skip_no_lowm_fp8
@pytest.mark.parametrize("m", [1, 16])
def test_fp8_lowm_rms_norm_matches_norm_then_gemm(m):
    """The A RMS norm projects ``rms_norm(x) * gamma`` with the row scale applied in FP32 after
    the MMA; a separate BF16 norm and the same kernel differ by BF16 rounding of A only."""
    n, k, eps = 4096, 1280, 1e-6
    g = torch.Generator(device="cuda").manual_seed(m)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(115, 128, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    x = (torch.randn(m, k, device="cuda", generator=g) * 3).to(torch.bfloat16)
    gamma = (torch.rand(k, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    ref = (normalized * gamma.float()) @ dequant_mxfp8_weight(w, s).t()
    actual = mxfp8_lowm_linear(x, w, s, rms_norm=(gamma, eps))
    assert isinstance(actual, torch.Tensor)
    actual = actual.float()
    torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())
    separate = mxfp8_lowm_linear((normalized * gamma.float()).to(torch.bfloat16), w, s)
    assert isinstance(separate, torch.Tensor)
    separate = separate.float()
    torch.testing.assert_close(actual, separate, rtol=1e-2, atol=1e-2 * ref.abs().max().item())
    # Output RoPE rotates each pair with the row scale on both partners.
    positions = torch.randint(0, 64, (m,), device="cuda", dtype=torch.int32, generator=g)
    rope = (positions, torch.randn(64, 2, 32, device="cuda", generator=g), 128)
    roped = mxfp8_lowm_linear(x, w, s, rms_norm=(gamma, eps), rope=rope)
    assert isinstance(roped, torch.Tensor)
    roped = roped.float()
    separate = mxfp8_lowm_linear((normalized * gamma.float()).to(torch.bfloat16), w, s, rope=rope)
    assert isinstance(separate, torch.Tensor)
    separate = separate.float()
    torch.testing.assert_close(roped, separate, rtol=1e-2, atol=1e-2 * separate.abs().max().item())


@_skip_no_lowm_fp8
@torch.inference_mode()
def test_fp8_lowm_ue8m0_endpoints() -> None:
    """Use known dot products to check each scale decoder independently."""
    k = 512
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((24, k), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.tensor([0, 127, 255], device="cuda", dtype=torch.uint8)
    scales = scales.repeat_interleave(8)[:, None].expand(-1, k // 32).contiguous()
    for options in ((False, False), (True, False)):
        out = mxfp8_lowm_linear(x, w, scales, mma_options=options)
        assert isinstance(out, torch.Tensor)
        assert (out[:, :8] == k * 2.0**-127).all()
        assert (out[:, 8:16] == k).all()
        assert torch.isnan(out[:, 16:]).all()


@_skip_no_lowm_fp8
@torch.inference_mode()
@pytest.mark.parametrize("m", [1, 5, 8])
def test_fp8_lowm_bf16_dequant_and_swap_ab_bitwise(m, monkeypatch):
    """The BF16 weight conversion and, at <= 8 rows, two tiles per CTA with swapped MMA operands give
    the plain kernel's bits (MXFP8 with and without the RMS norm, and the grouped FP8 GEMM)."""
    g = torch.Generator(device="cuda").manual_seed(m)

    def run(options, fn):
        monkeypatch.setattr(_mod, "lowm_mma_options", lambda: options)
        return fn()

    def bits(y):
        return y.view(torch.int16)

    plain, dequant, both = (False, False), (True, False), (True, True)
    n, k, edge = 4096, 1280, 64
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(110, 125, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    # The first output columns take the NaN codes and full-range scale bytes; the rest stay finite.
    w.view(torch.uint8)[: edge // 2, ::97] = 0x7F
    w.view(torch.uint8)[: edge // 4, 1::97] = 0xFF
    s[edge // 2 : edge] = torch.randint(
        0, 256, (edge // 2, k // 32), device="cuda", dtype=torch.uint8, generator=g
    )
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    gamma = (torch.rand(k, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    tiles = 2 if m <= 8 else 1
    for norm in (None, (gamma, 1e-6)):
        ref = run(plain, lambda: mxfp8_lowm_linear(x, w, s, rms_norm=norm))
        assert torch.isfinite(ref[:, edge:]).all()
        assert torch.equal(
            bits(run(dequant, lambda: mxfp8_lowm_linear(x, w, s, rms_norm=norm))), bits(ref)
        )
        swapped = run(both, lambda: mxfp8_lowm_linear(x, w, s, rms_norm=norm, n_tiles=tiles))
        assert torch.equal(bits(swapped), bits(ref))
    # Split outputs whose boundary falls inside a CTA's two tiles.
    split = run(both, lambda: torch.cat(mxfp8_lowm_linear(x, w, s, split_n=1032, n_tiles=tiles), 1))
    assert torch.equal(bits(split), bits(run(plain, lambda: mxfp8_lowm_linear(x, w, s))))

    groups, rank, head_dim, heads = 2, 1024, 512, 8
    depth = heads * head_dim
    wa = (torch.randn(groups * rank, depth, device="cuda", generator=g) * 0.5).to(
        torch.float8_e4m3fn
    )
    sa = torch.exp2(
        torch.randint(-12, -4, (groups * rank // 128, depth // 128), device="cuda", generator=g)
    ).float()
    sa[0, :4] = torch.tensor([0.3, 1.0 + 2**-9, 3e-3, 2.0**-130], device="cuda")
    xa = torch.randn(m, groups * depth, device="cuda", generator=g).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (m,), device="cuda", dtype=torch.int32, generator=g)
    cos_sin = torch.randn(4096, 2, 32, device="cuda", generator=g)
    rope = (positions, cos_sin, head_dim)
    ref = run(plain, lambda: fp8_grouped_lowm(xa, wa, sa, rank, inverse_rope=rope))
    swapped = run(
        both, lambda: fp8_grouped_lowm(xa, wa, sa, rank, inverse_rope=rope, n_tiles=tiles)
    )
    assert torch.equal(bits(swapped), bits(ref))


@_skip_no_lowm_fp8
@torch.inference_mode()
@pytest.mark.parametrize("m", [1, 6, 12, 16])
def test_fp8_lowm_index_query_matches_packed_rope_projection(m):
    """The packed index queries are ``pack_index_queries_split`` of the RoPE'd projection, bit for
    bit, with zero, tiny, huge, NaN and infinite rows."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_index_queries_split,
    )

    n, k = 4096, 1280
    g = torch.Generator(device="cuda").manual_seed(m)
    w, s = torch.ops.trtllm.mxfp8_quantize(
        (torch.randn(n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16), True
    )
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    for row, scale in zip(range(1, m), (0.0, 1e-30, 1e30, float("nan"), float("inf"))):
        x[row] *= scale
    positions = torch.randint(0, 64, (m,), device="cuda", dtype=torch.int32, generator=g)
    cos_sin = torch.randn(64, 2, 32, device="cuda", generator=g)
    query = mxfp8_lowm_linear(x, w, s, rope=(positions, cos_sin, 128), scale_swizzled=True)
    assert isinstance(query, torch.Tensor)
    expected = pack_index_queries_split(query.view(m, n // 128, 128))
    for got, want in zip(mxfp8_lowm_index_query(x, w, s, positions, cos_sin), expected):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (is_blackwell_datacenter() or get_sm_version() == 107),
    reason="the fused shared expert requires SM100, SM103 or SM107",
)
@torch.inference_mode()
@pytest.mark.parametrize("m", [8, 9] if get_sm_version() in (103, 107) else [6])
def test_shared_expert_piece_stores_the_swiglu(m, monkeypatch):
    """The full-TP shared-expert piece's gate_up GEMM stores the clamped SwiGLU: the bits of the
    GEMM, the separate SwiGLU launch and the down GEMM, eagerly and in graph replays."""
    from tensorrt_llm._torch.models.modeling_deepseekv4 import full_tp_shared_expert_forward
    from tensorrt_llm._torch.modules import low_m_gemm
    from tensorrt_llm._torch.modules import swiglu as swiglu_module
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    limit, k, inter = 10.0, 5120, 320
    g = torch.Generator(device="cuda").manual_seed(m * 1000 + inter)

    def weight(n, kk):
        w = (torch.randn(n, kk, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
        s = torch.randint(115, 128, (n, kk // 32), device="cuda", dtype=torch.uint8, generator=g)
        return w, s

    (w13, s13), (w2, s2) = weight(2 * inter, k), weight(k, inter)
    x = torch.empty(m, k, device="cuda", dtype=torch.bfloat16)
    sm103_opt_in = get_sm_version() == 103 and decode_moe.sm103_lowm_moe_supported(x.device)
    fast = sm103_opt_in and m <= 8

    def new_input(scale):
        x.copy_(torch.randn(m, k, device="cuda", generator=g) * scale)
        x[0] *= 16  # past the clamp limit

    mma_options = (True, False) if get_sm_version() == 107 and m <= 8 else None

    def separate():
        gate_up = mxfp8_lowm_linear(x, w13, s13, mma_options=mma_options)
        hidden = swiglu_module.swiglu(gate_up, swiglu_limit=limit)
        return mxfp8_lowm_linear(hidden, w2, s2, mma_options=mma_options)

    def no_swiglu(*args, **kwargs):
        raise AssertionError("the shared expert launched the separate SwiGLU")

    def folded(use_sm103_fast_fc1: bool = False):
        options = []
        fast_calls = []
        orig_fast = getattr(torch.ops.trtllm, "sm103_fast_shared_fc1_swiglu", None)

        def record_mma_options(*args, **kwargs):
            options.append(kwargs.get("mma_options"))
            return mxfp8_lowm_linear(*args, **kwargs)

        def record_fast(*args, **kwargs):
            fast_calls.append(True)
            return orig_fast(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(swiglu_module, "swiglu", no_swiglu)
            patch.setattr(low_m_gemm, "mxfp8_lowm_linear", record_mma_options)
            if orig_fast is not None:
                patch.setattr(torch.ops.trtllm, "sm103_fast_shared_fc1_swiglu", record_fast)
            out = full_tp_shared_expert_forward(
                x, (w13, s13, w2, s2), limit, use_sm103_fast_fc1=use_sm103_fast_fc1
            )
        expect_fast = use_sm103_fast_fc1 and fast
        assert options == ([mma_options] if expect_fast else [mma_options, mma_options])
        assert len(fast_calls) == int(expect_fast)
        return out

    new_input(2)
    assert torch.equal(folded(use_sm103_fast_fc1=False), separate())
    assert torch.equal(folded(use_sm103_fast_fc1=True), separate())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = folded(use_sm103_fast_fc1=sm103_opt_in)
    for scale in (1, 4, 8):
        new_input(scale)
        graph.replay()
        assert torch.equal(out, separate())


def _lowm_call(variant: str, m: int) -> Callable[[], Any]:
    """A small-M MMA GEMM call of ``variant`` on ``m`` rows, as a no-argument function. Calls
    with ``lowm_tiles`` tiles swap their MMA operands at <= 8 rows where the GPU does."""
    g = torch.Generator(device="cuda").manual_seed(m)
    n, k = 512, 1024
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(115, 128, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    positions = torch.randint(0, 64, (m,), device="cuda", dtype=torch.int32, generator=g)
    cos_sin = torch.randn(64, 2, 32, device="cuda", generator=g)
    if variant == "rope":
        return lambda: mxfp8_lowm_linear(x, w, s, rope=(positions, cos_sin, 128))
    if variant == "rms_norm":
        gamma = (torch.rand(k, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
        return lambda: mxfp8_lowm_linear(x, w, s, rms_norm=(gamma, 1e-6), n_tiles=lowm_tiles(n, m))
    if variant == "split_n":
        return lambda: mxfp8_lowm_linear(x, w, s, split_n=128, n_tiles=lowm_tiles(n, m))
    if variant == "swiglu_out":
        return lambda: mxfp8_lowm_linear(x, w, s, swiglu_out_limit=10.0)
    if variant == "index_query":
        ws, ss = torch.ops.trtllm.mxfp8_quantize(
            (torch.randn(n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16), True
        )
        return lambda: mxfp8_lowm_index_query(x, ws, ss, positions, cos_sin)
    if variant == "grouped_inverse_rope":
        groups = 2
        xg = torch.randn(m, groups * k, device="cuda", generator=g).to(torch.bfloat16)
        block = torch.exp2(torch.randint(-3, 3, (n // 128, k // 128), device="cuda", generator=g))
        tiles = lowm_tiles(n, m, n // groups)
        return lambda: fp8_grouped_lowm(
            xg, w, block.float(), n // groups, (positions, cos_sin, 128), n_tiles=tiles
        )
    wb = torch.randn(n, k, device="cuda", generator=g).to(torch.bfloat16)
    return lambda: bf16_lowm_linear(x, wb)


@_skip_no_lowm_fp8
@pytest.mark.parametrize("m", [3, 5, 13, 17, 40, 50])
@pytest.mark.parametrize(
    "variant",
    [
        "rope",
        "rms_norm",
        "split_n",
        "swiglu_out",
        "index_query",
        "grouped_inverse_rope",
        "bf16",
    ],
)
def test_eager_rows_run_the_row_bucket_kernel_bitwise(
    variant: str, m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An eager call runs the kernel of its row bucket on rows padded with an earlier call's, and a
    CUDA graph captured after it runs that kernel without compiling; a decode-graph call runs the
    kernel of its exact rows, which later eager calls reuse. The real rows of all four results carry
    the same bits."""
    kernel_rows = []
    mma_kernel = _mod._mma_kernel
    compiled_mma = _mod._compiled_mma

    def record(m: int, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        fn, rows = mma_kernel(m, *args, **kwargs)
        kernel_rows.append(rows)
        return fn, rows

    monkeypatch.setattr(_mod, "_MMA_SIGNATURES", {})
    monkeypatch.setattr(_mod, "_MMA_BUILT", set())
    monkeypatch.setattr(_mod, "_MMA_ROUTES", {})
    bucket = {3: 3, 5: 5, 13: 16, 17: 32, 40: 48, 50: 64}[m]
    if bucket > m:
        # Leaves other rows in the staging rows this call pads with.
        _lowm_call(variant, bucket - 1)()
    monkeypatch.setattr(_mod, "_mma_kernel", record)
    call = _lowm_call(variant, m)
    eager = call()
    misses = compiled_mma.cache_info().misses
    # A padded call under capture keeps its buffer to the capture, out of the staging cache.
    monkeypatch.setattr(_mod, "_A_STAGING", threading.local())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    assert compiled_mma.cache_info().misses == misses
    assert not _mod._staging_buffers()
    graph.replay()
    torch.cuda.synchronize()
    with flashinfer_mxfp8_decode_graph_capture():
        exact = call()
    reused = call()
    assert kernel_rows == [bucket, bucket, m, m]
    results = [r if isinstance(r, tuple) else (r,) for r in (eager, captured, exact, reused)]
    if variant == "split_n":
        assert [t.shape for t in results[0]] == [(m, 128), (m, 384)]
    if variant == "index_query":
        data, scales = results[0]
        assert data.shape == (m, 4, 64) and data.dtype == torch.int8
        assert scales.shape == (m, 4, 4) and scales.dtype == torch.uint8
    assert len({len(r) for r in results}) == 1
    for outputs in zip(*results):
        for t in outputs:
            assert t.shape == outputs[0].shape and t.shape[0] == m and t.is_contiguous()
            assert torch.equal(t.view(torch.uint8), outputs[0].view(torch.uint8))
    assert len(_mod._MMA_SIGNATURES) == 1


@_skip_no_lowm_fp8
def test_prewarm_compiles_every_row_bucket_of_eager_calls_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prewarm compiles the eleven buckets an eager call did not reach and none of a GEMM that
    only a decode graph ran. Afterwards no eager row count compiles, and eager calls of the decode
    graph's row count run its exact kernel."""
    compiled_mma = functools.lru_cache(maxsize=None)(_mod._compiled_mma.__wrapped__)
    monkeypatch.setattr(_mod, "_compiled_mma", compiled_mma)
    monkeypatch.setattr(_mod, "_MMA_SIGNATURES", {})
    monkeypatch.setattr(_mod, "_MMA_BUILT", set())
    monkeypatch.setattr(_mod, "_MMA_ROUTES", {})

    def rows(m: int) -> torch.Tensor:
        return torch.zeros(m, 512, device="cuda", dtype=torch.bfloat16)

    eager_w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    graph_w = torch.randn(72, 512, device="cuda").to(torch.bfloat16)
    bf16_lowm_linear(rows(3), eager_w)
    with flashinfer_mxfp8_decode_graph_capture():
        bf16_lowm_linear(rows(3), graph_w)
    assert compiled_mma.cache_info().misses == 2
    assert _mod.prewarm_mma_row_buckets() == (11, 1)
    assert compiled_mma.cache_info().misses == 13
    for m in range(1, 65):
        bf16_lowm_linear(rows(m), eager_w)
    bf16_lowm_linear(rows(3), graph_w)
    assert compiled_mma.cache_info().misses == 13
    bf16_lowm_linear(rows(13), graph_w)
    assert compiled_mma.cache_info().misses == 14


@_skip_no_lowm_fp8
def test_prewarm_stops_at_the_bucket_that_holds_the_most_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a row bound, the prewarm compiles the buckets up to the first one that holds it."""
    compiled_mma = functools.lru_cache(maxsize=None)(_mod._compiled_mma.__wrapped__)
    monkeypatch.setattr(_mod, "_compiled_mma", compiled_mma)
    for name, fresh in (("_MMA_SIGNATURES", {}), ("_MMA_BUILT", set()), ("_MMA_ROUTES", {})):
        monkeypatch.setattr(_mod, name, fresh)
    w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    bf16_lowm_linear(torch.zeros(3, 512, device="cuda", dtype=torch.bfloat16), w)
    assert _mod.prewarm_mma_row_buckets(8) == (7, 1)
    assert _mod.prewarm_mma_row_buckets(20) == (2, 1)
    assert _mod.prewarm_mma_row_buckets() == (2, 1)
    assert compiled_mma.cache_info().misses == 12


@_skip_no_lowm_fp8
def test_a_bucket_route_yields_to_an_exact_kernel_built_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An eager call that compiles its bucket's kernel while another thread builds the exact one
    leaves later eager calls of its row count on the exact kernel."""
    for name, fresh in (("_MMA_SIGNATURES", {}), ("_MMA_BUILT", set()), ("_MMA_ROUTES", {})):
        monkeypatch.setattr(_mod, name, fresh)
    compiled_mma = _mod._compiled_mma
    compiling_bucket, exact_built = threading.Event(), threading.Event()

    def bucket_after_exact(rows: int, *args: Any, **kwargs: Any) -> Any:
        if rows == 16:
            compiling_bucket.set()
            assert exact_built.wait(timeout=60)
        return compiled_mma(rows, *args, **kwargs)

    monkeypatch.setattr(_mod, "_compiled_mma", bucket_after_exact)
    w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    x = torch.randn(13, 512, device="cuda").to(torch.bfloat16)
    eager = threading.Thread(target=bf16_lowm_linear, args=(x, w))
    eager.start()
    try:
        assert compiling_bucket.wait(timeout=60)
        with flashinfer_mxfp8_decode_graph_capture():
            bf16_lowm_linear(x, w)
    finally:
        exact_built.set()
        eager.join(timeout=60)
    routes = [r for (m, _, graph), (_, r) in _mod._MMA_ROUTES.items() if m == 13 and not graph]
    assert routes == [13]


@_skip_no_lowm_fp8
def test_padded_calls_run_in_and_out_of_inference_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """A padded call's staging buffer is a normal tensor: calls in and out of inference mode both
    write it, and both match the exact-row kernel."""
    for name, fresh in (
        ("_A_STAGING", threading.local()),
        ("_MMA_SIGNATURES", {}),
        ("_MMA_BUILT", set()),
    ):
        monkeypatch.setattr(_mod, name, fresh)
    monkeypatch.setattr(_mod, "_MMA_ROUTES", {})
    w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    x = torch.randn(13, 512, device="cuda").to(torch.bfloat16)
    with torch.inference_mode():
        inside = bf16_lowm_linear(x, w)
    outside = bf16_lowm_linear(x, w)
    with flashinfer_mxfp8_decode_graph_capture():
        exact = bf16_lowm_linear(x, w)
    assert torch.equal(inside, exact) and torch.equal(outside, exact)


@_skip_no_lowm_fp8
def test_padded_calls_keep_the_staging_buffer_out_of_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A padded call copies its rows detached: the staging buffer it reuses never joins the autograd
    graph of an input that requires gradients."""
    for name, fresh in (
        ("_A_STAGING", threading.local()),
        ("_MMA_SIGNATURES", {}),
        ("_MMA_BUILT", set()),
        ("_MMA_ROUTES", {}),
    ):
        monkeypatch.setattr(_mod, name, fresh)
    w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    with torch.enable_grad():
        for _ in range(2):
            x = torch.randn(13, 512, device="cuda").to(torch.bfloat16).requires_grad_()
            bf16_lowm_linear(x, w)
    (buf,) = _mod._staging_buffers().values()
    assert not buf.requires_grad and buf.grad_fn is None


@_skip_no_lowm_fp8
def test_padded_calls_of_two_threads_on_one_stream_keep_their_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each host thread pads into its own staging buffer: a padded call that another thread submits
    to the same stream between this call's copy and its launch cannot overwrite this launch's rows."""
    for name, fresh in (
        ("_A_STAGING", threading.local()),
        ("_MMA_SIGNATURES", {}),
        ("_MMA_BUILT", set()),
        ("_MMA_ROUTES", {}),
    ):
        monkeypatch.setattr(_mod, name, fresh)
    w = torch.randn(64, 512, device="cuda").to(torch.bfloat16)
    x = {name: torch.randn(13, 512, device="cuda").to(torch.bfloat16) for name in "AB"}
    expected = {name: bf16_lowm_linear(x[name], w) for name in "AB"}
    mma_kernel = _mod._mma_kernel
    copied, submitted = threading.Event(), threading.Event()

    def launch_after_the_other_submits(m: int, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        fn, rows = mma_kernel(m, *args, **kwargs)
        if threading.current_thread().name != "A":
            return fn, rows

        def launch(*launch_args: Any, **launch_kwargs: Any) -> Any:
            copied.set()
            assert submitted.wait(timeout=60)
            return fn(*launch_args, **launch_kwargs)

        return launch, rows

    monkeypatch.setattr(_mod, "_mma_kernel", launch_after_the_other_submits)
    out = {}
    a = threading.Thread(target=lambda: out.update(A=bf16_lowm_linear(x["A"], w)), name="A")
    a.start()
    try:
        assert copied.wait(timeout=60)
        out["B"] = bf16_lowm_linear(x["B"], w)
    finally:
        submitted.set()
        a.join(timeout=60)
    torch.cuda.synchronize()
    assert torch.equal(out["A"], expected["A"]) and torch.equal(out["B"], expected["B"])


@_skip_no_lowm_fp8
def test_prewarm_keeps_going_past_a_failed_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bucket that fails to compile is reported and left to its first call; the other buckets of
    its GEMM and the other GEMMs still compile."""
    compiled_mma = _mod._compiled_mma

    def flaky(rows: int, *args: Any, **kwargs: Any) -> Any:
        if rows == 16 and args[0] == 64:
            raise RuntimeError("no compiler")
        return compiled_mma(rows, *args, **kwargs)

    monkeypatch.setattr(_mod, "_compiled_mma", flaky)
    for name, fresh in (("_MMA_SIGNATURES", {}), ("_MMA_BUILT", set()), ("_MMA_ROUTES", {})):
        monkeypatch.setattr(_mod, name, fresh)
    x = torch.zeros(3, 512, device="cuda", dtype=torch.bfloat16)
    for n in (64, 72):
        bf16_lowm_linear(x, torch.randn(n, 512, device="cuda").to(torch.bfloat16))
    with patch.object(_mod.logger, "warning") as warning:
        assert _mod.prewarm_mma_row_buckets() == (2 * 11 - 1, 2)
    warning.assert_called_once()
    for signature in _mod._MMA_SIGNATURES:
        for rows in _mod._MMA_ROW_BUCKETS:
            failed = rows == 16 and signature[0][0] == 64
            assert ((rows, signature) in _mod._MMA_BUILT) is not failed


@_skip_no_lowm_fp8
def test_cute_views_are_reused_per_tensor_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base tensor's CuTe view is exported once per host thread and reused by that thread; another
    thread, new storage, a view, or a dead tensor does not reuse it. A thread's cache goes with the
    thread while the tensor lives on."""
    monkeypatch.setattr(_mod, "_CUTE_VIEWS", threading.local())
    t = torch.zeros(8, 64, device="cuda", dtype=torch.bfloat16)
    first = _mod._cute_view(t)
    assert _mod._cute_view(t) is first
    other = []

    def use_in_worker(u: torch.Tensor) -> None:
        other.extend((_mod._cute_view(u), _mod._cute_view(u), weakref.ref(_mod._views())))

    worker = threading.Thread(target=use_in_worker, args=(t,))
    worker.start()
    worker.join()
    assert other[0] is other[1] and other[0] is not first
    worker_cache = other[2]
    other.clear()
    gc.collect()
    assert worker_cache() is None
    t.data = torch.zeros(8, 64, device="cuda", dtype=torch.bfloat16)
    assert _mod._cute_view(t) is not first
    assert _mod._cute_view(t[:4]) is not _mod._cute_view(t[:4])
    key = id(t)
    del t
    gc.collect()
    assert key not in _mod._views()


# ---------------------------------------------------------------------------
# Race timing
# ---------------------------------------------------------------------------


class _HostDeviceCostRunner(TunableRunner):
    """Returns its input after ``host_s`` of host work and a ``cycles`` device sleep."""

    def __init__(self, name: str, host_s: float, cycles: int) -> None:
        self.name, self.host_s, self.cycles = name, host_s, cycles

    def unique_id(self) -> tuple:
        return (self.name,)

    def get_valid_tactics(self, inputs, profile, **kwargs):
        return [0]

    def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
        time.sleep(self.host_s)
        torch.cuda._sleep(self.cycles)
        return inputs[0]


@_skip_no_cuda
@pytest.mark.parametrize("pdl", ["1", "0"])
@torch.inference_mode()
def test_race_times_device_work_not_host_launch(pdl: str, monkeypatch) -> None:
    """The decode CUDA graphs pay device time only, so the race times inside a CUDA graph, PDL on or off: a
    runner with a slow host launch and a short kernel beats one with a fast launch and a longer kernel. Eager
    timing (positive control) picks the other one."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", pdl)
    monkeypatch.setattr(_mod, "LOW_M_GEMM_ACTIVE", True)
    dispatcher = LowMGemmDispatcher()
    dispatcher._init_runners()
    config = dispatcher._tuning_config
    assert config.use_cuda_graph
    # ~2 us vs ~40 us of device sleep at ~1-2 GHz; 2 ms of host time per launch.
    slow_launch = _HostDeviceCostRunner("slow_launch", host_s=2e-3, cycles=2_000)
    slow_kernel = _HostDeviceCostRunner("slow_kernel", host_s=0.0, cycles=60_000)
    x = torch.zeros((4, 128), dtype=torch.bfloat16, device="cuda")
    w_t = torch.zeros((128, 64), dtype=torch.bfloat16, device="cuda")
    tuner = AutoTuner.get()
    winners = {}
    for graph in (True, False):
        tuner.clear_cache()
        with autotune(skip_dynamic_tuning_buckets=True):
            runner, _ = tuner.choose_one(
                f"test::low_m_race_timing_{graph}",
                [slow_kernel, slow_launch],
                dataclasses.replace(config, use_cuda_graph=graph),
                [x, w_t],
            )
        winners[graph] = runner
    tuner.clear_cache()
    assert winners[True] is slow_launch
    assert winners[False] is slow_kernel


@_skip_no_cuda
@pytest.mark.parametrize("rows", [2, 6])
@pytest.mark.parametrize("width", [320, 384])
@torch.inference_mode()
def test_sm103_gate_up_exact(rows, width, monkeypatch) -> None:
    """Compare SM103 gate-up and CuTe after refitting the captured UE8M0 scales."""
    from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import sm103_lowm_moe_supported

    if not sm103_lowm_moe_supported():
        pytest.skip("requires an SM103 build and device")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")

    gen = torch.Generator(device="cuda").manual_seed(704 + rows)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=gen)

    x = rand(rows, 5120).bfloat16()
    w13 = rand(2 * width, 5120).to(torch.float8_e4m3fn)
    scales = torch.randint(
        120, 128, (2 * width, 160), device="cuda", generator=gen, dtype=torch.uint8
    )

    def run():
        native = x.new_empty((rows, width))
        torch.ops.trtllm.sm103_fast_shared_fc1_swiglu(x, w13.view(torch.uint8), scales, 7.0, native)
        cute = mxfp8_lowm_linear(x, w13, scales, swiglu_out_limit=7.0, release_after_wait=True)
        return native, cute

    a, b = run()
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, other = run()
    for _ in range(3):
        x.normal_(generator=gen)
        graph.replay()
        assert torch.equal(output.view(torch.uint8), other.view(torch.uint8))
        assert torch.equal(output, run()[1])

    # A 2^-127 scale on up must survive cancellation between K partitions.
    w = torch.zeros_like(w13, dtype=torch.bfloat16)
    w[:width, 0] = 2
    w[width:, 0], w[width:, 640], w[width:, 1280] = 4, -3, 3
    w13.copy_(w)
    scales[:width].fill_(127)
    scales[width:].zero_()
    x[:, ::640] = 1
    graph.replay()
    assert (output.view(torch.int16) == 0x0161).all()
    assert torch.equal(output, other)


@pytest.mark.cpu_only
def test_shared_tile_round_trip_and_rejection() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.linear import _shared_tile_scale
    from tensorrt_llm._torch.modules.shared_expert_scales import prepare_shared_tiles

    module = SimpleNamespace(shared_expert_refit=True)
    tiny = _shared_tile_scale(module, torch.tensor([[0]], dtype=torch.uint8))
    assert tiny.item() == 2.0**-127
    weight = torch.ones((128, 384)).to(torch.float8_e4m3fn)
    scale = torch.tensor([[tiny.item(), 1.5, 2.0**-8]])
    scale[0, 2] = torch.nextafter(scale[0, 2], torch.tensor(0.0))
    new_w, new_s = prepare_shared_tiles(weight, scale)
    assert new_s[0, 0] == tiny.item()
    assert new_w[0, 0].float() == 1
    assert new_w[0, 128].float() * new_s[0, 1] == 1.5
    assert new_w[0, 256].float() * new_s[0, 2] == 2.0**-8
    assert prepare_shared_tiles(new_w, new_s)[0] is new_w
    huge = torch.full((1, 3), torch.finfo(torch.float32).max)
    zeros = torch.zeros_like(weight)
    assert not prepare_shared_tiles(zeros, huge)[0].float().any()
    with pytest.raises(ValueError, match="Nonfinite"):
        prepare_shared_tiles(weight, torch.full_like(scale, 3.99 * 2**126))
    with pytest.raises(ValueError, match="nonnegative"):
        prepare_shared_tiles(weight, scale.fill_(float("nan")))


@pytest.mark.cpu_only
@pytest.mark.parametrize("scale_first", [False, True])
def test_shared_tile_split_hf_buckets(scale_first) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.linear import (
        FP8BlockScalesLinearMethod,
        _set_weight_scale_block128,
    )
    from tensorrt_llm._torch.modules.shared_expert_scales import prepare_shared_tiles

    module = SimpleNamespace(
        bias=None,
        has_weight_only_quant=False,
        shared_expert_refit=True,
        weight=torch.empty((128, 128), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty((1, 1)),
        weight_scale_block128=torch.empty((1, 1)),
        load_shard=lambda obj, key=None, **kw: obj.get(key) if key else obj,
    )
    method = FP8BlockScalesLinearMethod()
    cached = module.weight_scale_block128
    for scale, expected in (
        (torch.tensor([[1.5]]), 1.5),
        (torch.zeros((1, 1), dtype=torch.uint8), 2.0**-127),
    ):
        buckets = [
            {"weight": torch.ones_like(module.weight, dtype=torch.float32).to(module.weight.dtype)},
            {"weight_scale_inv": scale},
        ]
        if scale_first:
            buckets.reverse()
        for bucket in buckets:
            method.load_weights_vanilla(module, [bucket], allow_partial_loading=True)
        weight, normalized = prepare_shared_tiles(module.weight, module.weight_scale)
        _set_weight_scale_block128(module, normalized)
        assert module.weight_scale_block128 is cached
        assert weight[0, 0].float().item() * cached.item() == expected


@pytest.mark.cpu_only
def test_mxfp8_refit_preserves_captured_scales(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    linear = torch.nn.Linear(64, 8, bias=False)
    linear.weight_scale = torch.zeros((8, 2), dtype=torch.uint8)
    assert _mod.stage_mxfp8_linear_scale(linear, linear.weight_scale) is None
    with torch.inference_mode():
        captured = _mod.mxfp8_linear_scale(linear)
    linear.weight_scale = torch.full((8, 2), 127, dtype=torch.uint8)
    staged = _mod.stage_mxfp8_linear_scale(linear, linear.weight_scale)
    assert staged is not None and staged[0] is captured and staged[1] is linear.weight_scale
    assert not captured.any()
    updated = _mod.mxfp8_linear_scale(linear, refresh=True)
    assert captured is not None and updated is not None
    assert captured.data_ptr() == updated.data_ptr()
    assert torch.equal(captured, linear.weight_scale)

    address = captured.data_ptr()
    before = captured.clone()
    for incompatible in (
        torch.zeros((9, 2), dtype=torch.uint8),
        torch.zeros((8, 2), dtype=torch.float32),
        torch.empty((8, 2), dtype=torch.uint8, device="meta"),
    ):
        linear.weight = torch.nn.Parameter(torch.empty(incompatible.shape[0], 64))
        linear.weight_scale = incompatible
        with pytest.raises(ValueError, match="layout"):
            _mod.mxfp8_linear_scale(linear, refresh=True)
        assert _mod.mxfp8_linear_scale(linear) is captured
        assert captured.data_ptr() == address
        assert torch.equal(captured, before)


@pytest.mark.cpu_only
def test_shared_scale_boundaries() -> None:
    from tensorrt_llm._torch.modules.shared_expert_scales import (
        decode_scales,
        prepare_shared_tiles,
        requantize_shared_block128,
    )

    for limit in (1e40, 1e-50, float("inf")):
        assert not _mod.swiglu_out_supported(
            2, 128, torch.empty((16, 128), dtype=torch.float8_e4m3fn), limit
        )
    codes = torch.arange(255, dtype=torch.uint8)
    expected = torch.exp2(codes.double() - 127)
    assert torch.equal(decode_scales(codes).double(), expected)
    assert torch.equal(decode_scales(codes.view(torch.float8_e8m0fnu)).double(), expected)
    weight = torch.ones((128, 128)).to(torch.float8_e4m3fn)
    q, scale = prepare_shared_tiles(weight, torch.zeros(1, 1))
    assert not q.float().any() and scale.item() == 1.0
    for invalid in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            prepare_shared_tiles(weight, torch.full((1, 1), invalid))
    with pytest.raises(ValueError):
        decode_scales(torch.tensor([255], dtype=torch.uint8))
    with pytest.raises(ValueError, match="rounded"):
        requantize_shared_block128(torch.full((128, 128), torch.finfo(torch.bfloat16).max))
    for value in (2.0**-120, 2.0**-126, 2.0**-127, 2.0**-133):
        q, scale = requantize_shared_block128(torch.full((131, 1), value))
        assert (scale == 2.0**-127).all()
        assert (q.float() * scale[0, 0] == value).all()


@pytest.mark.cpu_only
def test_shared_dummy_scale_initialization() -> None:
    from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
    from tensorrt_llm._torch.pyexecutor.model_loader import initialize_dummy_weights

    moe = DeepseekV4MoE.__new__(DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.shared_experts = torch.nn.Module()
    for key in ("gate_up_proj", "down_proj"):
        proj = torch.nn.Module()
        proj.weight_scale = torch.nn.Parameter(torch.empty(2, 2), requires_grad=False)
        setattr(moe.shared_experts, key, proj)
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _configure_shared_expert_scales
    from tensorrt_llm._torch.modules.linear import FP8BlockScalesLinearMethod

    moe.shared_experts.gate_up_proj.quant_method = FP8BlockScalesLinearMethod()
    _configure_shared_expert_scales(moe)
    assert moe.shared_experts.gate_up_proj.shared_expert_refit is not None
    assert not hasattr(moe.shared_experts.down_proj, "shared_expert_refit")
    initialize_dummy_weights(moe, low=-1.0, high=-0.5)
    assert (moe.shared_experts.gate_up_proj.weight_scale == 1).all()
    assert (moe.shared_experts.down_proj.weight_scale < 0).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("code", [0, 127, 255])
def test_shared_v2_checkpoint_scales(code) -> None:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.shared_expert import (
        SharedExpertFp8,
        load_shared_expert_fp8,
    )

    shared = SharedExpertFp8(128, 128, 7.0)
    weights = {}
    for name in ("w1", "w2", "w3"):
        weights[f"shared_experts.{name}.weight"] = torch.full((128, 128), 2.0).to(
            torch.float8_e4m3fn
        )
        weights[f"shared_experts.{name}.scale"] = torch.full((4, 4), code, dtype=torch.uint8)
    if code == 255:
        with pytest.raises(ValueError, match="finite"):
            load_shared_expert_fp8(shared, weights, "", "cpu")
        return
    load_shared_expert_fp8(shared, weights, "", "cpu")
    expected = 2.0 ** (code - 126)
    assert (shared.w13.float() * shared.s13.repeat_interleave(128, 0) == expected).all()
    assert (shared.w2.float() * shared.s2 == expected).all()

    # A warm-up pass creates inference tensors. A later reload can run outside it.
    with torch.inference_mode():
        gate, down = shared._deep_gemm_scales()
    for key, value in weights.items():
        if key.endswith(".scale"):
            value.fill_(127 if code == 0 else 0)
    load_shared_expert_fp8(shared, weights, "", "cpu")
    assert shared.sf13 is gate and shared.sf2 is down
    # Peak 2 requires 2**-7. Peak 2**-126 uses the scale floor 2**-127.
    expected_code = 120 if code == 0 else 0
    assert (gate == expected_code).all()
    assert (down == expected_code).all()

    def snapshot(tensor: torch.Tensor) -> torch.Tensor:
        # A singleton K axis can be contiguous with non-unit stride. Copy into canonical
        # storage before the byte view, without changing the live DeepGEMM layout.
        return tensor.detach().clone(memory_format=torch.contiguous_format).view(torch.uint8)

    live = [*shared.parameters(), gate, down]
    before = [snapshot(p) for p in live]

    def assert_unchanged() -> None:
        assert shared.sf13 is gate and shared.sf2 is down
        for current, original, previous in zip(
            [*shared.parameters(), gate, down], live, before, strict=True
        ):
            assert current is original
            assert torch.equal(snapshot(current), previous)

    weights["shared_experts.w1.scale"].fill_(126)
    bad = dict(weights)
    bad["shared_experts.w2.weight"] = weights["shared_experts.w2.weight"][:1]
    bad["shared_experts.w2.scale"] = weights["shared_experts.w2.scale"][:1]
    with pytest.raises(ValueError, match="shape"):
        load_shared_expert_fp8(shared, bad, "", "cpu")
    assert_unchanged()
    with patch.object(shared, "sf2", down[:0]):
        with pytest.raises(ValueError, match="layout"):
            load_shared_expert_fp8(shared, weights, "", "cpu")
    assert_unchanged()
    weights["shared_experts.w2.weight"].view(torch.uint8).fill_(127)  # E4M3 NaN
    with pytest.raises(ValueError, match="Nonfinite"):
        load_shared_expert_fp8(shared, weights, "", "cpu")
    assert_unchanged()


@_skip_no_cuda
@pytest.mark.parametrize("scale_first", [False, True])
def test_shared_r128c4_split_refit(monkeypatch, scale_first) -> None:
    """Exercise the SM107 layout on a CUDA device with the real R128c4 packer."""
    from tensorrt_llm._torch.modules import linear

    monkeypatch.setattr(linear, "_fp8_block_scales_uses_cute_dsl_sm107", lambda _: True)
    monkeypatch.setattr(linear, "_uses_fp8_small_m_gemm", lambda _: True)
    module = torch.nn.Module()
    module.shared_expert_refit = True
    module.has_weight_only_quant = False
    module.bias = None
    module.load_shard = lambda obj, key=None, **kw: obj.get(key) if key else obj
    module.rebuild_tensor_metadata = {}
    method = linear.FP8BlockScalesLinearMethod()
    addresses = None
    for code in (0, 127):
        module.weight = torch.nn.Parameter(
            torch.empty(128, 128, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        module.weight_scale = torch.nn.Parameter(torch.empty(1, 1), requires_grad=False)
        buckets = [
            {"weight": torch.full((128, 128), 2.0).to(module.weight.dtype)},
            {"weight_scale_inv": torch.tensor([[code]], dtype=torch.uint8)},
        ]
        for bucket in reversed(buckets) if scale_first else buckets:
            method.load_weights_vanilla(module, [bucket], allow_partial_loading=True)
        method.transform_weights(module)
        tiles = module.weight_scale_block128
        current = [x.data_ptr() for x in (module.weight, module.weight_scale, tiles)]
        if addresses is not None:
            assert addresses == current
        addresses = current
        assert torch.equal(module.weight_scale, torch.full_like(module.weight_scale, code))
        assert tiles.item() == 2.0 ** (code - 127)
        assert (module.weight.float() * tiles).sum(1)[0].item() == 2.0 ** (code - 119)


@pytest.mark.cpu_only
def test_shared_inference_refit() -> None:
    from tensorrt_llm._torch.modules.linear import _set_weight_scale_block128
    from tensorrt_llm._torch.modules.shared_expert_scales import prepare_shared_tiles

    linear = torch.nn.Module()
    weight = torch.ones(128, 128).to(torch.float8_e4m3fn)
    with torch.inference_mode():
        _, scale = prepare_shared_tiles(weight, torch.tensor([[1.5]]))
        _set_weight_scale_block128(linear, scale)
    assert scale.is_inference()
    _set_weight_scale_block128(linear, torch.ones(1, 1))
    assert linear.weight_scale_block128 is scale
    assert scale.item() == 1


def _shared_checkpoint(dim, inter):
    ck = {}
    for name in ("w1", "w3", "w2"):
        n, k = (dim, inter) if name == "w2" else (inter, dim)
        ck[name + ".weight"] = torch.full((n, k), 2.0).to(torch.float8_e4m3fn)
        ck[name + ".scale"] = torch.zeros(n // 32, k // 32, dtype=torch.uint8)
    return ck


@pytest.mark.cpu_only
@pytest.mark.parametrize("target", ["default.attention_dp", "dep"])
def test_shared_megamoe_floor(target) -> None:
    from importlib import import_module
    from types import SimpleNamespace

    root = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
    loader = import_module(f"{root}.flash_nvfp4__sm_103__{target}.weights")
    packed = []
    moe = SimpleNamespace(cfg=SimpleNamespace(swiglu_limit=7.0), set_shared=packed.append)
    ck = {"shared_experts." + k: v for k, v in _shared_checkpoint(512, 256).items()}
    loader.load_megamoe_shared(moe, ck, "", "cpu")
    for name in ("fc1", "fc2"):
        assert (packed[0][name + "_weight"].float() == 2).all()
        assert not packed[0][name + "_weight_sf"].any()
    for carrier in (torch.uint8, torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float32):
        for name in ("w1", "w3", "w2"):
            key = f"shared_experts.{name}.scale"
            codes = torch.full_like(ck[key], 120, dtype=torch.uint8)
            codes[0, 0] = 127
            ck[key] = (
                codes.view(carrier)
                if carrier != torch.float32
                else codes.view(torch.float8_e8m0fnu).float()
            )
        loader.load_megamoe_shared(moe, ck, "", "cpu")
        for name in ("fc1_weight", "fc2_weight", "fc1_weight_sf", "fc2_weight_sf"):
            assert torch.equal(
                packed[-1][name].view(torch.uint8), packed[1][name].view(torch.uint8)
            )
    ck["shared_experts.w2.scale"] = torch.full_like(
        ck["shared_experts.w2.scale"], 255, dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="finite"):
        loader.load_megamoe_shared(moe, ck, "", "cpu")
    assert len(packed) == 5


@pytest.mark.cpu_only
@pytest.mark.parametrize("target", ["default.attention_tp", "tep8_moe_tp4_ep2"])
def test_shared_tp_invalid_refit(target) -> None:
    from importlib import import_module

    root = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__"
    loader = import_module(root + target + ".weights")
    model = import_module(root + target + (".core" if target.endswith("tp") else ".modeling"))
    se = model._SharedExpert(512, 1024, 7.0, 8)
    # The 96-column cut crosses a K128 tile. The larger peak on the other side must
    # determine this rank's multiplier too.
    split = model._SharedExpert(128, 768, 7.0, 8)
    cut = _shared_checkpoint(128, 768)
    cut["w2.scale"][:, 3] = 9
    cut["w1.scale"][3] = 9
    loader.load_shared_expert(split, cut, "", "cpu", 8, 0)
    assert split.w2_s[0, 2] == split.w13_s[95, 0] == 2
    assert split.w2[0, 95].float() == split.w13[95, 0].float() == 0.5
    ck = _shared_checkpoint(512, 1024)
    loader.load_shared_expert(se, ck, "", "cpu", 8, 0)
    before = [p.detach().view(torch.uint8).clone() for p in se.parameters()]
    ck["w1.scale"].fill_(127)
    ck["w2.scale"].fill_(255)
    with pytest.raises(ValueError, match="finite"):
        loader.load_shared_expert(se, ck, "", "cpu", 8, 0)
    for p, saved in zip(se.parameters(), before, strict=True):
        assert torch.equal(p.view(torch.uint8), saved)


@pytest.mark.cpu_only
def test_shared_sm120_row_scales() -> None:
    """Check the SM120 row conversion without loading a target-specific CUDA library."""
    from tensorrt_llm._torch.modules.shared_expert_scales import (
        dequant_shared_block32,
        requantize_shared_rows128,
    )

    weight = torch.full((64, 256), 2.0).to(torch.float8_e4m3fn)
    codes = torch.zeros((2, 8), dtype=torch.uint8)
    codes[0, :4] = 127
    codes[1, 4:] = 126
    expected = torch.tensor([[2.0, 2.0**-126], [2.0**-126, 1.0]]).repeat_interleave(32, 0)
    for dtype in (torch.uint8, torch.float8_e8m0fnu):
        dense = dequant_shared_block32(weight, codes.view(dtype))
        q, scales = requantize_shared_rows128(dense)
        assert scales.shape == (64, 2)
        assert torch.equal(
            q.float() * scales.repeat_interleave(128, 1), expected.repeat_interleave(128, 1)
        )


@_skip_no_cuda
@torch.inference_mode()
def test_sm103_fc2_scale_floor() -> None:
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import sm103_lowm_moe_supported

    if not sm103_lowm_moe_supported():
        pytest.skip("requires an SM103 build and device")
    # Width 640 has two K partitions. Their normal partial sums leave a subnormal difference.
    x = torch.ones((2, 640), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((5120, 640), device="cuda", dtype=torch.bfloat16)
    w[:, 0], w[:, 320] = 4, -3
    w = w.to(torch.float8_e4m3fn)
    scales = torch.zeros((5120, 20), device="cuda", dtype=torch.uint8)
    op = torch.ops.trtllm.sm103_fast_shared_fc2_ab
    assert (op(x, w, scales, 40, True).view(torch.int16) == 0x0040).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, w, scales, 40, True)
    x.neg_()
    graph.replay()
    assert (out.view(torch.int16) == -32704).all()


@_skip_no_cuda
@torch.inference_mode()
def test_megamoe_shared_fc12_ue8m0_floor() -> None:
    """Both scale layouts must retain a small FC1 activation through the fused FC2."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights
    from tensorrt_llm._torch.moe.kernels.megamoe_shared_fc12 import run_shared_fc12

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires GB300")
    h = 512
    x = torch.zeros((1, h), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1
    gate_up = torch.zeros(2 * h, h, device="cuda")
    gate_up[0, 0], gate_up[h, 0] = 1, 128
    down = torch.zeros(h, h, device="cuda")
    down[:, 0] = 1
    s13 = torch.ones(2 * h // 128, h // 128, dtype=torch.float32, device="cuda")
    s13[h // 128, 0] = 2.0**-127
    s2 = torch.full((h // 128, h // 128), 2.0**120, dtype=torch.float32, device="cuda")
    for packed in (False, True):

        def projection(w, scale):
            if packed:
                from tensorrt_llm.quantization.utils.fp8_utils import (
                    transform_sf_into_required_layout,
                )

                scale = transform_sf_into_required_layout(scale, *w.shape, recipe=(1, 128, 128))
            return SimpleNamespace(weight=w.to(torch.float8_e4m3fn), weight_scale=scale)

        shared = SimpleNamespace(
            gate_up_proj=projection(gate_up, s13),
            down_proj=projection(down, s2),
            activation=torch.nn.functional.silu,
        )
        params = build_shared_expert_weights(shared, h)
        assert params is not None
        keys = ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf")
        out = run_shared_fc12(
            x,
            *(params[k].unsqueeze(0) for k in keys),
            swiglu_limit=None,
            sm_count=16,
            max_tokens=256,
        )
        # silu(1) * 128 rounds to E4M3 96. The two scale factors give 96 / 128.
        assert torch.equal(out, torch.full_like(x, 0.75))


@pytest.mark.cpu_only
@pytest.mark.parametrize("scale_first", [False, True])
def test_shared_projection_refit(scale_first: bool) -> None:
    """Feed split buckets through Linear. A warm dummy cache is not a loaded checkpoint."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.modeling_deepseekv41 import _configure_shared_expert_scales
    from tensorrt_llm._torch.modules.linear import FP8BlockScalesLinearMethod, Linear, WeightMode
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    def projection(fused: bool) -> Linear:
        proj = Linear.__new__(Linear)
        torch.nn.Module.__init__(proj)
        proj.tp_mode = None
        proj.use_cute_dsl_blockscaling_mm = True
        proj.disable_deep_gemm = False
        proj.round_block_scales_to_ue8m0 = True
        proj._weights_created = proj._weights_transformed = True
        proj.quant_method = FP8BlockScalesLinearMethod()
        mode = WeightMode.FUSED_GATE_UP_LINEAR if fused else WeightMode.VANILLA
        proj.weights_loading_config = SimpleNamespace(weight_mode=mode)
        rows = 256 if fused else 128
        proj.weight = torch.zeros((rows, 128), dtype=torch.float8_e4m3fn)
        proj.weight_scale = torch.ones((rows // 128, 1), dtype=torch.float32)
        if fused:
            proj.fused_weight_shard_indices_mapping = {"gate": (0, 128), "up": (128, 128)}
            with torch.inference_mode():
                proj.weight_scale_block128 = proj.weight_scale.clone()
        return proj

    mlp = torch.nn.Module()
    mlp.shared_experts = torch.nn.Module()
    gu = mlp.shared_experts.gate_up_proj = projection(True)
    down = mlp.shared_experts.down_proj = projection(False)
    _configure_shared_expert_scales(mlp)
    cache = gu.weight_scale_block128
    ptrs = [t.data_ptr() for p in (gu, down) for t in (p.weight, p.weight_scale)]

    def stage(gate: float | None, up: float | None, down_value: float | None) -> None:
        for proj, values in ((gu, (gate, up)), (down, (down_value,))):
            proj.pre_reload_weights()
            batches = [
                [
                    {} if v is None else {"weight": torch.ones(128, 128).to(proj.weight.dtype)}
                    for v in values
                ],
                [
                    {}
                    if v is None
                    else {"weight_scale_inv": torch.tensor([[v]], dtype=torch.float32)}
                    for v in values
                ],
            ]
            for batch in reversed(batches) if scale_first else batches:
                proj.load_weights(batch, allow_partial_loading=True)

    stage(1.0, None, None)
    with pytest.raises(ValueError, match="first shared expert refit"):
        finish_shared_refit(mlp)
    assert not gu.weight.view(torch.uint8).any()
    from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4ForCausalLM
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM

    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = mlp
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41WeightLoader

    loader = DeepseekV41WeightLoader.__new__(DeepseekV41WeightLoader)
    loader.model, loader.is_draft_model, loader._forwarded = model, False, None
    with patch.object(loader, "_load_weights_impl"):
        loader.load_weights({"model.norm.weight": torch.ones(128)}, allow_partial_loading=True)
    with pytest.raises(ValueError, match="first shared expert refit"):
        model.post_load_weights()
    assert "_v41_target_update" not in model.__dict__
    stage(1.5, 2.0, 4.0)
    model._v41_partial_raw_staging = {"leftover": {}}
    with patch.object(DeepseekV4ForCausalLM, "_clear_partial_staging") as clear:
        with pytest.raises(ValueError, match="incomplete staged"):
            model.post_load_weights()
        clear.assert_called_once()
    assert not gu.shared_expert_refit.pending and not down.shared_expert_refit.pending
    assert not gu.weight.view(torch.uint8).any() and not down.weight.view(torch.uint8).any()

    stage(1.5, 2.0, 4.0)

    def check_parent_load() -> None:
        # The parent snapshots full-TP weights here. Stop before unrelated layer setup.
        assert gu.weight[0, 0].float() * cache[0, 0] == 1.5
        assert gu.weight[128, 0].float() * cache[1, 0] == 2.0
        assert down.weight[0, 0].float() * down.weight_scale[0, 0] == 4.0
        raise StopIteration

    with patch.object(DeepseekV4ForCausalLM, "post_load_weights", side_effect=check_parent_load):
        with pytest.raises(StopIteration):
            model.post_load_weights()
    before = gu.weight[128:].view(torch.uint8).clone()
    stage(3.0, None, None)
    finish_shared_refit(mlp)
    assert torch.equal(before, gu.weight[128:].view(torch.uint8))
    assert gu.weight_scale[1].item() == 2.0
    stage(None, 1.5, None)
    finish_shared_refit(mlp)
    assert gu.weight_scale_block128 is cache
    assert torch.equal(cache, gu.weight_scale)
    assert gu.weight[0, 0].float() * cache[0, 0] == 3.0
    assert gu.weight[128, 0].float() * cache[1, 0] == 1.5
    assert down.weight[0, 0].float() * down.weight_scale[0, 0] == 4.0
    assert getattr(down, "weight_scale_block128", None) is None
    assert [t.data_ptr() for p in (gu, down) for t in (p.weight, p.weight_scale)] == ptrs
    stage(4.0, None, 3.0)
    down.load_weights([{"weight_scale_inv": torch.ones(2, 1)}], allow_partial_loading=True)
    with pytest.raises(ValueError, match="one shared expert scale"):
        finish_shared_refit(mlp)
    assert gu.weight[0, 0].float() * cache[0, 0] == 3.0
    stage(5.0, None, None)
    finish_shared_refit(mlp, abort=True)
    gu.load_weights([{"weight_scale": torch.ones(1, 1)}, {}], allow_partial_loading=True)
    with pytest.raises(ValueError, match="Incomplete"):
        finish_shared_refit(mlp)


@pytest.mark.cpu_only
def test_shared_tile_layout_validation() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (
        deep_gemm_weight_scale,
    )
    from tensorrt_llm._torch.modules.linear import _shared_tile_scale

    module = SimpleNamespace(shared_expert_refit=True, weight_scale=torch.empty(2, 2))
    with pytest.raises(ValueError, match="grid"):
        _shared_tile_scale(module, torch.ones(1, 1), 2)
    scales = torch.ones(2, 8, dtype=torch.float32)
    out = torch.zeros(256, 2, dtype=torch.int32)
    with pytest.raises(ValueError, match="layout"):
        deep_gemm_weight_scale(scales, 256, 1024, out=out)
    assert not out.any()


@pytest.mark.cpu_only
def test_shared_projection_packed_full_reload() -> None:
    _check_packed_reload("cpu")


@_skip_no_cuda
def test_shared_r128c4_full_reload() -> None:
    _check_packed_reload("cuda")


def _check_packed_reload(device: str) -> None:
    """A full reload resets transform guards before handing already packed projections to the loader."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.checkpoints.model_hooks import reset_weights_transformed
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _configure_shared_expert_scales
    from tensorrt_llm._torch.modules.linear import FP8BlockScalesLinearMethod, Linear, WeightMode
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    mlp = torch.nn.Module()
    mlp.shared_experts = torch.nn.Module()
    gu = mlp.shared_experts.gate_up_proj = Linear.__new__(Linear)
    torch.nn.Module.__init__(gu)
    gu.tp_mode = None
    gu.use_cute_dsl_blockscaling_mm = False
    gu.disable_deep_gemm = False
    gu._weights_created = gu._weights_transformed = True
    gu.quant_method = FP8BlockScalesLinearMethod()
    gu.weights_loading_config = SimpleNamespace(weight_mode=WeightMode.FUSED_GATE_UP_LINEAR)
    gu.fused_weight_shard_indices_mapping = {"gate": (0, 128), "up": (128, 128)}
    _configure_shared_expert_scales(mlp)
    with torch.inference_mode():
        gu.weight = torch.zeros(256, 1024, dtype=torch.float8_e4m3fn, device=device)
        gu.weight_scale = (
            torch.zeros(2, 256, dtype=torch.int32).T
            if device == "cpu"
            else torch.zeros(256 * 32, dtype=torch.uint8, device=device)
        )
        gu.weight_scale_block128 = torch.ones(2, 8, dtype=torch.float32, device=device)
    packed = gu.weight_scale
    reset_weights_transformed(mlp)
    gate = {"weight": torch.ones(128, 1024).to(gu.weight.dtype), "weight_scale": torch.ones(1, 8)}
    up = {**gate, "weight_scale": torch.full((1, 8), 0.5)}
    gu.load_weights([gate, up])
    finish_shared_refit(mlp)
    gu.transform_weights()
    assert gu.weight_scale is packed
    gate_bytes, up_bytes = packed.chunk(2)
    if device == "cpu":
        assert packed.stride() == (1, 256)
        assert (up_bytes == 0x7E7E7E7E).all()
        unit = 0x7F7F7F7F
    else:
        assert (up_bytes == 126).all()
        unit = 127
    assert (gate_bytes == unit).all()
    gu.pre_reload_weights()
    gu.load_weights(
        [{}, {**gate, "weight_scale": torch.zeros(1, 8, dtype=torch.uint8)}],
        allow_partial_loading=True,
    )
    finish_shared_refit(mlp)
    assert (gate_bytes == unit).all() and not up_bytes.any()
    assert (gu.weight_scale_block128[1] == 2.0**-127).all()


@_skip_no_cuda
def test_shared_fp16_default_dequant() -> None:
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _requantize_dense_stem

    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        q = torch.full((128, 128), 2.0).to(torch.float8_e4m3fn)
        scales = torch.zeros(4, 4, dtype=torch.uint8)
        w, s = _requantize_dense_stem(q, scales, shared_expert=True)
        assert (w.float() == 2).all() and s.item() == 2.0**-127
    finally:
        torch.set_default_dtype(saved)


def _shared_projection_mlp(*, deferred=False, exclude=None, tp=1, rank=0, intermediate=128):
    from tensorrt_llm._torch.configs.deepseekv4 import DeepseekV4Config
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_deepseekv4 import (
        DeepseekV4MoE,
        _make_shared_expert_mlp,
    )
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _configure_shared_expert_scales
    from tensorrt_llm._torch.models.modeling_utils import apply_quant_config_exclude_modules
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    config = ModelConfig(
        pretrained_config=DeepseekV4Config(),
        mapping=Mapping(world_size=tp, rank=rank, tp_size=tp),
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128, exclude_modules=exclude
        ),
        skip_create_weights_in_init=deferred,
    )
    config._frozen = True
    original_quant = config.quant_config
    policies = DeepseekV4MoE._get_shared_expert_projection_quant_configs(config, 0)
    moe = torch.nn.Module()
    moe.shared_experts = _make_shared_expert_mlp(
        GatedMLP,
        config,
        *policies,
        hidden_size=128,
        intermediate_size=intermediate,
        bias=False,
        dtype=torch.bfloat16,
        use_cute_dsl_blockscaling_mm=True,
        reduce_output=False,
    )
    assert config._frozen and config.skip_create_weights_in_init is deferred
    assert config.quant_config is original_quant
    _configure_shared_expert_scales(moe)
    if deferred:
        apply_quant_config_exclude_modules(config, moe.named_modules(prefix="model.layers.0.mlp"))
        for projection in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
            projection.create_weights()
    return moe.shared_experts


@pytest.mark.cpu_only
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("inverse_first", [False, True])
def test_shared_projection_mixed_load(deferred, inverse_first, monkeypatch) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41WeightLoader
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    for attr, value in (("get_sm_version", 103), ("is_sm_100f", True), ("is_sm_120f", False)):
        monkeypatch.setattr(linear, attr, lambda value=value: value)
    shared = _shared_projection_mlp(deferred=deferred, exclude=["*shared_experts.down_proj"])
    gu, down = shared.gate_up_proj, shared.down_proj
    assert gu.shared_expert_refit is not None and down.shared_expert_refit is None
    assert down.weight.dtype == torch.bfloat16 and not hasattr(down, "weight_scale")
    raw = {"layers.0.ffn.shared_experts.w2.weight": torch.ones_like(down.weight)}
    layer = SimpleNamespace(mlp=SimpleNamespace(shared_experts=shared))
    loader = DeepseekV41WeightLoader.__new__(DeepseekV41WeightLoader)
    loader.model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    loader.config = SimpleNamespace(num_hidden_layers=1)
    loader.model_config = SimpleNamespace(pretrained_config=loader.config)
    assert loader._stage_partial_raw_pairs(raw) == raw
    with pytest.raises(ValueError, match="BF16"):
        loader._stage_partial_raw_pairs({"layers.0.ffn.shared_experts.w2.scale": torch.ones(1, 1)})
    # The vanilla BF16 loader normally stages its shard on CUDA before copying.
    with patch.object(linear, "_to_device", side_effect=lambda tensor, device: tensor):
        down.load_weights([{"weight": next(iter(raw.values()))}])
    assert (down.weight == 1).all()
    weight = torch.full((128, 128), 1.125).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="BF16"):
        down.load_weights([{"weight": weight, "weight_scale": torch.ones(1, 1)}])
    assert (down.weight == 1).all()
    gu.weight_scale.fill_(42)
    keys = ["weight_scale", "weight_scale_inv"]
    if inverse_first:
        keys.reverse()
    gate = {"weight": weight, keys[0]: torch.full((1, 1, 1, 1), 1.25)}
    up = {"weight": weight, keys[1]: torch.ones(1, 1)}
    with pytest.raises(ValueError, match="Incomplete"):
        gu.load_weights([gate, {"weight": weight}])
    assert not gu.shared_expert_refit.loaded and (gu.weight_scale == 42).all()
    gu.load_weights([gate, up])
    gu.transform_weights()
    assert gu.weight_scale.flatten().tolist() == [1.25, 1.0]
    ptrs = (gu.weight.data_ptr(), gu.weight_scale.data_ptr())
    gu.load_weights([gate, up])
    finish_shared_refit(shared)
    assert gu.weight[0, 0].float() * gu.weight_scale[0, 0] == 1.40625
    # Alias precedence is independent of checkpoint bucket order.
    for key in keys:
        gu.load_weights([{key: torch.full((1, 1), 2.0 if key.endswith("inv") else 3.0)}, {}], True)
    gu.load_weights([{"weight": weight}, {}], True)
    finish_shared_refit(shared)
    assert gu.weight_scale.flatten().tolist() == [2.0, 1.0]
    for scale in (torch.zeros(1, 1), -torch.zeros(1, 1), torch.zeros(1, 1, dtype=torch.uint8)):
        gu.load_weights([{"weight": weight, "weight_scale": scale}, {}], True)
        finish_shared_refit(shared)
        assert gu.weight_scale[0, 0] == (2**-127 if scale.dtype == torch.uint8 else 0)
    gu.load_weights(
        [
            {"weight": weight, "weight_scale": torch.full((1, 1), torch.finfo(torch.float32).max)},
            {},
        ],
        True,
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        finish_shared_refit(shared)
    assert ptrs == (gu.weight.data_ptr(), gu.weight_scale.data_ptr())


@pytest.mark.cpu_only
def test_shared_projection_scalar_and_first_update() -> None:
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    shared = _shared_projection_mlp(exclude=["*shared_experts.gate_up_proj"])
    down = shared.down_proj
    assert shared.gate_up_proj.shared_expert_refit is None
    finish_shared_refit(shared)  # dummy warm-up
    with pytest.raises(ValueError, match="first shared expert refit"):
        finish_shared_refit(shared, require_loaded=True)
    pair = {
        "weight": torch.ones_like(down.weight, dtype=torch.float32).to(down.weight.dtype),
        "weight_scale_inv": torch.ones(1, 1),
    }
    down.load_weights([{**pair, "input_scale": torch.tensor(4.0)}])
    ptrs = down.input_scale.data_ptr(), down.inv_input_scale.data_ptr()
    for update, expected in (
        ({}, 4.0),
        ({"input_scale": torch.tensor(2.0)}, 2.0),
        (pair, 2.0),
        ({**pair, "input_scale": torch.tensor(8.0)}, 8.0),
    ):
        down.load_weights([update], allow_partial_loading=not bool("weight" in update))
        finish_shared_refit(shared, require_loaded=True)
        assert (down.input_scale.item(), down.inv_input_scale.item()) == (expected, 1 / expected)
        assert ptrs == (down.input_scale.data_ptr(), down.inv_input_scale.data_ptr())
    down.load_weights([{"input_scale": torch.ones(2)}], True)
    with pytest.raises(ValueError, match="layout"):
        finish_shared_refit(shared)
    assert down.input_scale.item() == 8.0


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [0, 1])
def test_shared_projection_global_grid(rank: int) -> None:
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    shared = _shared_projection_mlp(tp=2, rank=rank, intermediate=2304)
    gu = shared.gate_up_proj
    gu.weight_scale.fill_(42)
    for partial in (False, True):
        for bad in ({"weight_scale": torch.ones(10, 1)}, {"weight": torch.ones(1152, 128)}):
            with pytest.raises(ValueError, match="global shared expert"):
                gu.load_weights([bad, {}], allow_partial_loading=partial)
    assert (gu.weight_scale == 42).all()
    lazy = MagicMock()
    lazy.get_shape.return_value = [10, 1, 1, 1]
    with pytest.raises(ValueError, match="global shared expert"):
        gu.load_weights([{"weight_scale_inv": lazy}, {}], allow_partial_loading=True)
    lazy.__getitem__.assert_not_called()
    good = {
        "weight": torch.ones(2304, 128).to(torch.float8_e4m3fn),
        "weight_scale_inv": torch.ones(18, 1, 1, 1),
    }
    # Rank 0 owns rows 0..8. Both ranks must reject a bad value in row 9.
    raw = torch.full((18, 1, 1, 1), 127, dtype=torch.uint8)
    raw[9] = 255
    numeric = torch.ones(18, 1)
    numeric[9] = torch.nan
    for warm in (False, True):
        for alias, grid in (("weight_scale_inv", raw), ("weight_scale", numeric)):
            bad_gate = {"weight": good["weight"], alias: grid}
            with pytest.raises(ValueError, match="finite nonnegative"):
                gu.load_weights([bad_gate, good], allow_partial_loading=warm)
            assert gu.shared_expert_refit.loaded == warm
            assert (gu.weight_scale == 42).all()
            finish_shared_refit(shared, abort=True)
        if not warm:
            gu.load_weights([good, good])
            assert (gu.weight_scale == 1).all()
            gu.weight_scale.fill_(42)

    # Down projects along the other TP axis. A scale-only bucket is validated immediately.
    down = shared.down_proj
    down.load_weights([{"weight": good["weight"].T, "weight_scale": torch.ones(1, 18)}])
    with pytest.raises(ValueError, match="finite nonnegative"):
        down.load_weights([{"weight_scale": numeric.T}], allow_partial_loading=True)
    assert (down.weight_scale == 1).all()
    finish_shared_refit(shared, abort=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("down", [False, True])
def test_shared_projection_global_peak(rank, down, monkeypatch) -> None:
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm._torch.modules.shared_expert_scales import finish_shared_refit

    monkeypatch.setattr(linear, "get_sm_version", lambda: 103)
    monkeypatch.setattr(linear, "is_sm_120f", lambda: False)
    shared = _shared_projection_mlp(tp=2, rank=rank, intermediate=2304)
    proj = shared.down_proj if down else shared.gate_up_proj
    axis = int(down)
    weight = torch.ones((128, 2304) if down else (2304, 128))
    scale = torch.ones((1, 18) if down else (18, 1))
    valid = {"weight": weight.to(torch.float8_e4m3fn), "weight_scale": scale.clone()}
    # Rank 0 sees only finite local products. Both ranks must still reject
    # the bad tile owned by rank 1 before any live buffer is modified.
    weight.select(axis, 9 * 128).fill_(-448)
    scale.flatten()[9] = 2.0**127
    bad = {"weight": weight.to(torch.float8_e4m3fn), "weight_scale": scale}
    proj.weight.view(torch.uint8).zero_()
    proj.weight_scale.fill_(42)
    baseline = (proj.weight.data_ptr(), proj.weight_scale.data_ptr())

    def check_unchanged(value):
        assert baseline == (proj.weight.data_ptr(), proj.weight_scale.data_ptr())
        assert (proj.weight.float() == value).all()
        assert (proj.weight_scale == 42).all()
        assert not proj.shared_expert_refit.pending

    with pytest.raises(ValueError, match="Nonfinite shared expert tile"):
        proj.load_weights([bad] if down else [valid, bad])
    check_unchanged(0)
    assert not proj.shared_expert_refit.loaded
    proj.load_weights([valid] if down else [valid, valid])
    other = {key: value.T for key, value in valid.items()}
    if down:
        shared.gate_up_proj.load_weights([other, other])
    else:
        shared.down_proj.load_weights([other])
    proj.weight_scale.fill_(42)
    for keys in (("weight", "weight_scale"), ("weight_scale", "weight")):
        for key in keys:
            part = {key: bad[key]}
            proj.load_weights([part] if down else [{}, part], allow_partial_loading=True)
        with pytest.raises(ValueError, match="Nonfinite shared expert tile"):
            finish_shared_refit(shared)
        check_unchanged(1)
        assert proj.shared_expert_refit.loaded


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_scale,draft_scale,fuse",
    [
        (1.5, 2**-127, False),
        (1.0, 1.5, False),
        (1.0, 2**-127, True),
        (None, 1.5, False),
        (None, 1.0, True),
    ],
)
def test_shared_projection_draft_fusion(target_scale, draft_scale, fuse) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.models import modeling_deepseekv4
    from tensorrt_llm._torch.models.checkpoints.model_hooks import walk_full_post_load
    from tensorrt_llm._torch.models.modeling_dspark import (
        DSv4DSparkDraftModel,
        DSv4DSparkForCausalLM,
    )
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights

    def layer(fmt, scale):
        def projection(cols):
            return SimpleNamespace(
                weight=torch.zeros(512, cols, dtype=torch.float8_e4m3fn),
                weight_scale=torch.full((4, cols // 128), scale, dtype=torch.float32),
            )

        shared = SimpleNamespace(
            activation=torch.nn.functional.silu,
            gate_up_proj=projection(512),
            down_proj=projection(256),
        )
        backend = MagicMock(spec=MegaMoECuteDsl, combine_format=fmt)
        backend.can_fuse_shared_expert.side_effect = (
            lambda mlp: build_shared_expert_weights(mlp, 512) is not None
        )
        experts = SimpleNamespace(
            backend=backend, num_fused_shared_expert=1, layer_idx=0, fuse_shared_expert=MagicMock()
        )
        backend.decline_shared_expert.side_effect = lambda: setattr(
            experts, "num_fused_shared_expert", 0
        )
        return SimpleNamespace(
            mlp=SimpleNamespace(experts=experts, shared_experts=shared),
            self_attn=torch.nn.Identity(),
        )

    def empty_module(cls):
        module = cls.__new__(cls)
        torch.nn.Module.__init__(module)
        return module

    draft = empty_module(DSv4DSparkDraftModel)
    draft._use_bf16_linear = False
    draft._bind_attn_projections = MagicMock()
    stage = layer("bf16", draft_scale)
    other = layer("16e2m1xbf16", 1.0)
    draft.mtp_layers = [stage, other]
    draft.post_load_weights({})
    for item in draft.mtp_layers:
        item.mlp.experts.fuse_shared_expert.assert_not_called()
        item.mlp.experts.backend.decline_shared_expert.assert_not_called()

    # Rounding during the explicit load must not erase a raw scale veto.
    stage.mlp.shared_experts.gate_up_proj.weight_scale.fill_(1)
    stage.mlp.shared_experts.down_proj.weight_scale.fill_(1)
    group = [stage]
    if target_scale is None:
        # Modeling V2 leaves the draft with independent workspaces.
        host = torch.nn.Module()
    else:
        host = empty_module(modeling_deepseekv4.DeepseekV4ForCausalLM)
        target = layer("bf16", target_scale)
        target.fusion_config = SimpleNamespace()
        host._post_load_decoder_layers = MagicMock(return_value=[target])
        group.append(target)

    host.draft_model = empty_module(DSv4DSparkForCausalLM)
    host.draft_model.dspark_model = draft
    with (
        patch.object(SpecDecOneEngineForCausalLM, "post_load_weights"),
        patch.object(modeling_deepseekv4.logger, "warning") as warn,
    ):
        walk_full_post_load(host)
        draft.post_load_weights()
        assert warn.call_count == int(not fuse)
    for item in group:
        assert (item.mlp.shared_experts is None) == fuse
        assert item.mlp.experts.fuse_shared_expert.call_count == int(fuse)
        assert item.mlp.experts.backend.decline_shared_expert.call_count == int(not fuse)
    assert other.mlp.shared_experts is None
    other.mlp.experts.fuse_shared_expert.assert_called_once()
    other.mlp.experts.backend.decline_shared_expert.assert_not_called()
    draft._bind_attn_projections.assert_called_once()
