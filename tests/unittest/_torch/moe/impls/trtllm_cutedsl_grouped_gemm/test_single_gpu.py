# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL NVFP4 FC1 layouts and FC2 evict-first tuning.

FC1 weights and scales use [gate16, up16] row groups on Rubin and [up64, gate64] on Blackwell.

The FC2 evict-first runner tunes up to ``MoEDecodeOptions.fc2_weights_evict_first_rows``.
When DEP4 warmup reaches that bound, the profiles and cache keys stay unchanged.
"""

from types import SimpleNamespace

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_grouped_gemm._fc1 import (
    FC1_ROWS,
    HIDDEN,
    INTERMEDIATE,
    SF_VEC,
    _raw_fc1,
)

import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops as cute_dsl_custom_ops
from tensorrt_llm._torch.autotuner import AutoTuner, TuningConfig
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.moe.fused_moe import quantization as quant_mod
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    NVFP4CuteDslFusedMoEMethod,
    interleave_gate_and_linear,
    interleave_linear_and_gate,
)
from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf


def _expected_rows(x: torch.Tensor, sm: int) -> torch.Tensor:
    if sm == 107:
        return interleave_gate_and_linear(x, group_size=16, dim=0)
    return interleave_linear_and_gate(x, group_size=64, dim=0)


def _module_namespace(is_gated_activation: bool = True, **extra) -> SimpleNamespace:
    return SimpleNamespace(
        intermediate_size_per_partition=INTERMEDIATE,
        hidden_size=HIDDEN,
        scaling_vector_size=SF_VEC,
        is_gated_activation=is_gated_activation,
        **extra,
    )


def _random_swizzled_scales(num_experts: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (num_experts, FC1_ROWS, HIDDEN // SF_VEC), dtype=torch.uint8, generator=g
    ).view(quant_mod.float4_sf_dtype)


def _expected_scales(dst: torch.Tensor, sm: int) -> torch.Tensor:
    # Mirrors _interleave_w3_w1_weight_scale_cute_dsl with an explicit helper.
    unswizzled = unswizzle_sf(dst.cuda(), FC1_ROWS, HIDDEN).view(FC1_ROWS, HIDDEN // SF_VEC)
    return swizzle_sf(_expected_rows(unswizzled, sm), FC1_ROWS, HIDDEN).view(
        FC1_ROWS, HIDDEN // SF_VEC
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
@pytest.mark.parametrize("sm", [107, 100], ids=["rubin_gate16", "blackwell_up64"])
def test_weight_method_picks_the_interleave_by_sm(monkeypatch, sm):
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: sm)
    method = NVFP4CuteDslFusedMoEMethod()

    raw = _raw_fc1()[0]
    dst = raw.clone()
    method._interleave_w3_w1_weight(dst)
    assert torch.equal(dst, _expected_rows(raw, sm))

    scales = _random_swizzled_scales(1, seed=1)[0]
    dst_sf = scales.clone()
    method._interleave_w3_w1_weight_scale_cute_dsl(_module_namespace(), dst_sf)
    assert torch.equal(
        dst_sf.view(torch.uint8), _expected_scales(scales, sm).cpu().view(torch.uint8)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
@pytest.mark.parametrize("sm", [107, 100], ids=["rubin_gate16", "blackwell_up64"])
def test_eplb_host_mirrors_get_the_same_interleave_as_device_weights(monkeypatch, sm):
    # Online EPLB copies experts into slots from the host mirrors, bypassing
    # process_weights_after_loading, so the mirror hooks must apply the exact
    # permutation the device path applies.
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: sm)
    method = NVFP4CuteDslFusedMoEMethod()
    num_experts = 3

    raw = _raw_fc1(num_experts, seed=2)
    scales = _random_swizzled_scales(num_experts, seed=3)
    module = _module_namespace(
        local_shared_w3_w1_tensors=raw.clone(),
        local_shared_w3_w1_scale_tensors=scales.clone(),
    )
    method._prepare_shared_weights_for_finalization(module)
    method._prepare_shared_weight_scales_for_finalization(module)

    for e in range(num_experts):
        device_w = raw[e].clone()
        method._interleave_w3_w1_weight(device_w)
        assert torch.equal(module.local_shared_w3_w1_tensors[e], device_w)
        assert torch.equal(module.local_shared_w3_w1_tensors[e], _expected_rows(raw[e], sm))

        device_sf = scales[e].clone()
        method._interleave_w3_w1_weight_scale_cute_dsl(_module_namespace(), device_sf)
        assert torch.equal(
            module.local_shared_w3_w1_scale_tensors[e].view(torch.uint8),
            device_sf.view(torch.uint8),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
def test_eplb_hooks_skip_non_gated_modules(monkeypatch):
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: 107)
    method = NVFP4CuteDslFusedMoEMethod()
    raw = _raw_fc1(2, seed=4)
    module = _module_namespace(is_gated_activation=False, local_shared_w3_w1_tensors=raw.clone())
    method._prepare_shared_weights_for_finalization(module)
    assert torch.equal(module.local_shared_w3_w1_tensors, raw)


# Qwen3.5-397B NVFP4 under DEP4.
_DEP4_EXPERTS, _DEP4_TOP_K, _DEP4_LOCAL = 512, 10, 128
_DEP4_HIDDEN, _DEP4_INTERMEDIATE = 4096, 1024
# DEP4 GEN reference: CUDA graphs up to 48 requests x 7 rows (MTP 6) per rank. The evict-first bound is
# those rows x dp_size; the generation-only autotuner warmup runs 48 x 7 rows per rank, which the EP4
# dispatch receives from every rank.
_DEP4_BOUND = 48 * 7 * 4
_DEP4_TUNING_TOKENS = 4 * 48 * 7


def _evict_first_runner(
    monkeypatch: pytest.MonkeyPatch, tile_size: int, evict_first: bool, max_tokens: int
) -> "cute_dsl_custom_ops.Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner":
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 103)
    return cute_dsl_custom_ops.Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
        _DEP4_EXPERTS,
        _DEP4_TOP_K,
        _DEP4_LOCAL,
        0,
        tile_size,
        torch.bfloat16,
        weights_evict_first=evict_first,
        weights_evict_first_max_tokens=max_tokens,
    )


def _tuning_helper(tile_size: int) -> cute_dsl_custom_ops.GroupedGemmInputsHelper:
    return cute_dsl_custom_ops.GroupedGemmInputsHelper(
        _DEP4_EXPERTS, _DEP4_TOP_K, _DEP4_LOCAL, 0, tile_size
    )


def _tuning_inputs(tokens: int, tile_size: int) -> list[torch.Tensor]:
    """Shapes of the finalize op's inputs for a call of ``tokens`` tokens (meta tensors: only shapes matter)."""
    rows = _tuning_helper(tile_size).get_max_num_permuted_tokens(tokens)
    meta = dict(device="meta")
    return [
        torch.empty((rows, _DEP4_INTERMEDIATE // 2), **meta),
        torch.empty((_DEP4_LOCAL, _DEP4_HIDDEN, _DEP4_INTERMEDIATE // 2), **meta),
        torch.empty((rows * _DEP4_INTERMEDIATE // 16,), **meta),
        torch.empty((_DEP4_LOCAL, _DEP4_HIDDEN, _DEP4_INTERMEDIATE // 16), **meta),
        torch.empty((_DEP4_LOCAL,), **meta),
        torch.empty((tokens, _DEP4_HIDDEN), **meta),
        torch.empty((rows // tile_size,), **meta),
        torch.empty((rows // tile_size,), **meta),
        torch.empty((rows,), **meta),
        torch.empty((1,), **meta),
        torch.empty((tokens, _DEP4_TOP_K), **meta),
    ]


_ProfileShapes = tuple[tuple[int, ...], ...]


def _tuning_profiles(config: TuningConfig, inputs: list[torch.Tensor]) -> list[_ProfileShapes]:
    # Even with meta tensors, AutoTuner.get() reads the CUDA device name on first use.
    return [p.get_opt_shapes() for p in AutoTuner.get()._optimization_profiles(config, inputs)]


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_evict_first_runner_tunes_up_to_its_bound(
    monkeypatch: pytest.MonkeyPatch, tile_size: int
) -> None:
    helper = _tuning_helper(tile_size)
    evict = _evict_first_runner(monkeypatch, tile_size, True, _DEP4_BOUND).get_tuning_config()
    assert evict.tune_max_num_tokens == helper.get_max_num_permuted_tokens(_DEP4_BOUND)
    # Without the evict-first policy (or a bound) the runner keeps tuning up to the tuning call.
    assert (
        _evict_first_runner(monkeypatch, tile_size, False, _DEP4_BOUND)
        .get_tuning_config()
        .tune_max_num_tokens
        is None
    )
    assert (
        _evict_first_runner(monkeypatch, tile_size, True, 0).get_tuning_config().tune_max_num_tokens
        is None
    )
    # A tuning call below the bound (e.g. fewer warmup tokens than the evict-first rows) still tunes every
    # bucket that a call the runner serves (1..bound tokens) looks up; without the bound the larger ones are
    # missing, so those calls ran the default tactic.
    small = _tuning_inputs(_DEP4_BOUND // 4, tile_size)
    untuned = _evict_first_runner(monkeypatch, tile_size, True, 0).get_tuning_config()
    looked_up = {
        helper.map_to_tuning_buckets(helper.get_max_num_permuted_tokens(t))
        for t in range(1, _DEP4_BOUND + 1)
    }
    tuned = lambda config: {p[0][0] for p in _tuning_profiles(config, small)}  # noqa: E731
    assert looked_up <= tuned(evict)
    assert not looked_up <= tuned(untuned)


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_dep4_reference_tuning_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tile_size: int
) -> None:
    """DEP4 GEN reference: the tuning call is at the evict-first bound, so the bound adds no profile, and every
    runtime call the evict-first runner serves (1..bound tokens) reads the same cache key."""
    assert _DEP4_TUNING_TOKENS == _DEP4_BOUND
    with_bound = _evict_first_runner(monkeypatch, tile_size, True, _DEP4_BOUND).get_tuning_config()
    without = _evict_first_runner(monkeypatch, tile_size, True, 0).get_tuning_config()
    tuning_inputs = _tuning_inputs(_DEP4_TUNING_TOKENS, tile_size)
    assert _tuning_profiles(with_bound, tuning_inputs) == _tuning_profiles(without, tuning_inputs)

    def key(config: TuningConfig, shapes: _ProfileShapes, at_runtime: bool) -> _ProfileShapes:
        return AutoTuner._find_nearest_profile(
            tuple(torch.Size(s) for s in shapes),
            config.dynamic_tensor_specs,
            config.constraint_specs,
            config.tune_max_num_tokens,
            at_runtime,
        )

    # Lookups at runtime (bucketed) ...
    for tokens in range(1, _DEP4_BOUND + 1):
        shapes = tuple(tuple(t.shape) for t in _tuning_inputs(tokens, tile_size))
        assert key(with_bound, shapes, True) == key(without, shapes, True), tokens
    # ... and the keys the tuned profiles are stored under.
    for profile in _tuning_profiles(without, tuning_inputs):
        assert key(with_bound, profile, False) == key(without, profile, False), profile


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
def test_finalize_op_takes_the_bound() -> None:
    schema = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell.default._schema
    assert "weights_evict_first_max_tokens" in [a.name for a in schema.arguments]
