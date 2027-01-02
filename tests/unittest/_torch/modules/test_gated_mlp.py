# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Callable
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules import gated_mlp as gated_mlp_module
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear as _RealLinear
from tensorrt_llm._torch.modules.situ import SituAndMul
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._torch.visual_gen import config as visual_gen_config


def _make_gate_up_proj(
    projected: torch.Tensor,
    *,
    partitioned: bool,
) -> nn.Module:
    gate_up_proj = nn.Module()
    gate_up_proj.has_nvfp4 = True
    gate_up_proj.has_bias = False
    gate_up_proj.partition_plan = SimpleNamespace(enabled=partitioned)
    gate_up_proj.can_use_cute_dsl_nvfp4_swiglu_blackwell = Mock(return_value=not partitioned)
    gate_up_proj.forward = Mock(return_value=projected)
    return gate_up_proj


def _make_down_proj() -> nn.Module:
    down_proj = nn.Module()
    down_proj.has_fp8_qdq = False
    down_proj.has_w4a8_nvfp4_fp8 = False
    # The unfused branch calls ``_can_fuse_swiglu_fp8_quant``, whose first
    # check reads this attribute, so a stand-in without it raises
    # AttributeError before the assertions below are reached.
    down_proj.has_fp8_block_scales = False
    down_proj.forward = Mock(side_effect=lambda value, **kwargs: value + 1)
    return down_proj


@pytest.mark.cpu_only
def test_diffusion_config_without_locality_domain_policy() -> None:
    config = visual_gen_config.DiffusionModelConfig()
    mlp = GatedMLP(
        hidden_size=8,
        intermediate_size=16,
        bias=False,
        dtype=torch.bfloat16,
        config=config,
    )

    assert mlp.gate_up_proj.weight.shape == (32, 8)
    assert mlp.down_proj.weight.shape == (8, 16)
    for projection in (mlp.gate_up_proj, mlp.down_proj):
        assert not projection._locality_domain_policy.enabled
        assert not projection.partition_plan.enabled
        assert projection._locality_domain_weight_shards is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["fp8", "bf16", "nvfp4"])
@pytest.mark.parametrize("batched", [False, True])
def test_shared_gate_up_result_preserves_activation_dispatch(
    monkeypatch: pytest.MonkeyPatch, mode: str, batched: bool
) -> None:
    mlp = GatedMLP(hidden_size=4, intermediate_size=4, bias=False)
    projected = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    if batched:
        projected = projected.unsqueeze(0)
    activated = F.silu(projected[..., :4]) * projected[..., 4:]
    quantized = (activated.reshape(3, 4), torch.ones(3, 1))
    packed = torch.zeros(3, 2, dtype=torch.uint8)
    scales = torch.ones(3, 1)
    fp4_result = Mock()
    down_proj = _make_down_proj()
    down_proj.input_scale = torch.tensor(1.0)
    down_proj.prefers_bf16_swiglu_input = Mock(return_value=mode == "bf16")
    down_proj.forward = Mock(return_value=activated if mode == "bf16" else activated.reshape(3, 4))
    mlp.down_proj = down_proj
    monkeypatch.setattr(mlp, "_can_fuse_swiglu_fp8_quant", lambda: mode != "nvfp4")
    monkeypatch.setattr(mlp, "_can_fuse_swiglu_nvfp4_quant", lambda: mode == "nvfp4")
    activation = Mock(return_value=activated)
    monkeypatch.setattr(mlp, "_apply_activation", activation)
    monkeypatch.setattr(gated_mlp_module, "get_sm_version", lambda: 107)
    fp8_quantize = Mock(return_value=quantized)
    nvfp4_quantize = Mock(return_value=(packed, scales))
    fp4_wrapper = Mock(return_value=fp4_result)
    monkeypatch.setattr(
        torch.ops.trtllm, "silu_and_mul_fp8_quantize_1x128_packed_ue8m0", fp8_quantize
    )
    monkeypatch.setattr(torch.ops.trtllm, "swiglu_nvfp4_quantize", nvfp4_quantize)
    monkeypatch.setattr(gated_mlp_module, "Fp4QuantizedTensor", fp4_wrapper)

    final_params = object()
    mlp.layer_idx = 7
    output = mlp._down_from_gate_up(projected, final_params)

    torch.testing.assert_close(output, activated)
    down_proj.forward.assert_called_once()
    assert down_proj.forward.call_args.kwargs == {
        "all_reduce_params": final_params,
        "layer_idx": 7,
    }
    down_input = down_proj.forward.call_args.args[0]
    if mode == "fp8":
        assert down_input is quantized
        fp8_quantize.assert_called_once()
        torch.testing.assert_close(fp8_quantize.call_args.args[0], projected.reshape(3, 8))
        assert fp8_quantize.call_args.args[1:] == (mlp.swiglu_limit, True)
        activation.assert_not_called()
        nvfp4_quantize.assert_not_called()
    elif mode == "bf16":
        assert down_input is activated
        activation.assert_called_once_with(projected)
        down_proj.prefers_bf16_swiglu_input.assert_called_once()
        fp8_quantize.assert_not_called()
        nvfp4_quantize.assert_not_called()
    else:
        assert down_input is fp4_result
        nvfp4_quantize.assert_called_once()
        torch.testing.assert_close(nvfp4_quantize.call_args.args[0], projected.reshape(3, 8))
        assert nvfp4_quantize.call_args.args[1] is down_proj.input_scale
        fp4_wrapper.assert_called_once()
        assert fp4_wrapper.call_args.args[0].dtype == torch.uint8
        assert fp4_wrapper.call_args.args[1] is scales
        activation.assert_not_called()
        fp8_quantize.assert_not_called()


def test_gate_up_partition_falls_back_to_swiglu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlp = GatedMLP(hidden_size=2, intermediate_size=2, bias=False)
    mlp.use_cute_dsl_blockscaling_mm = True
    projected = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    mlp.gate_up_proj = _make_gate_up_proj(projected, partitioned=True)
    mlp.down_proj = _make_down_proj()

    gate, up = projected.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    swiglu = Mock(side_effect=lambda value, **kwargs: F.silu(value[..., :2]) * value[..., 2:])
    monkeypatch.setattr(gated_mlp_module, "swiglu", swiglu)
    fused_gate_up_swiglu = Mock(side_effect=AssertionError("Blackwell fused op must not run"))
    monkeypatch.setattr(mlp, "_fused_gate_up_swiglu", fused_gate_up_swiglu)

    inputs = torch.tensor([[5.0, 6.0]])
    output = mlp(inputs)

    assert not mlp._can_fuse_gate_up_swiglu()
    mlp.gate_up_proj.forward.assert_called_once_with(inputs)
    # ``GatedMLP`` forwards all three SwiGLU shape parameters on every call;
    # they are None here because this layer is plain SwiGLU.
    swiglu.assert_called_once_with(
        projected, swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None
    )
    mlp.down_proj.forward.assert_called_once()
    down_args, down_kwargs = mlp.down_proj.forward.call_args
    torch.testing.assert_close(down_args[0], activated)
    assert down_kwargs == {"all_reduce_params": None, "layer_idx": None}
    fused_gate_up_swiglu.assert_not_called()
    torch.testing.assert_close(output, activated + 1)


@pytest.mark.parametrize(
    "swiglu_limit, expected",
    [(None, True), (float("inf"), True), (7.0, False)],
)
def test_swiglu_limit_controls_gate_up_fusion_capability(
    swiglu_limit: float | None,
    expected: bool,
) -> None:
    mlp = GatedMLP(
        hidden_size=2,
        intermediate_size=2,
        bias=False,
        swiglu_limit=swiglu_limit,
        use_cute_dsl_blockscaling_mm=True,
    )

    assert mlp.gate_up_proj.use_cute_dsl_nvfp4_swiglu_blackwell is expected


@pytest.mark.parametrize(
    ("activation", "expected"),
    [
        pytest.param(F.silu, True, id="plain-swiglu"),
        pytest.param(lambda value: value, False, id="custom-swiglu-oai"),
    ],
)
def test_activation_controls_fp8_quant_fusion_capability(
    monkeypatch: pytest.MonkeyPatch,
    activation: Callable[[torch.Tensor], torch.Tensor],
    expected: bool,
) -> None:
    mlp = GatedMLP(
        hidden_size=2,
        intermediate_size=2,
        bias=False,
        activation=activation,
    )
    down_proj = nn.Module()
    down_proj.has_fp8_block_scales = True
    down_proj.use_cute_dsl_blockscaling_mm = True
    down_proj.disable_deep_gemm = False
    mlp.down_proj = down_proj
    monkeypatch.setattr(gated_mlp_module, "get_sm_version", lambda: 107)
    monkeypatch.setattr(gated_mlp_module, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", True)

    assert mlp._can_fuse_swiglu_fp8_quant() is expected


@pytest.mark.parametrize(
    ("mlp_kwargs", "expected_enabled"),
    [
        pytest.param({}, False, id="default"),
        pytest.param(
            {"enable_locality_domain_bf16_linear": True},
            True,
            id="explicit-opt-in",
        ),
    ],
)
def test_locality_domain_bf16_linear_opt_in_propagates_to_both_projections(
    monkeypatch: pytest.MonkeyPatch,
    mlp_kwargs: dict[str, bool],
    expected_enabled: bool,
) -> None:
    policy = LocalityDomainPolicy(enabled=True)
    config = ModelConfig(
        use_cute_dsl_bf16_gemm=True,
        locality_domain_policy=policy,
    )
    linear_constructor = Mock(side_effect=[nn.Module(), nn.Module()])
    # GatedMLP.__init__ calls Linear._calc_shard for uneven-TP sharding;
    # the Mock must delegate to the real staticmethod or the arithmetic
    # downstream operates on Mock objects.
    linear_constructor._calc_shard = _RealLinear._calc_shard
    monkeypatch.setattr(gated_mlp_module, "Linear", linear_constructor)

    GatedMLP(
        hidden_size=8,
        intermediate_size=16,
        bias=False,
        dtype=torch.bfloat16,
        config=config,
        **mlp_kwargs,
    )

    assert linear_constructor.call_count == 2
    gate_up_call, down_call = linear_constructor.call_args_list
    assert gate_up_call.args == (8, 32)
    assert down_call.args == (16, 8)
    for projection_call in (gate_up_call, down_call):
        assert projection_call.kwargs["use_cute_dsl_bf16_gemm"] is True
        assert projection_call.kwargs["enable_locality_domain_bf16_linear"] is expected_enabled
        assert projection_call.kwargs["locality_domain_policy"] is policy


def test_deepseek_dense_layer_enables_locality_domain_bf16_mlp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models import modeling_deepseekv3
    from tensorrt_llm.models.modeling_utils import QuantConfig

    policy = LocalityDomainPolicy(enabled=True)
    pretrained_config = SimpleNamespace(
        hidden_size=128,
        moe_intermediate_size=64,
        n_routed_experts=None,
        n_shared_experts=0,
        num_experts_per_tok=1,
        model_type="deepseek_v3",
        first_k_dense_replace=3,
        moe_layer_freq=1,
        intermediate_size=256,
        torch_dtype=torch.bfloat16,
        rms_norm_eps=1e-6,
    )
    config = ModelConfig(
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(),
        skip_create_weights_in_init=True,
        use_cute_dsl_bf16_gemm=True,
        locality_domain_policy=policy,
    )
    monkeypatch.setattr(
        modeling_deepseekv3,
        "DeepseekV3Attention",
        Mock(return_value=nn.Identity()),
    )
    monkeypatch.setattr(
        modeling_deepseekv3,
        "can_access_peer",
        Mock(return_value=False),
    )
    gated_mlp_constructor = Mock(return_value=nn.Identity())
    monkeypatch.setattr(modeling_deepseekv3, "GatedMLP", gated_mlp_constructor)

    modeling_deepseekv3.DeepseekV3DecoderLayer(
        config,
        layer_idx=0,
        aux_stream_dict={AuxStreamType.Attention: None},
    )

    assert gated_mlp_constructor.call_count == 1
    call = gated_mlp_constructor.call_args
    assert call.kwargs["config"] is config
    assert call.kwargs["enable_locality_domain_bf16_linear"] is True


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="needs SM100/SM103/SM107",
)
@pytest.mark.parametrize("rows", [6, 12])
@pytest.mark.parametrize("backend", ["deep_gemm", "cute_dsl", "disable_deep_gemm"])
@torch.inference_mode()
def test_fp8_block_scale_mlp_small_m_matches_deep_gemm(rows, backend):
    """A tuned shared-expert-sized FP8 MLP is at least as close to the exact product as its
    untuned forward."""
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.custom_ops import torch_custom_ops
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    if backend != "deep_gemm" and (
        torch.cuda.get_device_capability() != (10, 7) or not IS_CUTLASS_DSL_RUBIN_AVAILABLE
    ):
        pytest.skip("The CuTe DSL candidate requires Rubin helpers on SM107")
    torch.manual_seed(0)
    hidden, intermediate = 5120, 1152
    config = ModelConfig(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
    )
    mlp = GatedMLP(
        hidden_size=hidden,
        intermediate_size=intermediate,
        bias=False,
        dtype=torch.bfloat16,
        config=config,
        use_cute_dsl_blockscaling_mm=backend == "cute_dsl",
    ).cuda()
    if backend == "disable_deep_gemm":
        for linear in (mlp.gate_up_proj, mlp.down_proj):
            linear.disable_deep_gemm = True

    def block_scaled(out_features, in_features):
        weight = torch.randn(out_features, in_features) * in_features**-0.5
        blocks = weight.view(out_features // 128, 128, in_features // 128, 128)
        scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax((1, 3)) / 448)))
        quantized = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn)
        dequantized = (quantized.double() * scale[:, None, :, None]).view(out_features, in_features)
        return {
            "weight": quantized.view(out_features, in_features),
            "weight_scale_inv": scale,
        }, dequantized.cuda()

    gate, gate_ref = block_scaled(intermediate, hidden)
    up, up_ref = block_scaled(intermediate, hidden)
    down, down_ref = block_scaled(hidden, intermediate)
    mlp.gate_up_proj.load_weights([gate, up])
    mlp.down_proj.load_weights([down])
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        linear.use_fp8_small_m_gemm = True
        linear.post_load_weights()
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    reference = (F.silu(x.double() @ gate_ref.t()) * (x.double() @ up_ref.t())) @ down_ref.t()

    def rms_error(output):
        return (output.double() - reference).square().mean().sqrt().item()

    AutoTuner.get().clear_cache()
    plain = mlp(x)
    with autotune():
        mlp(x)
    cache = AutoTuner.get().profiling_cache
    with patch.object(cache, "search_cache", wraps=cache.search_cache) as cache_search:
        tuned = mlp(x)
    # Whichever kernels win, the tuned forward is at least as close to the exact product.
    assert rms_error(tuned) <= 1.05 * rms_error(plain)

    def activation_group_size(width: int, cache_calls, *, fused_swiglu: bool = False) -> int:
        operation = (
            torch_custom_ops._FP8_BLOCK_SCALE_SWIGLU_GEMM_AUTOTUNED_OP
            if fused_swiglu
            else torch_custom_ops._FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP
        )
        calls = [
            call
            for call in cache_calls
            if call.args[0] == operation and call.args[2][0][-1] == width
        ]
        if calls:
            hit, _, tactic, _ = cache.search_cache(*calls[-1].args, **calls[-1].kwargs)
            if hit:
                return 0 if tactic == 0 else 128
        if not fused_swiglu:
            linear = mlp.gate_up_proj if width == hidden else mlp.down_proj
            if linear.fp8_low_m_gemm.serves(x):
                return 32
        return 128

    def quantized_activation(value: torch.Tensor, group_size: int) -> torch.Tensor:
        blocks = value.float().reshape(rows, -1, group_size)
        scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448)))
        quantized = (blocks / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        return (quantized.double() * scale.double().unsqueeze(-1)).reshape_as(value)

    def check_precision(output, cache_calls):
        gate_group_size = activation_group_size(hidden, cache_calls)
        down_group_size = 0
        if mlp._can_fuse_swiglu_fp8_quant():
            down_group_size = activation_group_size(
                2 * intermediate, cache_calls, fused_swiglu=True
            )
        if not down_group_size:
            down_group_size = activation_group_size(intermediate, cache_calls)
        precision_reference = reference
        if gate_group_size or down_group_size:
            gate_input = quantized_activation(x, gate_group_size) if gate_group_size else x.double()
            gate_product = gate_input @ gate_ref.t()
            up_product = gate_input @ up_ref.t()
            if down_group_size:
                gate_product = gate_product.to(torch.bfloat16).float()
                up_product = up_product.to(torch.bfloat16).float()
            activation_reference = F.silu(gate_product) * up_product
            if down_group_size:
                activation_reference = quantized_activation(
                    activation_reference.to(torch.bfloat16), down_group_size
                )
            precision_reference = activation_reference @ down_ref.t()
        absolute_error = (output.double() - precision_reference).square().mean().sqrt().item()
        limit = 2e-2 * precision_reference.square().mean().sqrt().item()
        assert absolute_error <= limit, (
            f"gate/down activation groups {gate_group_size}/{down_group_size}: "
            f"RMS error {absolute_error:.3e} > {limit:.3e}"
        )
        return gate_group_size, down_group_size

    check_precision(tuned, cache_search.call_args_list)

    tuned_operations = (
        torch_custom_ops._FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP,
        torch_custom_ops._FP8_BLOCK_SCALE_SWIGLU_GEMM_AUTOTUNED_OP,
    )

    def checked_forward(*, expect_cache_miss=False):
        with patch.object(cache, "search_cache", wraps=cache.search_cache) as controlled_search:
            output = mlp(x)
        if expect_cache_miss:
            for call in controlled_search.call_args_list:
                if call.args[0] in tuned_operations:
                    hit, _, _, _ = cache.search_cache(*call.args, **call.kwargs)
                    assert not hit, f"cache-miss control hit a tuned entry for {call.args[0]}"
        return check_precision(output, controlled_search.call_args_list)

    cache_keys = set()
    tactic_overrides = {}
    has_gate_tactic = False
    for call in cache_search.call_args_list:
        operation, runners, shapes, tuning_config = call.args[:4]
        if operation not in tuned_operations:
            continue
        for runner in runners:
            cache_keys.add(cache.get_cache_key(operation, runner, shapes, tuning_config))
        hit, runner_id, _, _ = cache.search_cache(*call.args, **call.kwargs)
        if not hit:
            continue
        cache_key = cache.get_cache_key(operation, runners[runner_id], shapes, tuning_config)
        gate_lookup = shapes[0][-1] == hidden
        has_gate_tactic = has_gate_tactic or gate_lookup
        tactic_overrides[cache_key] = (runner_id, 0 if gate_lookup else -1, 0.0)
    if has_gate_tactic:
        with patch.dict(cache.cache, tactic_overrides):
            assert checked_forward() == (0, 128)
    if cache_keys:
        with patch.dict(cache.cache):
            for cache_key in cache_keys:
                cache.cache.pop(cache_key, None)
            fallback_groups = checked_forward(expect_cache_miss=True)
            assert all(fallback_groups), f"cache-miss activation groups {fallback_groups}"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mlp(x)
    x.copy_(torch.randn_like(x))
    expected = mlp(x)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


class _UnfusedKimiMLP(nn.Module):
    """HF ``KimiMLP`` layout: separate gate/up GEMMs + torch.cat."""

    def __init__(self, hidden_size, intermediate_size, situ_beta, situ_linear_beta, dtype):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.act_fn = SituAndMul(beta=situ_beta, linear_beta=situ_linear_beta)

    def forward(self, x):
        gate_up = torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1)
        return self.down_proj(self.act_fn(gate_up))


def _make_pair(
    hidden_size,
    intermediate_size,
    situ_beta,
    situ_linear_beta,
    device,
    seed=1234,
    *,
    fused_activation=False,
):
    """Unfused reference with random split weights + fused twin via row-concat."""
    torch.manual_seed(seed)
    dtype = torch.bfloat16
    ref = _UnfusedKimiMLP(hidden_size, intermediate_size, situ_beta, situ_linear_beta, dtype).to(
        device
    )
    with torch.no_grad():
        for proj in (ref.gate_proj, ref.up_proj, ref.down_proj):
            proj.weight.copy_(torch.randn_like(proj.weight, dtype=torch.float32) * 0.05)

    fused = GatedMLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        bias=False,
        activation=SituAndMul(
            beta=situ_beta, linear_beta=situ_linear_beta, use_fused_activation=fused_activation
        ),
        dtype=dtype,
        reduce_output=True,
    ).to(device)
    with torch.no_grad():
        # GatedMLP expects the gate projection before the up projection.
        inter = intermediate_size
        fused.gate_up_proj.weight[:inter].copy_(ref.gate_proj.weight)
        fused.gate_up_proj.weight[inter:].copy_(ref.up_proj.weight)
        fused.down_proj.weight.copy_(ref.down_proj.weight)
    return fused, ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
class TestGatedMLPSiTU:
    @pytest.mark.parametrize(
        "situ_beta,situ_linear_beta",
        [
            (4.0, 25.0),  # Kimi K3 defaults
            (1.0, None),  # linear_beta disabled (identity up half)
        ],
        ids=["default", "no_linear_beta"],
    )
    @pytest.mark.parametrize("num_tokens", [1, 500], ids=lambda n: f"tokens{n}")
    def test_fused_gate_up_matches_unfused_reference(
        self, num_tokens: int, situ_beta: float, situ_linear_beta: float | None
    ) -> None:
        device = torch.device("cuda")
        hidden_size, intermediate_size = 512, 384
        fused, ref = _make_pair(hidden_size, intermediate_size, situ_beta, situ_linear_beta, device)

        torch.manual_seed(7)
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device) * 0.5
        out_fused = fused(x)
        out_ref = ref(x)

        assert out_fused.shape == out_ref.shape and out_fused.dtype == out_ref.dtype
        # Identical weights and identical eager activation; the only difference
        # is one [H, 2I] GEMM vs two [H, I] GEMMs (kernel-tactic level).
        torch.testing.assert_close(out_fused, out_ref, rtol=1.6e-2, atol=1e-3)

    def test_gate_up_half_swap_mutation_breaks_accuracy(self) -> None:
        """Check that swapping the gate and up weights breaks agreement with the unfused MLP."""
        device = torch.device("cuda")
        hidden_size, intermediate_size = 512, 384
        fused, ref = _make_pair(hidden_size, intermediate_size, 4.0, 25.0, device)
        torch.manual_seed(13)
        x = torch.randn(64, hidden_size, dtype=torch.bfloat16, device=device) * 0.5
        torch.testing.assert_close(fused(x), ref(x), rtol=1.6e-2, atol=1e-3)
        with torch.no_grad():
            swapped = torch.cat(
                [
                    fused.gate_up_proj.weight[intermediate_size:],
                    fused.gate_up_proj.weight[:intermediate_size],
                ],
                dim=0,
            )
            fused.gate_up_proj.weight.copy_(swapped)

        with pytest.raises(AssertionError):
            torch.testing.assert_close(fused(x), ref(x), rtol=1.6e-2, atol=1e-3)

    @pytest.mark.parametrize(
        "situ_beta,situ_linear_beta",
        [(4.0, 25.0), (1.0, None)],
        ids=["default", "no_linear_beta"],
    )
    def test_gated_mlp_supports_fused_situ(
        self, situ_beta: float, situ_linear_beta: float | None
    ) -> None:
        """Compare fused SiTU with separate gate and up projections."""
        device = torch.device("cuda")
        hidden_size, intermediate_size = 512, 384
        gated, reference = _make_pair(
            hidden_size,
            intermediate_size,
            situ_beta,
            situ_linear_beta,
            device,
            seed=17,
            fused_activation=True,
        )
        x = torch.randn(64, hidden_size, dtype=torch.bfloat16, device=device) * 0.5
        torch.testing.assert_close(gated(x), reference(x), rtol=1.6e-2, atol=1e-3)
