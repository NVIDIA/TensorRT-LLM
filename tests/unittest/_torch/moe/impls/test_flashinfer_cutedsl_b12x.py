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
"""B12x MoE backend gating and dispatch tests."""

import dataclasses
import gc
import inspect
import math
import sys
import types
import weakref
from typing import NoReturn, Optional
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import b12x_refit, quantization
from tensorrt_llm._torch.moe.fused_moe.cutlass import TrtllmCutlassNvfp4Impl
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cute_dsl_b12x import (
    CuteDslB12xFusedMoE,
    FlashinferCutedslNvfp4Impl,
    FlashinferCutedslW4a16Nvfp4Impl,
    _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation,
    b12x_shared_buffers,
)
from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
    MoECommPlan,
    MoEDeployment,
    MoEEnvironment,
    MoEProblem,
    MoERejectReason,
    MoERunContext,
    canonical_quant,
)
from tensorrt_llm._torch.moe.fused_moe.impl_environment import MoEDep
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    NVFP4CuteDslB12xFusedMoEMethod,
    NVFP4CutlassFusedMoEMethod,
)
from tensorrt_llm._torch.moe.fused_moe.routing import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.peft.lora.layer import LoraModuleType
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


# Spelled out rather than read from _SUPPORTED_SM_VERSIONS: deriving the input
# from the value under test hides a narrowing of that set, which is the
# direction that silently drops hardware support.
SUPPORTED_SM = [120, 121]

# (leaf, the one quantization format it admits). Both leaves run the mixin's
# ``can_implement``, so the gates other than the format are tested on one leaf.
B12X_LEAVES = [
    (FlashinferCutedslNvfp4Impl, QuantAlgo.NVFP4),
    (FlashinferCutedslW4a16Nvfp4Impl, QuantAlgo.W4A16_NVFP4),
]
LEAF_IDS = [leaf.__name__ for leaf, _ in B12X_LEAVES]
NVFP4_LEAF = FlashinferCutedslNvfp4Impl


def _deployment(
    sm: int,
    *,
    flashinfer: bool = True,
    ep_size: int = 1,
    tp_size: int = 1,
    use_dp: bool = False,
    parallel_size: Optional[int] = None,
    eplb: bool = False,
    force_dynamic_quantization: bool = False,
    oss_cutlass_moe: bool = True,
) -> MoEDeployment:
    """Declare the machine rather than patching the probes that read it."""
    return MoEDeployment(
        ep_size=ep_size,
        tp_size=tp_size,
        parallel_size=ep_size * tp_size if parallel_size is None else parallel_size,
        use_dp=use_dp,
        num_slots=8,
        eplb_enabled=eplb,
        force_dynamic_quantization=force_dynamic_quantization,
        env=MoEEnvironment(
            sm=sm,
            oss_cutlass_moe=oss_cutlass_moe,
            available_deps=(MoEDep.FLASHINFER.value,) if flashinfer else (),
        ),
    )


def _problem(
    quant_algo=QuantAlgo.NVFP4,
    dtype=torch.bfloat16,
    swiglu_gptoss_style=None,
    intermediate_size: int = 2048,
) -> MoEProblem:
    return MoEProblem(
        quant=canonical_quant(quant_algo),
        dtype_act=dtype,
        hidden_size=2048,
        intermediate_size=intermediate_size,
        num_experts=8,
        top_k=2,
        swiglu_gptoss_style=swiglu_gptoss_style,
    )


@pytest.mark.parametrize("sm_version", [80, 89, 90, 100, 103])
def test_can_implement_rejects_unsupported_sm(sm_version):
    verdict = NVFP4_LEAF.can_implement(_problem(), _deployment(sm_version))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.SM_UNSUPPORTED
    assert f"SM{sm_version}" in verdict.detail


@pytest.mark.parametrize("leaf,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
@pytest.mark.parametrize("sm_version", SUPPORTED_SM)
def test_can_implement_accepts_supported_sm(leaf, quant_algo, sm_version):
    verdict = leaf.can_implement(_problem(quant_algo), _deployment(sm_version))
    assert verdict.eligible
    assert verdict.reject_reason is None


@pytest.mark.parametrize(
    "leaf,rejected_algo",
    [
        (FlashinferCutedslNvfp4Impl, None),
        (FlashinferCutedslNvfp4Impl, QuantAlgo.FP8_BLOCK_SCALES),
        (FlashinferCutedslNvfp4Impl, QuantAlgo.W4A16_NVFP4),
        (FlashinferCutedslW4a16Nvfp4Impl, QuantAlgo.NVFP4),
    ],
)
def test_can_implement_rejects_foreign_quant(leaf, rejected_algo):
    """Each leaf admits one format -- neither answers for the other's."""
    verdict = leaf.can_implement(_problem(rejected_algo), _deployment(120))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.QUANT_UNSUPPORTED


def test_family_name_is_not_an_implementation():
    """``CuteDslB12xFusedMoE`` names both leaves; asking it gives a verdict that
    points at them instead of failing on the format it does not carry."""
    verdict = CuteDslB12xFusedMoE.can_implement(_problem(), _deployment(120))
    assert verdict.reject_reason is MoERejectReason.NOT_AN_IMPL
    assert FlashinferCutedslNvfp4Impl.__name__ in verdict.detail


@pytest.mark.parametrize("alias", [QuantAlgo.NVFP4_AWQ, QuantAlgo.NVFP4_ARC])
def test_nvfp4_leaf_admits_the_calibration_aliases(alias):
    """The format gate compares identities, so an uncanonicalized alias is
    admitted, as the CUTLASS NVFP4 leaf admits it, and shape-gated as NVFP4 is."""
    problem = MoEProblem(quant=alias.value, dtype_act=torch.bfloat16, intermediate_size=2048)
    assert NVFP4_LEAF.can_implement(problem, _deployment(120)).eligible
    # FC1 rows 2 * 1000 are not a multiple of 128.
    unaligned = MoEProblem(quant=alias.value, dtype_act=torch.bfloat16, intermediate_size=1000)
    verdict = NVFP4_LEAF.can_implement(unaligned, _deployment(120))
    assert verdict.reject_reason is MoERejectReason.SHAPE_UNALIGNED


def test_can_implement_rejects_swiglu_gptoss_style():
    verdict = NVFP4_LEAF.can_implement(_problem(swiglu_gptoss_style=True), _deployment(120))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.ACTIVATION_UNSUPPORTED


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float8_e4m3fn])
@pytest.mark.parametrize("leaf,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
def test_can_implement_rejects_unsupported_activation_dtype(leaf, quant_algo, dtype):
    """``B12xMoEWrapper`` reads and writes bfloat16 only, so float16 is turned
    down too, on both leaves: the W4A16 kernel has a float16 path of its own,
    but the wrapper hands it a bfloat16 output buffer."""
    verdict = leaf.can_implement(_problem(quant_algo, dtype=dtype), _deployment(120))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.DTYPE_UNSUPPORTED


def test_can_implement_rejects_missing_flashinfer():
    verdict = NVFP4_LEAF.can_implement(_problem(), _deployment(120, flashinfer=False))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.DEP_MISSING


def test_can_implement_rejects_eplb():
    """EPLB is its own reject class, not a topology one: the machine is fine."""
    verdict = NVFP4_LEAF.can_implement(_problem(), _deployment(120, eplb=True))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.EPLB_UNSUPPORTED


@pytest.mark.parametrize("oss_cutlass_moe", [True, False], ids=["oss", "internal"])
@pytest.mark.parametrize(
    "leaf,quant_algo,eligible",
    [
        pytest.param(FlashinferCutedslNvfp4Impl, QuantAlgo.NVFP4, False, id="nvfp4"),
        pytest.param(FlashinferCutedslW4a16Nvfp4Impl, QuantAlgo.W4A16_NVFP4, True, id="w4a16"),
    ],
)
def test_can_implement_declines_forced_dynamic_quantization(
    leaf, quant_algo, eligible, oss_cutlass_moe
):
    """The NVFP4 decode kernel quantizes against load-time scales, so per-call
    scales would reach only the CUTLASS prefill chunks. Declined on every build,
    for that reason rather than the prefill build gate's. The W4A16 kernel
    quantizes no activation, so the setting asks nothing of it."""
    deployment = _deployment(120, force_dynamic_quantization=True, oss_cutlass_moe=oss_cutlass_moe)
    verdict = leaf.can_implement(_problem(quant_algo), deployment)
    assert verdict.eligible is eligible
    if not eligible:
        assert verdict.reject_reason is MoERejectReason.DYNAMIC_QUANT_UNSUPPORTED
        assert "force_dynamic_quantization" in verdict.detail


def test_can_implement_rejects_expert_parallelism():
    verdict = NVFP4_LEAF.can_implement(_problem(), _deployment(120, ep_size=2))
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.TOPOLOGY_UNSUPPORTED


def test_can_implement_rejects_attention_dp_without_expert_parallelism():
    """moe_tp == tp leaves ep_size at 1, so the EP gate alone would let this in."""
    verdict = NVFP4_LEAF.can_implement(
        _problem(), _deployment(120, ep_size=1, use_dp=True, parallel_size=2)
    )
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.TOPOLOGY_UNSUPPORTED
    assert "attention-DP" in verdict.detail


@pytest.mark.parametrize("leaf,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
@pytest.mark.parametrize(
    "intermediate_size,eligible",
    [pytest.param(256, True, id="aligned"), pytest.param(192, False, id="unaligned")],
)
def test_can_implement_rejects_unaligned_nvfp4_fc1_shard(
    leaf, quant_algo, intermediate_size, eligible
):
    """Both leaves consume the FC1 buffer the CUTLASS NVFP4 loader pads, which
    splits gate/up at the wrong row for an unaligned shard."""
    verdict = leaf.can_implement(
        _problem(quant_algo, intermediate_size=intermediate_size), _deployment(120, tp_size=2)
    )
    assert verdict.eligible is eligible
    if not eligible:
        assert verdict.reject_reason is MoERejectReason.SHAPE_UNALIGNED


def test_nvfp4_decode_applies_the_awq_pre_quant_scale():
    """b12x has no operand for an NVFP4_AWQ pre-quant scale, so a decode chunk
    is scaled before it is handed over, as the CUTLASS prefill path does."""
    moe = object.__new__(FlashinferCutedslNvfp4Impl)
    x = torch.ones(FlashinferCutedslNvfp4Impl._PREFILL_VIA_CUTLASS_THRESHOLD - 1, 4)

    moe.fc31_act_scale = None
    out, out_sf = moe.quantize_input(x)
    assert out is x
    assert out_sf is None

    moe.fc31_act_scale = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out, out_sf = moe.quantize_input(x)
    assert torch.equal(out, x * moe.fc31_act_scale)
    assert out_sf is None


@pytest.mark.parametrize("has_pre_quant_scale", [False, True], ids=["nvfp4", "nvfp4_awq"])
def test_w4a16_applies_the_awq_pre_quant_scale(has_pre_quant_scale):
    """This leaf never quantizes the activation, but an AWQ checkpoint still
    needs its pre-quant scale: it stores ``W / s``, so the weights the b12x
    W4A16 kernel dequantizes expect ``x * s``. ``load_quant_scales`` fills
    ``fc31_act_scale`` from the ``*.pre_quant_scale`` keys without consulting
    ``quant_algo``, so a plain NVFP4 checkpoint leaves it None and the input is
    handed over untouched.

    ``__new__`` without ``__init__``: the real constructor wants a GPU, while
    ``quantize_input`` reads one parameter. Registered the way
    ``create_weights`` does -- the slot as ``None``, then a ``(1, hidden)``
    parameter of the module dtype -- so the ``nn.Module`` parameter lookup and
    the broadcast shape are the production ones.
    """
    hidden_size = 8
    moe = FlashinferCutedslW4a16Nvfp4Impl.__new__(FlashinferCutedslW4a16Nvfp4Impl)
    torch.nn.Module.__init__(moe)
    moe.register_parameter("fc31_act_scale", None)
    pre_quant_scale = None
    if has_pre_quant_scale:
        pre_quant_scale = torch.linspace(0.25, 4.0, hidden_size, dtype=torch.bfloat16).unsqueeze(0)
        moe.register_parameter(
            "fc31_act_scale", torch.nn.Parameter(pre_quant_scale, requires_grad=False)
        )
    x = torch.randn(3, hidden_size, dtype=torch.bfloat16)

    out, out_sf = moe.quantize_input(x)

    assert out_sf is None
    if has_pre_quant_scale:
        torch.testing.assert_close(out, x * pre_quant_scale, rtol=0, atol=0)
    else:
        assert out is x


@pytest.fixture
def fake_b12x_flashinfer(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Capture ``B12xMoEWrapper`` kwargs without building the real wrapper."""
    calls: list[dict[str, object]] = []

    class _FakeB12xWrapper:
        def __init__(self, **kwargs: object) -> None:
            """Record the configuration the production code passes in."""
            self._moe_output = None
            calls.append(kwargs)

    def _convert_sf_to_mma_layout(
        scales: torch.Tensor,
        *,
        m: int,
        k: int,
        num_groups: int,
    ) -> torch.Tensor:
        """Return ``scales`` unchanged; the real swizzle needs a GPU."""
        return scales

    flashinfer = types.ModuleType("flashinfer")
    flashinfer.B12xMoEWrapper = _FakeB12xWrapper
    cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    utils = types.ModuleType("flashinfer.cute_dsl.utils")
    utils.convert_sf_to_mma_layout = _convert_sf_to_mma_layout
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", cute_dsl)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", utils)
    return calls


def _b12x_module(
    *,
    quant_algo: QuantAlgo,
    num_experts: int,
    hidden_size: int,
    logical_intermediate_size: int,
    padded_intermediate_size: int,
    w3_w1_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    fc31_alpha: torch.Tensor,
    fc2_alpha: torch.Tensor,
    fc31_input_scale: torch.Tensor,
    fc2_input_scale: torch.Tensor,
) -> torch.nn.Module:
    """Build the module attributes ``transform_weights`` reads."""

    class _RoutingMethod:
        experts_per_token = 4

    module = torch.nn.Module()
    module.num_experts = num_experts
    module.hidden_size = hidden_size
    module.intermediate_size_per_partition = logical_intermediate_size
    module.moe_max_num_tokens = 8
    module._b12x_shared_buffers = b12x_shared_buffers(None)
    module.routing_method = _RoutingMethod()
    module.activation_type = ActivationType.Swiglu
    module.quant_config = QuantConfig(quant_algo=quant_algo)
    module.w3_w1_weight = torch.empty(
        num_experts,
        2 * padded_intermediate_size,
        hidden_size // 16,
        dtype=torch.int64,
    )
    module.w2_weight = torch.empty(
        num_experts,
        hidden_size,
        padded_intermediate_size // 16,
        dtype=torch.int64,
    )
    module.w3_w1_weight_scale = w3_w1_weight_scale
    module.w2_weight_scale = w2_weight_scale
    module.fc31_alpha = fc31_alpha
    module.fc2_alpha = fc2_alpha
    module.fc31_input_scale = fc31_input_scale
    module.fc2_input_scale = fc2_input_scale
    return module


def test_w4a16_nvfp4_post_load_uses_modelopt_scale_contract(
    fake_b12x_flashinfer: list[dict[str, object]],
) -> None:
    """W4A16 keeps the ModelOpt alpha contract and no FC1 input grid."""
    num_experts = 2
    hidden_size = 128
    logical_intermediate_size = 1856
    padded_intermediate_size = 1920
    module = _b12x_module(
        quant_algo=QuantAlgo.W4A16_NVFP4,
        num_experts=num_experts,
        hidden_size=hidden_size,
        logical_intermediate_size=logical_intermediate_size,
        padded_intermediate_size=padded_intermediate_size,
        w3_w1_weight_scale=torch.ones(
            num_experts,
            2 * padded_intermediate_size,
            hidden_size // 16,
            dtype=torch.float8_e4m3fn,
        ),
        w2_weight_scale=torch.ones(
            num_experts,
            hidden_size,
            padded_intermediate_size // 16,
            dtype=torch.float8_e4m3fn,
        ),
        fc31_alpha=torch.tensor([0.25, 0.5], dtype=torch.float32),
        fc2_alpha=torch.tensor([0.125, 0.25], dtype=torch.float32),
        fc31_input_scale=torch.tensor(2.0, dtype=torch.float32),
        fc2_input_scale=torch.tensor(4.0, dtype=torch.float32),
    )

    with patch.object(NVFP4CutlassFusedMoEMethod, "transform_weights", return_value=None):
        NVFP4CuteDslB12xFusedMoEMethod().transform_weights(module)

    assert fake_b12x_flashinfer
    wrapper_kwargs = fake_b12x_flashinfer[0]
    assert wrapper_kwargs.get("quant_mode") == "w4a16", wrapper_kwargs
    assert wrapper_kwargs["intermediate_size"] == padded_intermediate_size
    weights = module._b12x_weights
    assert weights is not None
    assert weights["fc2_input_scale"] is None
    assert weights["input_global_scale"] is None
    assert torch.equal(
        weights["w1_weight_sf"].float(),
        module.w3_w1_weight_scale.float(),
    )
    assert torch.equal(
        weights["w2_weight_sf"].float(),
        module.w2_weight_scale.float(),
    )
    torch.testing.assert_close(
        weights["w1_alpha"],
        torch.tensor([0.5, 1.0], dtype=torch.float32),
        rtol=1e-6,
        atol=0,
    )
    torch.testing.assert_close(
        weights["w2_alpha"],
        torch.tensor([0.5, 1.0], dtype=torch.float32),
        rtol=1e-6,
        atol=0,
    )


def _e4m3_block_scales(
    shape: tuple[int, ...],
    generator: torch.Generator,
) -> torch.Tensor:
    """Log-normal E4M3 block scales around the issue layer's median (180)."""
    return (
        (torch.randn(shape, generator=generator) * 0.55 + math.log(180.0))
        .exp()
        .clamp(2**-6, 448.0)
        .to(torch.float8_e4m3fn)
    )


def test_nvfp4_post_load_uses_checkpoint_scale_contract(
    fake_b12x_flashinfer: list[dict[str, object]],
) -> None:
    """FC1's grid stays separate from the E4M3 block scales.

    The b12x kernel dequantizes a weight block as
    ``fp4_code * stored_sf * alpha / input_global_scale``. Keeping the
    checkpoint's normalized block scales and passing the FC1 grid as
    ``input_global_scale`` makes ``stored_sf * w1_alpha`` reproduce
    ``sf * weight_scale_2`` up to fp32 rounding.
    """
    num_experts = 2
    hidden_size = 128
    padded_intermediate_size = 1920
    fc1_input_global_scale = torch.tensor(0.0020461310632526875, dtype=torch.float32)
    fc2_input_global_scale = torch.tensor(0.0340401791036129, dtype=torch.float32)
    fc31_input_scale = 1.0 / fc1_input_global_scale
    fc2_input_scale = 1.0 / fc2_input_global_scale
    w1_weight_scale_2 = torch.tensor([2e-5, 1.8e-5], dtype=torch.float32)
    w2_weight_scale_2 = torch.tensor([2e-5, 1.9e-5], dtype=torch.float32)

    generator = torch.Generator().manual_seed(0)
    w1_sf = _e4m3_block_scales(
        (num_experts, 2 * padded_intermediate_size, hidden_size // 16),
        generator,
    )
    w2_sf = _e4m3_block_scales(
        (num_experts, hidden_size, padded_intermediate_size // 16),
        generator,
    )

    module = _b12x_module(
        quant_algo=QuantAlgo.NVFP4,
        num_experts=num_experts,
        hidden_size=hidden_size,
        logical_intermediate_size=padded_intermediate_size,
        padded_intermediate_size=padded_intermediate_size,
        w3_w1_weight_scale=w1_sf.clone(),
        w2_weight_scale=w2_sf.clone(),
        fc31_alpha=w1_weight_scale_2 * fc1_input_global_scale,
        fc2_alpha=w2_weight_scale_2 * fc2_input_global_scale,
        fc31_input_scale=fc31_input_scale,
        fc2_input_scale=fc2_input_scale,
    )
    # The checkpoint has two local experts out of four global experts.
    module.num_experts = 4

    with patch.object(NVFP4CutlassFusedMoEMethod, "transform_weights", return_value=None):
        NVFP4CuteDslB12xFusedMoEMethod().transform_weights(module)

    assert fake_b12x_flashinfer
    wrapper_kwargs = fake_b12x_flashinfer[0]
    assert wrapper_kwargs.get("quant_mode") == "nvfp4", wrapper_kwargs
    assert wrapper_kwargs["num_experts"] == 4
    assert wrapper_kwargs["intermediate_size"] == padded_intermediate_size
    weights = module._b12x_weights
    assert weights is not None
    assert torch.equal(weights["w1_weight_sf"].float(), w1_sf.float())
    assert torch.equal(weights["w2_weight_sf"].float(), w2_sf.float())
    torch.testing.assert_close(
        weights["input_global_scale"],
        (1.0 / module.fc31_input_scale).expand(num_experts),
        rtol=1e-6,
        atol=0,
    )
    assert weights["input_global_scale"].shape == (num_experts,)
    assert weights["input_global_scale"].dtype == torch.float32
    assert weights["input_global_scale"].is_contiguous()
    torch.testing.assert_close(
        weights["fc2_input_scale"],
        1.0 / module.fc2_input_scale,
        rtol=1e-6,
        atol=0,
    )
    torch.testing.assert_close(
        weights["w1_alpha"],
        w1_weight_scale_2,
        rtol=1e-6,
        atol=0,
    )
    torch.testing.assert_close(
        weights["w2_alpha"],
        w2_weight_scale_2 * (1.0 / module.fc2_input_scale),
        rtol=1e-6,
        atol=0,
    )

    assert weights["w1_weight_sf"].float().min() >= 2**-6
    assert weights["w1_weight_sf"].float().max() <= 448.0
    # Folding weight_scale_2 into the block scales would put every one below
    # the E4M3 normal range.
    folded = w1_sf.float() * w1_weight_scale_2.view(-1, 1, 1)
    assert folded.max() < 2**-6


def test_dispatch_rejects_non_tensor():
    """Non-tensor inputs (e.g. Fp4QuantizedTensor) stay on the b12x path
    so the existing ValueError surfaces in quantize_input."""
    moe = object.__new__(FlashinferCutedslNvfp4Impl)
    assert moe._route_to_cutlass(object()) is False


# ---------------------------------------------------------------------------
# run_moe call boundary: each MoERunContext field is honoured or refused
# ---------------------------------------------------------------------------

_DECODE_TOKENS = FlashinferCutedslNvfp4Impl._PREFILL_VIA_CUTLASS_THRESHOLD - 1
_PREFILL_TOKENS = FlashinferCutedslNvfp4Impl._PREFILL_VIA_CUTLASS_THRESHOLD

# (leaf, chunk size, the kernel that chunk reaches): both routes of the NVFP4
# leaf, and the W4A16 leaf, which has only the b12x one.
B12X_ROUTES = [
    pytest.param(FlashinferCutedslNvfp4Impl, _DECODE_TOKENS, "b12x", id="nvfp4-decode"),
    pytest.param(FlashinferCutedslNvfp4Impl, _PREFILL_TOKENS, "cutlass", id="nvfp4-prefill"),
    pytest.param(FlashinferCutedslW4a16Nvfp4Impl, _PREFILL_TOKENS, "b12x", id="w4a16"),
]
B12X_KERNEL_ROUTES = [route for route in B12X_ROUTES if route.values[2] == "b12x"]

_LAYER_IDX = 3


def _moe_lora_params(layer_idx: int) -> dict:
    """``lora_params`` carrying a routed-expert MoE LoRA module for
    ``layer_idx``."""
    module_id = int(LoraModuleType.from_string("moe_h_to_4h"))
    return {
        "num_seqs": 1,
        layer_idx: {module_id: {"adapter_size": None, "weight_pointers": None}},
    }


class _B12xWrapperRecorder:
    """Stands in for ``B12xMoEWrapper``, writing bfloat16 as its kernels do."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.output: Optional[torch.Tensor] = None

    def run(self, *, x, token_selected_experts, token_final_scales, **weights) -> torch.Tensor:
        self.log.append("b12x")
        self.output = torch.zeros(x.shape, dtype=torch.bfloat16)
        return self.output


class _RecordingEvent:
    def __init__(self, log: list) -> None:
        self.log = log

    def wait(self, stream=None) -> None:
        self.log.append("wait")


def _leaf_with_recorded_kernels(
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    log: list,
    monkeypatch,
    *,
    cutlass_contexts: list[MoERunContext] | None = None,
) -> FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl:
    """A leaf whose two kernels -- b12x and the inherited CUTLASS NVFP4
    ``run_moe`` -- only record that they ran.

    ``__new__`` without ``__init__``: the real constructor wants a GPU, while
    ``run_moe`` reads only the layer index, the wrapper and its weights.
    """

    def cutlass_run_moe(self, ctx: MoERunContext, *, workspace=None) -> torch.Tensor:
        log.append("cutlass")
        if cutlass_contexts is not None:
            cutlass_contexts.append(ctx)
        return torch.zeros(ctx.x.shape, dtype=ctx.output_dtype)

    monkeypatch.setattr(TrtllmCutlassNvfp4Impl, "run_moe", cutlass_run_moe)
    leaf = leaf_cls.__new__(leaf_cls)
    leaf.layer_idx = _LAYER_IDX
    leaf.b12x_wrapper = _B12xWrapperRecorder(log)
    leaf._b12x_weights = {}
    return leaf


def _run_context(num_tokens: int, **overrides) -> MoERunContext:
    """What the scheduler hands a served B12x layer: routing already applied,
    no communication strategy, bfloat16 activations."""
    ctx = MoERunContext(
        token_selected_experts=torch.zeros((num_tokens, 2), dtype=torch.int32),
        token_final_scales=torch.ones((num_tokens, 2), dtype=torch.float32),
        x=torch.zeros((num_tokens, 8), dtype=torch.bfloat16),
        x_sf=None,
        output_dtype=torch.bfloat16,
        comm_plan=MoECommPlan(
            input_sf_swizzled=True,
            enable_alltoall=False,
            moe_output=None,
            payload_in_workspace=False,
        ),
    )
    return dataclasses.replace(ctx, **overrides)


@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_ROUTES)
def test_run_moe_hands_back_the_kernel_output_untouched(leaf_cls, num_tokens, kernel, monkeypatch):
    """The served configuration reaches its kernel, and the b12x output comes
    back as the very tensor the wrapper wrote."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)

    out = leaf.run_moe(_run_context(num_tokens, all_rank_num_tokens=[num_tokens]))

    assert log == [kernel]
    if kernel == "b12x":
        assert out is leaf.b12x_wrapper.output


@pytest.mark.parametrize(
    "overrides,error,match",
    [
        pytest.param(
            dict(do_finalize=False), NotImplementedError, "do_finalize=False", id="unfinalized"
        ),
        pytest.param(
            dict(lora_params=_moe_lora_params(_LAYER_IDX)), NotImplementedError, "LoRA", id="lora"
        ),
        pytest.param(
            dict(
                token_selected_experts=None,
                token_final_scales=None,
                router_logits=torch.zeros(1, 8),
            ),
            ValueError,
            "router_logits",
            id="router-logits-only",
        ),
        pytest.param(
            dict(
                comm_plan=MoECommPlan(
                    input_sf_swizzled=True,
                    enable_alltoall=True,
                    moe_output=None,
                    payload_in_workspace=False,
                )
            ),
            NotImplementedError,
            "all-to-all",
            id="alltoall",
        ),
    ],
)
@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_ROUTES)
def test_run_moe_refuses_what_neither_route_honours(
    leaf_cls, num_tokens, kernel, overrides, error, match, monkeypatch
):
    """Neither kernel the leaf runs returns the unfinalized triple, fuses LoRA,
    routes from logits or holds only a slice of the experts, so asking for any
    of these fails before a kernel launches instead of being ignored."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)

    with pytest.raises(error, match=match):
        leaf.run_moe(_run_context(num_tokens, **overrides))
    assert log == []


@pytest.mark.parametrize(
    "lora_params",
    [
        pytest.param({"num_seqs": 1}, id="no-layer-adapters"),
        pytest.param(_moe_lora_params(_LAYER_IDX + 1), id="moe-lora-on-another-layer"),
    ],
)
@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_ROUTES)
def test_run_moe_admits_lora_params_without_moe_lora_on_its_layer(
    leaf_cls, num_tokens, kernel, lora_params, monkeypatch
):
    """``lora_params`` describes every adapter of the forward. Only
    routed-expert LoRA on this layer asks the leaf for something it cannot
    fuse; adapters elsewhere leave its output as it is."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)

    leaf.run_moe(_run_context(num_tokens, lora_params=lora_params))

    assert log == [kernel]


@pytest.mark.parametrize(
    "lora_params",
    [
        pytest.param(_moe_lora_params(_LAYER_IDX), id="moe-lora"),
        pytest.param({"num_seqs": 1}, id="no-layer-adapters"),
    ],
)
@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_ROUTES)
def test_run_moe_refuses_lora_params_when_it_has_no_layer_index(
    leaf_cls, num_tokens, kernel, lora_params, monkeypatch
):
    """``layer_idx`` is what picks this layer's adapters out of ``lora_params``,
    and it defaults to None. A leaf without one cannot tell MoE LoRA from the
    adapters it may ignore, so it refuses every ``lora_params`` -- including the
    one the same leaf admits once it knows which layer it is."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)
    leaf.layer_idx = None

    with pytest.raises(NotImplementedError, match="layer_idx"):
        leaf.run_moe(_run_context(num_tokens, lora_params=lora_params))
    assert log == []


@pytest.mark.parametrize("output_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_KERNEL_ROUTES)
def test_b12x_route_refuses_an_output_dtype_it_cannot_write(
    leaf_cls, num_tokens, kernel, output_dtype, monkeypatch
):
    """``B12xMoEWrapper`` writes bfloat16 and refuses any other
    ``output_dtype`` at construction, so a chunk asking for another one fails
    rather than receiving bfloat16."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)

    with pytest.raises(ValueError, match="bfloat16"):
        leaf.run_moe(_run_context(num_tokens, output_dtype=output_dtype))
    assert log == []


def test_cutlass_route_writes_the_requested_output_dtype(monkeypatch):
    """The NVFP4 prefill route is the CUTLASS op, which writes any
    high-precision dtype; only the b12x route is bound to bfloat16."""
    log = []
    contexts: list[MoERunContext] = []
    leaf = _leaf_with_recorded_kernels(
        FlashinferCutedslNvfp4Impl, log, monkeypatch, cutlass_contexts=contexts
    )
    ctx = _run_context(_PREFILL_TOKENS, output_dtype=torch.float16)
    out = leaf.run_moe(ctx)
    assert log == ["cutlass"]
    assert contexts[0] is ctx
    assert out.dtype == torch.float16

    packed = _run_context(
        _PREFILL_TOKENS, x=torch.zeros((_PREFILL_TOKENS, 4), dtype=torch.uint8), output_dtype=None
    )
    out = leaf.run_moe(packed)
    assert contexts[1] is not packed
    assert contexts[1].output_dtype == out.dtype == torch.bfloat16
    assert packed.output_dtype is None


@pytest.mark.parametrize("leaf_cls,num_tokens,kernel", B12X_ROUTES)
def test_run_moe_joins_the_input_ready_event_before_its_kernel(
    leaf_cls, num_tokens, kernel, monkeypatch
):
    """``x`` may still be written on another stream; no kernel reads it before
    the event the scheduler handed over."""
    log = []
    leaf = _leaf_with_recorded_kernels(leaf_cls, log, monkeypatch)

    leaf.run_moe(_run_context(num_tokens, x_ready_event=_RecordingEvent(log)))

    assert log == ["wait", kernel]


# ---------------------------------------------------------------------------
# flashinfer W4A16 ultra-wide FC2 tile re-validation shim (nvbug 6721561)
# ---------------------------------------------------------------------------

# FC2 problem of Qwen3.6-35B-A3B (N=hidden_size, K=moe_intermediate_size), the
# SM count and opt-in shared memory of the RTX PRO 6000, and that memory minus
# flashinfer's 512-byte reserve: the exact geometry the post-merge failure
# re-pinned.
_QWEN36_FC2 = dict(problem_n=2048, problem_k=512)
_RTX_PRO_6000_SMS = 188
_RTX_PRO_6000_OPTIN_SMEM = 101376
_RTX_PRO_6000_SMEM = _RTX_PRO_6000_OPTIN_SMEM - 512
_ULTRA_FC2 = dict(tile_n=512, tile_k=32, cta_threads=256)


def _flashinfer_w4a16_kernel():
    kernel = pytest.importorskip("flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel")
    if hasattr(kernel, "_ultra_wide_fc2_tile_fits"):
        pytest.skip("installed flashinfer ships the ultra-wide FC2 tile fix; drop the shim")
    return kernel


def _reset_to_stock_validator(kernel, monkeypatch) -> None:
    """Start every test from flashinfer's own validator, whichever test or
    backend construction installed the shim earlier in this process."""
    fits = kernel._candidate_tile_fits
    monkeypatch.setattr(
        kernel, "_candidate_tile_fits", getattr(fits, "_trtllm_upstream_fits", fits)
    )


def _reset_to_pre_fix_validator(kernel: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from a validator that applies the search floor to every tile, as
    flashinfer 0.6.17 to 0.7.1 do, with their signature. Where the installed
    validator exempts forced tiles through ``enforce_search_floor``, that
    validator with the floor always on stands in for them."""
    _reset_to_stock_validator(kernel, monkeypatch)
    stock = kernel._candidate_tile_fits
    if "enforce_search_floor" not in inspect.signature(stock).parameters:
        return

    def pre_fix_fits(
        *,
        problem_n: int,
        problem_k: int,
        cta_m_blocks: int,
        tile_n: int,
        tile_k: int,
        cta_threads: int,
        max_shared_mem: int,
        scale_format: str = "e4m3_k16",
        weight_layout: str = "packed",
        allow_logical_tail: bool = False,
    ) -> bool:
        return stock(
            problem_n=problem_n,
            problem_k=problem_k,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=cta_threads,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            allow_logical_tail=allow_logical_tail,
            enforce_search_floor=True,
        )

    monkeypatch.setattr(kernel, "_candidate_tile_fits", pre_fix_fits)


def _fits(kernel, **overrides) -> bool:
    kwargs = dict(cta_m_blocks=1, max_shared_mem=_RTX_PRO_6000_SMEM, **_QWEN36_FC2, **_ULTRA_FC2)
    kwargs.update(overrides)
    return kernel._candidate_tile_fits(**kwargs)


def test_w4a16_ultra_wide_fc2_shim_accepts_repinned_ultra_tile(monkeypatch):
    kernel = _flashinfer_w4a16_kernel()
    _reset_to_pre_fix_validator(kernel, monkeypatch)
    assert not _fits(kernel), (
        "flashinfer's stock validator accepts the ultra-wide FC2 tile; the shim in "
        "fused_moe_cute_dsl_b12x.py is no longer needed"
    )
    stock_wide_fc2 = _fits(kernel, tile_n=256, tile_k=64)

    assert _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation() is True

    # The failing re-pin now passes ...
    assert _fits(kernel)
    assert _fits(kernel, scale_format="e8m0_k32")
    # ... under the override's own rule: exact N/K tiling and shared-memory fit.
    assert not _fits(kernel, problem_n=2048 + 256)
    assert not _fits(kernel, problem_k=512 + 16)
    assert not _fits(kernel, max_shared_mem=16 * 1024)
    # Everything that is not the ultra-wide FC2 tile still goes to flashinfer.
    assert _fits(kernel, tile_n=256, tile_k=64) is stock_wide_fc2
    assert not _fits(kernel, tile_n=256, tile_k=32, cta_threads=128)
    assert not _fits(kernel, tile_n=512, tile_k=32, cta_threads=128)


def test_w4a16_ultra_wide_fc2_shim_is_idempotent(monkeypatch):
    kernel = _flashinfer_w4a16_kernel()
    _reset_to_pre_fix_validator(kernel, monkeypatch)
    stock = kernel._candidate_tile_fits

    assert _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation() is True
    installed = kernel._candidate_tile_fits
    assert _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation() is True

    assert kernel._candidate_tile_fits is installed
    assert installed._trtllm_upstream_fits is stock


def test_w4a16_ultra_wide_fc2_shim_yields_to_upstream_fix(monkeypatch):
    kernel = _flashinfer_w4a16_kernel()
    _reset_to_pre_fix_validator(kernel, monkeypatch)
    stock = kernel._candidate_tile_fits
    monkeypatch.setattr(kernel, "_ultra_wide_fc2_tile_fits", lambda **_: True, raising=False)

    assert _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation() is False
    assert kernel._candidate_tile_fits is stock


def test_w4a16_ultra_wide_fc2_shim_stands_aside_on_enforce_search_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """flashinfer 0.7.2 re-validates forced tiles with
    ``_candidate_tile_fits(..., enforce_search_floor=False)``; the hook leaves
    that validator in place."""
    kernel = _flashinfer_w4a16_kernel()
    _reset_to_stock_validator(kernel, monkeypatch)
    stock = kernel._candidate_tile_fits
    if "enforce_search_floor" not in inspect.signature(stock).parameters:
        pytest.skip("installed flashinfer predates enforce_search_floor")

    assert _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation() is False
    assert kernel._candidate_tile_fits is stock


def test_w4a16_forced_ultra_wide_fc2_tile_reaches_kernel_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The custom-op launch recompiles with the tiles the selector chose,
    forced through ``force_tile_config``. After the hook every W4A16 B12x leaf
    runs at construction, that re-pin of the ultra-wide FC2 tile gets past tile
    validation to the kernel build, on the installed flashinfer."""
    kernel = _flashinfer_w4a16_kernel()
    _reset_to_stock_validator(kernel, monkeypatch)
    _patch_flashinfer_w4a16_ultra_wide_fc2_tile_validation()

    class KernelBuildReached(Exception):
        pass

    built: dict[str, object] = {}

    def build_kernel(**kwargs: object) -> NoReturn:
        built.update(kwargs)
        raise KernelBuildReached

    # The build compiles CuTe DSL code for a GPU; only the tiles it gets matter.
    monkeypatch.setattr(kernel, "W4A16FusedMoeKernel", build_kernel)
    with pytest.raises(KernelBuildReached):
        kernel.compile_w4a16_fused_moe(
            size_m=4,
            hidden_size=_QWEN36_FC2["problem_n"],
            intermediate_size=_QWEN36_FC2["problem_k"],
            num_experts=8,
            top_k=2,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=8,
            max_m_blocks=1,
            sms=_RTX_PRO_6000_SMS,
            max_shared_mem=_RTX_PRO_6000_OPTIN_SMEM,
            # (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n), 256 threads each.
            force_tile_config=(128, 128, 32, 512),
        )
    assert (built["fc2_tile_n"], built["fc2_tile_k"]) == (512, 32)


def _install_fake_flashinfer_with_output_buf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a fake flashinfer package whose ``B12xMoEWrapper`` allocates
    ``_moe_output`` only when ``use_cuda_graph=True``, matching upstream."""

    class _FakeB12xWrapper:
        def __init__(
            self,
            *,
            hidden_size: int,
            use_cuda_graph: bool = False,
            max_num_tokens: int = 4096,
            **kwargs: object,
        ) -> None:
            del kwargs
            self._moe_output = (
                torch.empty((max_num_tokens, hidden_size), dtype=torch.bfloat16)
                if use_cuda_graph
                else None
            )

    def _convert_sf_to_mma_layout(scales, *, m, k, num_groups):
        del m, k, num_groups
        return scales

    flashinfer = types.ModuleType("flashinfer")
    flashinfer.__version__ = "0.7.3"
    flashinfer.B12xMoEWrapper = _FakeB12xWrapper
    cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    utils = types.ModuleType("flashinfer.cute_dsl.utils")
    utils.convert_sf_to_mma_layout = _convert_sf_to_mma_layout
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", cute_dsl)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", utils)


def _b12x_model_config(
    quant_algo: QuantAlgo, max_num_tokens: int, use_cuda_graph: bool = True
) -> ModelConfig:
    """Build the config of one model. Leaves with the same config share a model."""
    return ModelConfig(
        quant_config=QuantConfig(quant_algo=quant_algo),
        max_num_tokens=max_num_tokens,
        use_cuda_graph=use_cuda_graph,
        skip_create_weights_in_init=True,
    )


def _build_b12x_leaf(
    *,
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    model_config: ModelConfig,
    hidden_size: int = 128,
    intermediate_size: int = 256,
) -> FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl:
    """Build a real B12x leaf from ``ModelConfig`` and run ``post_load_weights``."""
    num_experts = 2
    leaf = leaf_cls(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=torch.bfloat16,
        model_config=model_config,
    )
    leaf.quant_method = leaf._get_quant_method()
    leaf.scaling_vector_size = leaf.quant_method.scaling_vector_size
    leaf.w3_w1_weight = torch.nn.Parameter(
        torch.empty(num_experts, 2 * intermediate_size, hidden_size // 16, dtype=torch.int64),
        requires_grad=False,
    )
    leaf.w2_weight = torch.nn.Parameter(
        torch.empty(num_experts, hidden_size, intermediate_size // 16, dtype=torch.int64),
        requires_grad=False,
    )
    leaf.w3_w1_weight_scale = torch.nn.Parameter(
        torch.ones(
            num_experts, 2 * intermediate_size, hidden_size // 16, dtype=torch.float8_e4m3fn
        ),
        requires_grad=False,
    )
    leaf.w2_weight_scale = torch.nn.Parameter(
        torch.ones(num_experts, hidden_size, intermediate_size // 16, dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    leaf.fc31_alpha = torch.nn.Parameter(
        torch.ones(num_experts, dtype=torch.float32), requires_grad=False
    )
    leaf.fc2_alpha = torch.nn.Parameter(
        torch.ones(num_experts, dtype=torch.float32), requires_grad=False
    )
    leaf.fc31_input_scale = torch.nn.Parameter(
        torch.tensor(1.0, dtype=torch.float32), requires_grad=False
    )
    leaf.fc2_input_scale = torch.nn.Parameter(
        torch.tensor(1.0, dtype=torch.float32), requires_grad=False
    )
    leaf._weights_created = True

    with patch.object(NVFP4CutlassFusedMoEMethod, "transform_weights", return_value=None):
        leaf.post_load_weights()
    return leaf


def test_shared_output_buffer_reused_across_same_shape_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-shape CUDA-graph leaves of one model share one output tensor.

    Leaves without CUDA graphs allocate no pool entry.
    """
    _install_fake_flashinfer_with_output_buf(monkeypatch)
    eager_config = _b12x_model_config(QuantAlgo.NVFP4, 32, use_cuda_graph=False)
    non_graph = _build_b12x_leaf(leaf_cls=NVFP4_LEAF, model_config=eager_config)
    assert non_graph.b12x_wrapper._moe_output is None
    assert len(b12x_shared_buffers(eager_config).outputs) == 0

    config = _b12x_model_config(QuantAlgo.NVFP4, 32)
    layer_one = _build_b12x_leaf(leaf_cls=NVFP4_LEAF, model_config=config)
    # A drafter runs on the stream of the model, so it shares the buffer.
    layer_two = _build_b12x_leaf(
        leaf_cls=NVFP4_LEAF, model_config=config.deepcopy_with_shared_extra_attrs()
    )
    assert layer_two.b12x_wrapper._moe_output is layer_one.b12x_wrapper._moe_output
    assert len(b12x_shared_buffers(config).outputs) == 1


@pytest.mark.parametrize("leaf_cls,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
def test_shared_output_buffer_released_after_last_wrapper_is_collected(
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    quant_algo: QuantAlgo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pool keeps a buffer while a wrapper references it.

    The pool releases the entry and the tensor after the last reference goes.
    """
    _install_fake_flashinfer_with_output_buf(monkeypatch)
    config = _b12x_model_config(quant_algo, 64)
    pool = b12x_shared_buffers(config).outputs
    layer_one = _build_b12x_leaf(leaf_cls=leaf_cls, model_config=config)
    layer_two = _build_b12x_leaf(leaf_cls=leaf_cls, model_config=config)
    buf_ref = weakref.ref(layer_one.b12x_wrapper._moe_output)
    assert layer_two.b12x_wrapper._moe_output is buf_ref()

    # Releasing one owner keeps the buffer live and reusable for a peer.
    del layer_one
    gc.collect()
    assert buf_ref() is not None
    layer_three = _build_b12x_leaf(leaf_cls=leaf_cls, model_config=config)
    assert layer_three.b12x_wrapper._moe_output is buf_ref()

    # Releasing every owner drops the tensor and its pool entry.
    del layer_two, layer_three
    gc.collect()
    assert buf_ref() is None
    assert len(pool) == 0


def test_b12x_refit_input_global_scale() -> None:
    live = dict(w1_weight=torch.ones(1), w2_weight=torch.ones(1), input_global_scale=torch.ones(2))
    assert b12x_refit.can_refit_in_place(live, dict(live, input_global_scale=torch.zeros(2)))
    for scale in (torch.ones(1), torch.ones(2, dtype=torch.float16), None):
        assert not b12x_refit.can_refit_in_place(live, dict(live, input_global_scale=scale))
    w4a16 = dict(live, input_global_scale=None)
    assert b12x_refit.can_refit_in_place(w4a16, w4a16.copy())
    assert not b12x_refit.can_refit_in_place(w4a16, live)


@torch.no_grad()
def test_b12x_refit_preserves_folded_alpha_across_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    @dataclasses.dataclass
    class Views:
        w1_alpha: torch.Tensor
        w1_sf: torch.Tensor
        legacy_materialized = False
        _padded_w13_sf_storage = None

    cache = {}

    def prepare(**inputs) -> Views:
        tensors = [value for value in inputs.values() if isinstance(value, torch.Tensor)]
        key = tuple(t.data_ptr() for t in tensors)
        if key not in cache:
            cache[key] = Views(inputs["w1_alphas"].clone(), inputs["w1_blockscale"].clone())
            for tensor in tensors:
                weakref.finalize(tensor, cache.pop, key, None)
        return cache[key]

    dispatch = types.SimpleNamespace(
        _WEIGHT_CACHE=cache,
        _PADDED_SCALE_CACHE={},
        _PADDED_FP4_CACHE={},
        _prepare_weight_views=prepare,
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x",
        types.SimpleNamespace(moe_dispatch=dispatch),
    )

    class Wrapper:
        quant_mode = "nvfp4"
        activation = "silu"
        intermediate_size = hidden_size = 128
        _folded_w1_alpha_key = _weight_key = None

        def run(self, weights: b12x_refit.B12xWeights) -> None:
            alpha, scale = weights["w1_alpha"], weights["input_global_scale"]
            fold_key = (alpha.data_ptr(), scale.data_ptr(), alpha._version, scale._version)
            if self._folded_w1_alpha_key != fold_key:
                self._folded_w1_alpha = (alpha.float() * scale.float()).contiguous()
                self._folded_w1_alpha_key = fold_key
            packed = dict(
                w1_fp4=weights["w1_weight"],
                w1_blockscale=weights["w1_weight_sf"],
                w2_fp4=weights["w2_weight"],
                w2_blockscale=weights["w2_weight_sf"],
                w1_alphas=self._folded_w1_alpha,
                w2_alphas=weights["w2_alpha"],
            )
            key = tuple(t.data_ptr() for t in packed.values())
            if self._weight_key != key:
                self._weight_views = prepare(**packed)
                self._weight_key = key

    live = {name: torch.ones(2) for name in b12x_refit._PACKED_INPUTS}
    live["input_global_scale"] = torch.ones(2)
    wrapper = Wrapper()
    wrapper.run(live)
    folded, views = wrapper._folded_w1_alpha, wrapper._weight_views
    address = folded.data_ptr()
    tracked = (*live.values(), folded)
    hooks = [weakref.getweakrefcount(t) for t in tracked]
    alpha, scale = live["w1_alpha"], live["input_global_scale"]
    for step in (1, 2):
        updated = dict(
            live,
            w1_weight_sf=torch.full((2,), 10.0 * step),
            w1_alpha=torch.tensor([2.0, 3.0]) * step,
            input_global_scale=torch.full((2,), 0.25 * step),
        )
        b12x_refit.refit_in_place(wrapper, live, updated)
        assert alpha._version == scale._version == step
        assert wrapper._folded_w1_alpha_key == (alpha.data_ptr(), scale.data_ptr(), step, step)
        expected = updated["w1_alpha"] * updated["input_global_scale"]
        assert torch.equal(folded, expected)
        assert torch.equal(views.w1_alpha, expected)
        assert torch.equal(views.w1_sf, updated["w1_weight_sf"])
        assert not cache
        wrapper.run(live)
        assert wrapper._folded_w1_alpha is folded and folded.data_ptr() == address
        assert wrapper._weight_views is views
        assert [weakref.getweakrefcount(t) for t in tracked] == hooks

    wrapper._folded_w1_alpha = None
    with pytest.raises(RuntimeError, match="expected wrapper._folded_w1_alpha"):
        b12x_refit.refit_in_place(wrapper, live, updated)


def _refit_b12x_leaf(leaf: FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl) -> None:
    """Run the load and post-load hooks of a refit without the CUTLASS weight steps."""
    with (
        patch.object(NVFP4CutlassFusedMoEMethod, "load_expert_weights_to_dst", return_value=None),
        patch.object(NVFP4CutlassFusedMoEMethod, "load_quant_scales", return_value=None),
        patch.object(NVFP4CutlassFusedMoEMethod, "transform_weights", return_value=None),
    ):
        leaf.load_weights([{"refit": torch.empty(0)}], allow_partial_loading=True)
        leaf.post_load_weights()


@pytest.mark.parametrize("moved", [None, "w3_w1_weight", "w2_weight"])
def test_refit_keeps_the_wrapper_only_if_no_parameter_moved(
    moved: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One moved FP4 parameter is sufficient to need a new wrapper."""
    _install_fake_flashinfer_with_output_buf(monkeypatch)
    leaf = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=_b12x_model_config(QuantAlgo.NVFP4, 64, use_cuda_graph=False),
    )
    wrapper, live = leaf.b12x_wrapper, leaf._b12x_weights
    if moved is not None:
        parameter = torch.nn.Parameter(getattr(leaf, moved).clone(), requires_grad=False)
        setattr(leaf, moved, parameter)

    with patch.object(quantization, "refit_in_place", autospec=True) as refit:
        _refit_b12x_leaf(leaf)

    assert refit.called == (moved is None)
    assert (leaf.b12x_wrapper is wrapper) == (moved is None)
    assert (leaf._b12x_weights is live) == (moved is None)


@pytest.mark.parametrize("leaf_cls,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
def test_shared_output_buffer_keeps_address_across_same_layer_refit(
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    quant_algo: QuantAlgo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refit calls ``refit_in_place`` with the live wrapper and the new scales.

    The layer keeps the wrapper and the live weights. The pooled output buffer keeps
    its address, and the teardown releases it.
    """
    _install_fake_flashinfer_with_output_buf(monkeypatch)
    config = _b12x_model_config(quant_algo, 64)
    leaf = _build_b12x_leaf(leaf_cls=leaf_cls, model_config=config)
    wrapper, live = leaf.b12x_wrapper, leaf._b12x_weights
    buf_ref = weakref.ref(wrapper._moe_output)

    fc1_alpha, fc2_alpha = torch.tensor([0.5, 1.0]), torch.tensor([0.25, 0.125])
    for name, value in (
        ("fc31_input_scale", torch.tensor(4.0)),
        ("fc2_input_scale", torch.tensor(8.0)),
        ("fc31_alpha", fc1_alpha),
        ("fc2_alpha", fc2_alpha),
    ):
        getattr(leaf, name).data.copy_(value)
    with patch.object(quantization, "refit_in_place", autospec=True) as refit:
        _refit_b12x_leaf(leaf)

    refit.assert_called_once()
    assert refit.call_args.args[0] is wrapper and refit.call_args.args[1] is live
    assert leaf.b12x_wrapper is wrapper and leaf._b12x_weights is live
    updated = refit.call_args.args[2]
    for name in ("w1_weight", "w2_weight"):
        assert updated[name].data_ptr() == live[name].data_ptr()
    assert torch.equal(updated["w1_alpha"], fc1_alpha * 4)
    if quant_algo == QuantAlgo.W4A16_NVFP4:
        assert torch.equal(updated["w2_alpha"], fc2_alpha * 8)
        assert updated["fc2_input_scale"] is None
        assert updated["input_global_scale"] is None
    else:
        assert torch.equal(updated["w2_alpha"], fc2_alpha)
        assert torch.equal(updated["fc2_input_scale"], torch.tensor(1 / 8))
        assert torch.equal(updated["input_global_scale"], torch.full((2,), 1 / 4))
    for name in ("w1_weight_sf", "w2_weight_sf"):
        block_scales = updated[name].float()
        assert torch.equal(block_scales, torch.ones_like(block_scales)), name
    del wrapper, live, updated
    refit.reset_mock()
    assert leaf.b12x_wrapper._moe_output is buf_ref()

    del leaf
    gc.collect()
    assert buf_ref() is None
    assert len(b12x_shared_buffers(config).outputs) == 0


def _install_fake_flashinfer_with_workspaces(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list]:
    """Install a fake flashinfer package whose ``B12xMoEWrapper`` mirrors the
    shared workspace and output constructor parameters."""

    class _FakeWorkspace:
        def __init__(self, kind: str, max_num_tokens: int) -> None:
            self.kind = kind
            self.max_num_tokens = max_num_tokens

    records: dict[str, list] = {
        "calls": [],
        "static_allocs": [],
        "dynamic_allocs": [],
        "output_allocs": [],
    }

    class _FakeB12xWrapper:
        def __init__(
            self,
            *,
            num_experts: int,
            top_k: int,
            hidden_size: int,
            intermediate_size: int,
            use_cuda_graph: bool = False,
            max_num_tokens: int = 4096,
            activation: str = "silu",
            quant_mode: str = "nvfp4",
            shared_static_workspace: object | None = None,
            shared_dynamic_workspace: object | None = None,
            shared_output: torch.Tensor | None = None,
        ) -> None:
            records["calls"].append(
                {
                    "num_experts": num_experts,
                    "top_k": top_k,
                    "hidden_size": hidden_size,
                    "intermediate_size": intermediate_size,
                    "use_cuda_graph": use_cuda_graph,
                    "max_num_tokens": max_num_tokens,
                    "activation": activation,
                    "quant_mode": quant_mode,
                    "shared_static_workspace": shared_static_workspace,
                    "shared_dynamic_workspace": shared_dynamic_workspace,
                    "shared_output": shared_output,
                }
            )
            if not use_cuda_graph:
                assert shared_static_workspace is None
                assert shared_dynamic_workspace is None
                assert shared_output is None
                self._static_workspace = None
                self._dynamic_workspace = None
                self._moe_output = None
                return

            if shared_static_workspace is None:
                shared_static_workspace = _FakeWorkspace("static", max_num_tokens)
                records["static_allocs"].append(shared_static_workspace)
            self._static_workspace = shared_static_workspace

            if quant_mode != "w4a16" and max_num_tokens >= 64:
                if shared_dynamic_workspace is None:
                    shared_dynamic_workspace = _FakeWorkspace("dynamic", max_num_tokens)
                    records["dynamic_allocs"].append(shared_dynamic_workspace)
                self._dynamic_workspace = shared_dynamic_workspace
            else:
                self._dynamic_workspace = shared_dynamic_workspace

            if shared_output is None:
                shared_output = torch.empty((max_num_tokens, hidden_size), dtype=torch.bfloat16)
                records["output_allocs"].append(shared_output)
            self._moe_output = shared_output

    def _convert_sf_to_mma_layout(scales, *, m, k, num_groups):
        del m, k, num_groups
        return scales

    flashinfer = types.ModuleType("flashinfer")
    flashinfer.__version__ = "0.7.3"
    flashinfer.B12xMoEWrapper = _FakeB12xWrapper
    cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    utils = types.ModuleType("flashinfer.cute_dsl.utils")
    utils.convert_sf_to_mma_layout = _convert_sf_to_mma_layout
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", cute_dsl)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", utils)
    return records


def test_nvfp4_leaf_caps_b12x_max_num_tokens_below_cutlass_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``FlashinferCutedslNvfp4Impl`` routes ``>= 64`` tokens to CUTLASS, so its
    wrapper caps ``max_num_tokens`` below the threshold; W4A16 keeps full capacity."""
    records = _install_fake_flashinfer_with_workspaces(monkeypatch)
    nvfp4_large = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=_b12x_model_config(QuantAlgo.NVFP4, 8192),
    )
    nvfp4_small = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=_b12x_model_config(QuantAlgo.NVFP4, 32),
    )
    w4a16_large = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslW4a16Nvfp4Impl,
        model_config=_b12x_model_config(QuantAlgo.W4A16_NVFP4, 8192),
    )

    expected_cap = FlashinferCutedslNvfp4Impl._PREFILL_VIA_CUTLASS_THRESHOLD - 1
    assert records["calls"][0]["max_num_tokens"] == expected_cap
    assert nvfp4_large.b12x_wrapper._dynamic_workspace is None
    assert records["calls"][1]["max_num_tokens"] == 32
    assert records["calls"][2]["max_num_tokens"] == 8192
    assert w4a16_large.b12x_wrapper._moe_output.shape[0] == 8192
    assert nvfp4_small.b12x_wrapper._moe_output.shape[0] == 32


@pytest.mark.parametrize("leaf_cls,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
def test_shared_workspaces_reused_across_layers_refit_and_released(
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    quant_algo: QuantAlgo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching CUDA-graph layers pass shared workspaces and output buffers into
    ``B12xMoEWrapper``, preserve them across refit, and release them on teardown."""
    records = _install_fake_flashinfer_with_workspaces(monkeypatch)
    eager_config = _b12x_model_config(quant_algo, 128, use_cuda_graph=False)
    eager_pools = b12x_shared_buffers(eager_config)
    non_graph = _build_b12x_leaf(
        leaf_cls=leaf_cls,
        model_config=eager_config,
    )
    assert non_graph.b12x_wrapper._static_workspace is None
    assert len(eager_pools.static_workspaces) == 0
    assert len(eager_pools.dynamic_workspaces) == 0
    assert len(eager_pools.outputs) == 0

    config = _b12x_model_config(quant_algo, 128)
    pools = b12x_shared_buffers(config)
    layer_one = _build_b12x_leaf(
        leaf_cls=leaf_cls,
        model_config=config,
    )
    layer_two = _build_b12x_leaf(
        leaf_cls=leaf_cls,
        model_config=config,
    )

    # Second layer receives the pooled buffers before wrapper construction,
    # so only one static workspace and one output buffer are allocated.
    assert len(records["static_allocs"]) == 1
    assert len(records["output_allocs"]) == 1
    assert (
        records["calls"][-1]["shared_static_workspace"] is layer_one.b12x_wrapper._static_workspace
    )
    assert records["calls"][-1]["shared_output"] is layer_one.b12x_wrapper._moe_output
    assert layer_two.b12x_wrapper._static_workspace is layer_one.b12x_wrapper._static_workspace
    assert layer_two.b12x_wrapper._moe_output is layer_one.b12x_wrapper._moe_output
    assert len(pools.static_workspaces) == 1
    assert len(pools.outputs) == 1

    ws_ref = weakref.ref(layer_one.b12x_wrapper._static_workspace)
    out_ref = weakref.ref(layer_one.b12x_wrapper._moe_output)
    first_wrapper_id = id(layer_one.b12x_wrapper)
    # Drop recorder strong references before sole-owner refit so only
    # ``layer_one.b12x_wrapper`` keeps the pooled buffers alive.
    records["calls"].clear()
    records["static_allocs"].clear()
    records["dynamic_allocs"].clear()
    records["output_allocs"].clear()
    del layer_two
    gc.collect()
    assert ws_ref() is not None
    assert out_ref() is not None

    # A new wrapper reuses the live pooled workspace and output buffer.
    with (
        patch.object(NVFP4CutlassFusedMoEMethod, "load_expert_weights_to_dst", return_value=None),
        patch.object(NVFP4CutlassFusedMoEMethod, "load_quant_scales", return_value=None),
        patch.object(NVFP4CutlassFusedMoEMethod, "transform_weights", return_value=None),
        # Force a new wrapper, as when the FP4 parameters move.
        patch.object(quantization, "can_refit_in_place", return_value=False),
    ):
        layer_one.load_weights([{"refit": torch.empty(0)}], allow_partial_loading=True)
        layer_one.post_load_weights()

    assert id(layer_one.b12x_wrapper) != first_wrapper_id
    assert len(records["static_allocs"]) == 0
    assert len(records["output_allocs"]) == 0
    assert records["calls"][-1]["shared_static_workspace"] is ws_ref()
    assert records["calls"][-1]["shared_output"] is out_ref()
    assert layer_one.b12x_wrapper._static_workspace is ws_ref()
    assert layer_one.b12x_wrapper._moe_output is out_ref()

    # Drop records' strong refs so teardown collects the pooled objects.
    records["calls"].clear()
    records["static_allocs"].clear()
    records["dynamic_allocs"].clear()
    records["output_allocs"].clear()
    del layer_one
    gc.collect()
    assert ws_ref() is None
    assert out_ref() is None
    assert len(pools.static_workspaces) == 0
    assert len(pools.dynamic_workspaces) == 0
    assert len(pools.outputs) == 0


def test_shared_workspace_key_separates_different_intermediate_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layers with different intermediate sizes allocate distinct workspaces
    while still sharing output buffers of the same ``(max_num_tokens, hidden_size)``."""
    records = _install_fake_flashinfer_with_workspaces(monkeypatch)
    config = _b12x_model_config(QuantAlgo.NVFP4, 32)
    pools = b12x_shared_buffers(config)
    layer_small = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=config,
        hidden_size=128,
        intermediate_size=256,
    )
    layer_large = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=config,
        hidden_size=128,
        intermediate_size=512,
    )

    assert (
        layer_small.b12x_wrapper._static_workspace is not layer_large.b12x_wrapper._static_workspace
    )
    assert len(records["static_allocs"]) == 2
    assert len(pools.static_workspaces) == 2
    assert layer_small.b12x_wrapper._moe_output is layer_large.b12x_wrapper._moe_output
    assert len(records["output_allocs"]) == 1
    assert len(pools.outputs) == 1


def test_shared_dynamic_workspace_reused_and_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``B12xMoEWrapper`` allocates a dynamic workspace, matching layers
    reuse it through ``shared_dynamic_workspace`` and release it on teardown."""
    records = _install_fake_flashinfer_with_workspaces(monkeypatch)
    # Raise the cutlass threshold above 64 so the fake wrapper allocates a
    # dynamic workspace as FlashInfer does for large token capacities.
    monkeypatch.setattr(FlashinferCutedslNvfp4Impl, "_PREFILL_VIA_CUTLASS_THRESHOLD", 256)
    config = _b12x_model_config(QuantAlgo.NVFP4, 256)
    pools = b12x_shared_buffers(config)
    layer_one = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=config,
    )
    layer_two = _build_b12x_leaf(
        leaf_cls=FlashinferCutedslNvfp4Impl,
        model_config=config,
    )

    assert len(records["dynamic_allocs"]) == 1
    assert (
        records["calls"][-1]["shared_dynamic_workspace"]
        is layer_one.b12x_wrapper._dynamic_workspace
    )
    assert layer_two.b12x_wrapper._dynamic_workspace is layer_one.b12x_wrapper._dynamic_workspace
    assert len(pools.dynamic_workspaces) == 1

    dyn_ref = weakref.ref(layer_one.b12x_wrapper._dynamic_workspace)
    records["calls"].clear()
    records["static_allocs"].clear()
    records["dynamic_allocs"].clear()
    records["output_allocs"].clear()
    del layer_one, layer_two
    gc.collect()
    assert dyn_ref() is None
    assert len(pools.dynamic_workspaces) == 0


@pytest.mark.parametrize("leaf_cls,quant_algo", B12X_LEAVES, ids=LEAF_IDS)
def test_buffers_not_shared_between_models(
    leaf_cls: type[FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl],
    quant_algo: QuantAlgo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two same-shape models in one process use different workspaces and outputs.

    The models run on different streams and can overwrite a shared buffer.
    """
    records = _install_fake_flashinfer_with_workspaces(monkeypatch)
    # The fake wrapper allocates a dynamic workspace only for a large capacity.
    monkeypatch.setattr(FlashinferCutedslNvfp4Impl, "_PREFILL_VIA_CUTLASS_THRESHOLD", 256)
    models = [
        _build_b12x_leaf(leaf_cls=leaf_cls, model_config=_b12x_model_config(quant_algo, 256))
        for _ in range(2)
    ]

    assert len(records["static_allocs"]) == len(records["output_allocs"]) == len(models)
    assert len(records["dynamic_allocs"]) == (len(models) if leaf_cls is NVFP4_LEAF else 0)
    for name in ("_static_workspace", "_moe_output"):
        first, second = (getattr(model.b12x_wrapper, name) for model in models)
        assert first is not second, name
