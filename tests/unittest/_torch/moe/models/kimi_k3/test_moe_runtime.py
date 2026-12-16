# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test Kimi K3 routing, backend selection and expert checkpoint requirements."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from _torch.moe.models.kimi_k3.ref.kimi_k3_moe_block import KimiK3ReferenceMoEGate
from _torch.moe.situ_test_utils import _K3Config, situ_supported

import tensorrt_llm._torch.models.modeling_kimi_linear as modeling_kimi_linear
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_kimi_linear import KimiK3MoEGate, KimiK3MoERuntime
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo


def test_kimi_situ_betas_require_linear_beta():
    cfg = SimpleNamespace(activation_situ_beta=4.0, activation_situ_linear_beta=None)

    with pytest.raises(ValueError, match="require activation_situ_linear_beta"):
        modeling_kimi_linear._resolve_kimi_situ_betas(cfg)


@pytest.mark.parametrize(
    "situ_beta,situ_linear_beta",
    [(0.0, 25.0), (4.0, 0.0), (-1.0, 25.0), (4.0, -1.0)],
)
def test_kimi_situ_betas_must_be_positive(situ_beta, situ_linear_beta):
    cfg = SimpleNamespace(
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
    )

    with pytest.raises(ValueError, match="must be positive"):
        modeling_kimi_linear._resolve_kimi_situ_betas(cfg)


def test_kimi_k3_moe_split_selection() -> None:
    # Auto mapping default stays EP-only (the historical K3 layout), even
    # though the resolved mapping says moe_tp=8.
    auto = Mapping(world_size=8, tp_size=8)
    assert KimiK3MoERuntime._select_moe_tp_ep(auto) == (1, 8)

    # Explicit pure-TP and hybrid requests are honored. The MoE split is only
    # ever set through the config; there is no env override.
    tp = Mapping(world_size=8, tp_size=8, moe_tp_size=8, moe_ep_size=1)
    assert KimiK3MoERuntime._select_moe_tp_ep(tp) == (8, 1)
    tep = Mapping(world_size=8, tp_size=8, moe_tp_size=4, moe_ep_size=2)
    assert KimiK3MoERuntime._select_moe_tp_ep(tep) == (4, 2)


@pytest.mark.parametrize(
    "backend,expected_moe_max_num_tokens",
    [
        pytest.param("TRTLLM", 33024, id="trtllm"),
        pytest.param("MEGAMOE_DEEPGEMM", 131072, id="megamoe-deepgemm"),
        pytest.param("MEGAMOE_CUTEDSL", 131072, id="megamoe-cutedsl"),
    ],
)
def test_kimi_k3_routed_config_scopes_megamoe_capacity(
    backend: str, expected_moe_max_num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    info_once = MagicMock()
    monkeypatch.setattr(modeling_kimi_linear.logger, "info_once", info_once)
    model_config = ModelConfig(
        mapping=Mapping(
            world_size=16,
            rank=0,
            tp_size=16,
            moe_ep_size=16,
            enable_attention_dp=True,
        ),
        max_num_tokens=8192,
        moe_max_num_tokens=33024,
        moe_backend=backend,
    )

    routed_model_config = KimiK3MoERuntime._routed_moe_model_config(model_config)

    assert routed_model_config.moe_max_num_tokens == expected_moe_max_num_tokens
    assert model_config.moe_max_num_tokens == 33024

    if expected_moe_max_num_tokens > model_config.moe_max_num_tokens:
        info_once.assert_any_call(
            "Kimi K3 MegaMoE raises moe_max_num_tokens from 33024 to 131072 "
            "because the global DP SymmBuffer requires capacity for "
            "max_num_tokens * dp_size.",
            key="kimi_k3_megamoe_capacity_override_33024_131072",
        )


def test_kimi_k3_allow_list_matches_what_the_backends_declare():
    """The K3 allow-list must be *exactly* the backends that execute SiTU.

    Both sides are derived, neither is written down here. The expected set
    comes from each family's own ``activation_support``; the actual set comes
    from asking the allow-list. A hand-maintained second copy of a capability
    set is the defect this module exists to catch -- it is how CUTEDSL stayed
    shut for weeks after its kernel grew the epilogue -- and a test that
    restates the list has the same defect.

    Checking both directions matters: inclusion alone would pass while the
    allow-list offered a backend that cannot serve SiTU, which resolves and
    then fails at construction instead of being declined.

    ``any`` rather than ``all`` over a family: resolution walks family members
    in ``IMPL_PRIORITY`` order, so a family serves SiTU when one member does.
    ``CUTEDSL`` is exactly that case -- ``CuteDslB12xFusedMoE`` and the BF16
    grouped-GEMM leaf do not declare it, ``TrtllmCutedslGroupedGemmNvfp4Impl``
    does.
    """
    from tensorrt_llm._torch.moe.fused_moe.activation import MoEActivationSupport
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import BACKEND_FAMILY, MoEImplClass
    from tensorrt_llm._torch.utils import ActivationType

    def admits_situ(name):
        model_config = ModelConfig(
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            moe_backend=name,
        )
        try:
            routed = KimiK3MoERuntime._routed_moe_model_config(model_config)
        except ValueError as exc:
            assert "SiTU routed experts only support" in str(exc)
            assert model_config.moe_backend == name
            return False
        assert routed.moe_backend == model_config.moe_backend == name
        return True

    def supports_situ(cls: MoEImplClass) -> bool:
        support = getattr(cls, "activation_support", None)
        assert isinstance(support, MoEActivationSupport), cls
        return ActivationType.SiTu in support.kinds

    declares_situ = {
        name for name, family in BACKEND_FAMILY.items() if any(supports_situ(cls) for cls in family)
    }
    allow_listed = {name for name in BACKEND_FAMILY if admits_situ(name)}

    assert allow_listed == declares_situ, (
        "Kimi K3's routed-expert allow-list disagrees with the backends' own "
        f"activation_support.\n"
        f"  offered but cannot serve SiTU: {sorted(allow_listed - declares_situ)}\n"
        f"  serves SiTU but not offered:   {sorted(declares_situ - allow_listed)}"
    )
    # The set is derived, so guard against it being derived as empty -- that
    # would satisfy the equality above while testing nothing.
    assert {"CUTLASS", "TRTLLM", "CUTEDSL", "MEGAMOE_DEEPGEMM", "MEGAMOE_CUTEDSL"} <= declares_situ
    assert "TRITON" in BACKEND_FAMILY and "TRITON" not in allow_listed


def test_explicit_cutedsl_fails_instead_of_degrading_to_cutlass(monkeypatch):
    """K3 must propagate strict backend selection through create_moe."""
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.moe.fused_moe.activation import SiTuActivation
    from tensorrt_llm._torch.moe.fused_moe.cutlass import TrtllmCutlassNvfp4Impl
    from tensorrt_llm._torch.moe.fused_moe.interface import MoEEligibility, MoERejectReason
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import (
        BACKEND_FAMILY,
        impl_class_for,
        resolve_moe_impl,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    # Keep the real resolver and K3 caller; only make eligibility deterministic.
    for backend_cls in BACKEND_FAMILY["CUTEDSL"]:
        monkeypatch.setattr(
            backend_cls,
            "can_implement",
            classmethod(
                lambda cls, p, d: MoEEligibility.no(
                    MoERejectReason.DEP_MISSING, "CuTe DSL unavailable for this test"
                )
            ),
        )
    monkeypatch.setattr(
        TrtllmCutlassNvfp4Impl,
        "can_implement",
        classmethod(lambda cls, p, d: MoEEligibility.ok()),
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    pretrained_config = PretrainedConfig()
    pretrained_config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        moe_backend="CUTEDSL",
        quant_config_dict={"layers.0.mlp.experts": quant_config},
    )
    cfg = _K3Config(routed_expert_hidden_size=512, latent_moe_use_norm=True)
    gate = KimiK3MoEGate(cfg)
    report = resolve_moe_impl(
        model_config,
        override_quant_config=quant_config,
        activation=SiTuActivation(gate_softcap=4.0, linear_softcap=25.0),
        routing=gate.routing_method,
        num_experts=cfg.num_experts,
        hidden_size=cfg.routed_expert_hidden_size,
        intermediate_size=cfg.moe_intermediate_size,
        dtype=torch.bfloat16,
        allow_degradation=True,
    )
    assert report.degraded
    assert impl_class_for(report) is TrtllmCutlassNvfp4Impl

    # Removing CUTEDSL from K3's no-degradation list must fail this assertion.
    with pytest.raises(ValueError, match="CUTEDSL.*degradation disallowed") as excinfo:
        KimiK3MoERuntime(model_config, cfg, layer_idx=0, aux_stream_dict={})
    assert "dep_missing" in str(excinfo.value)


@pytest.mark.parametrize(
    "architecture", ["KimiK3ForConditionalGeneration", "KimiLinearForCausalLM"]
)
def test_kimi_k3_moe_auto_backend_defaults_to_trtllm(architecture):
    assert ModelConfig.resolve_moe_backend("AUTO", architecture) == "TRTLLM"


@situ_supported
def test_kimi_k3_trtllm_accepts_nvfp4_routed_experts():
    """The model-level format guard must admit TRTLLM-Gen's NVFP4 SiTu cubins."""
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod
    from tensorrt_llm.models.modeling_utils import QuantConfig

    nvfp4 = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    pretrained_config = PretrainedConfig()
    pretrained_config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        moe_backend="TRTLLM",
        quant_config_dict={"layers.0.mlp.experts": nvfp4},
    )
    cfg = _K3Config(
        routed_expert_hidden_size=512,
        latent_moe_use_norm=True,
        num_shared_experts=1,
    )

    runtime = KimiK3MoERuntime(
        model_config,
        cfg,
        layer_idx=0,
        aux_stream_dict={stream_type: torch.cuda.Stream() for stream_type in AuxStreamType},
    )

    from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _K3_EXPERT_CKPT_SPECS

    assert runtime.expert_ckpt_spec is _K3_EXPERT_CKPT_SPECS[QuantAlgo.NVFP4]
    assert isinstance(
        runtime.routed_experts.backend._get_quant_method(),
        NVFP4TRTLLMGenFusedMoEMethod,
    )


def test_kimi_k3_trtllm_situ_admits_every_backend_supported_quant():
    """The model must not narrow what the backend says it can serve.

    Asserting agreement rather than a literal set is the point: a new fused
    SiTu cubin family should require no edit here, and removing one should
    fail loudly rather than leave a stale allow-list behind.
    """
    from tensorrt_llm._torch.moe.fused_moe import TRTLLMGenFusedMoE

    supported = TRTLLMGenFusedMoE.situ_supported_quant_algos()
    assert QuantAlgo.NVFP4 in supported, (
        "trtllm-gen has shipped group-16 Bmm_E2m1_E2m1E2m1_..._siTuGlu_* cubins "
        "since #17940; if this fails the backend regressed, not the model."
    )
    for algo in supported:
        KimiK3MoERuntime._check_trtllm_situ_quant("TRTLLM", algo)


@pytest.mark.parametrize("quant_algo", [QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.W4A16_MXFP4, None])
def test_kimi_k3_trtllm_situ_rejects_quant_without_fused_cubin(quant_algo):
    """...and must still reject the formats that have no fused SiTu cubin.

    ``resolve_moe_backend`` sends every K3 architecture to TRTLLM, including
    the generic FP8_BLOCK_SCALES fallback, so this rejection is reachable
    without anyone asking for TRTLLM by name. It has to name the fix.
    """
    from tensorrt_llm._torch.moe.fused_moe import TRTLLMGenFusedMoE

    assert quant_algo not in TRTLLMGenFusedMoE.situ_supported_quant_algos()
    with pytest.raises(ValueError, match="fused SiTu cubins exist only for"):
        KimiK3MoERuntime._check_trtllm_situ_quant("TRTLLM", quant_algo)

    # Any other backend owns its own SiTu translation and is not this guard's
    # business -- gating it here is how CUTLASS would get blocked by a
    # trtllm-gen cubin inventory.
    KimiK3MoERuntime._check_trtllm_situ_quant("CUTLASS", quant_algo)


def test_kimi_k3_expert_ckpt_spec_selection():
    """The three loader call sites share one layout decision."""
    from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _k3_expert_ckpt_spec

    mxfp4 = _k3_expert_ckpt_spec(QuantAlgo.W4A8_MXFP4_MXFP8)
    assert mxfp4.kinds == ("weight_packed", "weight_scale")
    assert not mxfp4.needs_layer_finalize

    nvfp4 = _k3_expert_ckpt_spec(QuantAlgo.NVFP4)
    assert nvfp4.kinds == ("weight", "weight_scale", "weight_scale_2", "input_scale")
    assert nvfp4.needs_layer_finalize

    with pytest.raises(NotImplementedError, match="no per-expert checkpoint layout"):
        _k3_expert_ckpt_spec(QuantAlgo.FP8)


@dataclasses.dataclass
class _GateConfig:
    """Minimal config carrying the fields ``KimiK3MoEGate`` reads."""

    hidden_size: int = 512
    # 256 experts / top_k 8 / n_group 1 is a canonical noaux_tc shape and
    # sits inside the n_group == 1 kernel bounds (num_experts <= 1024,
    # top_k <= 32) that K3 (896 / 16) also satisfies.
    num_experts: int = 256
    num_experts_per_token: int = 8
    moe_renormalize: bool = True
    moe_router_activation_func: str = "sigmoid"
    routed_scaling_factor: float = 2.5
    num_expert_group: int = 1
    topk_group: int = 1


def _dense_weights(
    topk_idx: torch.Tensor, topk_weight: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Scatter per-token ``(index, weight)`` pairs into a dense
    ``[num_tokens, num_experts]`` map so the fused and eager outputs can be
    compared without depending on the (unsorted) top-k ordering."""
    dense = topk_weight.new_zeros((topk_idx.shape[0], num_experts))
    dense.scatter_(1, topk_idx.to(torch.int64), topk_weight.to(dense.dtype))
    return dense


@pytest.mark.skipif(not torch.cuda.is_available(), reason="noaux_tc_op is a CUDA custom op")
def test_fused_routing_matches_eager_reference():
    torch.manual_seed(0)
    cfg = _GateConfig()
    gate = KimiK3MoEGate(cfg).cuda()
    reference_gate = KimiK3ReferenceMoEGate(cfg).cuda()
    with torch.no_grad():
        gate.weight.normal_(0.0, 0.05)
        gate.e_score_correction_bias.normal_(0.0, 0.1)
        reference_gate.load_state_dict(gate.state_dict())

    num_tokens = 17
    hidden = torch.randn(1, num_tokens, cfg.hidden_size, device="cuda")

    idx_eager, wt_eager = reference_gate(hidden)
    idx_fused, wt_fused = gate.routing_method.apply(gate.compute_logits(hidden))

    assert idx_fused.shape == (num_tokens, cfg.num_experts_per_token)
    assert wt_fused.shape == (num_tokens, cfg.num_experts_per_token)

    # Same experts selected per token (top-k is unsorted, so compare sets).
    sel_fused = torch.sort(idx_fused, dim=-1).values
    sel_eager = torch.sort(idx_eager.to(torch.int64), dim=-1).values
    assert torch.equal(sel_fused, sel_eager)

    # Same renormalized + scaled weight on each selected expert.
    torch.testing.assert_close(
        _dense_weights(idx_fused, wt_fused, cfg.num_experts),
        _dense_weights(idx_eager, wt_eager, cfg.num_experts),
        rtol=2e-3,
        atol=2e-3,
    )


def _router_logits_kernel_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        return False
    from tensorrt_llm._torch.cute_dsl_utils import (
        IS_CUTLASS_DSL_AVAILABLE,
        IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    )

    # The kernel runs on SM107 only with a Rubin-capable CuTe DSL.
    return IS_CUTLASS_DSL_AVAILABLE and (
        torch.cuda.get_device_capability() != (10, 7) or IS_CUTLASS_DSL_RUBIN_AVAILABLE
    )


@pytest.mark.skipif(
    not _router_logits_kernel_available(),
    reason="the router-logits kernel needs SM100/SM103/SM107 and CuTe DSL",
)
@pytest.mark.parametrize("num_tokens", [1, 7, 16, 17, 64])
def test_router_logits_kernel_matches_router_gemm(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``logits_kernel=True`` gives the logits of ``dsv3_router_gemm_op`` bit for bit; above
    the kernel's 16 tokens the gate keeps ``dsv3_router_gemm_op``."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers the trtllm ops)

    torch.manual_seed(num_tokens)
    cfg = _GateConfig(hidden_size=7168, num_experts=896, num_experts_per_token=16)
    gates = []
    for logits_kernel in (False, True):
        gate = KimiK3MoEGate(cfg, logits_gemm_dtype=torch.bfloat16, logits_kernel=logits_kernel)
        gates.append(gate.cuda())
    with torch.no_grad():
        gates[0].weight.normal_(0.0, 0.05)
        gates[1].weight.copy_(gates[0].weight)
    hidden = torch.randn(num_tokens, cfg.hidden_size, device="cuda").to(torch.bfloat16)

    expected = gates[0].compute_logits(hidden)
    from unittest.mock import Mock

    ops = torch.ops.trtllm
    specialized = Mock(wraps=ops.kimi_k3_router_logits)
    generic = Mock(wraps=ops.dsv3_router_gemm_op)
    monkeypatch.setattr(ops, "kimi_k3_router_logits", specialized)
    monkeypatch.setattr(ops, "dsv3_router_gemm_op", generic)
    actual = gates[1].compute_logits(hidden)
    if num_tokens <= 16 and torch.cuda.get_device_capability() in ((10, 3), (10, 7)):
        specialized.assert_called_once()
        generic.assert_not_called()
    else:
        generic.assert_called_once()
        specialized.assert_not_called()
    assert actual.dtype == torch.float32 and actual.shape == (num_tokens, cfg.num_experts)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
