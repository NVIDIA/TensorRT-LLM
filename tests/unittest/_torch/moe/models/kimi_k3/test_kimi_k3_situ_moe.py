# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 native TRTLLM-Gen SiTU MoE tests.

Covers the SiTU cubin integration behavior:

* the native SiTU runner actually launches a kernel whose name contains
  ``siTuGlu``, and from the expected cubin family -- ``MxE4m3_MxE2m1`` for
  the MXFP4 drop, ``E2m1_E2m1E2m1`` for the NVFP4 one (tactic availability
  for both families is pinned at the op level in
  tests/unittest/_torch/moe/kernels/serial/test_moe.py);
* fused output matches the Python ``SituAndMul`` reference within
  MXFP8/MXFP4 quantization tolerance, for the default AND asymmetric
  non-default ``activation_situ_beta`` / ``activation_situ_linear_beta``;
* swapping the FC1 halves (gate-first packing) breaks accuracy
  (mutation test — proves the w3-first convention is load-bearing);
* module-level semantics (latent projections, RMSNorm, shared experts)
  survive the fused path.

The NVFP4 half of SiTU lives here too, on both FP4 backends. Both take it as
one ``SiTuActivation`` carrier; they differ only in what serves it -- CUTLASS
an ``ActivationType`` its kernels branch on, TRTLLM-Gen the fused
``Bmm_E2m1_E2m1E2m1_..._siTuGlu_*`` FC1 cubins. Tests that apply to both are
parametrized over ``moe_backend`` rather than duplicated.
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from _torch.moe.models.kimi_k3.ref._moe_kernels import is_native_situ_supported
from _torch.moe.models.kimi_k3.ref.kimi_k3_moe_block import KimiK3SparseMoeBlock
from _torch.moe.models.kimi_k3.test_k3_config import _K3Config
from utils.util import check_accuracy

import tensorrt_llm._torch.models.modeling_kimi_linear as modeling_kimi_linear
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_kimi_linear import KimiK3MoEGate, KimiK3MoERuntime
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_deepgemm import _MEGA_MOE_SYMM_BUFFER_CACHE
from tensorrt_llm._torch.utils import ActType_TrtllmGen, AuxStreamType
from tensorrt_llm._utils import get_free_port, get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo

situ_supported = pytest.mark.skipif(
    not is_native_situ_supported(),
    reason="native SiTU cubins require SM100/SM103 (Blackwell)",
)


@pytest.fixture
def _single_rank_nccl_process_group(monkeypatch):
    from tensorrt_llm._torch.distributed.initialization import init_torch_distributed

    if dist.is_initialized():
        yield
        return
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(get_free_port()))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    torch.cuda.set_device(0)
    init_torch_distributed(backend="nccl", rank=0, world_size=1)
    try:
        yield
    finally:
        _MEGA_MOE_SYMM_BUFFER_CACHE.clear()
        if dist.is_initialized():
            dist.destroy_process_group()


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


@pytest.mark.parametrize(
    "situ_beta,situ_linear_beta",
    [
        (float("nan"), 25.0),
        (4.0, float("nan")),
        (float("inf"), 25.0),
        (4.0, float("inf")),
        (0.0, 25.0),
        (-2.0, 25.0),
    ],
    ids=["nan_beta", "nan_linear", "inf_beta", "inf_linear", "zero", "negative"],
)
def test_cutedsl_kernel_rejects_unusable_situ_betas(situ_beta, situ_linear_beta):
    """NaN and infinity must be refused, not just zero and negatives.

    The betas fold into the kernel at trace time as ``2/beta`` and
    ``2*beta``, so a non-finite one is compiled in and comes back as quietly
    wrong activations. ``<= 0`` does not catch either: every comparison
    against NaN is false, and an infinity is positive.
    """
    pytest.importorskip("cutlass")
    from tensorrt_llm._torch.moe.kernels.blackwell.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (  # noqa: E501
        BlockScaledContiguousGatherGroupedGemmKernel,
    )
    from tensorrt_llm._torch.utils import ActivationType

    with pytest.raises(ValueError, match="finite and positive"):
        BlockScaledContiguousGatherGroupedGemmKernel(
            sf_vec_size=16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            vectorized_f32=True,
            topk=8,
            activation_type=ActivationType.SiTu,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )


def _init_block_weights(block: KimiK3SparseMoeBlock, seed: int = 1234):
    """Fill gate/latent/shared weights and the MXFP4 expert bank."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn_like_param(p, scale):
        return torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale

    with torch.no_grad():
        block.gate.weight.copy_(randn_like_param(block.gate.weight, 0.05))
        block.gate.e_score_correction_bias.copy_(
            randn_like_param(block.gate.e_score_correction_bias, 0.1)
        )
        if block.use_latent_moe:
            block.routed_expert_down_proj.weight.copy_(
                randn_like_param(block.routed_expert_down_proj.weight, 0.05).to(
                    block.routed_expert_down_proj.weight.dtype
                )
            )
            block.routed_expert_up_proj.weight.copy_(
                randn_like_param(block.routed_expert_up_proj.weight, 0.05).to(
                    block.routed_expert_up_proj.weight.dtype
                )
            )
            if block.routed_expert_norm is not None:
                block.routed_expert_norm.weight.fill_(1.0)
        if block.shared_experts is not None:
            block.shared_experts.gate_up_proj.weight.copy_(
                randn_like_param(block.shared_experts.gate_up_proj.weight, 0.05).to(
                    block.shared_experts.gate_up_proj.weight.dtype
                )
            )
            block.shared_experts.down_proj.weight.copy_(
                randn_like_param(block.shared_experts.down_proj.weight, 0.05).to(
                    block.shared_experts.down_proj.weight.dtype
                )
            )

    isize, hsize = block.expert_bank.intermediate_size, block.expert_bank.hidden_size
    for e in range(block.num_experts):
        w1 = torch.randn(isize, hsize, generator=gen, dtype=torch.float32) * 0.1
        w2 = torch.randn(hsize, isize, generator=gen, dtype=torch.float32) * 0.1
        w3 = torch.randn(isize, hsize, generator=gen, dtype=torch.float32) * 0.1
        block.expert_bank.store_expert(e, w1, w2, w3)


def _make_block_pair(config, device):
    """Fused block + reference block sharing identical weights."""
    fused = KimiK3SparseMoeBlock(
        config, use_fused_cubin=True, dtype=torch.bfloat16, device=device
    ).to(device)
    ref = KimiK3SparseMoeBlock(
        config, use_fused_cubin=False, dtype=torch.bfloat16, device=device
    ).to(device)
    _init_block_weights(fused)
    ref.load_state_dict(fused.state_dict())
    fused.build_fused_weights()
    return fused, ref


_LAUNCH_EVIDENCE_SCRIPTS = {
    # MXFP4: the K3 fused block (MXFP8 activations x group-32 MXFP4 weights).
    "mxfp4": r"""
import torch
from test_kimi_k3_situ_moe import _K3Config, _make_block_pair

device = torch.device("cuda")
config = _K3Config()
fused, _ = _make_block_pair(config, device)
x = torch.randn(1, 16, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5
fused(x)
torch.cuda.synchronize()
assert fused._cubin_call_count == 1
""",
    # NVFP4: the routed MoE on the TRTLLM-Gen backend (group-16 scales).
    "nvfp4": r"""
import torch
from test_kimi_k3_situ_moe import (
    _TP_EXPERTS,
    _TP_HIDDEN,
    _TP_INTERMEDIATE,
    _load_nvfp4_bank_for,
    _make_nvfp4_expert_bank,
    _make_nvfp4_moe,
    _make_test_gate,
)

gate = _make_test_gate()
moe = _make_nvfp4_moe(gate, moe_backend="TRTLLM")
bank = _make_nvfp4_expert_bank(_TP_EXPERTS, _TP_INTERMEDIATE, _TP_HIDDEN)
_load_nvfp4_bank_for(moe, bank, "TRTLLM")

torch.manual_seed(5)
x = torch.randn(16, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
out = moe.forward(x, gate.compute_logits(x), all_rank_num_tokens=None)
torch.cuda.synchronize()
assert torch.isfinite(out).all()
""",
}

# What separates the two fused SiTu FC1 cubin families in the launch log.
_SITU_CUBIN_FAMILY = {"mxfp4": "MxE4m3_MxE2m1", "nvfp4": "E2m1_E2m1E2m1"}


@situ_supported
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_fused_forward_launches_situ_kernel(fmt):
    """Launch evidence: the FC1 kernel selected must be a siTuGlu cubin from
    the expected quantization family.

    ``siTuGlu`` alone only proves that *some* SiTu kernel ran. The family
    substring is what separates the MXFP4 drop from the NVFP4 one, so a path
    silently resolving to the other family still fails here.

    Runs in a subprocess because the C++ logger level is fixed at process
    start (TLLM_LOG_LEVEL) and TLLM_BATCHED_GEMM_PRINT_NAME logs at INFO.
    """
    import subprocess
    import sys

    env = dict(os.environ)
    env["TLLM_BATCHED_GEMM_PRINT_NAME"] = "1"
    env["TLLM_LOG_LEVEL"] = "INFO"
    this_dir = os.path.dirname(os.path.abspath(__file__))
    # The child process imports _torch from tests/unittest.
    unittest_root = os.path.abspath(os.path.join(this_dir, "..", "..", "..", ".."))
    env["PYTHONPATH"] = os.pathsep.join([this_dir, unittest_root, env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", _LAUNCH_EVIDENCE_SCRIPTS[fmt]],
        capture_output=True,
        text=True,
        env=env,
        cwd=this_dir,
        timeout=600,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, f"fused forward failed:\n{log[-4000:]}"
    assert "siTuGlu" in log, (
        "expected the FC1 launch log to name a siTuGlu kernel; got:\n" + log[-4000:]
    )
    family = _SITU_CUBIN_FAMILY[fmt]
    assert family.lower() in log.lower(), (
        f"expected a {fmt.upper()} ({family}) SiTu cubin; got:\n" + log[-4000:]
    )


@situ_supported
@pytest.mark.parametrize(
    "situ_beta,situ_linear_beta",
    [
        (4.0, 25.0),  # Kimi K3 defaults
        (2.5, 7.0),  # asymmetric non-defaults — catches alpha/beta swaps
    ],
    ids=["default_alpha_beta", "asymmetric_alpha_beta"],
)
@pytest.mark.parametrize("num_tokens", [1, 15, 256], ids=lambda n: f"tokens{n}")
def test_fused_matches_reference(num_tokens, situ_beta, situ_linear_beta):
    device = torch.device("cuda")
    config = _K3Config(
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
    )
    fused, ref = _make_block_pair(config, device)

    torch.manual_seed(7)
    x = torch.randn(1, num_tokens, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5
    out_fused = fused(x)
    out_ref = ref(x)

    # Error budget: MXFP8 activation quantization (FC1 input and FC1->FC2
    # intermediate) on top of shared canonical MXFP4 weights.
    assert torch.isfinite(out_fused).all() and torch.isfinite(out_ref).all()
    check_accuracy(out_fused, out_ref, atol=0.1, rtol=0.15, percent=0.95)


@situ_supported
def test_fused_matches_reference_with_latent_and_shared_experts():
    device = torch.device("cuda")
    config = _K3Config(
        hidden_size=512,
        routed_expert_hidden_size=256,
        latent_moe_use_norm=True,
        num_shared_experts=2,
    )
    fused, ref = _make_block_pair(config, device)

    torch.manual_seed(11)
    x = torch.randn(2, 33, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5
    out_fused = fused(x)
    out_ref = ref(x)
    assert out_fused.shape == x.shape and out_fused.dtype == x.dtype
    assert torch.isfinite(out_fused).all() and torch.isfinite(out_ref).all()
    check_accuracy(out_fused, out_ref, atol=0.1, rtol=0.15, percent=0.95)


@situ_supported
def test_fc1_swap_mutation_breaks_accuracy():
    """Packing gate-first (HF order) must break the numerics.

    Guards the w3-first packing convention: if the kernel accepted either
    order, this mutation would silently pass and the convention assert in
    the docs would be untestable.
    """
    device = torch.device("cuda")
    config = _K3Config()
    fused, ref = _make_block_pair(config, device)

    # Rebuild the fused buffers with w1/w3 swapped.
    from _torch.moe.models.kimi_k3.ref._moe_kernels import pack_routed_expert_weights

    swapped = pack_routed_expert_weights(
        w1_packed=fused.expert_bank.w3_packed,
        w1_scales=fused.expert_bank.w3_scales,
        w3_packed=fused.expert_bank.w1_packed,
        w3_scales=fused.expert_bank.w1_scales,
        w2_packed=fused.expert_bank.w2_packed,
        w2_scales=fused.expert_bank.w2_scales,
        device=device,
    )
    fused.gemm1_weights = swapped["gemm1_weights"]
    fused.gemm1_weights_scale = swapped["gemm1_weights_scale"]

    torch.manual_seed(13)
    x = torch.randn(1, 64, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5
    out_fused = fused(x)
    out_ref = ref(x)
    assert torch.isfinite(out_fused).all() and torch.isfinite(out_ref).all()
    with pytest.raises(Exception, match="Mismatch percentage"):
        check_accuracy(out_fused, out_ref, atol=0.1, rtol=0.15, percent=0.95)


@situ_supported
def test_swiglu_act_mutation_breaks_accuracy():
    """Running the same weights through SwiGlu kernels must not match SiTU."""
    device = torch.device("cuda")
    config = _K3Config()
    fused, ref = _make_block_pair(config, device)

    import _torch.moe.models.kimi_k3.ref._moe_kernels as mk

    torch.manual_seed(17)
    x = torch.randn(1, 64, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5

    orig = mk.invoke_native_situ_moe

    def swiglu_invoke(**kwargs):
        kwargs["act_type"] = int(ActType_TrtllmGen.SwiGlu)
        return orig(**kwargs)

    from _torch.moe.models.kimi_k3.ref import kimi_k3_moe_block

    kimi_k3_moe_block.invoke_native_situ_moe = swiglu_invoke
    try:
        out_fused = fused(x)
    finally:
        kimi_k3_moe_block.invoke_native_situ_moe = orig

    out_ref = ref(x)
    assert torch.isfinite(out_fused).all() and torch.isfinite(out_ref).all()
    with pytest.raises(Exception, match="Mismatch percentage"):
        check_accuracy(out_fused, out_ref, atol=0.1, rtol=0.15, percent=0.95)


# ---------------------------------------------------------------------------
# Routed MoE TP/EP split selection (CPU-only).
# ---------------------------------------------------------------------------


def test_mapping_records_moe_tp_ep_user_specified() -> None:
    # Auto default: -1 sentinels resolve to (moe_tp=tp, moe_ep=1) but must
    # NOT be flagged as a user request.
    auto = Mapping(world_size=8, tp_size=8)
    assert auto.moe_tp_size == 8 and auto.moe_ep_size == 1
    assert not auto.moe_tp_ep_user_specified

    tp = Mapping(world_size=8, tp_size=8, moe_tp_size=8, moe_ep_size=1)
    assert tp.moe_tp_ep_user_specified

    # Setting only one side still counts as explicit.
    ep = Mapping(world_size=8, tp_size=8, moe_ep_size=8)
    assert ep.moe_tp_ep_user_specified
    assert ep.moe_tp_size == 1 and ep.moe_ep_size == 8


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


def test_kimi_k3_explicit_cutedsl_rejects_degradation_to_cutlass(monkeypatch):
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


# ---------------------------------------------------------------------------
# The K3 model layer and TRTLLMGenFusedMoE both have to know which routed-expert
# formats trtllm-gen has a fused SiTu FC1 cubin for. They disagreed once: the
# model's copy was written when MXFP4 was the only drop (#17865) and #17940 then
# shipped the NVFP4 cubins and updated only the backend, so for a week an NVFP4
# K3 checkpoint raised at construction on a path that the kernels supported.
#
# It survived because every other SiTu test calls ``create_moe`` directly and so
# never reaches the model-layer guard -- the kernel path was green throughout.
# These two tests enter through the guard instead.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# MoE tensor-parallel shard parity (ConfigurableMoE / TRTLLM-Gen, GPU).
#
# Production K3 TP8 geometry per rank: ALL experts, intermediate 3072/8=384,
# latent hidden 3584, group-32 packed MXFP4 weights column-sharded (w1/w3)
# and row-sharded (w2) by the stock TRTLLM-Gen quant-method loaders. These
# tests run the identical shard shapes on ONE GPU by loading each simulated
# rank through the real `load_packed_mxfp4_expert` path with a proxy module
# exposing (tp_size, tp_rank), then summing the per-rank partial outputs.
# ---------------------------------------------------------------------------

_TP_HIDDEN = 3584
_TP_INTERMEDIATE = 3072
_TP_EXPERTS = 8
_TP_TOPK = 2


def _make_packed_expert_bank(num_experts, intermediate, hidden, seed=101):
    """Random group-32 packed MXFP4 tensors in checkpoint layout (uint8)."""
    gen = torch.Generator().manual_seed(seed)

    def nibbles(*shape):
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)

    def scales(*shape):
        # UE8M0 exponents 2^-9..2^-4 keep bf16 outputs well-conditioned.
        return torch.randint(118, 124, shape, generator=gen, dtype=torch.uint8)

    bank = []
    for _ in range(num_experts):
        bank.append(
            {
                "w1": nibbles(intermediate, hidden // 2),
                "w1_sf": scales(intermediate, hidden // 32),
                "w3": nibbles(intermediate, hidden // 2),
                "w3_sf": scales(intermediate, hidden // 32),
                "w2": nibbles(hidden, intermediate // 2),
                "w2_sf": scales(hidden, intermediate // 32),
            }
        )
    return bank


def _make_test_gate(num_experts=_TP_EXPERTS, top_k=_TP_TOPK, seed=71):
    """One deterministically-initialized gate SHARED by all modules under
    comparison: the fused routing kernel applies the gate's
    e_score_correction_bias per module, so a per-module `torch.empty`
    (garbage) bias would silently route the shard and whole-expert modules
    to different experts."""
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiK3MoEGate

    cfg = _K3Config(
        hidden_size=_TP_HIDDEN,
        num_experts=num_experts,
        num_experts_per_token=min(top_k, num_experts),
    )
    gate = KimiK3MoEGate(cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        gate.weight.copy_(torch.randn(gate.weight.shape, generator=gen, dtype=torch.float32) * 0.05)
        gate.e_score_correction_bias.copy_(
            torch.randn(gate.e_score_correction_bias.shape, generator=gen, dtype=torch.float32)
            * 0.1
        )
    return gate.cuda()


def _make_routed_moe(
    intermediate_size,
    gate,
    num_experts=_TP_EXPERTS,
    moe_backend="TRTLLM",
    routed_quant_config=None,
    gate_softcap=4.0,
    linear_softcap=25.0,
):
    """Mirror KimiK3MoERuntime's create_moe call on a single-rank mapping.

    The soft-caps are parameters rather than constants so a test can build two
    layers that differ in nothing else; they are trace-time constants inside
    the CuteDSL epilogue, so that is the only way to ask whether they reach the
    kernel cache key.
    """
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.moe.fused_moe import ConfigurableMoE, SiTuActivation, create_moe
    from tensorrt_llm.models.modeling_utils import QuantConfig

    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = num_experts
    pretrained_config.hidden_size = _TP_HIDDEN
    pretrained_config.intermediate_size = intermediate_size
    pretrained_config.torch_dtype = torch.bfloat16
    pretrained_config.activation_situ_beta = gate_softcap
    pretrained_config.activation_situ_linear_beta = linear_softcap
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(),
        moe_backend=moe_backend,
    )
    moe_kwargs = dict(
        routing_method=gate.routing_method,
        num_experts=num_experts,
        hidden_size=_TP_HIDDEN,
        intermediate_size=intermediate_size,
        dtype=torch.bfloat16,
        reduce_results=True,
        model_config=model_config,
        override_quant_config=(
            routed_quant_config
            if routed_quant_config is not None
            else QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
        ),
        layer_idx=0,
        communication_method=None,
        # Mirror KimiK3MoERuntime exactly: one activation for every backend,
        # naming the two soft-caps rather than the ABI registers they land in.
        activation=SiTuActivation(gate_softcap=gate_softcap, linear_softcap=linear_softcap),
    )
    moe = create_moe(**moe_kwargs, allow_backend_degradation=False).cuda()
    assert isinstance(moe, ConfigurableMoE)
    return moe


def _load_bank(moe, bank, tp_size=1, tp_rank=0):
    """Load packed experts through the production per-expert adapter.

    ``tp_size > 1`` simulates one MoE-TP rank: the proxy exposes the shard
    coordinates so the stock `load_weight_shard` slicing runs exactly as it
    would on a real multi-rank mapping, while the backing module holds the
    shard-sized parameters.
    """
    backend = moe.backend
    if hasattr(backend.quant_method, "load_packed_mxfp4_expert"):
        loader_module = backend
        if hasattr(backend, "scaling_vector_size"):
            loader_module = SimpleNamespace(
                expert_size_per_partition=backend.expert_size_per_partition,
                initial_local_expert_ids=backend.initial_local_expert_ids,
                scaling_vector_size=backend.scaling_vector_size,
                intermediate_size=_TP_INTERMEDIATE,
                intermediate_size_per_partition=_TP_INTERMEDIATE // tp_size,
                tp_size=tp_size,
                tp_rank=tp_rank,
                w3_w1_weight=backend.w3_w1_weight,
                w2_weight=backend.w2_weight,
                w3_w1_weight_scale=backend.w3_w1_weight_scale,
                w2_weight_scale=backend.w2_weight_scale,
            )
        for expert_id, tensors in enumerate(bank):
            backend.quant_method.load_packed_mxfp4_expert(
                loader_module,
                global_expert_id=expert_id,
                local_slot_id=expert_id,
                w1_weight=tensors["w1"],
                w1_weight_scale=tensors["w1_sf"],
                w2_weight=tensors["w2"],
                w2_weight_scale=tensors["w2_sf"],
                w3_weight=tensors["w3"],
                w3_weight_scale=tensors["w3_sf"],
            )
    else:
        weights = {}
        for expert_id, tensors in enumerate(bank):
            prefix = f"{expert_id}."
            weights.update(
                {
                    prefix + "w1.weight": tensors["w1"],
                    prefix + "w1.weight_scale": tensors["w1_sf"],
                    prefix + "w2.weight": tensors["w2"],
                    prefix + "w2.weight_scale": tensors["w2_sf"],
                    prefix + "w3.weight": tensors["w3"],
                    prefix + "w3.weight_scale": tensors["w3_sf"],
                }
            )
        backend.load_weights([weights])
    backend._weights_transformed = False
    moe.post_load_weights()
    return moe


@situ_supported
@pytest.mark.parametrize("tp_size", [2, 8, 16], ids=lambda n: f"tp{n}")
def test_tp_shard_loader_matches_manual_slice(tp_size: int) -> None:
    """The stock shard loaders must equal a manual contiguous slice.

    Guards the group-32 packed-byte / scale slicing assumptions: w1/w3
    column-shard along intermediate rows, w2 row-shard along the packed
    intermediate bytes and per-32-group scales.
    """
    ipp = _TP_INTERMEDIATE // tp_size
    num_experts = 2
    bank = _make_packed_expert_bank(num_experts, _TP_INTERMEDIATE, _TP_HIDDEN)
    gate = _make_test_gate(num_experts=num_experts)

    for tp_rank in (0, tp_size - 1):
        via_shard = _make_routed_moe(ipp, gate, num_experts=num_experts)
        _load_bank(via_shard, bank, tp_size=tp_size, tp_rank=tp_rank)

        rows = slice(tp_rank * ipp, (tp_rank + 1) * ipp)
        cols_packed = slice(tp_rank * (ipp // 2), (tp_rank + 1) * (ipp // 2))
        cols_sf = slice(tp_rank * (ipp // 32), (tp_rank + 1) * (ipp // 32))
        manual_bank = [
            {
                "w1": e["w1"][rows].contiguous(),
                "w1_sf": e["w1_sf"][rows].contiguous(),
                "w3": e["w3"][rows].contiguous(),
                "w3_sf": e["w3_sf"][rows].contiguous(),
                "w2": e["w2"][:, cols_packed].contiguous(),
                "w2_sf": e["w2_sf"][:, cols_sf].contiguous(),
            }
            for e in bank
        ]
        # The TP16 destination is physically padded from 192 to 256. Loading
        # the logical slice through a tp1 module exercises the same padding
        # and transform while providing an ownership-independent reference.
        via_manual = _make_routed_moe(ipp, gate, num_experts=num_experts)
        _load_bank(via_manual, manual_bank)

        for name in ("w3_w1_weight", "w2_weight", "w3_w1_weight_scale", "w2_weight_scale"):
            a = getattr(via_shard.backend, name).data
            b = getattr(via_manual.backend, name).data
            assert torch.equal(a, b), f"{name} mismatch for tp_size={tp_size} tp_rank={tp_rank}"


@situ_supported
@pytest.mark.parametrize("tp_size", [8, 16], ids=lambda n: f"tp{n}")
@pytest.mark.parametrize("num_tokens", [1, 16], ids=lambda n: f"tokens{n}")
def test_tp_sharded_forward_matches_whole_expert(num_tokens: int, tp_size: int) -> None:
    """Sum of the TP-shard partial outputs == whole-expert reference.

    Per-element MXFP4/MXFP8 numerics are identical between the two layouts
    (group-32 boundaries align: 384 and 192 are multiples of 32), so the only
    expected error is bf16 rounding of the per-shard FC2 partial sums. At TP16
    each shard's 192-wide slice is zero-padded to 256 and run as valid 192.
    """
    ipp = _TP_INTERMEDIATE // tp_size  # 384 at TP8; 192 at TP16 (the no-spec layout)
    bank = _make_packed_expert_bank(_TP_EXPERTS, _TP_INTERMEDIATE, _TP_HIDDEN)
    gate = _make_test_gate()

    whole = _make_routed_moe(_TP_INTERMEDIATE, gate)
    _load_bank(whole, bank)

    torch.manual_seed(3)
    x = torch.randn(num_tokens, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    router_logits = gate.compute_logits(x)

    out_whole = whole.forward(x, router_logits, all_rank_num_tokens=None)

    partial_sum = torch.zeros(num_tokens, _TP_HIDDEN, dtype=torch.float32, device="cuda")
    for tp_rank in range(tp_size):
        shard = _make_routed_moe(ipp, gate)
        _load_bank(shard, bank, tp_size=tp_size, tp_rank=tp_rank)
        out_shard = shard.forward(x, router_logits, all_rank_num_tokens=None)
        partial_sum += out_shard.float()
        del shard
        torch.cuda.empty_cache()

    partial_sum = partial_sum.to(torch.bfloat16)
    assert torch.isfinite(partial_sum).all()
    assert torch.isfinite(out_whole).all()
    check_accuracy(partial_sum, out_whole, atol=0.08, rtol=0.08, percent=0.98)


@situ_supported
@pytest.mark.parametrize("num_tokens", [1, 16, 128], ids=lambda n: f"tokens{n}")
@pytest.mark.parametrize(
    "num_experts,top_k",
    [
        pytest.param(8, 1, id="experts8-top1"),
        pytest.param(8, 2, id="experts8-top2"),
        pytest.param(32, 16, id="experts32-top16"),
    ],
)
# 3072 is 512-aligned; 2304 clears DeepGEMM's real `% 128` host check but not
# 512, so it exercises the two intermediate SF records whose TMA-alignment
# asserts `3rdparty/patches/deepgemm_mega_moe_intermediate_sf_alignment.patch`
# drops. Without both the patch and the relaxed `MegaMoEDeepGemm` guard, the
# 2304 arm either hard-aborts in `get_symm_buffer_size_for_mega_moe` or silently
# falls back to a non-MegaMoE backend and compares TRTLLM-Gen with itself.
@pytest.mark.parametrize("intermediate_size", [3072, 2304], ids=lambda n: f"inter{n}")
def test_megamoe_deepgemm_situ_matches_trtllm_gen(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    _single_rank_nccl_process_group: None,
) -> None:
    """Compare SiTU kernels with identical packed MXFP4 weights and routing.

    MegaMoE folds routing weights into the FC1 activation before its MXFP8
    requantization, while TRTLLM-Gen combines after the expert output. The
    quantized graphs therefore need semantic, rather than elementwise,
    parity: high cosine similarity and bounded relative L2 error.
    """
    bank = _make_packed_expert_bank(num_experts, intermediate_size, _TP_HIDDEN)
    gate = _make_test_gate(num_experts=num_experts, top_k=top_k)

    trtllm_gen = _load_bank(
        _make_routed_moe(intermediate_size, gate, num_experts=num_experts),
        bank,
    )
    mega_moe = _load_bank(
        _make_routed_moe(
            intermediate_size,
            gate,
            num_experts=num_experts,
            moe_backend="MEGAMOE_DEEPGEMM",
        ),
        bank,
    )
    # A fallback would compare TRTLLM-Gen against itself and pass vacuously.
    mega_backend = type(mega_moe.backend)
    assert "mega_moe" in mega_backend.__module__ and mega_backend is not type(trtllm_gen.backend), (
        f"MEGAMOE_DEEPGEMM fell back to {mega_backend.__module__}."
        f"{mega_backend.__name__} for intermediate_size={intermediate_size}"
    )

    torch.manual_seed(37)
    x = torch.randn(num_tokens, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    router_logits = gate.compute_logits(x)

    with torch.inference_mode():
        trtllm_gen_output = trtllm_gen(x, router_logits)
        mega_moe_output = mega_moe(x, router_logits)

    assert torch.isfinite(mega_moe_output).all()
    diff = (mega_moe_output.float() - trtllm_gen_output.float()).abs()
    ref = trtllm_gen_output.float()
    cosine = torch.nn.functional.cosine_similarity(
        mega_moe_output.float().flatten(),
        ref.flatten(),
        dim=0,
    )
    relative_l2 = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref)
    print(
        f"M={num_tokens}, experts={num_experts}, top_k={top_k}: "
        f"cosine={cosine.item():.8f}, "
        f"relative_l2={relative_l2.item():.8f}, "
        f"mean_abs={diff.mean().item():.8f}, "
        f"p99_abs={torch.quantile(diff, 0.99).item():.8f}, "
        f"max_abs={diff.max().item():.8f}"
    )
    assert cosine > 0.998
    assert relative_l2 < 0.06


# ---------------------------------------------------------------------------
# NVFP4 streaming expert loading (nvidia/Kimi-K3-NVFP4).
#
# K3 never calls the MoE backend's whole-checkpoint ``load_weights``: the
# checkpoint is 1.5 TB, so experts are streamed one at a time through a
# per-expert adapter. For NVFP4 that adapter is
# ``NVFP4FusedMoEMethod.load_streaming_nvfp4_expert``, and the property that
# matters is that it lands the model in exactly the state ``load_weights``
# would have. Nothing about a wrong [w1 | w3] order or a lost slot raises —
# shapes still match and only accuracy moves — so it is asserted here.
# ---------------------------------------------------------------------------

_NVFP4_GROUP_SIZE = 16

nvfp4_moe_supported = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 100,
    reason="NVFP4 Cutlass MoE requires Blackwell (SM100+)",
)


@nvfp4_moe_supported
def test_tp16_nvfp4_padded_loaders_preserve_rank_ownership():
    """All four NVFP4 loaders slice rank 15 before adding a zero tail."""
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod

    method = object.__new__(NVFP4TRTLLMGenFusedMoEMethod)
    method.weight_alignment, method.input_hidden_alignment = method.resolve_alignments(
        _TP_HIDDEN, _TP_INTERMEDIATE // 16
    )
    module = SimpleNamespace(
        intermediate_size=_TP_INTERMEDIATE,
        intermediate_size_per_partition=_TP_INTERMEDIATE // 16,
        is_gated_activation=True,
        scaling_vector_size=_NVFP4_GROUP_SIZE,
        tp_size=16,
        tp_rank=15,
    )
    device = torch.device("cuda")

    # Use periods coprime to the shard widths so that each rank has distinct data.
    w1 = (
        torch.arange(_TP_INTERMEDIATE * 2, dtype=torch.int64)
        .reshape(_TP_INTERMEDIATE, 2)
        .remainder(251)
        .to(torch.uint8)
    )
    w3 = (w1 + 37).to(torch.uint8)
    w3_w1_dst = torch.full((512, 2), 0xFF, dtype=torch.uint8, device=device)
    method.load_expert_w3_w1_weight(module, w1, w3, w3_w1_dst)
    w3_dst, w1_dst = w3_w1_dst.chunk(2, dim=0)
    assert torch.equal(w3_dst[:192].cpu(), w3[-192:])
    assert torch.equal(w1_dst[:192].cpu(), w1[-192:])
    assert torch.count_nonzero(w3_dst[192:]) == 0
    assert torch.count_nonzero(w1_dst[192:]) == 0

    w2 = (
        torch.arange(2 * (_TP_INTERMEDIATE // 2), dtype=torch.int64)
        .reshape(2, _TP_INTERMEDIATE // 2)
        .remainder(251)
        .to(torch.uint8)
    )
    w2_dst = torch.full((2, 128), 0xFF, dtype=torch.uint8, device=device)
    method.load_expert_w2_weight(module, w2, w2_dst)
    assert torch.equal(w2_dst[:, :96].cpu(), w2[:, -96:])
    assert torch.count_nonzero(w2_dst[:, 96:]) == 0

    w1_sf = (
        torch.arange(_TP_INTERMEDIATE * 2, dtype=torch.float32)
        .reshape(_TP_INTERMEDIATE, 2)
        .remainder(17)
        .div(8)
        .to(torch.float8_e4m3fn)
    )
    w3_sf = (w1_sf.float() + 0.25).to(torch.float8_e4m3fn)
    w3_w1_sf_dst = torch.full((512, 2), 1.0, dtype=torch.float8_e4m3fn, device=device)
    method.load_expert_w3_w1_weight_scale_nvfp4(module, w1_sf, w3_sf, w3_w1_sf_dst)
    w3_sf_dst, w1_sf_dst = w3_w1_sf_dst.chunk(2, dim=0)
    assert torch.equal(w3_sf_dst[:192].float().cpu(), w3_sf[-192:].float())
    assert torch.equal(w1_sf_dst[:192].float().cpu(), w1_sf[-192:].float())
    assert torch.count_nonzero(w3_sf_dst[192:].float()) == 0
    assert torch.count_nonzero(w1_sf_dst[192:].float()) == 0

    w2_sf = (
        torch.arange(2 * (_TP_INTERMEDIATE // _NVFP4_GROUP_SIZE), dtype=torch.float32)
        .reshape(2, _TP_INTERMEDIATE // _NVFP4_GROUP_SIZE)
        .remainder(17)
        .div(8)
        .to(torch.float8_e4m3fn)
    )
    w2_sf_dst = torch.full((2, 16), 1.0, dtype=torch.float8_e4m3fn, device=device)
    method.load_expert_w2_weight_scale_nvfp4(module, w2_sf, w2_sf_dst)
    assert torch.equal(w2_sf_dst[:, :12].float().cpu(), w2_sf[:, -12:].float())
    assert torch.count_nonzero(w2_sf_dst[:, 12:].float()) == 0


def _skip_if_backend_unavailable(moe_backend):
    """Skip a CUTEDSL parametrization when the CuTe DSL wheel is absent.

    Probed here rather than in a ``pytest.mark.skipif``, because the marker
    is evaluated at collection time and importing ``cute_dsl_utils`` that
    early puts the wheel's package directory on ``sys.path`` for every other
    test file in the session.
    """
    if moe_backend == "CUTEDSL_FC12":
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

        # The fused FC1+FC2 kernel is Rubin-only; can_implement() turns every
        # other SM down, so there is no end-to-end path to exercise.
        if get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            pytest.skip("CUTEDSL_FC12 needs SM107 and CuTe DSL Rubin support")
        return
    if moe_backend != "CUTEDSL":
        return
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CuteDSL MoE requires the CuTe DSL wheel")
    # nvfp4_moe_supported admits every SM >= 100; the CuteDSL act-fusion
    # kernels with a SiTU epilogue exist for SM100/SM103 and SM107 (Rubin).
    sm_version = get_sm_version()
    if sm_version not in (100, 103, 107):
        pytest.skip(f"CuteDSL SiTU MoE needs SM100/SM103/SM107, got SM{sm_version}")
    if sm_version == 107:
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

        if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            pytest.skip("CuteDSL SiTU MoE on SM107 needs CuTe DSL Rubin support")


def _make_nvfp4_expert_bank(num_experts, intermediate, hidden, seed=907):
    """Random NVFP4 tensors in ``nvidia/Kimi-K3-NVFP4`` checkpoint layout."""
    gen = torch.Generator().manual_seed(seed)

    def nibbles(*shape):
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)

    def block_scales(*shape):
        # Modest exponents keep the dequantized weights well-conditioned.
        return (
            torch.randint(120, 132, shape, generator=gen, dtype=torch.int32)
            .to(torch.float32)
            .div(126.0)
            .to(torch.float8_e4m3fn)
        )

    bank = []
    for _ in range(num_experts):
        expert = {
            "w1.weight": nibbles(intermediate, hidden // 2),
            "w1.weight_scale": block_scales(intermediate, hidden // _NVFP4_GROUP_SIZE),
            "w3.weight": nibbles(intermediate, hidden // 2),
            "w3.weight_scale": block_scales(intermediate, hidden // _NVFP4_GROUP_SIZE),
            "w2.weight": nibbles(hidden, intermediate // 2),
            "w2.weight_scale": block_scales(hidden, intermediate // _NVFP4_GROUP_SIZE),
        }
        for w in ("w1", "w2", "w3"):
            # The real checkpoint stores one global weight scale per tensor and
            # a static activation scale of 1.0.
            expert[f"{w}.weight_scale_2"] = torch.tensor(0.00012207, dtype=torch.float32)
            expert[f"{w}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
        bank.append(expert)
    return bank


def _make_nvfp4_moe(
    gate, num_experts=_TP_EXPERTS, moe_backend="CUTLASS", gate_softcap=4.0, linear_softcap=25.0
):
    """NVFP4 + SiTU routed MoE on either FP4 backend.

    Both take the same ``SiTuActivation`` carrier; CUTLASS serves it as an
    ``ActivationType`` its kernels branch on, TRTLLM-Gen with the fused
    ``Bmm_E2m1_E2m1E2m1_..._siTuGlu_*`` FC1 cubins (group-16 block scales).
    ``_make_routed_moe`` already mirrors both of KimiK3MoERuntime's branches,
    so the backend is the only variable.
    """
    from tensorrt_llm.models.modeling_utils import QuantConfig

    return _make_routed_moe(
        _TP_INTERMEDIATE,
        gate,
        num_experts=num_experts,
        moe_backend=moe_backend,
        routed_quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=_NVFP4_GROUP_SIZE),
        gate_softcap=gate_softcap,
        linear_softcap=linear_softcap,
    )


def _stream_nvfp4_bank(moe, bank, swap_w1_w3=False, num_threads=1, *, check_drain=False):
    """Load a bank through the per-expert streaming adapter K3 uses."""
    backend = moe.backend
    quant_method = backend.quant_method
    quant_method.prepare_streaming_expert_load(backend)

    def load_one(expert_id):
        tensors = dict(bank[expert_id])
        if swap_w1_w3:
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                tensors[f"w1.{kind}"], tensors[f"w3.{kind}"] = (
                    tensors[f"w3.{kind}"],
                    tensors[f"w1.{kind}"],
                )
        quant_method.load_streaming_nvfp4_expert(
            backend,
            global_expert_id=expert_id,
            local_slot_id=expert_id,
            **{
                f"{w}_{kind}": tensors[f"{w}.{kind}"]
                for w in ("w1", "w2", "w3")
                for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")
            },
        )

        if check_drain:
            assert not backend.tmp_cutlass_w3_w1_weights, expert_id
            assert not backend.tmp_cutlass_w3_w1_weight_scales, expert_id

    if num_threads > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            list(pool.map(load_one, range(len(bank))))
    else:
        for expert_id in range(len(bank)):
            load_one(expert_id)

    backend.process_weights_after_loading()
    return backend


def _load_nvfp4_bank_whole(moe, bank):
    """Load the same bank through the stock whole-checkpoint path."""
    weights = {}
    for expert_id, tensors in enumerate(bank):
        for key, value in tensors.items():
            weights[f"{expert_id}.{key}"] = value
    moe.backend.load_weights([weights])
    return moe.backend


def _load_nvfp4_bank_for(moe, bank, moe_backend):
    """Load a bank and run the post-load transform, ready for ``forward``.

    CUTLASS uses the K3 checkpoint loader's per-expert streaming adapter.
    ``test_nvfp4_streaming_expert_load_matches_whole_checkpoint`` checks its buffers.
    TRTLLM-Gen's NVFP4 quant method does not override
    ``prepare_streaming_expert_load``, so it takes the stock whole-checkpoint
    path instead; the loader is not what these tests are about, the kernel is.
    """
    if moe_backend == "CUTLASS":
        backend = _stream_nvfp4_bank(moe, bank)
        # _stream_nvfp4_bank already ran process_weights_after_loading, which
        # the whole-checkpoint path leaves to post_load_weights below.
        backend._weights_transformed = False
    else:
        backend = _load_nvfp4_bank_whole(moe, bank)
    moe.post_load_weights()
    return backend


_NVFP4_LOADED_STATE = (
    "w3_w1_weight",
    "w2_weight",
    "w3_w1_weight_scale",
    "w2_weight_scale",
    "fc31_alpha",
    "fc2_alpha",
    "fc31_input_scale",
    "fc2_input_scale",
)


def _bitwise_equal(actual, expected):
    """Exact equality, including for the packed / float8 buffers.

    ``torch.equal`` refuses float8 operands, so those are compared through a
    uint8 reinterpretation — which in turn needs a non-0-dim tensor, hence the
    ``reshape(-1)`` for the scalar input scales.
    """
    if actual.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        actual = actual.reshape(-1).view(torch.uint8)
        expected = expected.reshape(-1).view(torch.uint8)
    return torch.equal(actual, expected)


@nvfp4_moe_supported
@pytest.mark.parametrize("num_threads", [1, 4], ids=lambda n: f"threads{n}")
def test_nvfp4_streaming_expert_load_matches_whole_checkpoint(num_threads: int) -> None:
    """Compare streamed weights with the full checkpoint using one thread and K3's four threads."""
    bank = _make_nvfp4_expert_bank(_TP_EXPERTS, _TP_INTERMEDIATE, _TP_HIDDEN)
    gate = _make_test_gate()

    reference = _load_nvfp4_bank_whole(_make_nvfp4_moe(gate), bank)
    streamed = _stream_nvfp4_bank(
        _make_nvfp4_moe(gate), bank, num_threads=num_threads, check_drain=num_threads == 1
    )

    assert streamed._streamed_expert_slots == set(range(_TP_EXPERTS))
    for name in _NVFP4_LOADED_STATE:
        expected = getattr(reference, name).data
        actual = getattr(streamed, name).data
        assert actual.shape == expected.shape, name
        assert _bitwise_equal(actual, expected), name

    if num_threads == 1:
        # Swapping gate and up must change the packed bytes without changing the shape.
        swapped = _stream_nvfp4_bank(_make_nvfp4_moe(gate), bank, swap_w1_w3=True)
        assert swapped.w3_w1_weight.shape == reference.w3_w1_weight.shape
        assert not _bitwise_equal(swapped.w3_w1_weight.data, reference.w3_w1_weight.data)


@nvfp4_moe_supported
def test_nvfp4_streaming_expert_load_rejects_duplicate_slot() -> None:
    bank = _make_nvfp4_expert_bank(2, _TP_INTERMEDIATE, _TP_HIDDEN)
    gate = _make_test_gate()
    moe = _make_nvfp4_moe(gate)
    backend = moe.backend
    backend.quant_method.prepare_streaming_expert_load(backend)

    kwargs = dict(
        global_expert_id=0,
        local_slot_id=0,
        **{
            f"{w}_{kind}": bank[0][f"{w}.{kind}"]
            for w in ("w1", "w2", "w3")
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")
        },
    )
    backend.quant_method.load_streaming_nvfp4_expert(backend, **kwargs)
    with pytest.raises(ValueError, match="loaded twice"):
        backend.quant_method.load_streaming_nvfp4_expert(backend, **kwargs)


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


def test_materialize_handles_scalar_lazy_safetensors(tmp_path):
    """The NVFP4 checkpoint stores weight_scale_2 / input_scale as 0-dim.

    ``_materialize`` realizes a lazy slice with ``[:]``, which a 0-dim entry
    rejects — so the fallback (non-file-grouped) expert load died on the very
    first NVFP4 scalar it touched.
    """
    import safetensors.torch
    from safetensors import safe_open

    pytest.importorskip("fla")
    from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _materialize

    scalar = torch.tensor(0.00012207, dtype=torch.float32)
    matrix = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_file({"scalar": scalar, "matrix": matrix}, path)

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        assert torch.equal(_materialize(handle.get_slice("scalar")), scalar)
        assert torch.equal(_materialize(handle.get_slice("matrix")), matrix)
    assert torch.equal(_materialize(scalar), scalar)


@nvfp4_moe_supported
def test_nvfp4_streamed_experts_forward_runs() -> None:
    """End-to-end guard for the geometry the loader writes into.

    The buffer-equality tests compare two loaders against each other, so they
    stay green even when both write into a wrongly-shaped destination. Only
    running the kernel catches that.
    """
    bank = _make_nvfp4_expert_bank(_TP_EXPERTS, _TP_INTERMEDIATE, _TP_HIDDEN)
    gate = _make_test_gate()
    moe = _make_nvfp4_moe(gate)

    backend = _stream_nvfp4_bank(moe, bank)
    assert backend.w3_w1_weight.shape[1] == 2 * _TP_INTERMEDIATE
    backend._weights_transformed = False
    moe.post_load_weights()

    torch.manual_seed(5)
    x = torch.randn(16, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    out = moe.forward(x, gate.compute_logits(x), all_rank_num_tokens=None)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def _situ_reference_moe(x, router_logits, routing_method, w1, w2, w3, beta, linear_beta):
    """Golden K3 routed-MoE, straight from the SituAndMul definition.

    ``out = [beta*tanh(g/beta)*sigmoid(g)] * [linear_beta*tanh(u/linear_beta)]``
    with g = w1(x) (gate_proj) and u = w3(x) (up_proj).
    """
    ids, weights = routing_method.apply(router_logits)
    out = torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    for token in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = int(ids[token, slot])
            g = xf[token] @ w1[e].float().t()
            u = xf[token] @ w3[e].float().t()
            situ = beta * torch.tanh(g / beta) * torch.sigmoid(g)
            u = linear_beta * torch.tanh(u / linear_beta)
            out[token] += float(weights[token, slot]) * ((situ * u) @ w2[e].float().t())
    return out


_SiTUExpertWeights = tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]


def _make_situ_expert_weights(inter: int) -> _SiTUExpertWeights:
    # A scale of 0.05 makes the weights 6–15 times larger than the checkpoint weights.
    # This keeps the SiTU and SwiGLU outputs distinguishable after NVFP4 quantization.
    num_experts, hidden = _TP_EXPERTS, _TP_HIDDEN
    w1 = [
        torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    w3 = [
        torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    w2 = [
        torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    return w1, w2, w3


@pytest.mark.post_merge
@nvfp4_moe_supported
def test_cutlass_situ_bf16_matches_reference() -> None:
    """CUTLASS + SiTU in BF16, against the golden activation. No quantization.

    This is the unambiguous form of the question the NVFP4 GSM8K collapse
    raised. With unquantized weights there is no 4-bit noise to hide behind,
    so a wrong FC1 half assignment or a swapped alpha/beta cannot pass, and
    nothing about the NVFP4 loader is involved.
    """
    from tensorrt_llm.models.modeling_utils import QuantConfig

    num_experts, hidden, inter = _TP_EXPERTS, _TP_HIDDEN, 512
    gate = _make_test_gate(num_experts=num_experts)
    moe = _make_routed_moe(
        inter,
        gate,
        num_experts=num_experts,
        moe_backend="CUTLASS",
        routed_quant_config=QuantConfig(),
    )

    torch.manual_seed(77)
    w1, w2, w3 = _make_situ_expert_weights(inter)
    weights = {}
    for e in range(num_experts):
        weights[f"{e}.w1.weight"] = w1[e]
        weights[f"{e}.w2.weight"] = w2[e]
        weights[f"{e}.w3.weight"] = w3[e]
    moe.backend.load_weights([weights])
    moe.backend._weights_transformed = False
    moe.post_load_weights()

    x = torch.randn(8, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
    router_logits = gate.compute_logits(x)
    actual = moe.forward(x, router_logits, all_rank_num_tokens=None).float()
    expected = _situ_reference_moe(
        x, router_logits, gate.routing_method, w1, w2, w3, beta=4.0, linear_beta=25.0
    )

    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    rel_l2 = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    print(f"cutlass-situ-bf16 vs reference: cosine={cosine.item():.6f} rel_l2={rel_l2.item():.6f}")
    assert cosine > 0.999, f"cosine={cosine.item()}, rel_l2={rel_l2.item()}"


def _quantize_expert_to_nvfp4(w1, w2, w3, input_scale):
    """One expert's checkpoint tensors, in nvidia/Kimi-K3-NVFP4's layout.

    w1 and w3 must share a global scale: the loader asserts their
    weight_scale_2 match when it folds them into a single fc31 alpha.
    """
    sv = _NVFP4_GROUP_SIZE
    w13_global = torch.min((448 * 6) / w1.abs().max().float(), (448 * 6) / w3.abs().max().float())
    w2_global = (448 * 6) / w2.abs().max().float()

    def q(w, g):
        packed, sf = torch.ops.trtllm.fp4_quantize(w, g, sv, False)
        # The checkpoint stores plain per-block scales; the swizzle is applied
        # by the backend at load time.
        return packed.cpu(), torch.ops.trtllm.block_scale_interleave_reverse(
            sf.cpu().view(w.shape[0], -1)
        )

    out = {}
    for name, w, g in (("w1", w1, w13_global), ("w3", w3, w13_global), ("w2", w2, w2_global)):
        packed, sf = q(w, g)
        out[f"{name}.weight"] = packed
        out[f"{name}.weight_scale"] = sf
        out[f"{name}.weight_scale_2"] = (1.0 / g).cpu().float()
        out[f"{name}.input_scale"] = torch.tensor(input_scale, dtype=torch.float32)
    return out


def _make_situ_nvfp4_inputs(
    input_scale: float | None,
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]], _SiTUExpertWeights]:
    """Build the SiTU input, NVFP4 checkpoint and original BF16 reference weights."""
    torch.manual_seed(91)
    x = torch.randn(8, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    if input_scale is None:
        input_scale = float(x.abs().max().float() / (448 * 6))
    w1, w2, w3 = _make_situ_expert_weights(_TP_INTERMEDIATE)
    bank = [_quantize_expert_to_nvfp4(w1[e], w2[e], w3[e], input_scale) for e in range(_TP_EXPERTS)]
    return x, bank, (w1, w2, w3)


# Derived from the NVFP4 error budget, NOT fitted to a measurement.
#
# One NVFP4 round trip of Gaussian data -- the e2m1 grid {0,.5,1,1.5,2,3,4,6}
# under a per-16 e4m3 block scale -- costs eps = 0.0950 relative L2. Both the
# model and the kernel agree on that: the checkpoint weights here round-trip at
# 0.09515 / 0.09510 / 0.09512.
#
# Quantization error does not amplify through a dot product of random data, so
# N independent stages compose as sqrt(N)*eps. With both references built from
# the dequantized checkpoint the weight stages cancel and three remain: the
# activation reaching the gate, the activation reaching the up projection --
# independent because they pass through different weight matrices, and SiTU
# multiplies them -- and the FC1->FC2 intermediate. So the floor is
#
#     sqrt(3) * 0.0950 = 0.1645
#
# Measured 2026-09-17 over 6 seeds x {CUTLASS, TRTLLM, CUTEDSL}: 0.1613 to
# 0.1656, i.e. 0.980 to 1.006 of the prediction, with the norm ratio in
# 0.9992..1.0035. The budget is confirmed, not calibrated.
#
# 0.20 is that floor plus ~21% of engineering headroom against a +-2% spread.
# It catches a SiTU scaled wrong by >=11.4%, since a scale error s shows up as
# sqrt(s**2 + 0.1645**2). It also sits under the plain-SwiGLU distance
# (>=0.2050 measured), though catching that is the ordering assertion's job.
#
# IF THIS FIRES, SUSPECT AN EXTRA QUANTIZATION STAGE BEFORE SUSPECTING THE
# BOUND: sqrt(4)*eps is 0.190 and sqrt(5)*eps is 0.212. The leading digit here
# is engineering judgement; the exponent is arithmetic. Do not move it.
_SITU_NVFP4_REL_L2_MAX = 0.20


def _dequantize_expert_bank(bank):
    """The expert weights the kernel actually sees, back in float32.

    A golden built from the ORIGINAL bf16 weights differs from the kernel by
    the whole 4-bit quantization error -- measured at 54% relative L2 on this
    configuration, which is an order of magnitude larger than any activation
    bug it is meant to expose. That leaves only an ordering comparison, and an
    ordering comparison cannot see a mis-scaled SiTU at all. Reading the
    checkpoint tensors back instead puts the same weights on both sides, so
    what remains is the kernel's own arithmetic and an absolute bound becomes
    meaningful.

    This uses the same dequantization op as ``e2m1_and_ufp8_scale_to_float_tensor_v2``
    in ``tests/unittest/_torch/moe/kernels/serial/test_moe.py``. The layout arguments
    follow ``_quantize_expert_to_nvfp4``, which stores UE4M3 block scales
    (``sfUseUE8M0=False`` -> ``sfType=1``) already de-swizzled by
    ``block_scale_interleave_reverse`` (-> ``isSfSwizzledLayout=False``).
    """

    def deq(name):
        return torch.ops.tensorrt_llm.e2m1_and_ufp8sf_scale_to_float_v2(
            bank[f"{name}.weight"].cpu(),
            bank[f"{name}.weight_scale"].cpu().reshape(-1),
            bank[f"{name}.weight_scale_2"].cpu().float().reshape(1),
            _NVFP4_GROUP_SIZE,
            1,
            False,
        ).cuda()

    return deq("w1"), deq("w2"), deq("w3")


@nvfp4_moe_supported
@pytest.mark.parametrize(
    "moe_backend,input_scale",
    [
        pytest.param("CUTLASS", 1.0, id="CUTLASS-static_1.0", marks=pytest.mark.post_merge),
        pytest.param("TRTLLM", 1.0, id="TRTLLM-static_1.0"),
        pytest.param("CUTEDSL", 1.0, id="CUTEDSL-static_1.0"),
        pytest.param("CUTEDSL_FC12", 1.0, id="CUTEDSL_FC12-static_1.0"),
        # derived_act_scale is a CUTLASS-path finding (see the reason below),
        # so it stays pinned to CUTLASS rather than becoming a strict xfail the
        # TRTLLM-Gen path would have to reproduce.
        pytest.param(
            "CUTLASS",
            None,
            id="CUTLASS-derived_act_scale",
            marks=[
                pytest.mark.post_merge,
                pytest.mark.xfail(
                    strict=True,
                    reason="OPEN: the conventional NVFP4 activation global scale is the WORSE "
                    "of the two. Measured cosine/rel_l2 vs the golden activation: "
                    "static 1.0 -> 0.9727/0.234, derived (448*6)/amax -> 0.8757/0.538. "
                    "Correct NVFP4 scaling maps amax onto the FP4xE4M3 range and should "
                    "reduce error, not double it, so this points at the activation scale "
                    "being applied more than once somewhere on the CUTLASS SiTU path -- "
                    "which a checkpoint shipping input_scale=1.0 cannot expose, because "
                    "applying 1.0 twice is still 1.0. nvidia/Kimi-K3-NVFP4 ships exactly "
                    "that, so this does not affect the current bring-up (GSM8K 96.40 "
                    "confirms the shipped configuration). strict=True so that fixing it "
                    "reports here instead of passing silently.",
                ),
            ],
        ),
    ],
)
def test_nvfp4_experts_match_situ_reference(moe_backend: str, input_scale: float | None) -> None:
    """Check NVFP4 scale handling and distinguish SiTU from a SwiGLU fallback.

    At checkpoint scale, their outputs differ by only 0.4%. The checkpoint uses input_scale=1.0.
    """
    _skip_if_backend_unavailable(moe_backend)
    gate = _make_test_gate()
    x, bank, (w1, w2, w3) = _make_situ_nvfp4_inputs(input_scale)

    moe = _make_nvfp4_moe(gate, moe_backend=moe_backend)
    _load_nvfp4_bank_for(moe, bank, moe_backend)

    router_logits = gate.compute_logits(x)
    actual = moe.forward(x, router_logits, all_rank_num_tokens=None).float()

    if moe_backend in ("CUTLASS", "TRTLLM"):
        # Compare against the original BF16 weights to check activation scaling.
        expected = _situ_reference_moe(
            x, router_logits, gate.routing_method, w1, w2, w3, beta=4.0, linear_beta=25.0
        )

        cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        rel_l2 = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
        print(
            f"nvfp4[{moe_backend}][{input_scale}] vs reference: "
            f"cosine={cosine.item():.6f} rel_l2={rel_l2.item():.6f}"
        )
        assert cosine > 0.95, f"cosine={cosine.item()}, rel_l2={rel_l2.item()}"
    if input_scale is None:
        # Compare SiTU and SwiGLU only at the checkpoint scale (input_scale=1.0).
        return

    # Compare both activations with the same dequantized checkpoint weights.
    dq = [_dequantize_expert_bank(b) for b in bank]
    w1q, w2q, w3q = ([d[i] for d in dq] for i in range(3))

    situ = _situ_reference_moe(
        x, router_logits, gate.routing_method, w1q, w2q, w3q, beta=4.0, linear_beta=25.0
    )
    swiglu = _plain_swiglu_reference_moe(x, router_logits, gate.routing_method, w1q, w2q, w3q)

    def score(ref):
        cos = torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0)
        l2 = torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref)
        return cos.item(), l2.item()

    situ_cos, situ_l2 = score(situ)
    swiglu_cos, swiglu_l2 = score(swiglu)
    # rel_l2**2 == r**2 - 2*r*cos + 1 with r the norm ratio, so printing r and
    # cosine splits the asserted number into a pure-magnitude and a
    # pure-direction half: r off with cosine intact is a scaling fault, the
    # reverse is the wrong activation.
    norm_ratio = (torch.linalg.vector_norm(actual) / torch.linalg.vector_norm(situ)).item()
    print(
        f"NVFP4[{moe_backend}] kernel vs SiTU ref:         "
        f"cosine={situ_cos:.6f} rel_l2={situ_l2:.6f} |k|/|ref|={norm_ratio:.6f}\n"
        f"NVFP4[{moe_backend}] kernel vs plain SwiGLU ref: "
        f"cosine={swiglu_cos:.6f} rel_l2={swiglu_l2:.6f}"
    )
    # Which reference it is nearer: the diagnosis. Says what went wrong, not
    # whether something did -- and being scale-free it accepts a SiTU output
    # scaled by any constant, so it cannot be the only assertion.
    assert situ_cos > swiglu_cos, (
        f"the NVFP4 {moe_backend} kernel matches a plain SwiGLU reference better "
        f"than the SiTU one (situ={situ_cos:.6f}, swiglu={swiglu_cos:.6f}): the "
        f"quantized path is not applying SiTU"
    )
    # The gate. rel_l2 rather than cosine because cosine is scale-invariant:
    # a correct SiTU multiplied by two still scores 1.0, so an epilogue that
    # applies a scale twice passes the ordering check above untouched.
    assert situ_l2 < _SITU_NVFP4_REL_L2_MAX, (
        f"the NVFP4 {moe_backend} kernel is {situ_l2:.6f} relative L2 from the "
        f"SiTU reference, over the {_SITU_NVFP4_REL_L2_MAX} bound whose floor "
        f"is sqrt(3)*0.0950 = 0.1645. Both references use the dequantized "
        f"checkpoint weights, so 4-bit weight error is already cancelled. "
        f"|k|/|ref|={norm_ratio:.6f} and cosine={situ_cos:.6f} split this: a "
        f"norm ratio away from 1.0 with cosine intact is a scaling fault, "
        f"which cosine alone cannot see. If both look right, the residual has "
        f"gained a quantization stage -- sqrt(4)*0.0950 is 0.190"
    )


def _plain_swiglu_reference_moe(x, router_logits, routing_method, w1, w2, w3):
    """Same routing/geometry as the SiTU reference, but plain SwiGLU.

    ``up * silu(gate)`` -- what the FC1 epilogue actually computes when it
    does not run SiTU. This is the realistic wrong answer, so it is the one
    worth measuring against: an earlier revision compared with SwigluBias
    (``gate*sigmoid(gate*alpha)*(up+beta)``), which no epilogue on this path
    computes, so a genuine SwiGLU fallback sat far from both references and
    still satisfied a "closer to SiTU" ordering.

    The dequant alpha is already folded into ``g`` and ``u`` here, exactly as
    the kernel applies it to the accumulator before either epilogue.
    """
    ids, weights = routing_method.apply(router_logits)
    out = torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    for token in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = int(ids[token, slot])
            g = xf[token] @ w1[e].float().t()
            u = xf[token] @ w3[e].float().t()
            h = u * (g * torch.sigmoid(g))
            out[token] += float(weights[token, slot]) * (h @ w2[e].float().t())
    return out


@nvfp4_moe_supported
def test_cutedsl_situ_betas_reach_the_kernel_cache_key(monkeypatch):
    """Each soft-cap must distinguish runner identities and compiled kernels.

    Fix FC1 and outer tactics so beta changes cannot be hidden by another
    tile's cache entry. Change each cap independently, then change both.
    References use the same dequantized checkpoint weights as the kernel.
    """
    _skip_if_backend_unavailable("CUTEDSL")
    from tensorrt_llm._torch.autotuner import AutoTuner

    tuner = AutoTuner.get()
    choose_one = tuner.choose_one
    identities = set()

    def fixed_tactic(custom_op, runners, tuning_config, inputs, **kwargs):
        if custom_op == "CuteDslFusedMoE::run_moe_nvfp4":
            return runners[0], -1
        if custom_op == "trtllm::cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell":
            identities.add(runners[0].unique_id())
            return runners[0], -1
        return choose_one(custom_op, runners, tuning_config, inputs, **kwargs)

    monkeypatch.setattr(tuner, "choose_one", fixed_tactic)
    gate = _make_test_gate()
    x, bank, _ = _make_situ_nvfp4_inputs(input_scale=1.0)
    dq = [_dequantize_expert_bank(b) for b in bank]
    w1q, w2q, w3q = ([d[i] for d in dq] for i in range(3))
    router_logits = gate.compute_logits(x)

    outputs = {}
    for gate_softcap, linear_softcap in ((4.0, 25.0), (2.0, 25.0), (4.0, 10.0), (2.0, 10.0)):
        moe = _make_nvfp4_moe(
            gate,
            moe_backend="CUTEDSL",
            gate_softcap=gate_softcap,
            linear_softcap=linear_softcap,
        )
        _load_nvfp4_bank_for(moe, bank, "CUTEDSL")
        actual = moe.forward(x, router_logits, all_rank_num_tokens=None).float()
        expected = _situ_reference_moe(
            x,
            router_logits,
            gate.routing_method,
            w1q,
            w2q,
            w3q,
            beta=gate_softcap,
            linear_beta=linear_softcap,
        )
        rel_l2 = (
            torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
        ).item()
        print(f"CUTEDSL SiTU betas=({gate_softcap}, {linear_softcap}): rel_l2={rel_l2:.6f}")
        assert rel_l2 < _SITU_NVFP4_REL_L2_MAX, (
            f"betas=({gate_softcap}, {linear_softcap}) gave rel_l2={rel_l2:.6f} against "
            f"its own SiTU reference. If the first pair passed and this one did not, "
            f"the kernel compiled for the first betas was reused -- check that "
            f"unique_id() still carries situ_beta and situ_linear_beta"
        )
        outputs[(gate_softcap, linear_softcap)] = actual

    assert len(identities) == len(outputs), "each soft-cap must participate in runner.unique_id()"
    first = outputs[(4.0, 25.0)]
    for betas, output in outputs.items():
        if betas != (4.0, 25.0):
            assert not torch.allclose(first, output), f"soft-caps {betas} reused the first output"


@nvfp4_moe_supported
def test_cutedsl_fc12_survives_autotune_warmup():
    """Drive FC12 through a cold AutoTuner warmup.

    ``do_preparation`` only runs from inside ``AutoTuner.choose_one``'s
    profiling path. Other FC12 tests call ``moe.forward`` outside any
    ``autotune()`` context, so that branch never runs there. ``clear_cache()``
    is load-bearing: in tuning mode a cache hit also returns early.
    """
    from tensorrt_llm._torch.autotuner import AutoTuner, AutoTunerStatistics, autotune
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("CUTEDSL_FC12 needs SM107 and CuTe DSL Rubin support")

    custom_op = "CuteDslFc12FusedMoE::run_moe_nvfp4"
    gate = _make_test_gate()
    x, bank, _ = _make_situ_nvfp4_inputs(input_scale=None)

    moe = _make_nvfp4_moe(gate, moe_backend="CUTEDSL_FC12")
    _stream_nvfp4_bank(moe, bank)
    moe.backend._weights_transformed = False
    moe.post_load_weights()

    router_logits = gate.compute_logits(x)

    autotuner = AutoTuner.get()
    saved = (autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs)
    autotuner.clear_cache()
    # The singleton outlives the test; fresh statistics keep the positive
    # control below from being satisfied by an earlier test.
    autotuner.stats = AutoTunerStatistics()
    # Tune the inner FC12 kernel before the outer runner captures its CUDA graph.
    autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs = 1, 1, 10
    try:
        # No cache_path: a shared on-disk cache would turn a cold miss into a
        # hit and skip the branch under test.
        with torch.inference_mode(), autotune():
            tuned = moe.forward(x, router_logits, all_rank_num_tokens=None)
    finally:
        autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs = saved

    assert tuned.shape == x.shape
    assert torch.isfinite(tuned.float()).all()
    # Positive control: without it the test passes when nothing is profiled.
    profiled = autotuner.stats.tuned_op_profiled_configs.get(custom_op, 0)
    assert profiled > 0, f"{custom_op} was never profiled; the warmup branch did not run"
    assert not autotuner.stats.failed_profiling_count.get(custom_op, set())


def test_fp8_block_scaled_dequantization():
    """FP8_PB_WO attention weights must be dequantized, never reinterpreted.

    nvidia/Kimi-K3-NVFP4 stores the attention projections as FP8 E4M3 plus a
    per-128x128-block FP32 scale; moonshotai/Kimi-K3 stores plain BF16 at the
    SAME shape. Nothing downstream can tell them apart, so before this the
    loader's shape check passed and src.to(param.dtype) reinterpreted the
    quantized values as real ones, silently dropping the scale.
    """
    pytest.importorskip("fla")
    from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _dequantize_fp8_block_scaled

    n, k = 256, 384
    torch.manual_seed(3)
    quantized = (torch.randn(n, k) * 2).to(torch.float8_e4m3fn)
    scale = torch.rand(n // 128, 1, k // 128, 1) * 3 + 0.5
    weights = {"w.weight": quantized, "w.weight_scale": scale}

    got = _dequantize_fp8_block_scaled("w.weight", quantized, weights)
    assert got.dtype == torch.bfloat16
    expected = quantized.float() * scale.reshape(n // 128, k // 128).repeat_interleave(
        128, 0
    ).repeat_interleave(128, 1)
    torch.testing.assert_close(got.float(), expected.to(torch.bfloat16).float())

    # A BF16 checkpoint (the MXFP4 original) must pass through untouched.
    bf16 = torch.randn(8, 8, dtype=torch.bfloat16)
    assert _dequantize_fp8_block_scaled("w.weight", bf16, {}) is bf16

    # FP8 without a scale is the silent-corruption case; it must raise.
    with pytest.raises(KeyError, match="refusing"):
        _dequantize_fp8_block_scaled("w.weight", quantized, {"w.weight": quantized})


@nvfp4_moe_supported
def test_mega_format_transform_is_slot_blockwise() -> None:
    """Chunking the MegaMoE-format transform must be exactly equivalent.

    ``_build_mega_format_weights`` runs the transform in slot chunks so its
    transient stays bounded: the transform materializes several contiguous
    copies of whatever it is handed, and at EP8 a whole layer's routed weights
    made that peak overflow the card (job 489557 asked for 1.15 GiB with ~50
    MiB free). Chunking only helps if slot i's output depends on slot i's input
    and nothing else.

    That property is asserted here BITWISE rather than argued from the code,
    because the transform's 16-atom gate/up interleave is exactly the kind of
    layout operation whose errors are silent -- shapes stay right, values go
    wrong, and only an accuracy run notices.

    Includes an uneven final chunk (a prime slot count against the chunk size),
    which is the case a divisible-only test would miss.
    """
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod as MegaMoE

    method = MegaMoE.__new__(MegaMoE)

    hidden, intermediate = 256, 64
    expand_intermediate = 2 * intermediate
    num_slots = 7  # deliberately not a multiple of the chunk size below
    h_bytes = hidden // 2

    torch.manual_seed(31)
    raw_w3_w1 = torch.randint(
        0, 255, (num_slots, expand_intermediate, h_bytes), dtype=torch.uint8, device="cuda"
    )
    raw_w2 = torch.randint(
        0, 255, (num_slots, hidden, intermediate // 2), dtype=torch.uint8, device="cuda"
    )
    raw_w3_w1_sf = torch.randint(
        0, 255, (num_slots, expand_intermediate, hidden // 16), dtype=torch.uint8, device="cuda"
    )
    raw_w2_sf = torch.randint(
        0, 255, (num_slots, hidden, intermediate // 16), dtype=torch.uint8, device="cuda"
    )

    def _run(lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return method._build_mega_format_buffers(
            raw_w3_w1=raw_w3_w1[lo:hi],
            raw_w3_w1_sf=raw_w3_w1_sf[lo:hi],
            raw_w2=raw_w2[lo:hi],
            raw_w2_sf=raw_w2_sf[lo:hi],
            num_slots=hi - lo,
            intermediate=intermediate,
            hidden=hidden,
            expand_intermediate=expand_intermediate,
        )

    whole = _run(0, num_slots)
    bundle = method._live_weight_bundle_layout(hidden, intermediate, expand_intermediate)
    planes = {plane.name: plane for plane in bundle.planes}
    for tensor, name in zip(
        whole,
        (
            "mega_fc1_weight",
            "mega_fc1_weight_sf",
            "mega_fc2_weight",
            "mega_fc2_weight_sf",
        ),
    ):
        shape, stride, dtype_name, element_size, pointer_alignment = planes[name].storage_metadata(
            num_slots
        )
        assert tuple(tensor.shape) == shape
        assert tuple(tensor.stride()) == stride
        assert tensor.dtype == getattr(torch, dtype_name)
        assert tensor.element_size() == element_size
        assert tensor.data_ptr() % pointer_alignment == 0

    for chunk in (1, 3, 16):  # 16 > num_slots: the single-call degenerate case
        pieces = [_run(lo, min(lo + chunk, num_slots)) for lo in range(0, num_slots, chunk)]
        for i, name in enumerate(("mega_fc1", "mega_fc1_sf", "mega_fc2", "mega_fc2_sf")):
            stitched = torch.cat([p[i] for p in pieces], dim=0)
            assert stitched.shape == whole[i].shape, (
                f"chunk={chunk} {name}: {stitched.shape} vs {whole[i].shape}"
            )
            assert _bitwise_equal(stitched, whole[i]), (
                f"chunk={chunk} {name} differs from the whole-layer transform"
            )
