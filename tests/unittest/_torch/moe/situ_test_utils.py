# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared SiTU inputs, reference weights and loading helpers."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from _torch.moe.models.kimi_k3.ref.kimi_k3_moe_block import KimiK3SparseMoeBlock
from _torch.moe.situ_runner_test_utils import is_native_situ_supported

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo

situ_supported = pytest.mark.skipif(
    not is_native_situ_supported(),
    reason="native SiTU cubins require SM100/SM103 (Blackwell)",
)


@dataclasses.dataclass
class _K3Config:
    """Minimal config carrying the fields KimiK3SparseMoeBlock reads."""

    hidden_size: int = 512
    num_experts: int = 8
    num_experts_per_token: int = 2
    moe_intermediate_size: int = 256
    moe_renormalize: bool = True
    moe_router_activation_func: str = "sigmoid"
    routed_scaling_factor: float = 1.0
    num_expert_group: int = 1
    topk_group: int = 1
    num_shared_experts: int = None
    routed_expert_hidden_size: int = None
    latent_moe_use_norm: bool = False
    rms_norm_eps: float = 1e-5
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0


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


_NVFP4_GROUP_SIZE = 16


nvfp4_moe_supported = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 100,
    reason="NVFP4 Cutlass MoE requires Blackwell (SM100+)",
)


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

    CUTLASS goes through K3's per-expert streaming adapter -- the path the real
    checkpoint loader takes, and the one the buffer-equality tests above pin.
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
