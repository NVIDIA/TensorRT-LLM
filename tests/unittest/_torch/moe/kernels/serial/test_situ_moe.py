# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check SiTU kernel parameters and native MoE results with precomputed routing."""

import pytest
import torch
from _torch.moe.situ_runner_test_utils import make_situ_alpha_beta, padded_fused_shapes
from _torch.moe.situ_test_utils import _K3Config, _make_block_pair, situ_supported
from utils.util import check_accuracy

from tensorrt_llm._torch.utils import ActType_TrtllmGen


def test_padded_fused_shapes():
    assert padded_fused_shapes(512, 256) == (512, 512, 256)
    assert padded_fused_shapes(128, 256) == (512, 128, 256)
    assert padded_fused_shapes(2880, 96) == (3072, 2944, 128)


@situ_supported
def test_make_situ_alpha_beta_contract():
    alpha, beta = make_situ_alpha_beta(
        local_num_experts=8,
        situ_beta=4.0,
        situ_linear_beta=25.0,
        device=torch.device("cuda"),
    )
    for buf, val in ((alpha, 4.0), (beta, 25.0)):
        assert buf.is_cuda and buf.dtype == torch.float32 and buf.is_contiguous()
        assert buf.shape == (8,)
        assert torch.all(buf == val)
    with pytest.raises(RuntimeError, match="must be > 0"):
        make_situ_alpha_beta(
            local_num_experts=8,
            situ_beta=-1.0,
            situ_linear_beta=25.0,
            device=torch.device("cuda"),
        )
    with pytest.raises(RuntimeError, match="must be > 0"):
        make_situ_alpha_beta(
            local_num_experts=8,
            situ_beta=4.0,
            situ_linear_beta=0.0,
            device=torch.device("cuda"),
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
    from _torch.moe.situ_runner_test_utils import pack_routed_expert_weights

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

    import _torch.moe.situ_runner_test_utils as mk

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
