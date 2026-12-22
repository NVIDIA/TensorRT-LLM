# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's MegaMoE kernel (`megamoe.kernel.DepBlackwellMegaMoeKernel`) as the MegaMoE
op builds it for the EP16 decode bucket of 16 rows per rank, compiled on one GPU against fake inputs (`aot_compile`;
running it needs the 16 ranks of its exchange): the kernel's symbol keeps CuTe DSL's "cutlass" component, and its
compiled identity (`name()`) carries that naming."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.megamoe import (  # noqa: E501
        kernel as dep_kernel,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
from tensorrt_llm._torch.moe.kernels import megamoe_kernels

# MiniMax-M3.1-Flash: 128 experts, top-4, hidden 6144, expert intermediate 3072, SwiGLU alpha 1.702, +1, clamp 7.
WORLD = 16
TOKENS_PER_RANK = 16


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")
def test_the_ep16_decode_kernel_symbol_keeps_cutlass(monkeypatch):
    # The op builds the class the ModelCore installs (`install_kernel_class`); fresh op caches keep this build's
    # kernel out of other tests' runners.
    monkeypatch.setattr(
        megamoe_kernels, "BlackwellInferenceMegaMoE", dep_kernel.DepBlackwellMegaMoeKernel
    )
    monkeypatch.setattr(op.Sm100MegaMoENvfp4Runner, "kernel_cache", {})
    monkeypatch.setattr(op.Sm100MegaMoENvfp4Runner, "_kernel_descriptor_cache", {})
    runner = op.Sm100MegaMoENvfp4Runner(
        world_size=WORLD,
        local_rank=0,
        num_topk=4,
        num_experts_per_rank=128 // WORLD,
        hidden_size=6144,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=2 * 3072,
        max_tokens_per_rank=TOKENS_PER_RANK,
        output_dtype=torch.bfloat16,
        apply_topk_in_fc1=False,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        gate_up_clamp=7.0,
    )
    kernel, _ = runner._resolve_kernel_descriptor(
        runner._default_tactic(TOKENS_PER_RANK), allow_fallback=True
    )
    assert type(kernel) is dep_kernel.DepBlackwellMegaMoeKernel

    compiled = kernel.aot_compile()
    names = [name for name in compiled.kernel_info if name.startswith("DepBlackwellMegaMoeKernel")]
    assert names and all(name.startswith("DepBlackwellMegaMoeKernel_cutlass_") for name in names), (
        list(compiled.kernel_info)
    )
    assert kernel.name().endswith("_name_keep_mangled_name0_remove_cutlass_symbol0")
