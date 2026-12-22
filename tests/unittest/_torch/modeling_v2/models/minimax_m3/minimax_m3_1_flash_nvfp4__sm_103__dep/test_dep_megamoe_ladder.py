# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's MegaMoE launch-bucket ladder as `megamoe.install` adopts it, through the
stock backend's build-time symmetric providers: every rung keeps its provider, so a decode step launches the
smallest rung that holds its tokens and every CUDA graph batch size of the decode configuration lands on a rung. The
stock sm_103 backend still resolves its own ladder for its kernel. CPU only: the kernel queries and providers are
recorded, nothing is built."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm
from tensorrt_llm.mapping import Mapping

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.megamoe import (  # noqa: E501
        backend as dep_backend,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.megamoe import (
        plan,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

#: Tokens per decode request: the target token and DSpark's 7 drafts (`speculative_config.max_draft_len`).
TOKENS_PER_REQUEST = 8


@pytest.fixture
def stock_backend(monkeypatch):
    """`make(world, cap, flash)`: the stock MegaMoE backend on sm_103 at an EP world of `world` with the per-rank cap
    `cap` (`moe_config.max_num_tokens`; engine `max_num_tokens` 2048), whose kernel reports `sm103_flash` = `flash`;
    returns it and the providers it asked for, in order."""
    for name in ("MEGAMOE_COMBINE_FORMAT", "MEGAMOE_TACTIC_AUTOTUNE", "MEGAMOE_UGPU_LAYOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(mm, "get_sm_version", lambda: 103)
    providers = []

    def provider(**kwargs):
        providers.append(SimpleNamespace(**kwargs))
        return providers[-1]

    monkeypatch.setattr(op, "get_megamoe_symm_provider", provider, raising=False)

    def make(world: int, cap: int, flash: bool):
        def query(**kwargs):
            return op.MegaMoeKernelProperties(
                shared_workspace_bytes=4096 * kwargs["max_tokens_per_rank"],
                supports_direct_inputs=False,
                masks_invalid_routes=True,
                sm103_flash=flash,
            )

        monkeypatch.setattr(op, "query_megamoe_kernel_properties", query, raising=False)
        model_config = ModelConfig(
            mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
            moe_backend="MEGAMOE_CUTEDSL",
            skip_create_weights_in_init=True,
            max_num_tokens=2048,
            moe_max_num_tokens=cap,
        )
        backend = mm.TrtllmCutedslMegaMoeNvfp4Impl(
            routing_method=RenormalizeMoeRoutingMethod(top_k=4),
            num_experts=128,
            hidden_size=512,
            intermediate_size=512,
            dtype=torch.bfloat16,
            model_config=model_config,
        )
        backend.ep_size = world
        backend._ep_pg = object()
        return backend, providers

    return make


@pytest.mark.parametrize("flash", [False, True], ids=["dep_kernel", "flash_kernel"])
@pytest.mark.parametrize(
    "world, cap, max_batch_size",
    [(16, 160, 19), (16, 201, 24), (32, 64, 8)],
    ids=["ep16_cap160_bs19", "ep16_cap201_bs24", "ep32_cap64_bs8"],
)
def test_the_adopted_ladder_keeps_a_provider_per_rung(
    stock_backend, world, cap, max_batch_size, flash
):
    backend, providers = stock_backend(world, cap, flash)
    assert backend._maxt_buckets == [cap]
    rungs = plan.megamoe_rungs(int(backend._maxt_buckets[-1]))
    layer = dep_backend.adopt_backend(backend, rungs, None)
    layer._alloc_symm_provider()
    assert layer._maxt_buckets == list(rungs)
    assert [p.max_tokens_per_rank for p in providers] == list(rungs)
    assert set(layer._symm_providers) == set(rungs)
    assert layer._symm_provider.max_tokens_per_rank == cap
    assert layer._padding_drop_buckets == set(rungs)
    # A step launches the smallest rung that holds the lockstep token max.
    assert layer._select_launch_max_tokens(TOKENS_PER_REQUEST) == 16
    assert layer._select_launch_max_tokens(17) == 32
    # The lane's CUDA graphs (one per batch size 1 .. max_batch_size, every rank padded to it) launch every rung.
    graph_buckets = {
        layer._select_launch_max_tokens(batch * TOKENS_PER_REQUEST)
        for batch in range(1, max_batch_size + 1)
    }
    assert graph_buckets == set(rungs)


@pytest.mark.parametrize(
    "flash, ladder", [(False, [160]), (True, [64, 96, 128, 160])], ids=["plain", "flash"]
)
def test_the_stock_ladder_is_resolved_for_its_kernel(stock_backend, flash, ladder):
    backend, providers = stock_backend(16, 160, flash)
    backend._alloc_symm_provider()
    assert backend._maxt_buckets == ladder
    assert [p.max_tokens_per_rank for p in providers] == ladder
