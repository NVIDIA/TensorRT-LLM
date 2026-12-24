# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""POST_MOE_FUSION finalization fallback for GLM-5.2 SM107 low-latency under compile or chunking."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.distributed import MoEAllReduceParams
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency._model import (
    Glm52DecoderLayer,
)
from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_nvfp4 import TrtllmTrtllmGenNvfp4Impl
from tensorrt_llm._torch.utils import torch_compiling
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


def test_glm52_sm107_low_latency_post_moe_fusion_finalizes_when_compiling_or_chunked() -> None:
    """SM107 low-latency prefill falls back to ``do_finalize=True`` under compile or chunking."""
    backend = TrtllmTrtllmGenNvfp4Impl.__new__(TrtllmTrtllmGenNvfp4Impl)
    torch.nn.Module.__init__(backend)
    backend.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    backend._weights_created = True
    experts = ConfigurableMoE.__new__(ConfigurableMoE)
    torch.nn.Module.__init__(experts)
    experts.backend = backend
    experts.unfinalized_combine_fn = None
    experts.comm = None
    experts.reduce_results = False
    experts.moe_max_num_tokens = 4
    norm = SimpleNamespace(weight=torch.ones(4, dtype=torch.bfloat16), variance_epsilon=1e-6)

    for compiling, rows, expect_do_finalize in [
        (False, 2, False),
        (True, 2, True),
        (False, 6, True),
    ]:
        hidden_states = torch.randn(rows, 4, dtype=torch.bfloat16)
        residual = torch.randn_like(hidden_states)
        routed = torch.randn_like(hidden_states)
        fc2 = torch.randn(rows * 2, 4, dtype=torch.bfloat16)
        perm = torch.zeros(rows, 2, dtype=torch.int32)
        seen_do_finalize: list[bool] = []

        mlp = MagicMock(
            side_effect=lambda *a, do_finalize, **kw: (
                seen_do_finalize.append(do_finalize)
                or (routed if do_finalize else [routed, fc2, torch.rand(rows, 2), perm])
            )
        )
        mlp.experts = experts
        allreduce = MagicMock(
            side_effect=lambda x, *, all_reduce_params: (x, all_reduce_params.residual)
        )
        moe_allreduce = MagicMock(
            side_effect=lambda x, *, all_reduce_params: (x, all_reduce_params.residual)
        )
        moe_allreduce.max_token = 64

        layer = SimpleNamespace(
            layer_idx=0,
            mapping=SimpleNamespace(tp_size=4, is_multi_node=lambda: False),
            model_config=SimpleNamespace(moe_backend="TRTLLM"),
            fusion_config=SimpleNamespace(PRE_MOE_FUSION=True, POST_MOE_FUSION=True),
            is_p2p_supported=True,
            post_attention_layernorm=norm,
            next_layer_layernorm=norm,
            allreduce=allreduce,
            moe_allreduce=moe_allreduce,
            mlp=mlp,
        )
        with torch_compiling(compiling):
            Glm52DecoderLayer.forward_MoE(
                layer, hidden_states, SimpleNamespace(all_rank_num_tokens=None), residual
            )

        assert seen_do_finalize == [expect_do_finalize]
        if expect_do_finalize:
            assert not moe_allreduce.called and allreduce.call_args.args[0] is routed
        else:
            params = moe_allreduce.call_args.kwargs["all_reduce_params"]
            assert moe_allreduce.call_args.args[0] is fc2
            assert (
                isinstance(params, MoEAllReduceParams)
                and params.expanded_idx_to_permuted_idx is perm
            )
