# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank MegaMoE layer and observations for live-row tests.

This module contains no tests. The ``test_`` prefix lets CBTS find direct importers.
"""

import contextlib
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._utils import get_sm_version, mpi_rank

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
    from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
    from tensorrt_llm._torch.moe.fused_moe.routing import BaseMoeRoutingMethod

    _LayerState = tuple[ConfigurableMoE, torch.Tensor, torch.Tensor, BaseMoeRoutingMethod, int]
    _AdaptiveLayerState = tuple[
        ConfigurableMoE,
        torch.Tensor,
        torch.Tensor,
        BaseMoeRoutingMethod,
        int,
        AdaptiveMoeLoadBalancer,
    ]

_BLACKWELL = torch.cuda.is_available() and get_sm_version() in (100, 103)
requires_blackwell = pytest.mark.skipif(not _BLACKWELL, reason="MegaMoE CuteDSL on SM100/SM103")

# One MegaMoE layer of the multi-GPU module tests' CI shape (experts, top-k, hidden, intermediate).
_SHAPE = (60, 4, 2048, 1408)
_WORLD = 4
# Requests of every rank's forward and rows per request: four, as a one-model MTP target
# forward with three draft tokens.
_REQUESTS, _ROWS_PER_REQUEST = 8, 4
_ROWS_PER_RANK = _REQUESTS * _ROWS_PER_REQUEST
# Real requests per rank: a full batch, graph padding behind five and behind three real
# requests, and an attention-DP placeholder rank.
_REAL_REQUESTS = (8, 5, 0, 3)
# DeepSeek-V4 routing takes the fused route+quant launch, which stages the bucket itself; its
# reference routing (gate_forward) takes 256 or 384 experts (and the rest of the CI shape).
_DSV4_SHAPE = (256, 6, 2048, 1408)
# DeepSeek-V4 with its FP8 shared expert fused into the kernel (megamoe_fuse_shared_expert), whose
# intermediate size the fusion needs as a multiple of 256 (gate/up rows in 512-row clusters).
_FUSED_SHARED = "dsv4_fused_shared"
_SHARED_INTERMEDIATE = 1024


def _live_row_word_and_count(real_requests: int) -> tuple[int, int]:
    """Return the live-row word and live row count for one rank's padded batch."""
    requests = [SimpleNamespace(is_dummy=index >= real_requests) for index in range(_REQUESTS)]
    seq_lens = torch.full((_REQUESTS,), _ROWS_PER_REQUEST, dtype=torch.int32)
    value = live_rows.forward_word(requests, num_contexts=0, seq_lens=seq_lens)
    return value, live_rows.live_row_count(value, _ROWS_PER_RANK)


@contextmanager
def _forward_kernels(runner_class):
    """Observe the descriptor returned to each actual runner forward, then restore the method."""
    kernels = []
    original = runner_class._resolve_kernel_descriptor

    def resolve(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        kernels.append(result[0])
        return result

    with patch.object(runner_class, "_resolve_kernel_descriptor", resolve):
        yield kernels


def _published_counts(
    fused_moe: torch.nn.Module, rank: int, rows: int, kernels: list
) -> torch.Tensor:
    """This rank's per-expert counts as its router published them to every peer (itself too)."""
    backend = fused_moe.backend
    max_tokens = backend._select_launch_max_tokens(rows)
    buffers = [b for key, b in backend._launch_buffers.items() if key[0] == max_tokens and key[-1]]
    assert len(buffers) == 1 and len(kernels) == 1, (len(buffers), len(kernels))
    (kernel,) = kernels
    assert kernel.max_tokens_per_rank == max_tokens
    router = kernel.token_comm._router
    offset = kernel._device_workspace.offset(router.sizes_by_rank_region)
    width = router.expert_count_padded
    matrix = buffers[0].shared_workspace[offset : offset + _WORLD * width * 4]
    return matrix.view(torch.int32).view(_WORLD, width)[rank, : router.expert_count].cpu().clone()


@contextmanager
def _megamoe_layer(
    combine_format: str,
    routing: str,
    rows: int = _ROWS_PER_RANK,
    adaptive=False,
    *,
    shared_weights: dict[str, torch.Tensor] | None = None,
):
    """One MegaMoE CuteDSL layer on this rank, the same inputs and weights on every rank; with
    ``adaptive``, under an adaptive load balancer with two spare slots per rank, its routes mapped
    in the dispatch router (home route tables), and the balancer is yielded too.
    Pass an empty shared_weights dict to retain the original FP8 weights for a reference calculation.
    """
    with pytest.MonkeyPatch.context() as env:
        env.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
        env.setenv("MEGAMOE_COMBINE_FORMAT", combine_format)
        with _create_megamoe_layer(routing, rows, adaptive, shared_weights) as layer:
            yield layer


@contextmanager
def _create_megamoe_layer(
    routing: str, rows: int, adaptive: bool, shared_weights: dict[str, torch.Tensor] | None
) -> Iterator["_LayerState | _AdaptiveLayerState"]:
    from _torch.moe.moe_test_utils import MoeTestFamily
    from _torch.moe.quantize_utils import FP8BlockScalesQuantizeUtil, get_test_quant_params
    from _torch.moe.test_moe_module import (
        _create_mapping_for_parallel_mode,
        _create_model_config,
        _ensure_dist_for_megamoe,
    )

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.moe.fused_moe import (
        DEFAULT_MOE_ACTIVATION,
        RenormalizeMoeRoutingMethod,
        create_moe,
    )
    from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
    from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
    from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
    from tensorrt_llm._torch.utils import ActivationType
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    rank = mpi_rank()
    mapping = _create_mapping_for_parallel_mode(_WORLD, "DEP")
    mapping.rank = rank
    torch.cuda.set_device(rank)
    backend_name = MoeTestFamily.MEGAMOE_CUTEDSL.value
    _ensure_dist_for_megamoe(backend_name, rank, _WORLD)
    shared = routing == _FUSED_SHARED
    dsv4 = routing == "dsv4" or shared
    num_experts, top_k, hidden_size, intermediate_size = _DSV4_SHAPE if dsv4 else _SHAPE
    dtype = torch.bfloat16

    with torch.device(f"cuda:{rank}"):
        torch.manual_seed(0)
        x = torch.randn((rows, hidden_size), dtype=dtype, device="cuda")
        if dsv4:
            bias = torch.randn(num_experts, device="cuda") * 0.1
            routing_method = DeepSeekV4MoeRoutingMethod(
                top_k=top_k,
                n_group=1,
                topk_group=1,
                routed_scaling_factor=1.5,
                callable_e_score_correction_bias=lambda: bias,
                callable_tid2eid=lambda: None,
                is_hashed=False,
            )
            router_logits = torch.randn((rows, num_experts), device="cuda")
        else:
            routing_method = RenormalizeMoeRoutingMethod(top_k=top_k, force_enable_pytorch_op=True)
            router_logits = torch.randn((rows, num_experts), dtype=dtype, device="cuda")
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.NVFP4, x, MoeTestFamily.MEGAMOE_CUTEDSL
        )
        quant_kwargs.pop("ref_cls", None)
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
            bias=False,
            swiglu_gptoss_style=False,
            swiglu_alpha=None,
            swiglu_beta=None,
            swiglu_limit=None,
            num_local_experts=num_experts // mapping.moe_ep_size,
            activation_type=ActivationType.Swiglu,
        )
        model_cfg = _create_model_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            mapping=mapping,
            quant_config=quant_config,
            impl_id="trtllm.cutedsl.mega_moe.nvfp4",
            max_num_tokens=max(256, rows),
        )
        if shared:
            # DeepSeek-V4's single shared expert, fused under attention DP.
            model_cfg.pretrained_config.architectures = ["DeepseekV41ForCausalLM"]
            model_cfg.pretrained_config.n_shared_experts = 1
            model_cfg = model_cfg.copy_with(megamoe_fuse_shared_expert=True)
        balancer = contextlib.nullcontext()
        if adaptive:
            from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
                maybe_create_moe_load_balancer,
            )
            from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

            model_cfg.moe_load_balancer = MoeAdaptiveLoadBalancerConfig(
                num_slots=num_experts + 2 * _WORLD
            )
            balancer = maybe_create_moe_load_balancer(model_cfg, mapping)
        with (
            nccl_window_tensor_scope(x),
            balancer as moe_balancer,
            create_moe(
                routing_method=routing_method,
                reduce_results=True,
                model_config=model_cfg,
                bias=False,
                activation=DEFAULT_MOE_ACTIVATION,
                weight_loading_mode=getattr(
                    quantize_util, "weight_loading_mode", MoEWeightLoadingMode.VANILLA
                ),
            ) as fused_moe,
        ):
            fused_moe.create_weights()
            fused_moe.load_weights([quantize_util.create_weights(**quant_kwargs)])
            fused_moe.post_load_weights()
            fused_moe.cuda(f"cuda:{rank}")
            if shared:
                shared_quant = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128)
                weights = FP8BlockScalesQuantizeUtil(
                    num_experts=1,
                    dtype=dtype,
                    intermediate_size=_SHARED_INTERMEDIATE,
                    hidden_size=hidden_size,
                    quant_config=shared_quant,
                ).create_weights(use_e8m0_scale=True)
                if shared_weights is not None:
                    shared_weights.update({k: v.clone() for k, v in weights.items()})
                mlp = GatedMLP(
                    hidden_size=hidden_size,
                    intermediate_size=_SHARED_INTERMEDIATE,
                    bias=False,
                    dtype=dtype,
                    config=ModelConfig(mapping=mapping, quant_config=shared_quant),
                    overridden_tp_size=1,
                    reduce_output=False,
                )
                mlp.gate_up_proj.load_weights(
                    [
                        {k: weights[f"0.{w}.{k}"] for k in ("weight", "weight_scale")}
                        for w in ("w1", "w3")
                    ]
                )
                mlp.down_proj.load_weights(
                    [{k: weights[f"0.w2.{k}"] for k in ("weight", "weight_scale")}]
                )
                # Before the Linear transforms, as DeepseekV4ForCausalLM.post_load_weights does.
                assert fused_moe.fuse_shared_expert(mlp)
            if not adaptive:
                yield fused_moe, x, router_logits, routing_method, rank
                return
            from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import (
                AdaptiveMoeLoadBalancer,
            )
            from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import (
                find_backends,
                prepare_layers,
            )

            assert isinstance(moe_balancer, AdaptiveMoeLoadBalancer)
            moe_balancer.register_weight_slots_after_to_cuda()
            moe_balancer.finalize_model()
            prepare_layers(
                find_backends(fused_moe, moe_balancer.layers), moe_balancer.layers, x.device
            )
            yield fused_moe, x, router_logits, routing_method, rank, moe_balancer
