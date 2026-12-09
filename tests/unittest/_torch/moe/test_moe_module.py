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
"""
MoE Module Unit Tests

This module provides a unified test framework for testing MoE modules through the
high-level create_moe() + forward() interface, rather than the backend-level interfaces.

Design Goals:
1. Test MoE module via: create_moe -> load_weights -> forward
2. Cover key quantization + backend combinations
3. Support EPLB (Expert Load Balancing) testing
4. Support autotune and tactic capture testing
"""

import copy
import functools
import logging
import os
import pickle
import sys
import tempfile
import traceback
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import product
from typing import List, NamedTuple, Optional
from unittest.mock import patch

import cloudpickle
import pytest
import torch
import torch.distributed as dist
from _torch.helpers import isolate_autotuner_cache
from _torch.moe.moe_test_utils import (
    IS_CI_MODE,
    MoeModelConfig,
    MoeTestFamily,
    create_test_param,
    get_impl_class,
    get_quick_skip_reason,
    get_test_impl_id,
    get_test_impl_ids,
    impl_serves_quant,
    impl_test_family,
    iter_base_test_configs,
    resolve_deepseek_group_config,
    should_skip_cutedsl,
    should_skip_cutlass,
    should_skip_deepgemm,
    should_skip_densegemm,
    should_skip_megamoe_cutedsl,
    should_skip_megamoe_deepgemm,
    should_skip_multi_gpu,
    should_skip_to_accelerate_ci,
    should_skip_trtllm,
    skip_if_insufficient_gpu_memory,
)
from _torch.moe.quantize_utils import W4A8AWQRefGatedMLPFusedMoE, get_test_quant_params
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers.configuration_utils import PretrainedConfig

import tensorrt_llm.bindings.internal.runtime as _tbr
from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import (
    DEFAULT_MOE_ACTIVATION,
    DeepSeekV3MoeRoutingMethod,
    DeepSeekV4MoeRoutingMethod,
    DefaultMoeRoutingMethod,
    Llama4RenormalizeMoeRoutingMethod,
    MiniMaxM2MoeRoutingMethod,
    MiniMaxM3MoeRoutingMethod,
    RenormalizeMoeRoutingMethod,
    RenormalizeNaiveMoeRoutingMethod,
    SigmoidRenormMoeRoutingMethod,
    SwigluBiasActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import DeepEPLowLatency
from tensorrt_llm._torch.moe.fused_moe.fused_moe_vanilla import VanillaMoE
from tensorrt_llm._torch.moe.fused_moe.impl_environment import collect_moe_environment
from tensorrt_llm._torch.moe.fused_moe.interface import MoE, MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.moe.fused_moe.moe_resolution import backend_family_of
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    BF16TRTLLMGenFusedMoEMethod,
    DeepSeekFP8BlockScalesFusedMoEMethod,
    DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm,
    FP8QDQFusedMoEMethod,
    INT8WoqPerChannelFusedMoEMethod,
    NVFP4CuteDslFusedMoEMethod,
    NVFP4CutlassFusedMoEMethod,
    NVFP4MegaMoECuteDslMethod,
    NVFP4TRTLLMGenFusedMoEMethod,
    UnquantizedFusedMoEMethod,
    W4A8MXFP4FP8CutlassFusedMoEMethod,
    W4A8MXFP4FP8TRTLLMGenFusedMoEMethod,
    W4A8MXFP4MXFP8CutlassFusedMoEMethod,
    W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod,
    W4A8NVFP4FP8TRTLLMGenFusedMoEMethod,
    W4A16MXFP4TRTLLMGenFusedMoEMethod,
    WFP4A16FusedMoEMethod,
    WInt4AFP8FusedMoEMethod,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm._utils import get_sm_version, mpi_comm, mpi_rank
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

G_LOGGER = logging.getLogger(__name__)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)


def test_duplicate_layer_ids_preserve_all_moe_registrations() -> None:
    model_config = ModelConfig(skip_create_weights_in_init=True)
    moe_layers = [torch.nn.Module() for _ in range(3)]
    for layer in moe_layers:
        layer.layer_idx = 0
        layer.layer_idx_str = "0"
        MoE._register_layer(layer, model_config)

    assert [layer.layer_idx_str for layer in moe_layers] == ["0", "0_0", "0_1"]
    assert [ref() for ref in model_config.extra_attrs["moe_layers"].values()] == moe_layers


def _ensure_dist_for_megamoe(moe_backend: str, rank: int, world_size: int) -> None:
    """MegaMoE backends resolve an EP ProcessGroup at construction time.

    Applies to both ``MEGAMOE_DEEPGEMM`` and ``MEGAMOE_CUTEDSL`` since they
    share the same ``_resolve_ep_pg`` contract.
    """
    megamoe_backend_values = {
        MoeTestFamily.MEGAMOE_DEEPGEMM.value,
        MoeTestFamily.MEGAMOE_CUTEDSL.value,
    }
    if moe_backend not in megamoe_backend_values:
        return
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MegaMoE tests")
    if dist.is_initialized():
        return
    if world_size == 1:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            store=dist.HashStore(),
            rank=rank,
            world_size=world_size,
        )
        return
    master_addr = "127.0.0.1"
    store = None
    if rank == 0:
        # Bind before publishing the OS-selected port. wait_for_workers must be
        # false because clients cannot connect until the port is broadcast.
        store = dist.TCPStore(
            host_name=master_addr,
            port=0,
            world_size=world_size,
            is_master=True,
            wait_for_workers=False,
        )
    master_port = mpi_comm().bcast(store.port if store is not None else None, root=0)
    if store is None:
        store = dist.TCPStore(
            host_name=master_addr,
            port=master_port,
            world_size=world_size,
            is_master=False,
            wait_for_workers=False,
        )

    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        store=store,
        rank=rank,
        world_size=world_size,
    )


def _create_mapping_for_parallel_mode(world_size, parallel_mode):
    """Create Mapping for different parallelism strategies.

    Args:
        world_size: Total number of GPUs
        parallel_mode: One of "DEP", "TEP", "DTP", "TTP"
            - DEP: Attention uses DP, MoE uses EP
            - TEP: Attention uses TP, MoE uses EP
            - DTP: Attention uses DP, MoE uses TP
            - TTP: Attention uses TP, MoE uses TP

    Returns:
        Mapping object configured for the specified parallel mode
    """
    configs = {
        "DEP": {  # Attention DP, MoE EP
            "moe_ep_size": world_size,
            "moe_tp_size": 1,
            "enable_attention_dp": True,
        },
        "TEP": {  # Attention TP, MoE EP
            "moe_ep_size": world_size,
            "moe_tp_size": 1,
            "enable_attention_dp": False,
        },
        "DTP": {  # Attention DP, MoE TP
            "moe_ep_size": 1,
            "moe_tp_size": world_size,
            "enable_attention_dp": True,
        },
        "TTP": {  # Attention TP, MoE TP
            "moe_ep_size": 1,
            "moe_tp_size": world_size,
            "enable_attention_dp": False,
        },
    }
    if parallel_mode not in configs:
        raise ValueError(
            f"Unknown parallel_mode: {parallel_mode}. Must be one of {list(configs.keys())}"
        )

    cfg = configs[parallel_mode]
    return Mapping(
        world_size=world_size,
        tp_size=world_size,
        moe_ep_size=cfg["moe_ep_size"],
        moe_tp_size=cfg["moe_tp_size"],
        enable_attention_dp=cfg["enable_attention_dp"],
    )


def _create_moe_load_balancer(model_cfg, enable_eplb):
    """Create MoeLoadBalancer if EPLB is enabled, otherwise return nullcontext."""
    if not enable_eplb:
        return nullcontext()

    ep_rank = model_cfg.mapping.moe_ep_rank
    ep_size = model_cfg.mapping.moe_ep_size
    model_cfg.moe_load_balancer.setup(ep_rank=ep_rank, ep_size=ep_size)
    return MoeLoadBalancer(
        ep_rank=ep_rank,
        ep_size=ep_size,
        layer_updates_per_iter=model_cfg.moe_load_balancer.layer_updates_per_iter,
    )


def _setup_autotuner_for_test(mapping):
    """Configure AutoTuner for faster unit test profiling."""
    AutoTuner.get().setup_distributed_state(mapping)
    AutoTuner.get().clear_cache()
    autotuner = AutoTuner.get()
    autotuner.warmup = 0  # default: 2
    autotuner.repeat = 1  # default: 10
    autotuner.stream_delay_micro_secs = 10  # default: 1000


@pytest.fixture
def isolated_autotuner(monkeypatch: pytest.MonkeyPatch) -> None:
    autotuner = isolate_autotuner_cache(monkeypatch)
    autotuner.warmup = 0
    autotuner.repeat = 1
    autotuner.stream_delay_micro_secs = 10


def _create_model_config(
    num_experts,
    hidden_size,
    intermediate_size,
    dtype,
    mapping,
    quant_config,
    impl_id,
    enable_eplb=False,
    num_slots=-1,
    layer_updates_per_iter=-1,
    max_num_tokens=None,
):
    """Create PretrainedConfig and ModelConfig for MoE testing."""
    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = num_experts
    pretrained_config.hidden_size = hidden_size
    pretrained_config.intermediate_size = intermediate_size
    pretrained_config.torch_dtype = dtype

    moe_load_balancer_config = (
        MoeLoadBalancerConfig(
            num_slots=num_slots,
            layer_updates_per_iter=layer_updates_per_iter,
        )
        if enable_eplb
        else None
    )

    kwargs = dict(
        pretrained_config=pretrained_config,
        mapping=mapping,
        quant_config=quant_config,
        moe_backend=backend_family_of(get_impl_class(impl_id)),
        moe_tactic=impl_id,
        moe_disable_finalize_fusion=False,
        moe_load_balancer=moe_load_balancer_config,
    )
    if max_num_tokens is not None:
        kwargs["max_num_tokens"] = max_num_tokens

    return ModelConfig(**kwargs)


def _run_autotune_test(
    run_forward_fn,
    ref_fused_moe,
    ref_output,
    expected_tuned_ops: tuple[str, ...] = (),
    *,
    use_cache: bool = True,
) -> None:
    """Tune the module and check a subsequent inference forward against the reference."""
    cache_path = None
    if use_cache and not expected_tuned_ops:
        cache_path = os.path.join(tempfile.gettempdir(), "moe_module_autotuner_cache.json")
    with torch.inference_mode(), autotune(cache_path=cache_path):
        _ = run_forward_fn()

    if expected_tuned_ops:
        cache = AutoTuner.get().profiling_cache
        search_cache = cache.search_cache
        cache_hits = set()

        def record_cache_hits(custom_op: str, *args, **kwargs):
            result = search_cache(custom_op, *args, **kwargs)
            hit, _, tactic, _ = result
            if hit and tactic != -1:
                cache_hits.add(custom_op)
            return result

        with patch.object(cache, "search_cache", side_effect=record_cache_hits):
            output = run_forward_fn()
        missing = set(expected_tuned_ops) - cache_hits
        assert not missing, f"Forward did not use a tuned tactic for {sorted(missing)}"
    else:
        output = run_forward_fn()
    with torch.inference_mode():
        ref_fused_moe.check_accuracy(output, ref_output)


def _run_eplb_test(
    run_forward_fn, ref_fused_moe, ref_output, moe_load_balancer, initial_expert_ids
):
    """Run EPLB multi-iteration test.

    Args:
        run_forward_fn: Forward function to run
        ref_fused_moe: Reference MoE module for accuracy check
        ref_output: Reference output for comparison
        moe_load_balancer: MoeLoadBalancer instance
        initial_expert_ids: Expert IDs recorded immediately after MoE initialization (before any forward)
    """
    assert isinstance(moe_load_balancer, MoeLoadBalancer), (
        "Moe load balancer should be created when eplb is enabled"
    )
    assert initial_expert_ids is not None, (
        "initial_expert_ids should be recorded before any forward pass"
    )

    # Run multiple iterations so online EPLB actually migrates several layers'
    # experts between slots (roughly layer_updates_per_iter layers per step). A
    # single step can pass even when migrated experts are laid out incorrectly,
    # because few/no experts have moved yet -- exercise enough steps for the
    # migration path (and any layout bug in it) to take effect.
    extra_steps = 8
    for _ in range(extra_steps):
        output = run_forward_fn()
        ref_fused_moe.check_accuracy(output, ref_output)

    current_expert_ids = copy.deepcopy(
        moe_load_balancer.single_layer_load_balancers[0].get_old_rank_expert_ids()
    )

    # EPLB should have updated expert_ids from initial state
    assert initial_expert_ids != current_expert_ids, (
        f"Expert ids after eplb update should be different from the initial loaded ones. "
        f"Initial: {initial_expert_ids}, Current: {current_expert_ids}"
    )


def _create_routing_method(routing_method_cls, top_k, num_experts, dtype, model_config=None):
    """
    Create a routing method instance with appropriate parameters for each routing method type.

    Args:
        routing_method_cls: The routing method class to instantiate
        top_k: Number of experts to select per token
        num_experts: Total number of experts
        dtype: Data type for tensors
        model_config: Optional model config with routing-specific parameters

    Returns:
        An instance of the routing method
    """
    # Routing methods with force_enable_pytorch_op support
    if routing_method_cls in (RenormalizeMoeRoutingMethod, DefaultMoeRoutingMethod):
        return routing_method_cls(top_k=top_k, force_enable_pytorch_op=True)

    # Simple routing methods (only top_k)
    if routing_method_cls in (RenormalizeNaiveMoeRoutingMethod, Llama4RenormalizeMoeRoutingMethod):
        return routing_method_cls(top_k=top_k)

    # DeepSeekV3 routing method requires special parameters
    if routing_method_cls == DeepSeekV3MoeRoutingMethod:
        if model_config is None:
            model_config = MoeModelConfig(num_experts, top_k, hidden_size=0, intermediate_size=0)
        n_group, topk_group = resolve_deepseek_group_config(model_config)
        routed_scaling_factor = 1.0
        e_score_correction_bias = torch.zeros(num_experts, dtype=dtype, device="cuda")
        return routing_method_cls(
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            callable_e_score_correction_bias=lambda: e_score_correction_bias,
            is_fused=False,  # Use PyTorch implementation for testing
        )

    # MiniMax routing methods require the correction bias and expert count.
    if routing_method_cls in (MiniMaxM2MoeRoutingMethod, MiniMaxM3MoeRoutingMethod):
        # Create e_score_correction_bias as a zero tensor (no bias correction in test)
        e_score_correction_bias = torch.zeros(num_experts, dtype=dtype, device="cuda")
        kwargs = dict(
            top_k=top_k,
            num_experts=num_experts,
            callable_e_score_correction_bias=lambda: e_score_correction_bias,
        )
        if routing_method_cls == MiniMaxM3MoeRoutingMethod:
            kwargs["routed_scaling_factor"] = 2.0
        return routing_method_cls(**kwargs)

    # SigmoidRenorm routing method requires num_experts
    if routing_method_cls == SigmoidRenormMoeRoutingMethod:
        return routing_method_cls(
            top_k=top_k,
            num_experts=num_experts,
        )

    # Fallback: try with just top_k
    return routing_method_cls(top_k=top_k)


def _test_moe_worker(
    impl_id,
    dtype,
    quant_algo,
    mapping=None,
    enable_eplb=False,
    layer_updates_per_iter=-1,
    num_slots=-1,
    model_config: Optional[MoeModelConfig] = None,
    seq_len: int = 4,
    enable_autotune: bool = False,
    routing_method_cls=RenormalizeMoeRoutingMethod,
    dtype_routing_logits=None,
    swiglu_alpha: float = 1,
    swiglu_beta: float = 0,
    swiglu_limit: float = float("inf"),
    bias_dtype: Optional[torch.dtype] = None,
    graph_padding_replay: bool = False,
    without_pre_quant_scale: bool = False,
    required_pre_quant_scale: bool = False,
    omitted_pre_quant_scale_flag: bool = False,
    simulate_sm89_scale_loading: bool = False,
    quant_test_family: Optional[MoeTestFamily] = None,
    expected_tuned_ops: tuple[str, ...] = (),
):
    """
    Test MoE module worker function.

    This test verifies:
    1. MoE module forward pass produces correct results
    2. EPLB (Expert Load Balancing) works correctly when enabled
    3. Autotune works correctly with the module when enabled

    Args:
        routing_method_cls: Routing method class to use (default: RenormalizeMoeRoutingMethod)
        dtype_routing_logits: Data type for routing logits (default: same as dtype).
                              DeepSeekV3 routing requires torch.float32.
        swiglu_alpha: SwiGLU alpha parameter (default=1, non-gptoss)
        swiglu_beta: SwiGLU beta parameter (default=0, non-gptoss)
        swiglu_limit: SwiGLU limit parameter (default=inf, non-gptoss)
        bias_dtype: Data type for routing bias (default: same as dtype).
                    Use torch.float32 to test fp32 bias plumbing.
        quant_test_family: Selects the quantized test inputs and numerical reference.
        expected_tuned_ops: Operations whose tactics the inference forward must read
                            from the case's in-memory tuning cache.
    """
    env_key = "TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL"
    old_sync_protocol = os.environ.get(env_key)
    if graph_padding_replay:
        os.environ[env_key] = "fence"
    try:
        _test_moe_worker_impl(
            impl_id=impl_id,
            dtype=dtype,
            quant_algo=quant_algo,
            mapping=mapping,
            enable_eplb=enable_eplb,
            layer_updates_per_iter=layer_updates_per_iter,
            num_slots=num_slots,
            model_config=model_config,
            seq_len=seq_len,
            enable_autotune=enable_autotune,
            routing_method_cls=routing_method_cls,
            dtype_routing_logits=dtype_routing_logits,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            bias_dtype=bias_dtype,
            graph_padding_replay=graph_padding_replay,
            without_pre_quant_scale=without_pre_quant_scale,
            required_pre_quant_scale=required_pre_quant_scale,
            omitted_pre_quant_scale_flag=omitted_pre_quant_scale_flag,
            simulate_sm89_scale_loading=simulate_sm89_scale_loading,
            quant_test_family=quant_test_family,
            expected_tuned_ops=expected_tuned_ops,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if graph_padding_replay:
            if old_sync_protocol is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old_sync_protocol


def _test_moe_worker_impl(
    impl_id,
    dtype,
    quant_algo,
    mapping=None,
    enable_eplb=False,
    layer_updates_per_iter=-1,
    num_slots=-1,
    model_config: Optional[MoeModelConfig] = None,
    seq_len: int = 4,
    enable_autotune: bool = False,
    routing_method_cls=RenormalizeMoeRoutingMethod,
    dtype_routing_logits=None,
    swiglu_alpha: float = 1,
    swiglu_beta: float = 0,
    swiglu_limit: float = float("inf"),
    bias_dtype: Optional[torch.dtype] = None,
    graph_padding_replay: bool = False,
    without_pre_quant_scale: bool = False,
    required_pre_quant_scale: bool = False,
    omitted_pre_quant_scale_flag: bool = False,
    simulate_sm89_scale_loading: bool = False,
    quant_test_family: Optional[MoeTestFamily] = None,
    expected_tuned_ops: tuple[str, ...] = (),
):
    """Actual implementation of _test_moe_worker."""
    # Default routing logits dtype to model dtype if not specified
    if dtype_routing_logits is None:
        dtype_routing_logits = dtype
    # Parse model config
    if model_config is not None:
        num_experts = model_config.num_experts
        top_k = model_config.top_k
        hidden_size = model_config.hidden_size
        intermediate_size = model_config.intermediate_size
    else:
        num_experts, top_k, hidden_size, intermediate_size = 8, 2, 512, 512

    # Setup mapping
    mapping = mapping or Mapping()
    mapping.rank = mpi_rank()
    # DP modes need per-rank token counts for cross-rank dispatch; non-DP modes
    # (TTP/TEP) have no dispatch and the scheduler derives [x.shape[0]] from None.
    all_rank_num_tokens = [seq_len] * mapping.world_size if mapping.enable_attention_dp else None
    torch.cuda.set_device(mapping.rank)
    _ensure_dist_for_megamoe(impl_test_family(impl_id).value, mapping.rank, mapping.world_size)

    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)

        # Create routing method and input tensors
        effective_bias_dtype = bias_dtype if bias_dtype is not None else dtype
        routing_method = _create_routing_method(
            routing_method_cls,
            top_k=top_k,
            num_experts=num_experts,
            dtype=effective_bias_dtype,
            model_config=model_config,
        )
        x = torch.randn((seq_len, hidden_size), dtype=dtype, device="cuda")
        if enable_eplb:
            # Same router_logits for all tokens to force the eplb update weights
            router_logits = torch.randn(
                (1, num_experts), dtype=dtype_routing_logits, device="cuda"
            ).repeat(seq_len, 1)
        else:
            router_logits = torch.randn(
                (seq_len, num_experts), dtype=dtype_routing_logits, device="cuda"
            )

        backend_type = impl_test_family(impl_id)

        # Determine swiglu_gptoss_style
        swiglu_gptoss_style = swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf")
        is_minimax_megamoe = backend_type == MoeTestFamily.MEGAMOE_CUTEDSL and swiglu_gptoss_style
        expert_bias = swiglu_gptoss_style and not is_minimax_megamoe

        # In EP mode, swiglu tensors must be sized per local experts
        # (C++ kernels check: swiglu_alpha.size(0) == num_experts_on_rank)
        num_local_experts = num_experts // mapping.moe_ep_size

        # Setup quantization
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            quant_algo, x, quant_test_family or backend_type
        )
        if without_pre_quant_scale or omitted_pre_quant_scale_flag:
            if without_pre_quant_scale:
                quant_config.pre_quant_scale = required_pre_quant_scale
            else:
                assert "pre_quant_scale" not in quant_config.model_fields_set
            quant_kwargs["weight_loading_mode"] = MoEWeightLoadingMode.VANILLA
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
            bias=expert_bias,
            swiglu_gptoss_style=swiglu_gptoss_style,
            swiglu_alpha=swiglu_alpha if swiglu_gptoss_style else None,
            swiglu_beta=swiglu_beta if swiglu_gptoss_style else None,
            swiglu_limit=swiglu_limit if swiglu_gptoss_style else None,
            num_local_experts=num_local_experts,
            activation_type=(
                ActivationType.SwigluBias if is_minimax_megamoe else ActivationType.Swiglu
            ),
        )
        if without_pre_quant_scale or omitted_pre_quant_scale_flag:
            quantize_util.weight_loading_mode = MoEWeightLoadingMode.VANILLA
        ref_cls = quant_kwargs.pop("ref_cls", None)
        ref_module_kwargs = {}

        # Use a small max_num_tokens for unit tests to avoid NVSHMEM buffer
        # allocation failures.  DeepEP low-latency buffers are sized by
        # max_num_tokens * hidden_size * num_experts, and the default 8192
        # causes cuMemMap failures for large configs (e.g. e384 * h7168).
        # Unit tests only send seq_len tokens, so 256 is more than enough.
        test_max_num_tokens = max(256, seq_len)

        # Create configs
        model_cfg = _create_model_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            mapping=mapping,
            quant_config=quant_config,
            impl_id=impl_id,
            enable_eplb=enable_eplb,
            num_slots=num_slots,
            layer_updates_per_iter=layer_updates_per_iter,
            max_num_tokens=test_max_num_tokens,
        )

        # Create MoE load balancer
        moe_load_balancer = _create_moe_load_balancer(model_cfg, enable_eplb)

        # Get swiglu tensors if swiglu_gptoss_style is enabled
        swiglu_tensors = quantize_util.get_swiglu_tensors()

        # Get weight_loading_mode from quantize_util if available
        # (e.g., W4A8AWQQuantizeUtil uses W4A8_CUSTOM mode)
        weight_loading_mode = getattr(
            quantize_util, "weight_loading_mode", MoEWeightLoadingMode.VANILLA
        )

        with (
            # Standalone outputs remain live through reference and accuracy checks.
            nccl_window_tensor_scope(x),
            moe_load_balancer,
            create_moe(
                routing_method=routing_method,
                reduce_results=True,
                model_config=model_cfg,
                bias=expert_bias,
                activation=(
                    SwigluBiasActivation(
                        gate_sigmoid_scale=swiglu_tensors["swiglu_alpha"],
                        linear_offset=swiglu_tensors["swiglu_beta"],
                        clamp=swiglu_tensors["swiglu_limit"],
                    )
                    if swiglu_tensors
                    else DEFAULT_MOE_ACTIVATION
                ),
                weight_loading_mode=weight_loading_mode,
            ) as fused_moe,
        ):
            assert type(fused_moe.backend).descriptor.impl_id == impl_id
            # Direct construction: no host post-init to allocate for us, and
            # the branch below reads the backend's quant_method shapes.
            fused_moe.create_weights()
            if without_pre_quant_scale or omitted_pre_quant_scale_flag:
                assert isinstance(fused_moe.quant_method, WInt4AFP8FusedMoEMethod)
            # W4A8_MXFP4_MXFP8 needs backend-layout-aware weights.  In
            # particular, MegaMoEDeepGemm and TRTLLMGen can have different
            # padded backend/ref tensor layouts, so create weights after the
            # backend exposes its quant_method shapes.
            if quant_algo == QuantAlgo.W4A8_MXFP4_MXFP8:
                (
                    weights,
                    ref_weights,
                    ref_module_kwargs,
                ) = quantize_util.prepare_weights_from_backend(fused_moe, **quant_kwargs)
            else:
                weights = quantize_util.create_weights(**quant_kwargs)
                ref_weights = weights

            if without_pre_quant_scale or omitted_pre_quant_scale_flag:
                for name, value in weights.items():
                    if name.endswith(".weight") and not required_pre_quant_scale:
                        weights[name] = value.view(torch.uint8)
                    elif name.endswith(".weight_scale"):
                        expert_id, projection, _ = name.split(".")
                        channels = torch.arange(
                            value.shape[0], device=value.device, dtype=torch.float32
                        ).unsqueeze(1)
                        groups = torch.arange(
                            value.shape[1], device=value.device, dtype=torch.float32
                        ).unsqueeze(0)
                        weights[name] = (
                            0.001953125
                            * (1 + int(expert_id) / 2)
                            * (1 + int(projection[1:]) / 4)
                            * (1 + groups / value.shape[1] + channels / (4 * value.shape[0]))
                        )
                        kernel_dtype = torch.float16 if get_sm_version() == 89 else torch.bfloat16
                        weights[name][0, 0] = 0.001953125 * (
                            1 + 0.375 * torch.finfo(kernel_dtype).eps
                        )
                    elif name.endswith(".weight_scale_2"):
                        weights[name] = torch.full_like(
                            value, 0.09375 * (1 + int(name.split(".")[0])), dtype=torch.float32
                        )
                    elif name.endswith(".input_scale"):
                        weights[name] = torch.full_like(
                            value, 0.125 * (1 + int(name.split(".")[0])), dtype=torch.float32
                        )
            if without_pre_quant_scale:
                ref_weights = {
                    key: torch.ones_like(value) if key.endswith(".pre_quant_scale") else value
                    for key, value in weights.items()
                }
                weights = {
                    key: value
                    for key, value in ref_weights.items()
                    if not key.endswith(".pre_quant_scale")
                }
            elif omitted_pre_quant_scale_flag:
                weights = {
                    key: torch.full_like(value, 1.5) if key.endswith(".pre_quant_scale") else value
                    for key, value in weights.items()
                }
                ref_weights = weights

            # For EPLB, keep backend weights on CPU.
            if enable_eplb:
                for key, value in weights.items():
                    if isinstance(value, torch.Tensor):
                        weights[key] = value.to("cpu")
                if ref_weights is weights:
                    ref_weights = copy.deepcopy(weights)

            if without_pre_quant_scale and required_pre_quant_scale:
                with pytest.raises(KeyError, match=r"\.pre_quant_scale"):
                    fused_moe.load_weights([weights])
                return
            fused_moe.load_weights([weights])
            if simulate_sm89_scale_loading:
                assert fused_moe.backend.sm_version == 90
                with (
                    patch.object(fused_moe.backend, "sm_version", 89),
                    patch.object(fused_moe.backend.quant_config, "pre_quant_scale", True),
                ):
                    with pytest.raises(KeyError, match=r"\.pre_quant_scale"):
                        fused_moe.quant_method.load_quant_scales(fused_moe.backend, weights)
                return
            fused_moe.post_load_weights()
            fused_moe.cuda(f"cuda:{mapping.rank}")

            # Record initial expert_ids before any forward pass (for EPLB test)
            initial_expert_ids = None
            if isinstance(moe_load_balancer, MoeLoadBalancer):
                moe_load_balancer.register_weight_slots_after_to_cuda()
                moe_load_balancer.finalize_model()
                moe_load_balancer.set_iter_info(enable_statistic=True, enable_update_weights=True)
                # Record initial expert_ids immediately after initialization
                # Use deepcopy to avoid reference issues if the list is modified in-place
                initial_expert_ids = copy.deepcopy(
                    moe_load_balancer.single_layer_load_balancers[0].get_old_rank_expert_ids()
                )
                G_LOGGER.info(f"[EPLB Debug] Initial expert_ids (after init): {initial_expert_ids}")

            # Create reference module
            if ref_cls is not None:
                ref_fused_moe = quantize_util.create_ref_module(
                    routing_method, ref_cls=ref_cls, **ref_module_kwargs
                )
            else:
                ref_fused_moe = quantize_util.create_ref_module(routing_method, **ref_module_kwargs)
            ref_fused_moe.moe_tp_size = mapping.moe_tp_size
            ref_fused_moe.load_weights([ref_weights])
            ref_fused_moe.cuda(f"cuda:{mapping.rank}")

            if (
                mapping.enable_attention_dp
                and backend_type == MoeTestFamily.TRTLLM
                and quant_algo == QuantAlgo.W4A8_MXFP4_FP8
            ):
                # Keep checkpoint weights and scales identical across ranks,
                # then vary inputs/routes without changing their calibration range.
                x.copy_(x.roll(mapping.rank, dims=-1))
                router_logits.copy_(router_logits.roll(mapping.rank, dims=-1))

            # Define forward function
            def run_forward():
                with torch.inference_mode():
                    if isinstance(moe_load_balancer, MoeLoadBalancer):
                        with MoeLoadBalancerIterContext(moe_load_balancer):
                            output = fused_moe.forward(
                                x, router_logits, all_rank_num_tokens=all_rank_num_tokens
                            )
                    else:
                        output = fused_moe.forward(
                            x, router_logits, all_rank_num_tokens=all_rank_num_tokens
                        )
                torch.cuda.synchronize()
                if without_pre_quant_scale or omitted_pre_quant_scale_flag:
                    assert torch.isfinite(output).all()
                return output

            if (
                bias_dtype == torch.float32
                and impl_id == "deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales"
                and routing_method_cls is DeepSeekV3MoeRoutingMethod
            ):
                # Without bias, the first top_k experts win. A +1 bias on the
                # last top_k beats the first group's sigmoid(1) score.
                router_logits.zero_()
                router_logits[:, :top_k] = 1
                routing_method.e_score_correction_bias[-top_k:] = 1
                with patch.object(
                    fused_moe.backend, "run_moe", wraps=fused_moe.backend.run_moe
                ) as dispatch:
                    run_forward()
                dispatch.assert_called_once()
                expert_ids = dispatch.call_args.args[0].token_selected_experts
                expected_ids = torch.arange(
                    num_experts - top_k, num_experts, dtype=expert_ids.dtype
                )
                torch.testing.assert_close(
                    expert_ids.sort(dim=-1).values, expected_ids.expand(seq_len, -1)
                )

            # Get reference output
            with torch.inference_mode():
                ref_output = ref_fused_moe.forward(x, router_logits)

            if graph_padding_replay:
                _check_graph_padding_replay(
                    fused_moe, impl_id, x, router_logits, all_rank_num_tokens
                )

            # Run tests
            if enable_autotune:
                isolated_autotune = without_pre_quant_scale or omitted_pre_quant_scale_flag
                if isolated_autotune:
                    AutoTuner.get().setup_distributed_state(mapping)
                else:
                    _setup_autotuner_for_test(mapping)
                _run_autotune_test(
                    run_forward,
                    ref_fused_moe,
                    ref_output,
                    expected_tuned_ops,
                    use_cache=not isolated_autotune,
                )
            else:
                output = run_forward()
                ref_fused_moe.check_accuracy(output, ref_output)

            if enable_eplb:
                _run_eplb_test(
                    run_forward, ref_fused_moe, ref_output, moe_load_balancer, initial_expert_ids
                )


# ---------------------------------------------------------------------------
# Module-scoped MPIPoolExecutor reuse (perf).
#
# Creating/destroying an MPIPoolExecutor per test case re-spawns workers that
# re-import tensorrt_llm and re-init CUDA/NCCL/comm (~20s/case, dwarfing the
# ~2s of actual MoE compute). Reusing one executor for the whole module makes
# that a one-time cost. The per-case communication method is applied per task
# (in _moe_worker_entry) instead of being baked into worker init, so every case
# still runs with exactly the TRTLLM_FORCE_COMM_METHOD it requested.
#
# The executor is provided through a module-scoped fixture. Its pool manager
# thread is spawned lazily on first submit and persists by design, so the
# multi-GPU tests disable pytest-threadleak via @pytest.mark.threadleak(
# enabled=False) (same convention as the conftest mpi_pool_executor users
# test_nvlink_one_sided / test_autotuner), rather than excluding it in pytest.ini.
# ---------------------------------------------------------------------------


def _moe_init_worker(custom_paths):
    # Align worker sys.path with the main process for submodule import.
    for custom_path in custom_paths:
        if custom_path.endswith("tests/unittest") and custom_path not in sys.path:
            sys.path.append(custom_path)


def _reset_moe_comm_state():
    # Reusing one worker process across cases means process-global comm state
    # survives between cases. NVLINK one-sided comm keeps a symmetric-memory
    # workspace singleton that assumes a single workspace size per process
    # lifetime, so a later case with a different shape would otherwise reuse a
    # mismatched workspace. Reset it after every case to match the fresh-process
    # semantics of the original per-case executor.
    import gc as _gc

    try:
        from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import (
            NVLinkOneSided as _NVOS,
        )
    except ImportError:
        _NVOS = None
    if _NVOS is not None:
        for _attr in ("_WORKSPACES", "_WORKSPACE_REFCOUNTS"):
            _d = getattr(_NVOS, _attr, None)
            if isinstance(_d, dict):
                _d.clear()
        if hasattr(_NVOS, "_WORKSPACE"):
            _NVOS._WORKSPACE = None
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _moe_worker_entry(comm_method_type, *worker_args):
    # Per-task comm method: must be set per case (not baked into the reused
    # worker) so each case gets exactly the comm method it requested.
    # MegaMoEDeepGemm / MegaMoECuteDsl pass the IGNORE sentinel and own their
    # cross-rank communication, so they must not force TRTLLM_FORCE_COMM_METHOD.
    if comm_method_type == MEGAMOE_IGNORE_COMM_METHOD:
        os.environ.pop("TRTLLM_FORCE_COMM_METHOD", None)
    else:
        os.environ["TRTLLM_FORCE_COMM_METHOD"] = comm_method_type
    try:
        return _test_moe_worker(*worker_args)
    finally:
        _reset_moe_comm_state()


@pytest.fixture(scope="module")
def moe_multi_gpu_executor():
    """Module-scoped MPIPoolExecutor shared by all multi-GPU MoE cases.

    Reused for the whole module so each case avoids re-spawning workers. The
    pool's manager thread is spawned lazily on first submit and persists by
    design, so the multi-GPU tests disable pytest-threadleak via
    @pytest.mark.threadleak(enabled=False) (same convention as the other
    mpi_pool_executor users, test_nvlink_one_sided / test_autotuner). world_size is 4.
    """
    world_size = 4
    with MPIPoolExecutor(
        initializer=_moe_init_worker,
        initargs=(sys.path,),
        max_workers=world_size,
    ) as executor:
        yield executor


def _test_moe_multi_gpu(
    executor,
    comm_method_type,
    impl_id,
    quant_algo,
    dtype,
    world_size,
    parallel_mode="DEP",
    enable_eplb=False,
    layer_updates_per_iter=-1,
    num_slots=-1,
    model_config: Optional[MoeModelConfig] = None,
    seq_len: int = 4,
    enable_autotune: bool = False,
    routing_method_cls=RenormalizeMoeRoutingMethod,
    dtype_routing_logits=None,
    swiglu_alpha: float = 1,
    swiglu_beta: float = 0,
    swiglu_limit: float = float("inf"),
):
    """
    Test MoE module with multi-GPU support.

    Args:
        executor: Shared module-scoped MPIPoolExecutor (see moe_multi_gpu_executor)
        comm_method_type: Communication method type
        impl_id: Full registered implementation ID
        quant_algo: Quantization algorithm
        dtype: Activation data type
        world_size: Total world size
        parallel_mode: Parallelism strategy ("DEP", "TEP", "DTP", "TTP")
        enable_eplb: Enable Expert Load Balancing
        layer_updates_per_iter: EPLB layer updates per iteration
        num_slots: EPLB number of slots
        model_config: MoE model configuration
        seq_len: Sequence length for test input
        enable_autotune: Tune before checking forward accuracy
        routing_method_cls: Routing method class to use
        dtype_routing_logits: Data type for routing logits (default: same as dtype)
        swiglu_alpha: SwiGLU alpha parameter (default=1, non-gptoss)
        swiglu_beta: SwiGLU beta parameter (default=0, non-gptoss)
        swiglu_limit: SwiGLU limit parameter (default=inf, non-gptoss)
    """

    mapping = _create_mapping_for_parallel_mode(world_size, parallel_mode)

    results = executor.map(
        _moe_worker_entry,
        *zip(
            *[
                (
                    comm_method_type,
                    impl_id,
                    dtype,
                    quant_algo,
                    mapping,
                    enable_eplb,
                    layer_updates_per_iter,
                    num_slots,
                    model_config,
                    seq_len,
                    enable_autotune,
                    routing_method_cls,
                    dtype_routing_logits,
                    swiglu_alpha,
                    swiglu_beta,
                    swiglu_limit,
                )
            ]
            * world_size
        ),
    )
    for r in results:
        assert r is None


# ============================================================================
# Test Parameters Configuration
# ============================================================================

# Quantization algorithms to test
QUANT_ALGOS = [
    None,  # Unquantized
    QuantAlgo.FP8,
    QuantAlgo.NVFP4,
    QuantAlgo.FP8_BLOCK_SCALES,
    QuantAlgo.W4A8_NVFP4_FP8,
    QuantAlgo.W4A16_MXFP4,
    QuantAlgo.W4A8_MXFP4_FP8,
    QuantAlgo.W4A8_MXFP4_MXFP8,
    QuantAlgo.MXFP8,
    QuantAlgo.W8A16,
    QuantAlgo.W4A8_AWQ,
]

# Existing input and skip policy groups included in the impl matrix
TEST_FAMILIES = [
    MoeTestFamily.CUTLASS,
    MoeTestFamily.TRTLLM,
    MoeTestFamily.CUTEDSL,
    MoeTestFamily.DEEPGEMM,
    MoeTestFamily.DENSEGEMM,
    MoeTestFamily.MEGAMOE_DEEPGEMM,
    MoeTestFamily.MEGAMOE_CUTEDSL,
    MoeTestFamily.CUTE_DSL_B12X,
    MoeTestFamily.MARLIN,
]

# Data types to test
DTYPES = [
    torch.float16,
    torch.bfloat16,
]

# Model configurations for testing
# (num_experts, top_k, hidden_size, intermediate_size)
#
# Default runs the CI subset (TRTLLM_TEST_MOE_CI=1).
# Set TRTLLM_TEST_MOE_CI=0 for the full local config matrix.
_SINGLE_GPU_TUNING_MODEL = MoeModelConfig(8, 1, 512, 512)
CI_MOE_MODEL_CONFIGS = [
    MoeModelConfig(60, 4, 2048, 1408),  # retained 60-expert backend shape
    MoeModelConfig(256, 6, 4096, 2048),  # DeepSeek-V4-Flash
    MoeModelConfig(128, 4, 2880, 2880),  # GPT-OSS-120B
    _SINGLE_GPU_TUNING_MODEL,  # boundary: top_k=1, single expert activated
]

LOCAL_MOE_MODEL_CONFIGS = CI_MOE_MODEL_CONFIGS + [
    MoeModelConfig(64, 6, 2048, 1408),  # DeepSeek-MoE-16B / DeepSeek-V2-Lite
    MoeModelConfig(256, 8, 7168, 2048),  # DeepSeek-V3
    MoeModelConfig(384, 8, 7168, 2048),  # Kimi-K2
    # === Boundary Tests: num_experts / top_k ===
    MoeModelConfig(4, 4, 512, 512),  # top_k=num_experts, all experts activated
    MoeModelConfig(7, 2, 256, 512),  # prime num_experts
    MoeModelConfig(13, 3, 256, 512),  # prime num_experts, odd top_k
    # === Boundary Tests: small sizes ===
    MoeModelConfig(4, 2, 64, 128),  # very small hidden_size
    MoeModelConfig(4, 2, 128, 64),  # intermediate < hidden
]

MOE_MODEL_CONFIGS = CI_MOE_MODEL_CONFIGS if IS_CI_MODE else LOCAL_MOE_MODEL_CONFIGS

# Sequence lengths to test
SEQ_LENS = [1, 8]

# Routing methods to test
ROUTING_METHODS = [
    RenormalizeMoeRoutingMethod,  # TopK -> Softmax (Mixtral, etc.)
    DefaultMoeRoutingMethod,  # Softmax -> TopK
    RenormalizeNaiveMoeRoutingMethod,  # Softmax -> TopK -> Renormalize (Qwen3)
    Llama4RenormalizeMoeRoutingMethod,  # Top1 -> Sigmoid (Llama4)
    DeepSeekV3MoeRoutingMethod,  # Sigmoid -> BiasAdd -> Group TopK (DeepSeek-V3)
    MiniMaxM2MoeRoutingMethod,  # Sigmoid -> BiasAdd -> TopK -> Renormalize (MiniMax-M2)
    SigmoidRenormMoeRoutingMethod,  # Sigmoid -> TopK -> Renormalize
]


MULTI_GPU_ROUTING_METHODS = [
    RenormalizeMoeRoutingMethod,  # TopK -> Softmax (Mixtral, etc.)
    DeepSeekV3MoeRoutingMethod,  # Sigmoid -> BiasAdd -> Group TopK (DeepSeek-V3)
]


# ============================================================================
# Multi-GPU Test Configuration
# ============================================================================
# Parallel modes to test
PARALLEL_MODES = [
    "DEP",  # Attention DP, MoE EP
    "TEP",  # Attention TP, MoE EP
    "DTP",  # Attention DP, MoE TP
    "TTP",  # Attention TP, MoE TP
]

# Communication methods to test
COMM_METHODS = [
    "NVLINK_ONE_SIDED",
    "NVLINK_TWO_SIDED",
    "DEEPEP",
    "DEEPEPLOWLATENCY",
]

# Both MegaMoE backends (DeepGemm, CuteDsl) own cross-rank exchange in the
# fused kernel, so the test harness must NOT force a host
# ``Communication.dispatch`` strategy: the ``IGNORE`` comm sentinel tells the
# worker (``comm_method_type == MEGAMOE_IGNORE_COMM_METHOD``) to pop
# ``TRTLLM_FORCE_COMM_METHOD`` and let the backend take the fused path.
MEGAMOE_IGNORE_COMM_METHOD = "IGNORE"
MEGAMOE_PARALLEL_MODES = ["DEP"] if IS_CI_MODE else ["DEP", "TEP"]
# SwiGLU parameters for swiglu_gptoss_style testing
SWIGLU_ALPHAS = [1, 1.702]  # default, GPT-OSS (modeling_gpt_oss.py)
SWIGLU_BETAS = [0, 1.0]  # default, GPT-OSS
SWIGLU_LIMITS = [float("inf"), 7.0]  # default, GPT-OSS

# Full product of all SwiGLU combos (local exhaustive testing only)
LOCAL_SWIGLU_COMBOS = list(product(SWIGLU_ALPHAS, SWIGLU_BETAS, SWIGLU_LIMITS))

# CI / Multi-GPU: only non-gptoss (default) and one gptoss combo
# All non-default combos trigger the same swiglu_gptoss_style=True code path;
# different alpha/beta/limit values are just kernel parameters, not code branches.
CI_SWIGLU_COMBOS = [
    (1, 0, float("inf")),  # non-gptoss (default SwiGLU)
    (1.702, 1.0, 7.0),  # gptoss style (GPT-OSS real values)
]

# Default runs CI subset. Set TRTLLM_TEST_MOE_CI=0 for full local matrix.
SWIGLU_COMBOS = CI_SWIGLU_COMBOS if IS_CI_MODE else LOCAL_SWIGLU_COMBOS


@functools.lru_cache(maxsize=1)
def _is_mnnvl_supported() -> bool:
    """Cached check for MNNVL platform support (pynvml query is expensive)."""
    return MnnvlMemory.supports_mnnvl()


def _get_comm_method_skip_reason(
    comm_method: str,
    model_config: "MoeModelConfig",
    dtype: Optional[torch.dtype] = None,
) -> Optional[str]:
    """
    Check if a communication method is compatible with the given model config.

    Returns a skip reason string if incompatible, None otherwise.
    """
    # NVLink-based methods require all NVLink links active.
    # NVLINK_ONE_SIDED/TWO_SIDED: base.py:53-58 raises RuntimeError without MNNVL.
    # DEEPEP: upstream DeepEP check_nvlink_connections() asserts NVLink P2P
    #   between all GPU pairs; NUM_MAX_NVL_PEERS=8 hardcoded in configs.cuh.
    # DeepEPLowLatency does NOT require NVLink (RDMA only, num_nvl_bytes=0).
    if comm_method in ("NVLINK_ONE_SIDED", "NVLINK_TWO_SIDED", "DEEPEP"):
        if not _is_mnnvl_supported():
            return (
                f"{comm_method} requires NVLink support (all links active). "
                f"Not supported on this platform."
            )

    # DeepEP/DeepEPLowLatency only support bfloat16 at runtime:
    # is_workload_feasible (deep_ep.py:136, deep_ep_low_latency.py:164)
    # rejects non-bfloat16.  The auto-selection path already guards this
    # (communication_factory.py:157: act_dtype == torch.bfloat16), but
    # the forced-method path used by tests creates the NVSHMEM buffer
    # unconditionally.  Buffer creation is a collective NVSHMEM operation
    # that can hang when followed by immediate destruction on fallback.
    # Skip here to avoid creating buffers that will never be used.
    if (
        comm_method in ("DEEPEP", "DEEPEPLOWLATENCY")
        and dtype is not None
        and dtype != torch.bfloat16
    ):
        return (
            f"{comm_method} only supports bfloat16 (dtype={dtype}). "
            f"Auto-selection already skips DeepEP for non-bfloat16 "
            f"(communication_factory.py:157); forced-method buffer "
            f"creation hangs on collective NVSHMEM init."
        )

    if comm_method == "DEEPEPLOWLATENCY":
        if model_config.hidden_size not in DeepEPLowLatency.SUPPORTED_HIDDEN_SIZES:
            return (
                f"DeepEPLowLatency does not support hidden_size={model_config.hidden_size}, "
                f"requires one of {sorted(DeepEPLowLatency.SUPPORTED_HIDDEN_SIZES)}"
            )
    return None


def should_skip_MegaMoEDeepGemm(
    parallel_mode: str,
    comm_method: str,
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo],
    dtype: torch.dtype,
    model_config: MoeModelConfig,
    routing_method_cls,
    swiglu_gptoss_style: bool,
) -> Optional[str]:
    """Check MegaMoEDeepGemm constraints for module-level multi-GPU tests."""
    if backend_type != MoeTestFamily.MEGAMOE_DEEPGEMM:
        return None

    if comm_method != MEGAMOE_IGNORE_COMM_METHOD:
        return (
            "MegaMoEDeepGemm uses DeepGEMM internal EP communication; "
            f"use comm={MEGAMOE_IGNORE_COMM_METHOD} instead of "
            f"forcing {comm_method}."
        )

    if parallel_mode != "DEP":
        return f"MegaMoEDeepGemm multi-GPU tests require DEP (got {parallel_mode})"

    base_reason = should_skip_megamoe_deepgemm(
        backend_type,
        quant_algo=quant_algo,
        dtype=dtype,
        model_config=model_config,
        moe_tp_size=1,
        swiglu_gptoss_style=swiglu_gptoss_style,
    )
    if base_reason:
        return base_reason

    # The DeepGEMM mega kernel consumes precomputed top-k expert ids and
    # routing weights. Routing itself runs before the kernel, so module tests
    # can cover the routing methods already used by the multi-GPU matrix.
    if routing_method_cls not in (RenormalizeMoeRoutingMethod, DeepSeekV3MoeRoutingMethod):
        return (
            "MegaMoEDeepGemm module multi-GPU coverage is limited to "
            "Renormalize and DeepSeekV3 routing methods"
        )

    return None


def should_skip_MegaMoECuteDsl(
    parallel_mode: str,
    comm_method: str,
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo],
    dtype: torch.dtype,
    model_config: MoeModelConfig,
    routing_method_cls,
    swiglu_gptoss_style: bool,
) -> Optional[str]:
    """Check MegaMoECuteDsl constraints for module-level multi-GPU tests.

    Mirrors :func:`should_skip_MegaMoEDeepGemm` but applies to the
    NVFP4 CuteDSL variant: the kernel owns cross-rank exchange via
    ``MegaMoeSymmMemProvider``, so any forced host comm method is
    rejected. Multi-GPU coverage is limited to EP-shard routing
    (``DEP`` / ``TEP``) and routing methods exercised elsewhere in
    the multi-GPU matrix.
    """
    if backend_type != MoeTestFamily.MEGAMOE_CUTEDSL:
        return None

    if comm_method != MEGAMOE_IGNORE_COMM_METHOD:
        return (
            "MegaMoECuteDsl uses an in-kernel cuMem symmetric-memory "
            f"provider; use comm={MEGAMOE_IGNORE_COMM_METHOD} "
            f"instead of forcing {comm_method}."
        )

    if parallel_mode not in ("DEP", "TEP"):
        return f"MegaMoECuteDsl is EP-only (got {parallel_mode})"

    base_reason = should_skip_megamoe_cutedsl(
        backend_type,
        quant_algo=quant_algo,
        dtype=dtype,
        model_config=model_config,
        moe_tp_size=1,
        swiglu_gptoss_style=swiglu_gptoss_style,
    )
    if base_reason:
        return base_reason

    # MegaMoECuteDsl kernel consumes precomputed top-k expert ids and
    # routing weights (same as DG). Limit routing coverage to the
    # methods already exercised in the multi-GPU matrix.
    if routing_method_cls not in (RenormalizeMoeRoutingMethod, DeepSeekV3MoeRoutingMethod):
        return (
            "MegaMoECuteDsl module multi-GPU coverage is limited to "
            "Renormalize and DeepSeekV3 routing methods"
        )

    return None


def generate_multi_gpu_test_params(
    parallel_modes,
    comm_methods,
    swiglu_combos,
    model_configs,
    seq_lens,
    dtypes,
    test_families,
    quant_algos,
    routing_methods,
) -> List:
    """
    Generate test parameter combinations for multi-GPU tests.

    Args:
        parallel_modes: List of parallel modes
        comm_methods: List of communication methods
        swiglu_combos: List of (swiglu_alpha, swiglu_beta, swiglu_limit) tuples
        model_configs: List of MoeModelConfig
        seq_lens: List of sequence lengths
        dtypes: List of data types
        test_families: Test families to include in the implementation matrix.
        quant_algos: List of quantization algorithms
        routing_methods: List of routing method classes

    Returns:
        List of pytest.param objects for runnable test configurations only
    """
    params: List = []
    for parallel_mode, comm_method in product(parallel_modes, comm_methods):
        for (
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            model_config,
            seq_len,
            dtype,
            impl_id,
            quant_algo,
            routing_method_cls,
            skip_reason,
            base_test_id,
        ) in iter_base_test_configs(
            swiglu_combos,
            model_configs,
            seq_lens,
            dtypes,
            get_test_impl_ids(test_families),
            quant_algos,
            routing_methods,
            b12x_mapping=_create_mapping_for_parallel_mode(4, parallel_mode),
        ):
            # Check multi-GPU specific skip conditions (short-circuit on first match)
            backend_type = impl_test_family(impl_id)
            if not skip_reason:
                # TP modes shard intermediate_size; EP modes don't
                moe_tp_size = 4 if parallel_mode in ("DTP", "TTP") else 1
                # Match the canonical predicate used by the worker impl so
                # backend skip checks also apply to multi-GPU runs.
                swiglu_gptoss_style = (
                    swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf")
                )
                for reason in (
                    _get_comm_method_skip_reason(comm_method, model_config, dtype=dtype),
                    should_skip_trtllm(
                        backend_type,
                        quant_algo,
                        model_config,
                        swiglu_gptoss_style=swiglu_gptoss_style,
                        moe_tp_size=moe_tp_size,
                        parallel_mode=parallel_mode,
                    ),
                    should_skip_cutlass(
                        backend_type,
                        comm_method,
                        quant_algo=quant_algo,
                        model_config=model_config,
                        moe_tp_size=moe_tp_size,
                        dtype=dtype,
                        swiglu_gptoss_style=swiglu_gptoss_style,
                    ),
                    should_skip_cutedsl(
                        backend_type,
                        quant_algo,
                        model_config,
                        comm_method,
                        moe_tp_size=moe_tp_size,
                    ),
                    should_skip_deepgemm(
                        backend_type,
                        comm_method,
                        quant_algo=quant_algo,
                        model_config=model_config,
                        moe_tp_size=moe_tp_size,
                    ),
                    should_skip_densegemm(
                        backend_type,
                        quant_algo=quant_algo,
                        model_config=model_config,
                        comm_method=comm_method,
                        moe_tp_size=moe_tp_size,
                        parallel_mode=parallel_mode,
                    ),
                    should_skip_megamoe_deepgemm(
                        backend_type,
                        quant_algo=quant_algo,
                        dtype=dtype,
                        model_config=model_config,
                        comm_method=comm_method,
                        moe_tp_size=moe_tp_size,
                        parallel_mode=parallel_mode,
                        swiglu_gptoss_style=swiglu_alpha != 1
                        or swiglu_beta != 0
                        or swiglu_limit != float("inf"),
                    ),
                    should_skip_megamoe_cutedsl(
                        backend_type,
                        quant_algo=quant_algo,
                        dtype=dtype,
                        model_config=model_config,
                        comm_method=comm_method,
                        moe_tp_size=moe_tp_size,
                        parallel_mode=parallel_mode,
                        swiglu_gptoss_style=swiglu_alpha != 1
                        or swiglu_beta != 0
                        or swiglu_limit != float("inf"),
                    ),
                    should_skip_multi_gpu(
                        parallel_mode, model_config, world_size=4, comm_method=comm_method
                    ),
                ):
                    if reason:
                        skip_reason = reason
                        break

            if skip_reason:
                continue

            test_id = f"parallel={parallel_mode}-comm={comm_method}-{base_test_id}"
            param_values = (
                parallel_mode,
                comm_method,
                dtype,
                impl_id,
                quant_algo,
                seq_len,
                model_config,
                routing_method_cls,
                swiglu_alpha,
                swiglu_beta,
                swiglu_limit,
            )
            params.append(create_test_param(param_values, test_id))

    return params


def _generate_focused_multi_gpu_test_params(
    *,
    backend_type,
    quant_algo,
    parallel_modes,
    comm_methods,
    should_skip_fn=None,
) -> List:
    """Generate focused module multi-GPU coverage for one backend.

    Shared by the backends that opt out of the full ``COMM_METHODS`` matrix:

    - MegaMoE (DeepGemm / CuteDsl): the fused kernel owns dispatch/combine,
      so the comm method is the ``IGNORE`` sentinel (the worker pops
      ``TRTLLM_FORCE_COMM_METHOD`` and takes the fused path) and each backend
      passes its capability skip hook via ``should_skip_fn``.
    - Marlin: an EXTERNAL_COMM backend whose ``run_moe`` can route internally,
      but under attention-DP the scheduler precomputes routing and dispatches
      plain BF16 activations (W4A16 — no activation scales). Coverage is
      pinned to ALLGATHER, which every SM90 node has; the NVLink a2a
      strategies in ``COMM_METHODS`` also need all NVLink links up
      (``_get_comm_method_skip_reason``).
    """
    params: List = []
    seq_lens = [8] if IS_CI_MODE else SEQ_LENS

    for parallel_mode, comm_method in product(parallel_modes, comm_methods):
        for (
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            model_config,
            seq_len,
            dtype,
            impl_id,
            quant_algo,
            routing_method_cls,
            skip_reason,
            base_test_id,
        ) in iter_base_test_configs(
            [(1, 0, float("inf"))],
            MOE_MODEL_CONFIGS,
            seq_lens,
            [torch.bfloat16],
            get_test_impl_ids([backend_type]),
            [quant_algo],
            MULTI_GPU_ROUTING_METHODS,
        ):
            backend_type = impl_test_family(impl_id)
            if not skip_reason and should_skip_fn is not None:
                skip_reason = should_skip_fn(
                    parallel_mode,
                    comm_method,
                    backend_type,
                    quant_algo,
                    dtype,
                    model_config,
                    routing_method_cls,
                    swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf"),
                )

            if not skip_reason:
                skip_reason = should_skip_multi_gpu(
                    parallel_mode, model_config, world_size=4, comm_method=comm_method
                )

            if skip_reason:
                continue

            test_id = f"parallel={parallel_mode}-comm={comm_method}-{base_test_id}"
            param_values = (
                parallel_mode,
                comm_method,
                dtype,
                impl_id,
                quant_algo,
                seq_len,
                model_config,
                routing_method_cls,
                swiglu_alpha,
                swiglu_beta,
                swiglu_limit,
            )
            params.append(create_test_param(param_values, test_id))

    return params


def generate_base_test_params(
    swiglu_combos, model_configs, seq_lens, dtypes, test_families, quant_algos, routing_methods
) -> List:
    """
    Generate test parameter combinations for base tests.

    Args:
        swiglu_combos: List of (swiglu_alpha, swiglu_beta, swiglu_limit) tuples
        model_configs: List of MoeModelConfig
        seq_lens: List of sequence lengths
        dtypes: List of data types
        test_families: Test families to include in the implementation matrix.
        quant_algos: List of quantization algorithms
        routing_methods: List of routing method classes

    Returns:
        List of pytest.param objects for runnable test configurations only
    """
    params: List = []
    for (
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        model_config,
        seq_len,
        dtype,
        impl_id,
        quant_algo,
        routing_method_cls,
        skip_reason,
        base_test_id,
    ) in iter_base_test_configs(
        swiglu_combos,
        model_configs,
        seq_lens,
        dtypes,
        get_test_impl_ids(test_families),
        quant_algos,
        routing_methods,
    ):
        if skip_reason:
            continue
        param_values = (
            dtype,
            impl_id,
            quant_algo,
            seq_len,
            model_config,
            routing_method_cls,
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
        )
        params.append(create_test_param(param_values, base_test_id))

    return params


# ============================================================================
# MoE Single GPU Tests
# ============================================================================
# Pre-generate test parameters at module load time
BASE_TEST_PARAMS = generate_base_test_params(
    swiglu_combos=SWIGLU_COMBOS,
    model_configs=MOE_MODEL_CONFIGS,
    seq_lens=SEQ_LENS,
    dtypes=DTYPES,
    test_families=TEST_FAMILIES,
    quant_algos=QUANT_ALGOS,
    routing_methods=ROUTING_METHODS,
)

# CUTLASS profiles FC1 and FC2 independently. TRTLLM uses a separate
# MoE runner (and therefore a separate cache key) for each quantization mode.
_CUTLASS_TUNED_OPS = ("trtllm::fused_moe::gemm1", "trtllm::fused_moe::gemm2")
_TRTLLM_TUNED_OP = {
    None: "trtllm::bf16_moe_runner",
    QuantAlgo.FP8_BLOCK_SCALES: "trtllm::fp8_block_scale_moe_runner",
    QuantAlgo.NVFP4: "trtllm::fp4_block_scale_moe_runner",
    QuantAlgo.W4A8_NVFP4_FP8: "trtllm::fp8_fp4_block_scale_moe_runner",
    QuantAlgo.W4A16_MXFP4: "trtllm::bf16_mxe2m1_block_scale_moe_runner",
    QuantAlgo.W4A8_MXFP4_FP8: "trtllm::e4m3_mxe2m1_block_scale_moe_runner",
    QuantAlgo.W4A8_MXFP4_MXFP8: "trtllm::mxe4m3_mxe2m1_block_scale_moe_runner",
}


@pytest.mark.parametrize(
    "dtype,impl_id,quant_algo,seq_len,model_config,routing_method_cls,"
    "swiglu_alpha,swiglu_beta,swiglu_limit",
    BASE_TEST_PARAMS,
)
def test_configurable_moe_single_gpu(
    dtype: torch.dtype,
    impl_id: str,
    quant_algo: Optional[QuantAlgo],
    seq_len: int,
    model_config: MoeModelConfig,
    routing_method_cls,
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
):
    """
    Single-GPU test for ConfigurableMoE module.

    This test verifies:
    1. MoE create_moe -> load_weights -> forward produces correct results
    2. Various backend + quantization combinations work correctly
    3. The tuning representatives populate and use the AutoTuner cache
    4. swiglu_gptoss_style (SwiGLU with custom parameters) works correctly
    """
    swiglu_gptoss_style = swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf")
    backend_type = impl_test_family(impl_id)
    ci_skip = should_skip_to_accelerate_ci(
        backend_type=backend_type,
        quant_algo=quant_algo,
        model_config=model_config,
        routing_method_cls=routing_method_cls,
        dtype=dtype,
        seq_len=seq_len,
        swiglu_gptoss_style=swiglu_gptoss_style,
    )
    if ci_skip:
        pytest.skip(ci_skip)

    skip_if_insufficient_gpu_memory(
        model_config.num_experts,
        model_config.hidden_size,
        model_config.intermediate_size,
        dtype,
    )

    # DeepSeekV3 routing requires float32 routing_logits for TRTLLM backend
    # See: cpp/tensorrt_llm/thop/moe/trtllmGen/fp4BlockScaleMoe.cpp:70-72
    dtype_routing_logits = None
    if (
        impl_test_family(impl_id) == MoeTestFamily.TRTLLM
        and routing_method_cls == DeepSeekV3MoeRoutingMethod
    ):
        dtype_routing_logits = torch.float32

    sm = get_sm_version()
    sample_autotune = IS_CI_MODE and (
        (sm in (90, 100) and backend_type is MoeTestFamily.CUTLASS and quant_algo is not None)
        or (sm == 103 and backend_type is MoeTestFamily.TRTLLM)
    )
    expected_tuned_ops = ()
    if (
        sample_autotune
        and model_config == _SINGLE_GPU_TUNING_MODEL
        and seq_len == 8
        and routing_method_cls is RenormalizeMoeRoutingMethod
        # Hopper FP8 block scales uses Triton or a fixed DeepGEMM tactic.
        and not (sm == 90 and quant_algo == QuantAlgo.FP8_BLOCK_SCALES)
    ):
        # Use the same small shape for each supported format, dtype and
        # activation variant. Expert bias and SwiGLU change the tactic inputs.
        expected_tuned_ops = (
            _CUTLASS_TUNED_OPS
            if backend_type is MoeTestFamily.CUTLASS
            else (_TRTLLM_TUNED_OP[quant_algo],)
        )

    # Default-tactic forwards start with an empty cache, even when pytest
    # ran a tuning representative in the same process.
    tuner_scope = patch.object(AutoTuner, "_instance", None) if sample_autotune else nullcontext()
    with tuner_scope:
        _test_moe_worker(
            impl_id=impl_id,
            dtype=dtype,
            quant_algo=quant_algo,
            model_config=model_config,
            seq_len=seq_len,
            enable_autotune=not sample_autotune or bool(expected_tuned_ops),
            routing_method_cls=routing_method_cls,
            dtype_routing_logits=dtype_routing_logits,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            expected_tuned_ops=expected_tuned_ops,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "weight_loading_mode", [MoEWeightLoadingMode.VANILLA, MoEWeightLoadingMode.W4A8_CUSTOM]
)
def test_w4a8_reference_sm89_rounding(
    dtype: torch.dtype, weight_loading_mode: MoEWeightLoadingMode
) -> None:
    reference = W4A8AWQRefGatedMLPFusedMoE(
        num_experts=1,
        routing_method=RenormalizeMoeRoutingMethod(top_k=1),
        hidden_size=4,
        intermediate_size=4,
        dtype=dtype,
        weight_loading_mode=weight_loading_mode,
        scaling_group_size=2,
    )
    inputs = torch.eye(4, dtype=dtype, device="cuda") * 0.125
    weights = torch.tensor([[3, 7], [-5, 2], [1, -3], [6, 4]], dtype=torch.int8, device="cuda")
    group_scales = torch.tensor(
        [[0.1875, 0.1875], [0.15625, 0.15625]], dtype=torch.float32, device="cuda"
    )
    input_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    secondary_scale = None
    expected_alpha = 0.125
    if weight_loading_mode == MoEWeightLoadingMode.VANILLA:
        secondary_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        group_scales = group_scales * secondary_scale
        expected_alpha *= 0.5
    expected_weights = torch.tensor(
        [[0.5625, 1.25], [-0.9375, 0.375], [0.15625, -0.46875], [0.9375, 0.625]],
        dtype=torch.float32,
        device="cuda",
    )
    with patch("_torch.moe.quantize_utils.get_sm_version", return_value=89):
        output = reference._process_layer(
            inputs, weights, group_scales, input_scale, weight_scale_2=secondary_scale
        )
    torch.testing.assert_close(output.float(), expected_weights * expected_alpha, rtol=0, atol=0)
    assert output.dtype == dtype


@pytest.mark.parametrize("fuse_swiglu_quantization", [False, True])
@pytest.mark.parametrize("scalar_input_scale", [False, True])
@pytest.mark.parametrize(
    "dtype,gate_scale,up_scale,input_scale,pre_quant_scale,expected_fused,expected_separate",
    [
        # BF16 unit guards early SwiGLU narrowing; combined guards separately rounded scales.
        # BF16 separate guards backbone-rounded reciprocal multiplication. FP16 rows are
        # dtype/shape controls, not division-versus-reciprocal rounding counterexamples.
        pytest.param(torch.bfloat16, 0.4375, 0.125, 1.0, 1.0, 0.03515625, 0.03125, id="bf16-unit"),
        pytest.param(
            torch.float16, 0.4375, 0.125, 1.0, 1.0, 0.03515625, 0.03515625, id="fp16-unit"
        ),
        pytest.param(torch.bfloat16, 1.125, 1.25, 0.09375, 1.5, 1.5, 1.5, id="bf16-combined"),
        pytest.param(torch.float16, 1.125, 1.25, 0.09375, 1.5, 1.5, 1.5, id="fp16-combined"),
        pytest.param(
            torch.bfloat16, 2.75, 0.6875, 0.09375, 1.0, 1.6875, 1.6875, id="bf16-separate"
        ),
        pytest.param(torch.float16, 2.75, 0.6875, 0.09375, 1.0, 1.6875, 1.6875, id="fp16-separate"),
    ],
)
def test_w4a8_reference_sm89_swiglu_rounding(
    fuse_swiglu_quantization: bool,
    scalar_input_scale: bool,
    dtype: torch.dtype,
    gate_scale: float,
    up_scale: float,
    input_scale: float,
    pre_quant_scale: float,
    expected_fused: float,
    expected_separate: float,
) -> None:
    dim = 128
    reference = W4A8AWQRefGatedMLPFusedMoE(
        num_experts=1,
        routing_method=RenormalizeMoeRoutingMethod(top_k=1),
        hidden_size=dim,
        intermediate_size=dim,
        dtype=dtype,
        weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        fuse_swiglu_quantization=fuse_swiglu_quantization,
    )
    identity = torch.eye(dim, dtype=torch.uint8, device="cuda")
    packed_weight = identity[::2] | (identity[1::2] << 4)
    weights = {}
    for projection, group_scale in (("w1", gate_scale), ("w2", 1.0), ("w3", up_scale)):
        prefix = f"0.{projection}"
        weights[f"{prefix}.weight"] = packed_weight
        weights[f"{prefix}.weight_scale"] = torch.full(
            (dim, 1), group_scale, dtype=torch.float32, device="cuda"
        )
        weights[f"{prefix}.input_scale"] = torch.ones(
            () if scalar_input_scale else (1,), dtype=torch.float32, device="cuda"
        )
        weights[f"{prefix}.weight_scale_2"] = torch.ones(1, dtype=torch.float32, device="cuda")
        weights[f"{prefix}.pre_quant_scale"] = torch.ones(dim, dtype=dtype, device="cuda")
    weights["0.w2.input_scale"].fill_(input_scale)
    weights["0.w2.pre_quant_scale"].fill_(pre_quant_scale)
    reference.load_weights([weights])
    inputs = torch.ones((1, dim), dtype=dtype, device="cuda")
    router_logits = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
    with patch("_torch.moe.quantize_utils.get_sm_version", return_value=89):
        output = reference(inputs, router_logits)
    expected_value = expected_fused if fuse_swiglu_quantization else expected_separate
    torch.testing.assert_close(output, torch.full_like(output, expected_value), rtol=0, atol=0)


@pytest.mark.parametrize("required_pre_quant_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.usefixtures("isolated_autotuner")
def test_cutlass_w4a8_without_pre_quant_scale(
    required_pre_quant_scale: bool, dtype: torch.dtype
) -> None:
    if not torch.cuda.is_available() or get_sm_version() not in (89, 90):
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")
    _test_moe_worker(
        impl_id="trtllm.cutlass.grouped_gemm.w4a8_awq",
        dtype=dtype,
        quant_algo=QuantAlgo.W4A8_AWQ,
        without_pre_quant_scale=True,
        required_pre_quant_scale=required_pre_quant_scale,
        model_config=MoeModelConfig(2, 1, 2048, 768),
        enable_autotune=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.usefixtures("isolated_autotuner")
def test_cutlass_w4a8_undeclared_pre_quant_scale(dtype: torch.dtype) -> None:
    if not torch.cuda.is_available() or get_sm_version() not in (89, 90):
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")
    _test_moe_worker(
        impl_id="trtllm.cutlass.grouped_gemm.w4a8_awq",
        dtype=dtype,
        quant_algo=QuantAlgo.W4A8_AWQ,
        omitted_pre_quant_scale_flag=True,
        model_config=MoeModelConfig(2, 1, 2048, 768),
        enable_autotune=True,
    )


def test_vanilla_w4a8_without_pre_quant_scale() -> None:
    if not torch.cuda.is_available() or get_sm_version() not in (89, 90):
        pytest.skip("W4A8 AWQ requires SM89 or SM90")
    with torch.random.fork_rng(), torch.device("cuda"):
        torch.manual_seed(0)
        num_experts, hidden_size, intermediate_size = 2, 512, 512
        dtype = torch.bfloat16
        inputs = torch.randn(4, hidden_size, dtype=dtype)
        router_logits = torch.randn(4, num_experts, dtype=dtype)
        routing_method = RenormalizeMoeRoutingMethod(top_k=2)
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.W4A8_AWQ, inputs, MoeTestFamily.CUTLASS
        )
        quant_config.pre_quant_scale = False
        quant_kwargs["weight_loading_mode"] = MoEWeightLoadingMode.VANILLA
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
        )
        weights = quantize_util.create_weights(**quant_kwargs)
        weights = {
            key: value.squeeze() if key.endswith((".input_scale", ".weight_scale_2")) else value
            for key, value in weights.items()
        }
        ref_weights = {
            key: torch.ones_like(value) if key.endswith(".pre_quant_scale") else value
            for key, value in weights.items()
        }
        weights = {
            key: value for key, value in ref_weights.items() if not key.endswith(".pre_quant_scale")
        }
        model_config = _create_model_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            mapping=Mapping(),
            quant_config=quant_config,
            impl_id="trtllm.cutlass.grouped_gemm.w4a8_awq",
        ).copy_with(moe_backend="VANILLA", moe_tactic=None)
        fused_moe = create_moe(routing_method=routing_method, model_config=model_config)
        assert isinstance(fused_moe, VanillaMoE)
        fused_moe.create_weights()
        fused_moe.load_weights([weights])
        ref_moe = quantize_util.create_ref_module(
            routing_method,
            ref_cls=functools.partial(W4A8AWQRefGatedMLPFusedMoE, fuse_swiglu_quantization=False),
        )
        ref_moe.load_weights([ref_weights])
        with torch.inference_mode():
            output = fused_moe(inputs, router_logits)
            ref_output = ref_moe(inputs, router_logits)
        assert torch.isfinite(output).all()
        ref_moe.check_accuracy(output, ref_output)


@pytest.mark.parametrize("has_pre_quant_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cutlass_w4a8_sharded_vanilla_scales(has_pre_quant_scale: bool, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    with torch.cuda.device(0):
        _check_cutlass_w4a8_sharded_vanilla_scales(has_pre_quant_scale, dtype)


def _check_cutlass_w4a8_sharded_vanilla_scales(
    has_pre_quant_scale: bool, dtype: torch.dtype
) -> None:
    if get_sm_version() not in (89, 90):
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")

    num_experts, hidden_size, intermediate_size = 4, 256, 256
    mapping = Mapping(
        world_size=4,
        rank=3,
        tp_size=4,
        moe_tp_size=2,
        moe_ep_size=2,
        enable_attention_dp=True,
    )
    quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
        QuantAlgo.W4A8_AWQ,
        torch.empty(1, hidden_size, dtype=dtype, device="cuda"),
        MoeTestFamily.CUTLASS,
    )
    quant_config.pre_quant_scale = has_pre_quant_scale
    quantize_util = quantize_util_cls(
        num_experts=num_experts,
        dtype=dtype,
        intermediate_size=intermediate_size,
        hidden_size=hidden_size,
        quant_config=quant_config,
        num_local_experts=num_experts // mapping.moe_ep_size,
    )
    weights = quantize_util.create_weights(
        weight_loading_mode=MoEWeightLoadingMode.VANILLA, **quant_kwargs
    )
    fc31_channels = torch.arange(hidden_size, dtype=torch.float32, device="cuda")
    fc2_channels = torch.arange(intermediate_size, dtype=torch.float32, device="cuda")
    for expert_id in range(num_experts):
        weights[f"{expert_id}.w3.input_scale"] = torch.tensor([2.0**expert_id], device="cuda")
        weights[f"{expert_id}.w1.input_scale"] = torch.tensor(
            [2.0 ** (expert_id - 1)], device="cuda"
        )
        weights[f"{expert_id}.w2.input_scale"] = torch.tensor(
            [2.0 ** (expert_id + 1)], device="cuda"
        )
        weights[f"{expert_id}.w3.pre_quant_scale"] = (1.0 + expert_id / 4 + fc31_channels / 128).to(
            dtype
        )
        weights[f"{expert_id}.w1.pre_quant_scale"] = (2.0 + expert_id / 4 - fc31_channels / 256).to(
            dtype
        )
        weights[f"{expert_id}.w2.pre_quant_scale"] = (0.75 + expert_id / 4 + fc2_channels / 64).to(
            dtype
        )
    if not has_pre_quant_scale:
        weights = {
            key: value for key, value in weights.items() if not key.endswith(".pre_quant_scale")
        }

    model_config = _create_model_config(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
        mapping=mapping,
        quant_config=quant_config,
        impl_id="trtllm.cutlass.grouped_gemm.w4a8_awq",
    )
    with (
        torch.device("cuda:0"),
        create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=2),
            reduce_results=False,
            model_config=model_config,
            weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        ) as fused_moe,
    ):
        fused_moe.create_weights()
        fused_moe.load_weights([weights])
        assert fused_moe.backend.initial_local_expert_ids == [2, 3]

        expected_fc31 = torch.stack(
            [
                torch.maximum(
                    weights[f"{expert_id}.w3.pre_quant_scale"],
                    weights[f"{expert_id}.w1.pre_quant_scale"],
                )
                if has_pre_quant_scale
                else torch.ones(hidden_size, dtype=dtype, device="cuda")
                for expert_id in (2, 3)
            ]
        ).float() / torch.tensor([4.0, 8.0], device="cuda").unsqueeze(1)
        expected_fc2 = torch.stack(
            [
                weights[f"{expert_id}.w2.pre_quant_scale"][intermediate_size // 2 :]
                if has_pre_quant_scale
                else torch.ones(intermediate_size // 2, dtype=dtype, device="cuda")
                for expert_id in (2, 3)
            ]
        ).float().unsqueeze(-1) / torch.tensor([8.0, 16.0], device="cuda").view(2, 1, 1)
        torch.testing.assert_close(
            fused_moe.backend.fc31_act_scale, expected_fc31.to(dtype), rtol=0, atol=0
        )
        torch.testing.assert_close(
            fused_moe.backend.fc2_act_scale, expected_fc2.to(dtype), rtol=0, atol=0
        )

        backend = fused_moe.backend
        kernel_dtype = torch.float16 if get_sm_version() == 89 else torch.bfloat16
        input_scale_value = (1 + 2.0**-12) * 2.0**-13
        fc2_weight_scale_value = (1 + 2.0**-11) * 2.0**-13
        fc31_weight_scale_value = (1 + 2.0**-12) * 3 * 2.0**-25
        for name, value in weights.items():
            if name.endswith(".weight_scale"):
                expert_id, projection, _ = name.split(".")
                channels = torch.arange(
                    value.shape[0], device=value.device, dtype=torch.float32
                ).unsqueeze(1)
                groups = torch.arange(
                    value.shape[1], device=value.device, dtype=torch.float32
                ).unsqueeze(0)
                weights[name] = (
                    2.0**-26
                    * (1 + int(expert_id) / 4 + int(projection[1:]) / 8)
                    * (1 + groups / 4 + channels / (2 * value.shape[0]))
                )
                weights[name][value.shape[0] // 2, -1] = (
                    3 * 2.0**-26 * (1 + 0.375 * torch.finfo(kernel_dtype).eps)
                )
            elif name.endswith(".input_scale"):
                weights[name] = torch.full_like(value, input_scale_value, dtype=torch.float32)
            elif name.endswith(".weight_scale_2"):
                weights[name] = torch.full_like(
                    value,
                    fc2_weight_scale_value if ".w2." in name else fc31_weight_scale_value,
                    dtype=torch.float32,
                )
        fused_moe.load_weights([weights])
        torch.testing.assert_close(
            backend.fc2_alpha,
            torch.full_like(backend.fc2_alpha, input_scale_value * fc2_weight_scale_value),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            backend.fc31_alpha,
            torch.full_like(backend.fc31_alpha, input_scale_value * fc31_weight_scale_value),
            rtol=0,
            atol=0,
        )
        for local_id, expert_id in enumerate((2, 3)):
            expected_fc31_weights = (
                torch.cat(
                    [
                        weights[f"{expert_id}.{projection}.weight_scale"][intermediate_size // 2 :]
                        for projection in ("w3", "w1")
                    ]
                ).double()
                / fc31_weight_scale_value
            )
            expected_fc2_weights = (
                weights[f"{expert_id}.w2.weight_scale"][:, 1:].double() / fc2_weight_scale_value
            )
            for buffer, expected, interleave in (
                (backend.fc31_weight_scale, expected_fc31_weights, backend.interleave[0]),
                (backend.fc2_weight_scale, expected_fc2_weights, backend.interleave[1]),
            ):
                for group_id in range(expected.shape[1]):
                    torch.testing.assert_close(
                        buffer.view(kernel_dtype)[
                            local_id, group_id // interleave, group_id % interleave :: interleave
                        ],
                        expected[:, group_id].to(kernel_dtype),
                        rtol=0,
                        atol=0,
                    )


def test_cutlass_w4a8_sm89_without_pre_quant_scale() -> None:
    if not torch.cuda.is_available() or get_sm_version() != 90:
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM90 for test setup")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")
    _test_moe_worker(
        impl_id="trtllm.cutlass.grouped_gemm.w4a8_awq",
        dtype=torch.bfloat16,
        quant_algo=QuantAlgo.W4A8_AWQ,
        without_pre_quant_scale=True,
        simulate_sm89_scale_loading=True,
    )


@pytest.mark.parametrize(
    "moe_tactic", ["cutlass", "cutlass.none", "trtllm.cutlass.grouped_gemm.none"]
)
def test_a_tactic_builds_the_implementation_it_names(moe_tactic: str):
    """Model code builds MoE layers through create_moe; under a tactic the layer runs the
    implementation the tactic names on the layer's format, here CUTLASS over BF16 weights."""
    model_cfg = _create_model_config(
        num_experts=8,
        hidden_size=256,
        intermediate_size=512,
        dtype=torch.bfloat16,
        mapping=Mapping(),
        quant_config=QuantConfig(),
        impl_id="trtllm.cutlass.grouped_gemm.none",
    ).copy_with(moe_backend="CUTLASS", moe_tactic=moe_tactic)

    with create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        reduce_results=True,
        model_config=model_cfg,
    ) as moe:
        assert type(moe.backend).descriptor.impl_id == "trtllm.cutlass.grouped_gemm.none"


# ============================================================================
# FP32 Routing Bias Tests
# ============================================================================
# MiniMax-M2/M3 and DeepSeek models can have fp32 routing_bias with bf16 model
# dtype. These tests verify that the trtllmGen MoE backend correctly handles
# fp32 bias across all quantization paths (fp4, fp8, mxfp4, fp8_per_tensor).


def _create_routing_method_with_bias(routing_method_cls, top_k, num_experts, bias_tensor):
    """Create routing method with a specific bias tensor."""
    if routing_method_cls == DeepSeekV3MoeRoutingMethod:
        n_group = max(1, num_experts // 32)
        topk_group = min(n_group, max(1, n_group // 2))
        return routing_method_cls(
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=1.0,
            callable_e_score_correction_bias=lambda: bias_tensor,
            is_fused=False,
        )
    elif routing_method_cls == MiniMaxM2MoeRoutingMethod:
        return routing_method_cls(
            top_k=top_k,
            num_experts=num_experts,
            callable_e_score_correction_bias=lambda: bias_tensor,
        )
    else:
        raise ValueError(f"Unsupported routing method for bias test: {routing_method_cls}")


@pytest.mark.parametrize(
    "routing_method_cls,moe_model_config",
    [
        (MiniMaxM2MoeRoutingMethod, MoeModelConfig(256, 6, 2048, 1408)),
        (MiniMaxM3MoeRoutingMethod, MoeModelConfig(128, 4, 512, 512)),
        (DeepSeekV3MoeRoutingMethod, MoeModelConfig(256, 8, 7168, 2048, n_group=8, topk_group=4)),
    ],
)
@pytest.mark.parametrize(
    "impl_id,quant_algo",
    [
        (
            "trtllm.cutlass.grouped_gemm.nvfp4"
            if get_sm_version() in (120, 121)
            else "trtllm.trtllm_gen.fused_moe.nvfp4",
            QuantAlgo.NVFP4,
        ),
        (
            {
                90: "deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales",
                120: "trtllm.triton.grouped_gemm.fp8_block_scales",
                121: "trtllm.triton.grouped_gemm.fp8_block_scales",
            }.get(get_sm_version(), "trtllm.trtllm_gen.fused_moe.fp8_block_scales"),
            QuantAlgo.FP8_BLOCK_SCALES,
        ),
        (
            "trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8"
            if get_sm_version() in (120, 121)
            else "trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8",
            QuantAlgo.W4A8_MXFP4_MXFP8,
        ),
        ("trtllm.cutlass.grouped_gemm.fp8", QuantAlgo.FP8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_moe_fp32_routing_bias(routing_method_cls, moe_model_config, impl_id, quant_algo, dtype):
    """
    Test that the selected MoE implementation correctly handles fp32 routing_bias.

    MiniMax-M2/M3 and DeepSeek models emit fp32 routing_bias from
    trust_remote_code model definitions. TRTLLM-Gen cases verify that the bias
    reaches the thop boundary, Runner::run() and routing kernels without
    being read as bf16. FP8 uses CUTLASS, as do NVFP4 and MXFP4/MXFP8 on SM120/121.
    MiniMax-M3 also verifies its routed scaling factor through the unified
    ConfigurableMoE output reference.

    Compare the selected implementation's output against the PyTorch reference.
    """
    # Keep the TRTLLM shape and CI filters for this focused matrix.
    backend_type = MoeTestFamily.TRTLLM

    ci_skip = should_skip_to_accelerate_ci(
        backend_type=backend_type,
        quant_algo=quant_algo,
        model_config=moe_model_config,
        routing_method_cls=routing_method_cls,
        dtype=dtype,
    )
    if ci_skip:
        pytest.skip(ci_skip)

    skip_reason = should_skip_trtllm(
        backend_type, quant_algo, moe_model_config, routing_method_cls=routing_method_cls
    )
    fixture_family = backend_type
    if not skip_reason and quant_algo == QuantAlgo.W4A8_MXFP4_MXFP8:
        fixture_family = impl_test_family(impl_id)
        skip_reason = get_quick_skip_reason(
            impl_id, quant_algo, dtype, moe_model_config, routing_method_cls
        )
    if skip_reason:
        pytest.skip(skip_reason)

    skip_if_insufficient_gpu_memory(
        moe_model_config.num_experts,
        moe_model_config.hidden_size,
        moe_model_config.intermediate_size,
        dtype,
    )

    dtype_routing_logits = None
    if routing_method_cls in (
        DeepSeekV3MoeRoutingMethod,
        MiniMaxM3MoeRoutingMethod,
    ):
        dtype_routing_logits = torch.float32

    _test_moe_worker(
        impl_id=impl_id,
        dtype=dtype,
        quant_algo=quant_algo,
        model_config=moe_model_config,
        seq_len=8,
        enable_autotune=True,
        routing_method_cls=routing_method_cls,
        dtype_routing_logits=dtype_routing_logits,
        bias_dtype=torch.float32,
        quant_test_family=fixture_family,
    )


@pytest.mark.parametrize(
    "impl_id", ["trtllm.trtllm_gen.fused_moe.nvfp4", "trtllm.cutedsl.mega_moe.nvfp4"]
)
@pytest.mark.parametrize("seq_len", [6, 192])
def test_dsv4_fused_route_quant_matches_separate_launches(impl_id, seq_len):
    """The one-launch DeepSeek-V4 routing + NVFP4 quantization leaves the MoE output bitwise."""
    test_family = impl_test_family(impl_id)
    model = MoeModelConfig(num_experts=256, top_k=6, hidden_size=2048, intermediate_size=512)
    dtype = torch.bfloat16
    skip_reason = (
        should_skip_trtllm(test_family, QuantAlgo.NVFP4, model)
        if test_family == MoeTestFamily.TRTLLM
        else should_skip_megamoe_cutedsl(test_family, QuantAlgo.NVFP4, dtype, model)
    )
    if skip_reason:
        pytest.skip(skip_reason)
    torch.manual_seed(0)
    bias = torch.randn(model.num_experts, dtype=torch.float32, device="cuda") * 0.1
    routing_method = DeepSeekV4MoeRoutingMethod(
        top_k=model.top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )
    x = torch.randn((seq_len, model.hidden_size), dtype=dtype, device="cuda")
    router_logits = torch.randn((seq_len, model.num_experts), dtype=torch.float32, device="cuda")
    quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
        QuantAlgo.NVFP4, x, test_family
    )
    quant_kwargs.pop("ref_cls", None)
    quantize_util = quantize_util_cls(
        num_experts=model.num_experts,
        dtype=dtype,
        intermediate_size=model.intermediate_size,
        hidden_size=model.hidden_size,
        quant_config=quant_config,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1)
    model_cfg = _create_model_config(
        num_experts=model.num_experts,
        hidden_size=model.hidden_size,
        intermediate_size=model.intermediate_size,
        dtype=dtype,
        mapping=mapping,
        quant_config=quant_config,
        impl_id=impl_id,
        max_num_tokens=256,
    )
    # Unfinalized (per-expert rows, weights, permutation), as the model's fused all-reduce takes it.
    unfinalized = test_family == MoeTestFamily.TRTLLM
    with create_moe(
        routing_method=routing_method, reduce_results=not unfinalized, model_config=model_cfg
    ) as fused_moe:
        assert type(fused_moe.backend).descriptor.impl_id == impl_id
        fused_moe.create_weights()
        fused_moe.load_weights([quantize_util.create_weights(**quant_kwargs)])
        fused_moe.post_load_weights()
        fused_moe.cuda()
        assert fused_moe.backend._fuses_route_quant

        def forward(do_finalize):
            return fused_moe.forward(
                x, router_logits, all_rank_num_tokens=[seq_len], do_finalize=do_finalize
            )

        with torch.inference_mode():
            fused = forward(True)
            fused_rows = forward(False) if unfinalized else None
            fused_moe.backend._fuses_route_quant = False
            separate = forward(True)
            separate_rows = forward(False) if unfinalized else None
    # Bitwise, also where the TRTLLM leaf hands the runner its routing tables (6 tokens, not 192).
    torch.testing.assert_close(fused, separate, atol=0, rtol=0)
    if unfinalized:
        # An expert's rows may sit elsewhere in its block: compare them by expanded index.
        rows = [out[0][out[2].flatten().long()] for out in (fused_rows, separate_rows)]
        torch.testing.assert_close(rows[0], rows[1], atol=0, rtol=0)
        torch.testing.assert_close(fused_rows[1], separate_rows[1], atol=0, rtol=0)


@pytest.mark.parametrize("seq_len", [5, 64])
def test_dspark_draft_fused_route_quant_matches_separate_launches(seq_len, monkeypatch):
    """The DSpark draft bank (top-3 of 128, bias-selected) on TRTLLM-Gen MXFP4 x MXFP8 routes and
    quantizes its input in one launch, and the MoE output is bitwise that of the separate
    routing, scale cast and quantization launches."""
    test_family = MoeTestFamily.TRTLLM
    impl_id = get_test_impl_id(test_family, QuantAlgo.W4A8_MXFP4_MXFP8)
    model = MoeModelConfig(num_experts=128, top_k=3, hidden_size=2048, intermediate_size=512)
    dtype = torch.bfloat16
    skip_reason = should_skip_trtllm(test_family, QuantAlgo.W4A8_MXFP4_MXFP8, model)
    if skip_reason:
        pytest.skip(skip_reason)
    torch.manual_seed(3)
    bias = torch.randn(model.num_experts, dtype=torch.float32, device="cuda") * 0.1
    routing_method = DeepSeekV4MoeRoutingMethod(
        top_k=model.top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.5,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )
    x = torch.randn((seq_len, model.hidden_size), dtype=dtype, device="cuda")
    router_logits = torch.randn((seq_len, model.num_experts), dtype=torch.float32, device="cuda")
    quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
        QuantAlgo.W4A8_MXFP4_MXFP8, x, test_family
    )
    quant_kwargs.pop("ref_cls", None)
    quantize_util = quantize_util_cls(
        num_experts=model.num_experts,
        dtype=dtype,
        intermediate_size=model.intermediate_size,
        hidden_size=model.hidden_size,
        quant_config=quant_config,
    )
    model_cfg = _create_model_config(
        num_experts=model.num_experts,
        hidden_size=model.hidden_size,
        intermediate_size=model.intermediate_size,
        dtype=dtype,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        quant_config=quant_config,
        impl_id=impl_id,
        max_num_tokens=256,
    )
    with create_moe(
        routing_method=routing_method, reduce_results=False, model_config=model_cfg
    ) as fused_moe:
        assert type(fused_moe.backend).descriptor.impl_id == impl_id
        fused_moe.create_weights()
        fused_moe.load_weights([quantize_util.create_weights(**quant_kwargs)])
        fused_moe.post_load_weights()
        fused_moe.cuda()
        backend = fused_moe.backend
        fused_launch = backend._try_dsv4_draft_route_quant
        taken = []

        def spy(*args):
            result = fused_launch(*args)
            taken.append(result is not None)
            return result

        def forward():
            return fused_moe.forward(
                x, router_logits, all_rank_num_tokens=[seq_len], output_dtype=dtype
            )

        with torch.inference_mode():
            monkeypatch.setattr(backend, "_try_dsv4_draft_route_quant", spy)
            fused = forward()
            monkeypatch.setattr(backend, "_try_dsv4_draft_route_quant", lambda *_: None)
            separate = forward()
    assert taken == [True]
    torch.testing.assert_close(fused, separate, atol=0, rtol=0)


# ============================================================================
# MoE Multi-GPU Tests
# ============================================================================
# Pre-generate multi-GPU test parameters at module load time
MULTI_GPU_TEST_PARAMS = generate_multi_gpu_test_params(
    parallel_modes=PARALLEL_MODES,
    comm_methods=COMM_METHODS,
    swiglu_combos=SWIGLU_COMBOS,
    model_configs=MOE_MODEL_CONFIGS,
    seq_lens=[8] if IS_CI_MODE else SEQ_LENS,
    dtypes=DTYPES,
    test_families=[
        # Marlin gets focused ALLGATHER coverage below instead of the
        # COMM_METHODS grid.
        b
        for b in TEST_FAMILIES
        if b != MoeTestFamily.MARLIN
    ],
    quant_algos=QUANT_ALGOS,
    routing_methods=MULTI_GPU_ROUTING_METHODS,
)
MULTI_GPU_TEST_PARAMS += _generate_focused_multi_gpu_test_params(
    backend_type=MoeTestFamily.MARLIN,
    quant_algo=QuantAlgo.NVFP4,
    parallel_modes=["DEP"] if IS_CI_MODE else ["DEP", "TEP"],
    comm_methods=["ALLGATHER"],
)
MULTI_GPU_TEST_PARAMS += generate_multi_gpu_test_params(
    parallel_modes=["DEP"],
    comm_methods=["ALLGATHER"],
    swiglu_combos=[(1, 0, float("inf"))],
    model_configs=[MoeModelConfig(8, 1, 512, 512)],
    seq_lens=[8],
    dtypes=[torch.bfloat16],
    test_families=[MoeTestFamily.TRTLLM],
    quant_algos=[QuantAlgo.W4A8_MXFP4_FP8],
    routing_methods=[RenormalizeMoeRoutingMethod],
)
MULTI_GPU_TEST_PARAMS += _generate_focused_multi_gpu_test_params(
    backend_type=MoeTestFamily.MEGAMOE_DEEPGEMM,
    quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
    parallel_modes=MEGAMOE_PARALLEL_MODES,
    comm_methods=[MEGAMOE_IGNORE_COMM_METHOD],
    should_skip_fn=should_skip_MegaMoEDeepGemm,
)
MULTI_GPU_TEST_PARAMS += _generate_focused_multi_gpu_test_params(
    backend_type=MoeTestFamily.MEGAMOE_CUTEDSL,
    quant_algo=QuantAlgo.NVFP4,
    parallel_modes=MEGAMOE_PARALLEL_MODES,
    comm_methods=[MEGAMOE_IGNORE_COMM_METHOD],
    should_skip_fn=should_skip_MegaMoECuteDsl,
)


# ============================================================================
# Pre-merge subset of the multi-GPU matrix
# ============================================================================
# The full matrix runs post-merge. The pre-merge rows cover selected DEP
# communication paths (comm), TTP weight sharding (shard), and MegaMoE kernels
# with fused communication (fused).
# See MOE_DEVELOPER_GUIDE.md ("Tests") for when to add a _PremergeCase row.
_MULTI_GPU_ARGNAMES = (
    "parallel_mode",
    "comm_method_type",
    "dtype",
    "impl_id",
    "quant_algo",
    "seq_len",
    "model_config",
    "routing_method_cls",
    "swiglu_alpha",
    "swiglu_beta",
    "swiglu_limit",
)


class _PremergeCase(NamedTuple):
    """One matrix case that pre-merge runs; the case is bfloat16 at seq_len 8."""

    tier: str
    parallel_mode: str
    comm: str | None  # None for TTP, where the comm method is not used.
    impl_id: str
    model: str
    routing: str = "Renormalize"
    swiglu_alpha: float = 1


class _PremergeProblem(NamedTuple):
    """A listed case that the matrix does not generate exactly once on this node."""

    case: _PremergeCase
    sm_version: int
    num_matches: int

    def message(self) -> str:
        """The failure message of the case's parameter."""
        if self.num_matches:
            return (
                f"_MULTI_GPU_PREMERGE_CASES[{self.sm_version}] lists {self.case}, which matches "
                f"{self.num_matches} test_configurable_moe_multi_gpu cases on SM{self.sm_version}; "
                "make the row specific enough to pick one."
            )
        return (
            f"_MULTI_GPU_PREMERGE_CASES[{self.sm_version}] lists {self.case}, but "
            f"test_configurable_moe_multi_gpu generates no such case on SM{self.sm_version}. "
            "A renamed case, a new skip rule or a matrix change can cause this; update "
            "_MULTI_GPU_PREMERGE_CASES."
        )


_E60 = "e60_k4_h2048_i1408"
_E8 = "e8_k1_h512_i512"
_ONE_SIDED, _TWO_SIDED = "NVLINK_ONE_SIDED", "NVLINK_TWO_SIDED"
_DEEPEP, _DEEPEP_LL = "DEEPEP", "DEEPEPLOWLATENCY"
_NVLINK_COMM_METHODS = (_ONE_SIDED, _TWO_SIDED, _DEEPEP)
_ROUTING_METHODS = {
    "Renormalize": RenormalizeMoeRoutingMethod,
    "DeepSeekV3": DeepSeekV3MoeRoutingMethod,
}

_MULTI_GPU_PREMERGE_CASES = {
    90: [
        _PremergeCase("comm", "DEP", "ALLGATHER", "marlin.cuda.fused_moe.nvfp4", _E60),
    ],
    100: [
        # The TRTLLM kernel consumes the top-k routing results computed before dispatch.
        _PremergeCase("comm", "DEP", _ONE_SIDED, "trtllm.trtllm_gen.fused_moe.nvfp4", _E8),
        _PremergeCase(
            "comm", "DEP", _ONE_SIDED, "trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8", _E8
        ),
        _PremergeCase(
            "comm", "DEP", _TWO_SIDED, "trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8", _E8
        ),
        # DeepEP sends activations quantized to NVFP4 before dispatch.
        _PremergeCase("comm", "DEP", _DEEPEP, "trtllm.trtllm_gen.fused_moe.nvfp4", _E8),
        # DeepEP low-latency sends BF16 here: hidden size 2048 lacks NVFP4 dispatch support.
        _PremergeCase("comm", "DEP", _DEEPEP_LL, "trtllm.cutedsl.grouped_gemm.nvfp4", _E60),
        _PremergeCase("shard", "TTP", None, "trtllm.cutlass.grouped_gemm.nvfp4", _E8),
        _PremergeCase("shard", "TTP", None, "trtllm.cutedsl.grouped_gemm.nvfp4", _E8),
        _PremergeCase("shard", "TTP", None, "trtllm.trtllm_gen.fused_moe.nvfp4", _E8),
        _PremergeCase("shard", "TTP", None, "trtllm.trtllm_gen.fused_moe.w4a8_nvfp4_fp8", _E8),
        _PremergeCase(
            "fused",
            "DEP",
            MEGAMOE_IGNORE_COMM_METHOD,
            "deepgemm.cuda.mega_moe.w4a8_mxfp4_mxfp8",
            _E8,
            "DeepSeekV3",
        ),
        _PremergeCase(
            "fused",
            "DEP",
            MEGAMOE_IGNORE_COMM_METHOD,
            "trtllm.cutedsl.mega_moe.nvfp4",
            _E8,
            "DeepSeekV3",
        ),
        _PremergeCase(
            "fused",
            "DEP",
            MEGAMOE_IGNORE_COMM_METHOD,
            "trtllm.cutedsl.mega_moe.nvfp4",
            _E60,
            "DeepSeekV3",
        ),
    ],
    # DGX B300 covers the SM103-specific kernels for these backend/format combinations.
    103: [
        _PremergeCase("comm", "DEP", _DEEPEP, "trtllm.cutedsl.grouped_gemm.nvfp4", _E60),
        _PremergeCase("comm", "DEP", _DEEPEP, "trtllm.trtllm_gen.fused_moe.w4a8_nvfp4_fp8", _E60),
        _PremergeCase(
            "fused",
            "DEP",
            MEGAMOE_IGNORE_COMM_METHOD,
            "trtllm.cutedsl.mega_moe.nvfp4",
            _E8,
            "DeepSeekV3",
        ),
    ],
}


def _matches_premerge_case(case: _PremergeCase, values: Sequence[object]) -> bool:
    """Whether the MULTI_GPU_TEST_PARAMS entry with ``values`` is the case ``case`` names."""
    params = dict(zip(_MULTI_GPU_ARGNAMES, values, strict=True))
    return (
        params["parallel_mode"] == case.parallel_mode
        and (case.comm is None or params["comm_method_type"] == case.comm)
        and params["dtype"] == torch.bfloat16
        and params["impl_id"] == case.impl_id
        and params["seq_len"] == 8
        and str(params["model_config"]) == case.model
        and params["routing_method_cls"] is _ROUTING_METHODS[case.routing]
        and params["swiglu_alpha"] == case.swiglu_alpha
    )


def _premerge_case_skip_reason(case: _PremergeCase) -> str | None:
    """Why this node cannot generate ``case``, or None if the matrix should have it here.

    The matrix drops the NVLink and DeepEP comm methods on a node that does not report all
    NVLink links up (``_get_comm_method_skip_reason``). TTP rows match any comm variant, so
    on such a node they can lose every variant too.
    """
    if _is_mnnvl_supported():
        return None
    if case.comm is not None and case.comm not in _NVLINK_COMM_METHODS:
        return None
    return f"{case.comm or 'the comm methods'} need all NVLink links up, which this node does not report"


def _premerge_multi_gpu_params(sm_version: int) -> list:
    """The cases of _MULTI_GPU_PREMERGE_CASES for this SM, taken from MULTI_GPU_TEST_PARAMS.

    A listed case that the matrix no longer generates becomes a failing parameter, unless
    this node lacks the case's comm capability, which makes it a skipped one; a DEP row that
    matches more than one case fails too. Skips raised while a case runs are still reported
    as skips.
    """
    params = []
    for case in _MULTI_GPU_PREMERGE_CASES.get(sm_version, []):
        matches = [p for p in MULTI_GPU_TEST_PARAMS if _matches_premerge_case(case, p.values)]
        name = f"{case.parallel_mode}-{case.comm}-{case.impl_id}-{case.model}"
        if matches and (case.comm is None or len(matches) == 1):
            match = matches[0]
            params.append(
                pytest.param(match.values, id=f"tier={case.tier}-{match.id}", marks=match.marks)
            )
            continue
        problem = _PremergeProblem(case, sm_version, len(matches))
        skip_reason = None if matches else _premerge_case_skip_reason(case)
        kind = "ambiguous" if matches else ("skipped" if skip_reason else "missing")
        marks = [pytest.mark.skip(reason=skip_reason)] if skip_reason else []
        params.append(pytest.param(problem, id=f"tier={case.tier}-{kind}-{name}", marks=marks))
    return params


def _run_configurable_moe_multi_gpu(
    executor: MPIPoolExecutor,
    parallel_mode: str,
    comm_method_type: str,
    dtype: torch.dtype,
    impl_id: str,
    quant_algo: QuantAlgo | None,
    seq_len: int,
    model_config: MoeModelConfig,
    routing_method_cls: type,
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
) -> None:
    """Run one ``test_configurable_moe_multi_gpu`` case on the four-rank ``executor``."""
    swiglu_gptoss_style = swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf")
    backend_type = impl_test_family(impl_id)
    ci_skip = should_skip_to_accelerate_ci(
        backend_type=backend_type,
        quant_algo=quant_algo,
        model_config=model_config,
        routing_method_cls=routing_method_cls,
        dtype=dtype,
        seq_len=seq_len,
        swiglu_gptoss_style=swiglu_gptoss_style,
        parallel_mode=parallel_mode,
    )
    if ci_skip:
        pytest.skip(ci_skip)

    skip_if_insufficient_gpu_memory(
        model_config.num_experts,
        model_config.hidden_size,
        model_config.intermediate_size,
        dtype,
    )

    # DeepSeekV3 routing requires float32 routing_logits for TRTLLM backend
    # See: cpp/tensorrt_llm/thop/moe/trtllmGen/fp4BlockScaleMoe.cpp:70-72
    dtype_routing_logits = None
    if (
        impl_test_family(impl_id) == MoeTestFamily.TRTLLM
        and routing_method_cls == DeepSeekV3MoeRoutingMethod
    ):
        dtype_routing_logits = torch.float32

    world_size = 4
    _test_moe_multi_gpu(
        executor,
        comm_method_type,
        impl_id,
        quant_algo,
        dtype=dtype,
        world_size=world_size,
        parallel_mode=parallel_mode,
        model_config=model_config,
        seq_len=seq_len,
        routing_method_cls=routing_method_cls,
        dtype_routing_logits=dtype_routing_logits,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs to run this test")
@pytest.mark.parametrize(",".join(_MULTI_GPU_ARGNAMES), MULTI_GPU_TEST_PARAMS)
@pytest.mark.threadleak(enabled=False)  # module-scoped MPIPoolExecutor persists by design
def test_configurable_moe_multi_gpu(
    parallel_mode,
    comm_method_type,
    dtype,
    impl_id,
    quant_algo,
    seq_len,
    model_config,
    routing_method_cls,
    swiglu_alpha,
    swiglu_beta,
    swiglu_limit,
    moe_multi_gpu_executor,
) -> None:
    _run_configurable_moe_multi_gpu(
        moe_multi_gpu_executor,
        parallel_mode,
        comm_method_type,
        dtype,
        impl_id,
        quant_algo,
        seq_len,
        model_config,
        routing_method_cls,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs to run this test")
@pytest.mark.parametrize("case", _premerge_multi_gpu_params(get_sm_version()))
@pytest.mark.threadleak(enabled=False)  # module-scoped MPIPoolExecutor persists by design
def test_moe_multi_gpu_premerge(
    case: tuple | _PremergeProblem, moe_multi_gpu_executor: MPIPoolExecutor
) -> None:
    """The pre-merge cases of test_configurable_moe_multi_gpu, see _MULTI_GPU_PREMERGE_CASES."""
    if isinstance(case, _PremergeProblem):
        pytest.fail(case.message())
    _run_configurable_moe_multi_gpu(moe_multi_gpu_executor, *case)


# ============================================================================
# unfinalized_combine_fn: numerical hook-vs-finalize check under a real comm
# ============================================================================


def _hook_vs_finalize_worker(mapping, model_config, seq_len):
    try:
        _hook_vs_finalize_worker_impl(mapping, model_config, seq_len)
    except Exception:
        traceback.print_exc()
        raise


def _hook_vs_finalize_worker_impl(mapping, model_config, seq_len):
    """``do_finalize=False`` + registered hook must equal ``do_finalize=True``.

    The hook re-implements the kernel's own finalize (gather the permuted rows
    through ``expanded_idx_to_permuted_idx``, weight, sum; non-local slots are
    ``-1`` and contribute zeros), so running it on the dispatched rows and
    letting the combine reduce the finalized partials has to reproduce the
    in-kernel finalize up to accumulation order.
    """
    num_experts = model_config.num_experts
    top_k = model_config.top_k
    hidden_size = model_config.hidden_size
    intermediate_size = model_config.intermediate_size
    dtype = torch.bfloat16

    mapping.rank = mpi_rank()
    all_rank_num_tokens = [seq_len] * mapping.world_size
    torch.cuda.set_device(mapping.rank)

    with torch.device(f"cuda:{mapping.rank}"):
        # Per-rank inputs: attention DP ranks hold different tokens.
        torch.manual_seed(mapping.rank)
        torch.cuda.manual_seed(mapping.rank)

        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        x = torch.randn((seq_len, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((seq_len, num_experts), dtype=dtype, device="cuda")

        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.NVFP4, x, MoeTestFamily.TRTLLM
        )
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
        quant_kwargs.pop("ref_cls", None)

        model_cfg = _create_model_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            mapping=mapping,
            quant_config=quant_config,
            impl_id=get_test_impl_id(MoeTestFamily.TRTLLM, quant_config.quant_algo),
            enable_eplb=False,
            num_slots=-1,
            layer_updates_per_iter=-1,
            max_num_tokens=max(256, seq_len),
        )

        def model_finalize(
            *,
            gemm2_output,
            expanded_idx_to_permuted_idx,
            token_selected_slots,
            routing_weights,
            num_tokens,
        ):
            del token_selected_slots  # an identity transform needs no expert id
            rows = gemm2_output[..., :hidden_size].to(torch.float32)
            idx = expanded_idx_to_permuted_idx.view(num_tokens, -1).to(torch.long)
            weights = routing_weights.view(num_tokens, -1).to(torch.float32)
            valid = idx >= 0
            gathered = rows[idx.clamp(min=0)]
            return (gathered * (weights * valid).unsqueeze(-1)).sum(dim=1)

        with create_moe(
            routing_method=routing_method,
            reduce_results=False,  # the backend's unfinalized path asserts this
            model_config=model_cfg,
            weight_loading_mode=getattr(
                quantize_util, "weight_loading_mode", MoEWeightLoadingMode.VANILLA
            ),
            unfinalized_combine_fn=model_finalize,
        ) as fused_moe:
            fused_moe.create_weights()
            weights = quantize_util.create_weights(**quant_kwargs)
            fused_moe.load_weights([weights])
            fused_moe.post_load_weights()
            fused_moe.cuda(f"cuda:{mapping.rank}")

            assert fused_moe.comm is not None, (
                "the point of this test is the finalize-before-combine path; "
                "without a comm strategy it validates nothing"
            )

            with torch.inference_mode():
                finalized = fused_moe.forward(
                    x,
                    router_logits,
                    do_finalize=True,
                    output_dtype=dtype,
                    all_rank_num_tokens=all_rank_num_tokens,
                )
                hooked = fused_moe.forward(
                    x,
                    router_logits,
                    do_finalize=False,
                    output_dtype=dtype,
                    all_rank_num_tokens=all_rank_num_tokens,
                )
            torch.cuda.synchronize()

            assert hooked.shape == finalized.shape
            # Same expert outputs on both passes; the two finalizes differ only
            # in accumulation order and the hook's FP32 math vs the kernel's.
            torch.testing.assert_close(hooked.float(), finalized.float(), rtol=5e-2, atol=5e-2)


def _hook_vs_finalize_entry(comm_method_type, *worker_args):
    os.environ["TRTLLM_FORCE_COMM_METHOD"] = comm_method_type
    try:
        return _hook_vs_finalize_worker(*worker_args)
    finally:
        _reset_moe_comm_state()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs to run this test")
@pytest.mark.threadleak(enabled=False)  # module-scoped MPIPoolExecutor persists by design
def test_unfinalized_combine_fn_matches_in_kernel_finalize_multi_gpu(moe_multi_gpu_executor):
    if get_sm_version() < 100:
        pytest.skip("TRTLLM-Gen NVFP4 (the backend that returns the triple) needs Blackwell")

    world_size = 4
    mapping = _create_mapping_for_parallel_mode(world_size, "DEP")
    model_config = MoeModelConfig(8, 2, 512, 512)
    results = moe_multi_gpu_executor.map(
        _hook_vs_finalize_entry,
        *zip(*[("ALLGATHER", mapping, model_config, 4)] * world_size),
    )
    for r in results:
        assert r is None


# ============================================================================
# MoE Multi-GPU EPLB Tests
# ============================================================================
# EPLB-specific configuration
EPLB_PARALLEL_MODES = ["DEP"]  # EPLB only works with DEP mode (use_dp=True)
EPLB_COMM_METHODS = [
    "NVLINK_ONE_SIDED",
    "NVLINK_TWO_SIDED",
]  # Communication methods for EPLB
EPLB_ROUTING_METHODS = [RenormalizeMoeRoutingMethod]  # Common routing methods
EPLB_MODEL_CONFIGS = [MoeModelConfig(8, 2, 512, 512)]  # Model configs for EPLB
EPLB_NUM_SLOTS_LIST = [16]  # Must be > num_experts (8) to be effective


def _get_fused_moe_method_class(quant_algo, backend_type):
    """
    Get the FusedMoEMethod class based on quant_algo and backend_type.

    This mirrors the logic in each backend's _get_quant_method() method.

    Returns:
        FusedMoEMethod class or None if not found
    """
    backend_str = backend_type.value if hasattr(backend_type, "value") else str(backend_type)

    if quant_algo is None:
        # Unquantized: the CUTLASS method, or the TRTLLM-Gen BF16 method that
        # keeps the experts in its shuffled BlockMajorK layout.
        method_map = {
            "CUTLASS": UnquantizedFusedMoEMethod,
            "TRTLLM": BF16TRTLLMGenFusedMoEMethod,
        }
        return method_map.get(backend_str)

    # CUTLASS backend
    # What each CUTLASS leaf's _get_quant_method() returns, for the formats
    # this test sweeps.
    if backend_str == "CUTLASS":
        method_map = {
            QuantAlgo.FP8: FP8QDQFusedMoEMethod,
            QuantAlgo.FP8_BLOCK_SCALES: DeepSeekFP8BlockScalesFusedMoEMethod,
            QuantAlgo.NVFP4: NVFP4CutlassFusedMoEMethod,
            # W4A8_AWQ uses is_int4_weight_only_per_group() -> WInt4AFP8FusedMoEMethod
            QuantAlgo.W4A8_AWQ: WInt4AFP8FusedMoEMethod,
            QuantAlgo.W8A16: INT8WoqPerChannelFusedMoEMethod,
            QuantAlgo.W4A16_MXFP4: WFP4A16FusedMoEMethod,
            QuantAlgo.W4A8_MXFP4_FP8: W4A8MXFP4FP8CutlassFusedMoEMethod,
            QuantAlgo.W4A8_MXFP4_MXFP8: W4A8MXFP4MXFP8CutlassFusedMoEMethod,
            # Note: W4A8_NVFP4_FP8 is NOT supported by CUTLASS backend
        }
        return method_map.get(quant_algo)

    # TRTLLM backend
    if backend_str == "TRTLLM":
        method_map = {
            QuantAlgo.FP8_BLOCK_SCALES: DeepSeekFP8BlockScalesFusedMoEMethod,
            QuantAlgo.NVFP4: NVFP4TRTLLMGenFusedMoEMethod,
            QuantAlgo.W4A16_MXFP4: W4A16MXFP4TRTLLMGenFusedMoEMethod,
            QuantAlgo.W4A8_NVFP4_FP8: W4A8NVFP4FP8TRTLLMGenFusedMoEMethod,
            QuantAlgo.W4A8_MXFP4_FP8: W4A8MXFP4FP8TRTLLMGenFusedMoEMethod,
            QuantAlgo.W4A8_MXFP4_MXFP8: W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod,
        }
        return method_map.get(quant_algo)

    # CUTEDSL backend shares the CUTLASS NVFP4 pipeline but applies an extra
    # gate/up interleave on top, so it has its own quant method class. Using the
    # Cutlass class here would hide CuteDsl-specific behavior (e.g. its online
    # EPLB shared-weight layout handling).
    if backend_str == "CUTEDSL":
        method_map = {
            QuantAlgo.NVFP4: NVFP4CuteDslFusedMoEMethod,
        }
        return method_map.get(quant_algo)

    # DEEPGEMM backend
    if backend_str == "DEEPGEMM":
        method_map = {
            QuantAlgo.FP8_BLOCK_SCALES: DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm,
        }
        return method_map.get(quant_algo)

    # MEGAMOE_CUTEDSL backend: NVFP4 only, dynamic-EPLB supported via
    # NVFP4MegaMoECuteDslMethod which registers mega-format CPU staging
    # tensors and per-expert fc1_norm_const alongside the parent NVFP4 family.
    if backend_str == "MEGAMOE_CUTEDSL":
        method_map = {
            QuantAlgo.NVFP4: NVFP4MegaMoECuteDslMethod,
        }
        return method_map.get(quant_algo)

    return None


def _should_skip_EPLB(quant_algo, backend_type, num_slots, num_experts):
    """
    Check if EPLB test should be skipped based on quant_algo, backend_type, and slot configuration.

    Returns:
        str or None: Skip reason if should skip, None otherwise
    """
    # Check num_slots > num_experts requirement
    if num_slots <= num_experts:
        return f"EPLB requires num_slots ({num_slots}) > num_experts ({num_experts})"

    # Get the FusedMoEMethod class for this quant_algo + backend combination
    method_class = _get_fused_moe_method_class(quant_algo, backend_type)

    if method_class is None:
        # Cannot determine the method class, skip the test
        return (
            f"Cannot determine FusedMoEMethod for quant_algo={quant_algo}, backend={backend_type}"
        )

    # Query the method class directly for EPLB support
    if not method_class.supports_online_eplb():
        return f"EPLB not supported for {method_class.__name__} (supports_online_eplb=False)"

    return None


def generate_eplb_test_params(
    parallel_modes,
    comm_methods,
    model_configs,
    num_slots_list,
    dtypes,
    test_families,
    quant_algos,
    routing_methods,
) -> List:
    """
    Generate test parameter combinations for EPLB tests.

    EPLB requires num_slots > num_experts to be effective.

    Args:
        parallel_modes: List of parallel modes (only EP modes: DEP, TEP)
        comm_methods: List of communication methods
        model_configs: List of MoeModelConfig
        num_slots_list: List of EPLB slots (must be > num_experts)
        dtypes: List of data types
        test_families: Test families to include in the implementation matrix.
        quant_algos: List of quantization algorithms
        routing_methods: List of routing method classes

    Returns:
        List of pytest.param objects for runnable test configurations only
    """
    params: List = []

    for (
        parallel_mode,
        comm_method,
        model_config,
        num_slots,
        dtype,
        impl_id,
        quant_algo,
        routing_method_cls,
    ) in product(
        parallel_modes,
        comm_methods,
        model_configs,
        num_slots_list,
        dtypes,
        get_test_impl_ids(test_families),
        quant_algos,
        routing_methods,
    ):
        if not impl_serves_quant(impl_id, quant_algo):
            continue
        backend_type = impl_test_family(impl_id)
        # Get skip reason using existing logic
        skip_reason = get_quick_skip_reason(
            impl_id, quant_algo, dtype, model_config, routing_method_cls
        )

        # Check comm method platform compatibility (e.g. NVLink support)
        if not skip_reason:
            skip_reason = _get_comm_method_skip_reason(comm_method, model_config)

        # Check EPLB-specific skip conditions
        if not skip_reason:
            skip_reason = _should_skip_EPLB(
                quant_algo, backend_type, num_slots, model_config.num_experts
            )

        if skip_reason:
            continue

        routing_name = routing_method_cls.__name__.replace("MoeRoutingMethod", "")
        test_id = (
            f"parallel={parallel_mode}-comm={comm_method}-{model_config}-slots={num_slots}-"
            f"dtype={dtype}-impl={impl_id}-quant={quant_algo}-routing={routing_name}"
        )

        param_values = (
            parallel_mode,
            comm_method,
            dtype,
            impl_id,
            quant_algo,
            model_config,
            num_slots,
            routing_method_cls,
        )
        params.append(create_test_param(param_values, test_id))

    return params


def _generate_megamoe_eplb_test_params(
    *,
    backend_type,
    quant_algo,
    should_skip_fn,
) -> List:
    """Generate focused dynamic-EPLB params for a MegaMoE fused-comm backend.

    Both MegaMoE backends share the same EPLB param shape: they own
    cross-rank exchange in-kernel and support dynamic EPLB through CPU
    shared-staging tensors registered by their quantization method, so slot
    migration replaces all derived state atomically alongside the raw
    weights + scales. Only the backend/quant enum and capability skip hook
    differ between DeepGemm (W4A8_MXFP4_MXFP8) and CuteDsl (NVFP4).

    The comm method is hardcoded to the ``IGNORE`` sentinel: the fused
    kernel owns dispatch/combine, so the harness must pop
    ``TRTLLM_FORCE_COMM_METHOD`` instead of forcing a host
    ``Communication.dispatch`` strategy.
    """
    params: List = []
    ep_size = 4

    for parallel_mode, comm_method, num_slots in product(
        EPLB_PARALLEL_MODES, [MEGAMOE_IGNORE_COMM_METHOD], EPLB_NUM_SLOTS_LIST
    ):
        for (
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            model_config,
            _seq_len,
            dtype,
            impl_id,
            quant_algo,
            routing_method_cls,
            skip_reason,
            base_test_id,
        ) in iter_base_test_configs(
            [(1, 0, float("inf"))],
            EPLB_MODEL_CONFIGS,
            [8],
            [torch.bfloat16],
            get_test_impl_ids([backend_type]),
            [quant_algo],
            EPLB_ROUTING_METHODS,
        ):
            backend_type = impl_test_family(impl_id)
            if not skip_reason:
                skip_reason = should_skip_fn(
                    parallel_mode,
                    comm_method,
                    backend_type,
                    quant_algo,
                    dtype,
                    model_config,
                    routing_method_cls,
                    swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf"),
                )

            if not skip_reason and num_slots <= model_config.num_experts:
                skip_reason = (
                    f"EPLB requires num_slots ({num_slots}) > "
                    f"num_experts ({model_config.num_experts})"
                )

            if not skip_reason and num_slots % ep_size != 0:
                skip_reason = (
                    f"{backend_type.value} requires num_slots ({num_slots}) "
                    f"divisible by ep_size ({ep_size})."
                )

            if skip_reason:
                continue

            test_id = (
                f"parallel={parallel_mode}-comm={comm_method}-{base_test_id}-"
                f"slots={num_slots}-eplb=dynamic"
            )
            param_values = (
                parallel_mode,
                comm_method,
                dtype,
                impl_id,
                quant_algo,
                model_config,
                num_slots,
                routing_method_cls,
            )
            params.append(create_test_param(param_values, test_id))

    return params


# Pre-generate EPLB test parameters at module load time
EPLB_TEST_PARAMS = (
    generate_eplb_test_params(
        parallel_modes=EPLB_PARALLEL_MODES,
        comm_methods=EPLB_COMM_METHODS,
        model_configs=EPLB_MODEL_CONFIGS,
        num_slots_list=EPLB_NUM_SLOTS_LIST,
        dtypes=DTYPES,
        test_families=[
            b
            for b in TEST_FAMILIES
            if b not in (MoeTestFamily.MEGAMOE_DEEPGEMM, MoeTestFamily.MEGAMOE_CUTEDSL)
        ],
        quant_algos=QUANT_ALGOS,
        routing_methods=EPLB_ROUTING_METHODS,
    )
    + _generate_megamoe_eplb_test_params(
        backend_type=MoeTestFamily.MEGAMOE_DEEPGEMM,
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
        should_skip_fn=should_skip_MegaMoEDeepGemm,
    )
    + _generate_megamoe_eplb_test_params(
        backend_type=MoeTestFamily.MEGAMOE_CUTEDSL,
        quant_algo=QuantAlgo.NVFP4,
        should_skip_fn=should_skip_MegaMoECuteDsl,
    )
)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs to run this test")
@pytest.mark.skipif(
    not _tbr.is_host_accessible_device_memory_supported(),
    reason="needs support of host accessible device memory",
)
@pytest.mark.parametrize(
    "parallel_mode,comm_method_type,dtype,impl_id,quant_algo,model_config,num_slots,routing_method_cls",
    EPLB_TEST_PARAMS,
)
@pytest.mark.threadleak(enabled=False)  # module-scoped MPIPoolExecutor persists by design
def test_configurable_moe_multi_gpu_eplb(
    parallel_mode,
    comm_method_type,
    dtype,
    impl_id,
    quant_algo,
    model_config,
    num_slots,
    routing_method_cls,
    moe_multi_gpu_executor,
):
    skip_if_insufficient_gpu_memory(
        model_config.num_experts,
        model_config.hidden_size,
        model_config.intermediate_size,
        dtype,
    )

    world_size = 4
    _test_moe_multi_gpu(
        moe_multi_gpu_executor,
        comm_method_type,
        impl_id,
        quant_algo,
        dtype=dtype,
        world_size=world_size,
        parallel_mode=parallel_mode,
        enable_eplb=True,
        layer_updates_per_iter=1,
        num_slots=num_slots,
        model_config=model_config,
        routing_method_cls=routing_method_cls,
    )


def _check_graph_padding_replay(moe, impl_id, x, router_logits, all_rank_num_tokens):
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )
    from tensorrt_llm._torch.utils import model_extra_attrs

    assert type(moe.backend) is get_impl_class(impl_id)
    assert isinstance(moe.comm, NVLinkOneSided)
    assert moe.backend.capabilities.supports_graph_padding_trim
    mask = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
    attrs = {"moe_graph_padding": mask}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = BreakableCUDAGraph()
    with torch.inference_mode(), torch.cuda.stream(stream):
        reference = moe(x, router_logits, all_rank_num_tokens=all_rank_num_tokens).clone()
        with model_extra_attrs(attrs):
            moe(x, router_logits, all_rank_num_tokens=all_rank_num_tokens)
            with enable_breakable_cuda_graph(), BreakableCUDAGraphCapture(graph, stream=stream):
                output = moe(x, router_logits, all_rank_num_tokens=all_rank_num_tokens)
            assert graph.num_segments > 0
            try:
                # Rank-skewed counts and globally empty dispatch must still run
                # the real expert kernels and participate in all collectives.
                for count in (x.shape[0], MPI.COMM_WORLD.rank * 3, 0, x.shape[0]):
                    mask[:count].fill_(False)
                    mask[count:].fill_(True)
                    graph.replay()
                    live_ok = torch.allclose(
                        output[:count], reference[:count], rtol=0.05, atol=0.01
                    )
                    padding_ok = torch.count_nonzero(output[count:]).item() == 0
                    results = MPI.COMM_WORLD.allgather((live_ok, padding_ok))
                    assert all(a and b for a, b in results), (impl_id, count, results)
            finally:
                stream.synchronize()
                graph.reset()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    "impl_id,quant_algo",
    [
        ("trtllm.trtllm_gen.fused_moe.nvfp4", QuantAlgo.NVFP4),
        ("trtllm.cutlass.grouped_gemm.nvfp4", QuantAlgo.NVFP4),
        ("trtllm.cutedsl.grouped_gemm.nvfp4", QuantAlgo.NVFP4),
        ("deepgemm.cuda.grouped_gemm.fp8_block_scales", QuantAlgo.FP8_BLOCK_SCALES),
    ],
)
def test_configurable_moe_graph_padding_replay(moe_multi_gpu_executor, impl_id, quant_algo):
    if torch.cuda.device_count() < 4:
        pytest.skip("requires four NVLink GPUs")
    if get_sm_version() not in (100, 103, 107) or not _is_mnnvl_supported():
        pytest.skip("requires Blackwell/Rubin NVLink communication")
    mapping = _create_mapping_for_parallel_mode(4, "DEP")
    args = (
        impl_id,
        torch.bfloat16,
        quant_algo,
        mapping,
        False,
        -1,
        -1,
        MoeModelConfig(8, 2, 512, 512),
        32,
        False,
        RenormalizeMoeRoutingMethod,
        None,
        1,
        0,
        float("inf"),
        None,
        True,
    )
    futures = [
        moe_multi_gpu_executor.submit(_moe_worker_entry, "NVLINK_ONE_SIDED", *args)
        for _ in range(4)
    ]
    for future in futures:
        future.result()
