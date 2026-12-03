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
Communication Method Factory for MoE

Factory for creating and selecting the best communication method based on
hardware support and configuration.
"""

import os
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.logger import logger

from ..moe_comm_timeout_guard import get_moe_comm_timeout_budgets
from ..nccl_ep_utils import (
    is_nccl_ep_installed,
    nccl_ep_supports_group_timeout,
    nccl_ep_supports_version,
)
from .allgather_reducescatter import AllGatherReduceScatter
from .base import Communication
from .deep_ep import DeepEP
from .deep_ep_low_latency import DeepEPLowLatency
from .nccl_ep import NcclEP
from .nvlink_one_sided import NVLinkOneSided, NVLinkOneSidedConfigError, sentinel_payload_format
from .nvlink_two_sided import NVLinkTwoSided

if TYPE_CHECKING:
    from tensorrt_llm.models.modeling_utils import QuantConfig

# Settings of the removed all-to-all watchdog, which no MoE communication reads.
_REMOVED_WATCHDOG_ENVS = (
    "TRTLLM_ALLTOALL_WATCHDOG_TIMEOUT_S",
    "TRTLLM_ALLTOALL_WATCHDOG_POLL_INTERVAL_S",
)
_FAULT_TOLERANCE_MODE_ENV = "TLLM_FAULT_TOLERANCE_MODE"


def _warn_on_removed_fault_tolerance_envs() -> None:
    """Warn once about each set variable of the earlier Wide-EP fault tolerance mode."""
    for name in _REMOVED_WATCHDOG_ENVS:
        if name in os.environ:
            logger.warning_once(
                f"{name} is no longer read: the all-to-all watchdog was removed. "
                "Use enable_wide_ep_fault_tolerance for Wide-EP fault tolerance.",
                key=f"removed_env_{name}",
            )
    if os.environ.get(_FAULT_TOLERANCE_MODE_ENV) == "1":
        logger.warning_once(
            f"{_FAULT_TOLERANCE_MODE_ENV}=1 no longer turns on Wide-EP fault tolerance for the "
            "MoE layers; set enable_wide_ep_fault_tolerance=True. It only selects the MPI "
            "signal-handler mode, which is deprecated and will be removed in a future release.",
            key=f"removed_env_{_FAULT_TOLERANCE_MODE_ENV}",
        )


# Temporary NCCL-EP v0.1.0 limitation. The LL combine kernel derives its
# warp-group count and dynamic-SMEM requirement here:
# https://github.com/NVIDIA/nccl/blob/nccl-ep-v0.1.0/contrib/nccl_ep/device/low_latency.cu#L1990-L2025
# Its v0.1.0 group initialization limits LL execution to 14 warp groups:
# https://github.com/NVIDIA/nccl/blob/nccl-ep-v0.1.0/contrib/nccl_ep/nccl_ep.cc#L1302-L1314
# TODO: Remove this compatibility check after upgrading to NCCL-EP v0.2,
# which removes the v0.1.0 LL-combine launch limitation.
_NCCL_EP_V0_1_LL_MAX_WARP_GROUPS = 14


def _get_nccl_ep_ll_combine_smem_requirement(
    num_slots: int, hidden_size: int, num_device_sms: int
) -> int | None:
    """Return the NCCL-EP LL combine dynamic-SMEM requirement in bytes."""
    num_warp_groups = (num_slots + num_device_sms - 1) // num_device_sms
    if num_warp_groups > _NCCL_EP_V0_1_LL_MAX_WARP_GROUPS:
        return None
    num_warps_per_group = 32 // num_warp_groups

    num_warps = num_warp_groups * num_warps_per_group
    num_meta_bytes = hidden_size // 128 * 4
    num_send_tma_bytes = 32 * 16 * 4 + 16
    smem_send_size = num_warps * (3 * num_send_tma_bytes + num_meta_bytes)

    num_recv_tma_bytes = 16 + hidden_size * 2
    smem_recv_size = 2 * (3 * num_recv_tma_bytes + hidden_size * 2 + 3 * num_meta_bytes * 3)
    return max(smem_send_size, smem_recv_size)


class CommunicationFactory:
    """
    Factory for creating MoE communication methods

    Selects the best communication method based on:
    - Hardware support (NVLINK, DeepEP)
    - Configuration settings
    - Workload characteristics
    """

    @staticmethod
    def create_strategy(
        model_config: ModelConfig,
        num_experts: int,
        num_slots: int,
        top_k: int,
        expert_size_per_partition: int,
        payload_in_workspace: bool = False,
        alltoall_result_do_sum: bool = True,
        hidden_size: Optional[int] = None,
        communication_method: Optional[str] = None,
        allow_alltoall: bool = True,
        layer_quant_config: Optional["QuantConfig"] = None,
    ) -> Optional[Communication]:
        """
        Create the best communication method for the given configuration

        Selection priority (using try-catch mechanism):
        1. Force method (if specified via TRTLLM_FORCE_COMM_METHOD env)
        2. Auto-selection (tries in order):
           - NVLinkOneSided (highest priority for throughput)
           - NVLinkTwoSided (high priority for latency)
           - NcclEP (if nccl-ep is available)
           - DeepEP (if enabled via TRTLLM_CAN_USE_DEEP_EP)
           - DeepEPLowLatency (if enabled via TRTLLM_CAN_USE_DEEP_EP)
           - AllGather + ReduceScatter (fallback, always works)

        Args:
            model_config: Model configuration containing mapping, quant_config, max_num_tokens, etc.
            num_experts: Total number of experts
            num_slots: Total number of expert slots
            top_k: Number of experts per token
            expert_size_per_partition: Number of experts per partition (required for DeepEP)
            payload_in_workspace: If True, final_hidden_states is already in workspace (for NVLinkOneSided)
            alltoall_result_do_sum: If True, sum the alltoall results (for NVLinkTwoSided)
            hidden_size: Actual MoE activation dimension (the A2A payload width).
                For latent-MoE models this is moe_latent_size, not pretrained_config.hidden_size.
                Falls back to pretrained_config.hidden_size when not provided.
            communication_method: Optional model-selected communication method.
                ``TRTLLM_FORCE_COMM_METHOD`` takes precedence when set.
            allow_alltoall: Whether the backend supports all-to-all dispatch.
            layer_quant_config: The MoE layer's own quant config when it overrides the model's
                (mixed-precision checkpoints); it decides the rows the layer dispatches.
            # TODO: Need a way to indicate whether EPLB is enabled.

        Returns:
            The selected communication method, or None if attention does not use DP

        Note:
            Most parameters are extracted from model_config. Only MoE-specific parameters
            (num_experts, num_slots, top_k, expert_size_per_partition) need to be provided separately.

        Raises:
            ValueError: If the MoE communication timeout environment variables are invalid, or if
                enable_wide_ep_fault_tolerance is set and auto-selection cannot construct
                NVLinkOneSided, the only strategy that fault tolerance runs on.
        """
        # Backend constructors apply these budgets, and auto-selection below treats a constructor
        # error as "backend unavailable", so an invalid variable must fail here instead.
        get_moe_comm_timeout_budgets()
        _warn_on_removed_fault_tolerance_envs()

        # Extract parameters from model_config
        mapping = model_config.mapping
        if mapping.has_cp_helix():
            raise ValueError(
                "MoE communication requires Helix context-parallel ranks to be "
                "repurposed through Mapping.repurpose_helix_cp_to_tp() before "
                "strategy selection"
            )
        if hidden_size is None:
            hidden_size = model_config.pretrained_config.hidden_size
        act_dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        max_num_tokens = model_config.max_num_tokens
        moe_max_num_tokens = model_config.moe_max_num_tokens
        use_cuda_graph = model_config.use_cuda_graph
        use_low_precision_combine = model_config.use_low_precision_moe_combine
        dispatch_quant_config = (
            layer_quant_config if layer_quant_config is not None else quant_config
        )
        sentinel_format = sentinel_payload_format(
            dispatch_quant_config.quant_algo if dispatch_quant_config is not None else None
        )

        # If attention does not use data parallelism (either uses TP or single card), no MoE communication is needed
        if (not mapping.enable_attention_dp) or mapping.dp_size == 1:
            return None

        # If no attention DP, or if MoE TP is enabled, use AllGather + ReduceScatter
        # AlltoAll cannot support MoE TP
        if mapping.moe_tp_size != 1:
            return AllGatherReduceScatter(mapping)

        # A forced method comes either from the environment, which wins, or from the
        # model-selected argument. Keep the source with the value so the log below can
        # name the one the reader can actually go and change.
        env_method = os.environ.get("TRTLLM_FORCE_COMM_METHOD")
        if env_method is not None:
            force_method, force_source = env_method, "TRTLLM_FORCE_COMM_METHOD"
        else:
            force_method, force_source = communication_method, "communication_method"

        if not allow_alltoall:
            if force_method is not None and force_method.upper() != "ALLGATHER":
                raise ValueError(
                    f"{force_source}={force_method} requires all-to-all, which the "
                    "selected MoE backend does not support; use ALLGATHER"
                )
            logger.info(
                "Selected communication strategy: AllGatherReduceScatter (backend capability)"
            )
            return AllGatherReduceScatter(mapping)

        if force_method is not None:
            strategy = CommunicationFactory._create_forced_method(
                force_method,
                model_config,
                num_experts,
                num_slots,
                top_k,
                expert_size_per_partition,
                payload_in_workspace,
                alltoall_result_do_sum,
                hidden_size=hidden_size,
                layer_quant_config=layer_quant_config,
            )
            logger.info(
                f"Selected communication strategy: {strategy.__class__.__name__} "
                f"({force_source}={force_method})"
            )
            return strategy

        # Auto-selection: Try strategies in priority order using try-catch
        # Priority: NVLinkOneSided > NVLinkTwoSided > NcclEP > DeepEP > DeepEPLowLatency > AllGather

        try:
            enable_eplb = model_config.moe_load_balancer is not None
            strategy = NVLinkOneSided(
                mapping,
                num_slots,
                top_k,
                max_num_tokens,
                payload_in_workspace,
                hidden_size=hidden_size,
                dtype=act_dtype,
                num_experts=num_experts if enable_eplb else None,
                use_low_precision_combine=use_low_precision_combine,
                enable_wide_ep_fault_tolerance=model_config.enable_wide_ep_fault_tolerance,
                sentinel_payload_format=sentinel_format,
            )
            logger.info("Selected communication strategy: NVLinkOneSided")
            return strategy
        except NVLinkOneSidedConfigError:
            # An invalid setting, raised on every rank alike: fail instead of silently
            # selecting another strategy.
            raise
        except Exception as e:
            if model_config.enable_wide_ep_fault_tolerance:
                raise ValueError(
                    "enable_wide_ep_fault_tolerance requires the NVLinkOneSided all-to-all, "
                    f"which is unavailable: {e}"
                ) from e
            logger.info(f"NVLinkOneSided not available: {e}")

        # Non-divisible EP: NVLinkTwoSided and DeepEP require num_experts % ep_size == 0.
        if num_experts % mapping.moe_ep_size != 0:
            logger.info(
                f"Non-divisible EP (num_experts={num_experts}, ep_size={mapping.moe_ep_size}): "
                "falling back to AllGatherReduceScatter"
            )
            return AllGatherReduceScatter(mapping)

        try:
            strategy = NVLinkTwoSided(
                mapping,
                num_experts,
                num_slots,
                top_k,
                use_low_precision_combine,
                alltoall_result_do_sum=alltoall_result_do_sum,
            )
            logger.info("Selected communication strategy: NVLinkTwoSided")
            return strategy
        except Exception as e:
            logger.info(f"NVLinkTwoSided not available: {e}")

        # Try NCCL EP (rank-major LL). Falls through to DeepEP/AllGather if
        # prerequisites are not met or libnccl_ep.so is not available.
        nccl_ep_unavailable_reason = CommunicationFactory._get_nccl_ep_unavailable_reason(
            act_dtype,
            quant_config,
            num_slots,
            hidden_size,
            max_num_tokens,
            moe_max_num_tokens,
            top_k,
        )
        if nccl_ep_unavailable_reason is None:
            try:
                strategy = NcclEP(
                    mapping,
                    num_slots,
                    hidden_size,
                    max_num_tokens,
                    moe_max_num_tokens,
                    top_k=top_k,
                    quant_config=quant_config,
                    use_low_precision_combine=use_low_precision_combine,
                )
                logger.info("Selected communication strategy: NcclEP")
                return strategy
            except RuntimeError as e:
                logger.debug(f"NcclEP not available: {e}")
        else:
            logger.debug(f"NcclEP not available: {nccl_ep_unavailable_reason}")

        # Try DeepEP (if enabled and weight dtype is bfloat16)
        if os.environ.get("TRTLLM_CAN_USE_DEEP_EP", "1") == "1" and act_dtype == torch.bfloat16:
            try:
                strategy = DeepEP(
                    mapping,
                    num_slots,
                    hidden_size,
                    act_dtype,
                    quant_config,
                    expert_size_per_partition,
                    use_cuda_graph,
                )
                logger.info("Selected communication strategy: DeepEP")
                return strategy
            except Exception as e:
                logger.info(f"DeepEP not available: {e}")

            # Try DeepEPLowLatency as fallback when DeepEP is not available
            try:
                if top_k > DeepEPLowLatency.MAX_TOP_K:
                    raise ValueError(
                        f"top_k={top_k} exceeds the low-latency kernels' "
                        f"compile-time cap MAX_TOP_K={DeepEPLowLatency.MAX_TOP_K} "
                        "(kNumMaxTopK in internode_ll.cu); the kernel-side "
                        "EP_HOST_ASSERT would abort on the first dispatch/combine"
                    )
                strategy = DeepEPLowLatency(
                    mapping,
                    num_slots,
                    hidden_size,
                    act_dtype,
                    quant_config,
                    expert_size_per_partition,
                    max_num_tokens,
                    use_low_precision_combine,
                    moe_max_num_tokens,
                )
                logger.info("Selected communication strategy: DeepEPLowLatency")
                return strategy
            except Exception as e:
                logger.info(f"DeepEPLowLatency not available: {e}")

        # Fallback to AllGather + ReduceScatter (always works)
        strategy = AllGatherReduceScatter(mapping)
        logger.info("Selected communication strategy: AllGatherReduceScatter (fallback)")
        return strategy

    @staticmethod
    def _create_forced_method(
        method: str,
        model_config: ModelConfig,
        num_experts: int,
        num_slots: int,
        top_k: int,
        expert_size_per_partition: int,
        payload_in_workspace: bool,
        alltoall_result_do_sum: bool,
        hidden_size: Optional[int] = None,
        layer_quant_config: Optional["QuantConfig"] = None,
    ) -> Communication:
        """
        Create a specific method (for debugging/testing)

        ``layer_quant_config`` is the MoE layer's own quantization config when it overrides the
        model's; the NVLinkOneSided sentinel payload format follows it.

        Raises:
            RuntimeError: If the forced method is not supported on this platform
            ValueError: If method name is unknown
        """
        # Extract parameters from model_config
        mapping = model_config.mapping
        if hidden_size is None:
            hidden_size = model_config.pretrained_config.hidden_size
        act_dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        max_num_tokens = model_config.max_num_tokens
        moe_max_num_tokens = model_config.moe_max_num_tokens
        use_cuda_graph = model_config.use_cuda_graph
        use_low_precision_combine = model_config.use_low_precision_moe_combine
        dispatch_quant_config = (
            layer_quant_config if layer_quant_config is not None else quant_config
        )
        sentinel_format = sentinel_payload_format(
            dispatch_quant_config.quant_algo if dispatch_quant_config is not None else None
        )

        method = method.upper()

        # Whitelist check: non-divisible EP only supports NVLinkOneSided and AllGather.
        _NONDIVISIBLE_EP_ALLOWED = {"NVLINK_ONE_SIDED", "ALLGATHER"}
        if num_experts % mapping.moe_ep_size != 0 and method not in _NONDIVISIBLE_EP_ALLOWED:
            raise ValueError(
                f"Communication method '{method}' requires num_experts % ep_size == 0, "
                f"but got num_experts={num_experts}, ep_size={mapping.moe_ep_size}. "
                f"Allowed methods for non-divisible EP: {sorted(_NONDIVISIBLE_EP_ALLOWED)}"
            )

        # Create strategy - will raise RuntimeError if platform not supported
        if method in ["NVLINK_TWO_SIDED"]:
            return NVLinkTwoSided(
                mapping,
                num_experts,
                num_slots,
                top_k,
                use_low_precision_combine,
                alltoall_result_do_sum=alltoall_result_do_sum,
            )
        elif method in ["NVLINK_ONE_SIDED"]:
            enable_eplb = model_config.moe_load_balancer is not None
            return NVLinkOneSided(
                mapping,
                num_slots,
                top_k,
                max_num_tokens,
                payload_in_workspace,
                hidden_size=hidden_size,
                dtype=act_dtype,
                num_experts=num_experts if enable_eplb else None,
                use_low_precision_combine=use_low_precision_combine,
                enable_wide_ep_fault_tolerance=model_config.enable_wide_ep_fault_tolerance,
                sentinel_payload_format=sentinel_format,
            )
        elif method == "DEEPEP":
            return DeepEP(
                mapping,
                num_slots,
                hidden_size,
                act_dtype,
                quant_config,
                expert_size_per_partition,
                use_cuda_graph,
            )
        elif method == "DEEPEPLOWLATENCY":
            if top_k > DeepEPLowLatency.MAX_TOP_K:
                raise ValueError(
                    f"DeepEPLowLatency supports top_k <= {DeepEPLowLatency.MAX_TOP_K}, got {top_k}."
                )
            return DeepEPLowLatency(
                mapping,
                num_slots,
                hidden_size,
                act_dtype,
                quant_config,
                expert_size_per_partition,
                max_num_tokens,
                use_low_precision_combine,
                moe_max_num_tokens,
            )
        elif method == "NCCL_EP":
            nccl_ep_unavailable_reason = CommunicationFactory._get_nccl_ep_unavailable_reason(
                act_dtype,
                quant_config,
                num_slots,
                hidden_size,
                max_num_tokens,
                moe_max_num_tokens,
                top_k,
            )
            if nccl_ep_unavailable_reason is not None:
                raise ValueError(nccl_ep_unavailable_reason)
            return NcclEP(
                mapping,
                num_slots,
                hidden_size,
                max_num_tokens,
                moe_max_num_tokens,
                top_k=top_k,
                quant_config=quant_config,
                use_low_precision_combine=use_low_precision_combine,
            )
        elif method == "ALLGATHER":
            return AllGatherReduceScatter(mapping)
        else:
            raise ValueError(f"Unknown communication method: {method}")

    @staticmethod
    def _get_nccl_ep_unavailable_reason(
        act_dtype: torch.dtype,
        quant_config,
        num_slots: int,
        hidden_size: int,
        max_num_tokens: int,
        moe_max_num_tokens: Optional[int],
        top_k: int,
    ) -> Optional[str]:
        if act_dtype != torch.bfloat16:
            return f"NcclEP requires act_dtype=torch.bfloat16, got {act_dtype}."
        if not nccl_ep_supports_version("0.2") and quant_config is not None:
            quant_mode = getattr(quant_config, "layer_quant_mode", None)
            if quant_mode is not None and quant_mode.has_any_quant(exclude_kv_cache=True):
                return "NcclEP v0.1 does not support quantized MoE communication."
        if num_slots <= 0 or hidden_size <= 0 or max_num_tokens <= 0:
            return (
                "NcclEP requires positive num_slots, hidden_size, and max_num_tokens, got "
                f"{num_slots=}, {hidden_size=}, {max_num_tokens=}."
            )
        # LL combine consumes BF16 and requires 512-element alignment, including
        # NVFP4 combine. FP8 dispatch uses a BF16 view of width hidden_size / 2,
        # whose 256-element alignment also requires hidden_size divisible by 512.
        # TODO: Remove this guard when the pinned NCCL-EP supports unaligned hidden sizes.
        if hidden_size % 512 != 0:
            return (
                "NcclEP low-latency dispatch/combine requires hidden_size divisible by 512, "
                f"got {hidden_size=}."
            )
        if moe_max_num_tokens is not None and moe_max_num_tokens <= 0:
            return (
                f"NcclEP requires moe_max_num_tokens > 0 when provided, got {moe_max_num_tokens}."
            )
        if top_k <= 0 or top_k > num_slots:
            return f"NcclEP requires 0 < top_k <= num_slots, got {top_k=}, {num_slots=}."
        if not nccl_ep_supports_version("0.2") and torch.cuda.is_available():
            device_properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            required_smem = _get_nccl_ep_ll_combine_smem_requirement(
                num_slots, hidden_size, device_properties.multi_processor_count
            )
            max_dynamic_smem = getattr(
                device_properties,
                "shared_memory_per_block_optin",
                device_properties.shared_memory_per_block,
            )
            if required_smem is None:
                return (
                    "NcclEP low-latency combine requires at most "
                    f"{_NCCL_EP_V0_1_LL_MAX_WARP_GROUPS} expert warp groups, got "
                    f"{num_slots=} and {device_properties.multi_processor_count=}."
                )
            if required_smem > max_dynamic_smem:
                return (
                    "NcclEP low-latency combine requires "
                    f"{required_smem} bytes of dynamic shared memory, but the current device "
                    f"supports only {max_dynamic_smem} bytes."
                )
        if is_nccl_ep_installed() and not nccl_ep_supports_group_timeout():
            return (
                "NcclEP requires nccl.ep.Group.set_timeout_ns; rebuild so nccl-extensions "
                "carries 3rdparty/patches/nccl_ep_group_timeout.patch."
            )
        return None
