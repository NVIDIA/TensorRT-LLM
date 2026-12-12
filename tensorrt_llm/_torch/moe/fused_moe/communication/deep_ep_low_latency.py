# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
DeepEP Low Latency Communication Strategy

This module implements the DeepEP Low Latency communication method for MoE.
DeepEP Low Latency is optimized for small token counts with minimal communication overhead.
"""

import os
from typing import Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.moe.fused_moe.deep_ep_utils import (
    DeepEPBootstrapError,
    buffer_pool,
    deep_ep_installed,
    deep_ep_preflight,
)
from tensorrt_llm._utils import get_sm_version, is_sm_120f
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

from .base import Communication


class DeepEPLowLatency(Communication):
    """
    DeepEP Low Latency strategy supporting both pre-quant and post-quant
    """

    SUPPORTED_HIDDEN_SIZES: frozenset[int] = frozenset({2048, 2560, 3584, 4096, 5120, 6144, 7168})
    """frozenset[int]: Hidden sizes supported by the low-latency DeepEP kernel (SWITCH_HIDDEN in launch.cuh)."""

    SUPPORTED_HIDDEN_SIZES_EXTENSION: frozenset[int] = frozenset({4096, 6144, 7168})
    """frozenset[int]: Hidden sizes supported by extension kernels (nvfp4 post-quant/low-precision combine).

    Sourced from SWITCH_HIDDEN_FOR_EXTENSION_KERNELS in extension_kernels.cu.
    """

    MAX_TOP_K: int = 16
    """int: Compile-time top-k cap of the low-latency kernels.

    ``kNumMaxTopK``/``kNumMaxTopk`` in internode_ll.cu (dispatch and combine)
    size per-thread register arrays with it and guard it with
    ``EP_HOST_ASSERT(num_topk <= kNumMaxTopK)`` — a larger top_k aborts on the
    first dispatch/combine, so selection must reject it up front.
    """

    def __init__(
        self,
        mapping: Mapping,
        num_slots: int,
        hidden_size: int,
        weight_dtype: torch.dtype,
        quant_config: QuantConfig,
        expert_size_per_partition: int = 0,
        max_num_tokens: int = 1024,
        use_low_precision_combine: bool = False,
        moe_max_num_tokens: Optional[int] = None,
    ):
        with deep_ep_preflight(mapping):
            super().__init__(mapping)

            # Validate hidden_size against kernel constraints
            if hidden_size not in self.SUPPORTED_HIDDEN_SIZES:
                raise RuntimeError(
                    f"DeepEPLowLatency does not support hidden_size={hidden_size}. "
                    f"Supported hidden sizes: {sorted(self.SUPPORTED_HIDDEN_SIZES)}"
                )

            ep_size = mapping.moe_ep_size
            if ep_size > 8 and ep_size % 8:
                raise RuntimeError(
                    f"DeepEPLowLatency needs moe_ep_size <= 8 or a multiple of 8, got {ep_size}."
                )
            if num_slots % ep_size:
                raise RuntimeError(
                    f"DeepEPLowLatency needs num_slots ({num_slots}) divisible by moe_ep_size ({ep_size})."
                )
            pooled_ref = buffer_pool.low_latency_buffers.get(mapping)
            pooled = pooled_ref() if pooled_ref is not None else None
            if pooled is not None and pooled.num_experts not in (None, num_slots):
                raise RuntimeError(
                    f"The pooled DeepEP low-latency buffer serves {pooled.num_experts} experts, not {num_slots}."
                )

            # Store needed parameters
            self.num_slots = num_slots
            self.hidden_size = hidden_size
            self.weight_dtype = weight_dtype
            self.quant_config = quant_config
            self.moe_max_num_tokens = moe_max_num_tokens

            self.expert_size_per_partition = expert_size_per_partition
            self.use_low_precision_combine = (
                use_low_precision_combine and self.supports_low_precision_combine()
            )
            # Read from environment variable, same as wideEP
            self.enable_postquant_alltoall = (
                os.environ.get("TRTLLM_MOE_POST_QUANT_ALLTOALLV", "1") == "1"
            )

            # Calculate deep_ep_max_num_tokens
            assert moe_max_num_tokens is not None
            default_limit = min(max_num_tokens, moe_max_num_tokens)
            self.deep_ep_max_num_tokens = int(
                os.environ.get("TRTLLM_DEEP_EP_TOKEN_LIMIT", str(default_limit))
            )

            # Set nvshmem queue pair depth larger than the number of on-flight WRs
            # (ref: https://github.com/deepseek-ai/DeepEP/issues/427)
            os.environ["NVSHMEM_QP_DEPTH"] = str(max(128, 2 * (self.deep_ep_max_num_tokens + 1)))

        try:
            self.deep_ep_buffer = buffer_pool.get_low_latency_buffer(mapping)
            self.deep_ep_buffer.reserve(self.deep_ep_max_num_tokens, hidden_size, num_slots)
        except Exception as exc:
            raise DeepEPBootstrapError(
                "DeepEP-LL collective setup failed; backend fallback is unsafe"
            ) from exc
        self._adapter_free_placeholder_cache: Dict[
            Tuple[torch.device, int, torch.dtype], Tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def destroy(self):
        """Release the DeepEP low-latency buffer to prevent deadlock/hang.

        Buffer.__del__ calls intranode::barrier (collective op). Without
        explicit release, non-deterministic GC timing across ranks causes
        some ranks to block in the barrier indefinitely.
        """
        self._adapter_free_placeholder_cache.clear()
        self.deep_ep_buffer = None

    @staticmethod
    def is_platform_supported() -> bool:
        """Check if DeepEP Low Latency is supported on the current platform."""
        if not deep_ep_installed or get_sm_version() < 90:
            return False
        # SM120/121 (RTX PRO 6000 Blackwell): no NVSwitch -> NVSHMEM-LL deadlocks.
        if is_sm_120f():
            return False
        # Native NVSHMEM/IBGDA bootstrap aborts instead of raising on split
        # H100/H200 NVL systems. Disabling P2P does not avoid the abort: this
        # build has no IBRC fallback, and IBGDA fails before Buffer can use
        # allow_nvlink_for_low_latency_mode=False. Reject before setup.
        dev_id = torch.cuda.current_device()
        if MnnvlMemory._is_pcie_nvl_sku(dev_id):
            return False
        return True

    def supports_post_quant_dispatch(self) -> bool:
        """
        DeepEP Low Latency supports post-quant for: fp8_qdq, nvfp4, w4afp8

        Note: nvfp4 post-quant dispatch uses extension kernels which require
        hidden_size in SUPPORTED_HIDDEN_SIZES_EXTENSION.

        Note: fp8_qdq and w4afp8 post-quant dispatch views fp8 (1 byte) as
        bf16 (2 bytes) via .view(torch.bfloat16), halving the hidden dimension.
        The halved dimension must be in SUPPORTED_HIDDEN_SIZES for the dispatch
        kernel (SWITCH_HIDDEN in internode_ll.cu) to work.
        """
        if not self.enable_postquant_alltoall:
            return False
        if self._has_nvfp4():
            # nvfp4 dispatch uses extension kernels with stricter hidden_size requirement
            return self.hidden_size in self.SUPPORTED_HIDDEN_SIZES_EXTENSION
        if self._has_fp8_qdq() or self._has_w4afp8():
            # fp8/w4afp8 post-quant dispatch views fp8 (1 byte) as bf16 (2 bytes),
            # halving the hidden dimension. The kernel must support the halved size.
            return (self.hidden_size // 2) in self.SUPPORTED_HIDDEN_SIZES
        return False

    def supports_finalize_before_combine(self) -> bool:
        """``combine`` here is not an unweighted row sum over a per-token tensor.

        It consumes expert-major rows (``[local_experts, ep_size * max_tokens,
        hidden]``) and applies the routing weights itself, and the post-dispatch
        ``token_final_scales`` are unit placeholders. A finalize that already
        applied the real weights per token cannot feed it.
        """
        return False

    def supports_low_precision_combine(self) -> bool:
        """
        DeepEP Low Latency supports low-precision combine for: fp8_qdq, nvfp4, w4afp8

        Note: low-precision combine uses extension kernels which require
        hidden_size in SUPPORTED_HIDDEN_SIZES_EXTENSION.
        """
        if self.hidden_size not in self.SUPPORTED_HIDDEN_SIZES_EXTENSION:
            return False
        return self._has_nvfp4() or self._has_fp8_qdq() or self._has_w4afp8()

    def is_workload_feasible(self, all_rank_num_tokens: List[int], num_chunks: int) -> bool:
        """
        Check if DeepEP Low Latency is feasible for the given workload at runtime.

        This method performs runtime checks based on workload characteristics such as
        token counts, number of chunks, and weight dtype compatibility.
        """
        if num_chunks > 1:
            return False
        all_rank_max_num_tokens = max(all_rank_num_tokens)
        if all_rank_max_num_tokens > self.deep_ep_max_num_tokens:
            return False
        if self.weight_dtype != torch.bfloat16:
            return False
        return True

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        token_selected_slots: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        all_rank_num_tokens: List[int],
        use_dp_padding: Optional[bool] = None,
        pre_quant_scale: Optional[torch.Tensor] = None,
        use_direct_expert_metadata: bool = False,
        remove_adapter: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        DeepEP Low Latency dispatch
        """
        all_rank_max_num_tokens = max(all_rank_num_tokens)

        assert all_rank_max_num_tokens <= self.deep_ep_max_num_tokens
        if remove_adapter and not use_direct_expert_metadata:
            raise ValueError("Removing the DeepEP adapter requires direct expert metadata")
        if remove_adapter and (not self._has_nvfp4() or not self.supports_post_quant_dispatch()):
            raise ValueError(
                "Removing the DeepEP adapter requires NVFP4 post-quant DeepEPLowLatency dispatch"
            )

        deep_ep_topk_idx = token_selected_slots
        deep_ep_topk_weights = token_final_scales

        if not self.supports_post_quant_dispatch():
            # Pre-quant dispatch (unquantized data)
            hidden_states, recv_expert_count, deep_ep_handle = (
                self.deep_ep_buffer.low_latency_dispatch(
                    hidden_states, deep_ep_topk_idx, all_rank_max_num_tokens, self.num_slots
                )
            )
            expert_capacity = hidden_states.shape[1]

            hidden_states, _, token_selected_slots, token_final_scales = (
                self._modify_output_to_adapt_fused_moe(
                    hidden_states,
                    None,
                    recv_expert_count,
                    token_final_scales.dtype,
                    remove_adapter=remove_adapter,
                )
            )

            # Store dispatch state for combine
            self._dispatch_state = {
                "deep_ep_handle": deep_ep_handle,
                "deep_ep_topk_idx": deep_ep_topk_idx,
                "deep_ep_topk_weights": deep_ep_topk_weights,
                "recv_expert_count": recv_expert_count,
                "expert_capacity": expert_capacity,
            }

        else:
            # Post-quant dispatch (quantized data)
            if self._has_fp8_qdq():
                assert hidden_states.dtype == torch.float8_e4m3fn and hidden_states_sf is None, (
                    "hidden_states should be torch.float8_e4m3fn and hidden_states_sf should be None "
                    "in fp8 postquant alltoall"
                )

                hidden_states = hidden_states.view(torch.bfloat16)
                hidden_states, recv_expert_count, deep_ep_handle = (
                    self.deep_ep_buffer.low_latency_dispatch(
                        hidden_states, deep_ep_topk_idx, all_rank_max_num_tokens, self.num_slots
                    )
                )
                hidden_states = hidden_states.view(torch.float8_e4m3fn)

            elif self._has_nvfp4():
                token_num = hidden_states.shape[0]
                # For nvfp4, hidden_states.shape[1] is the quantized dimension (hidden_size // 2)
                # We need to calculate the original hidden_size
                # note: we use uint8 to store 2 fp4 values
                hidden_size = hidden_states.shape[1] * 2

                # Pre-dispatch assertions
                assert (
                    hidden_states.dtype == torch.uint8
                    and hidden_states_sf is not None
                    and hidden_states_sf.dtype == torch.uint8
                )
                assert hidden_size % 32 == 0, (
                    "HiddenSize should be divisible by 32 in nvfp4 postquant alltoall"
                )
                assert (
                    hidden_states_sf.shape[0] == token_num
                    and hidden_states_sf.shape[1] == hidden_size // 16
                )
                assert (
                    hidden_states.shape[0] == token_num
                    and hidden_states.shape[1] == hidden_size // 2
                )

                hidden_states, hidden_states_sf, recv_expert_count, deep_ep_handle = (
                    self.deep_ep_buffer.low_latency_dispatch_fp4(
                        hidden_states,
                        hidden_states_sf,
                        deep_ep_topk_idx,
                        all_rank_max_num_tokens,
                        self.num_slots,
                    )
                )

                # Post-dispatch assertions
                assert hidden_states.dtype == torch.uint8 and hidden_states_sf.dtype == torch.uint8
                assert hidden_states.dim() == 3 and hidden_states_sf.dim() == 3
                assert (
                    hidden_states.shape[2] == hidden_size // 2
                    and hidden_states_sf.shape[2] == hidden_size // 16
                )

            elif self._has_w4afp8():
                assert pre_quant_scale is not None, "W4AFP8 requires pre_quant_scale"
                assert (
                    pre_quant_scale.shape == (1, hidden_states.shape[1])
                    and pre_quant_scale.dtype == hidden_states.dtype
                )

                hidden_states = (
                    (hidden_states * pre_quant_scale).to(torch.float8_e4m3fn).view(torch.bfloat16)
                )
                hidden_states, recv_expert_count, deep_ep_handle = (
                    self.deep_ep_buffer.low_latency_dispatch(
                        hidden_states, deep_ep_topk_idx, all_rank_max_num_tokens, self.num_slots
                    )
                )
                hidden_states = hidden_states.view(torch.float8_e4m3fn)

            else:
                raise ValueError("Unsupported quantization mode for post-quant DeepEPLowLatency")

            expert_capacity = hidden_states.shape[1]
            hidden_states, hidden_states_sf, token_selected_slots, token_final_scales = (
                self._modify_output_to_adapt_fused_moe(
                    hidden_states,
                    hidden_states_sf,
                    recv_expert_count,
                    token_final_scales.dtype,
                    remove_adapter=remove_adapter,
                )
            )

            # Store dispatch state for combine
            self._dispatch_state = {
                "deep_ep_handle": deep_ep_handle,
                "deep_ep_topk_idx": deep_ep_topk_idx,
                "deep_ep_topk_weights": deep_ep_topk_weights,
                "recv_expert_count": recv_expert_count,
                "expert_capacity": expert_capacity,
            }

        return hidden_states, hidden_states_sf, token_selected_slots, token_final_scales

    def get_expert_major_dispatch_metadata(self) -> Tuple[torch.Tensor, int]:
        """Return device counts and per-expert capacity from the latest dispatch."""
        return (
            self._dispatch_state["recv_expert_count"],
            self._dispatch_state["expert_capacity"],
        )

    def combine(
        self,
        final_hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        DeepEP Low Latency combine - reads from self._dispatch_state
        """
        deep_ep_handle = self._dispatch_state["deep_ep_handle"]
        deep_ep_topk_idx = self._dispatch_state["deep_ep_topk_idx"]
        deep_ep_topk_weights = self._dispatch_state["deep_ep_topk_weights"]
        recv_expert_count = self._dispatch_state["recv_expert_count"]

        all_rank_max_num_tokens = kwargs.get("all_rank_max_num_tokens")
        assert all_rank_max_num_tokens is not None, (
            "all_rank_max_num_tokens must be provided in kwargs"
        )
        num_tokens_per_expert = self.mapping.moe_ep_size * all_rank_max_num_tokens

        final_hidden_states = final_hidden_states.view(
            self.expert_size_per_partition, num_tokens_per_expert, self.hidden_size
        )

        if deep_ep_topk_weights.dtype != torch.float32:
            # Deep ep low latency combine requires for fp32 weights
            deep_ep_topk_weights = deep_ep_topk_weights.to(torch.float32)

        if self.use_low_precision_combine:
            if self._has_nvfp4():
                precision = "nvfp4"
                global_scales = torch.ops.trtllm.calculate_nvfp4_global_scale(
                    final_hidden_states, recv_expert_count
                )
            else:
                precision = "fp8"
                global_scales = None

            final_hidden_states = self.deep_ep_buffer.low_latency_combine_low_precision(
                precision,
                final_hidden_states,
                global_scales,
                deep_ep_topk_idx,
                deep_ep_topk_weights,
                deep_ep_handle,
            )
        else:
            final_hidden_states = self.deep_ep_buffer.low_latency_combine(
                final_hidden_states, deep_ep_topk_idx, deep_ep_topk_weights, deep_ep_handle
            )

        return final_hidden_states

    def _has_nvfp4(self) -> bool:
        """Check if NVFP4 quantization is enabled"""
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_nvfp4()

    def _has_fp8_qdq(self) -> bool:
        """Check if FP8 QDQ quantization is enabled"""
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_fp8_qdq()

    def _has_w4afp8(self) -> bool:
        """Check if W4AFP8 quantization is enabled"""
        return (
            self.quant_config is not None
            and self.quant_config.quant_mode.is_int4_weight_only_per_group()
        )

    def _modify_output_to_adapt_fused_moe(
        self,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        recv_expert_count: torch.Tensor,
        final_scales_dtype: torch.dtype,
        remove_adapter: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Adapt expert-major DeepEP output to the fused-MoE interface.

        hidden_states shape: [#local experts, EP size * all_rank_max_num_tokens, hidden_size]
        recv_expert_count shape: [#local experts]

        Direct expert metadata makes selected-slot contents redundant. Its
        adapter-free path therefore returns views plus persistent placeholders;
        unit scales remain required by fused finalize.
        """
        if remove_adapter:
            expert_capacity = hidden_states.shape[1]
            num_rows = hidden_states.shape[0] * expert_capacity
            num_local_experts = hidden_states.shape[0]
            cache_key = (hidden_states.device, num_local_experts, final_scales_dtype)
            placeholders = self._adapter_free_placeholder_cache.get(cache_key)
            if placeholders is None:
                if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "DeepEP adapter-free placeholders must be warmed up before CUDA graph capture"
                    )
                max_expert_capacity = self.mapping.moe_ep_size * self.deep_ep_max_num_tokens
                max_num_rows = num_local_experts * max_expert_capacity
                token_selected_slots = torch.full(
                    (max_num_rows, 1), -1, dtype=torch.int32, device=hidden_states.device
                )
                token_final_scales = torch.ones(
                    (max_num_rows, 1), dtype=final_scales_dtype, device=hidden_states.device
                )
                placeholders = (token_selected_slots, token_final_scales)
                self._adapter_free_placeholder_cache[cache_key] = placeholders

            if num_rows > placeholders[0].size(0):
                raise ValueError(
                    "DeepEP adapter-free output exceeds the configured maximum token capacity"
                )

            hidden_states = hidden_states.view(num_rows, hidden_states.shape[2])
            if hidden_states_sf is not None:
                hidden_states_sf = hidden_states_sf.view(num_rows, hidden_states_sf.shape[2])
            return (
                hidden_states,
                hidden_states_sf,
                placeholders[0][:num_rows],
                placeholders[1][:num_rows],
            )

        mask = torch.arange(
            hidden_states.shape[1], dtype=torch.int32, device=hidden_states.device
        ).expand(hidden_states.shape[0], hidden_states.shape[1]) < recv_expert_count.unsqueeze(1)

        token_selected_slots = torch.where(
            mask,
            torch.arange(
                hidden_states.shape[0] * self.mapping.moe_ep_rank,
                hidden_states.shape[0] * (self.mapping.moe_ep_rank + 1),
                dtype=torch.int32,
                device=hidden_states.device,
            ).unsqueeze(1),
            self.num_slots,
        )

        hidden_states = hidden_states.reshape(
            hidden_states.shape[0] * hidden_states.shape[1], hidden_states.shape[2]
        )
        if hidden_states_sf is not None:
            hidden_states_sf = hidden_states_sf.reshape(
                hidden_states_sf.shape[0] * hidden_states_sf.shape[1], hidden_states_sf.shape[2]
            )

        token_selected_slots = token_selected_slots.view(hidden_states.shape[0], 1)
        token_final_scales = torch.ones_like(token_selected_slots, dtype=final_scales_dtype)

        return hidden_states, hidden_states_sf, token_selected_slots, token_final_scales
