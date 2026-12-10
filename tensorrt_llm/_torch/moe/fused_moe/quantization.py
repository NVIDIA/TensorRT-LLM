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

import inspect
import math
import os
import threading
from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import (Callable, Dict, Iterable, Iterator, List, NamedTuple,
                    Optional, Tuple, Union)

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.mmap_utils import advise_tensor_pageout
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import (TensorParallelMode,
                                                load_weight_shard)
from tensorrt_llm._torch.utils import (ActivationType,
                                       replace_parameter_and_save_metadata,
                                       swizzle_sf, unswizzle_sf)
from tensorrt_llm._utils import (get_sm_version, is_device_integrated,
                                 is_sm_100f, is_sm_120f)
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.models.modeling_utils import QuantAlgo
from tensorrt_llm.quantization.functional import \
    preprocess_weights_for_mixed_gemm
from tensorrt_llm.quantization.utils.fp4_utils import (
    NVFP4_PLUS_SF_VEC_SIZE, NVFP4_SF_VEC_SIZE, e8m0_to_ue5m3, float4_e2m1x2,
    float4_sf_dtype, get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices, get_shuffle_matrix_sf_a_row_indices,
    nvfp4_scaling_vector_size)
from tensorrt_llm.quantization.utils.fp8_utils import (
    resmooth_to_fp8_e8m0, transform_sf_into_required_layout)

from .activation import (materialize_activation_params,
                         resolve_activation_support)
from .interface import MoEWeightLoadingMode

# The declarations aligns with moe_kernels.h
# pack inputs into int64, e.g. 4 x bf16 input values
FUSED_MOE_NVFP4_INPUT_DTYPE = torch.int64
# pack weights into int64, e.g. 16 x nvfp4 weight values
FUSED_MOE_NVFP4_WEIGHT_DTYPE = torch.int64
FUSED_MOE_MXFP4_WEIGHT_DTYPE = torch.int64
# pack weight block scales into int32, e.g. 4 x fp8 weight values
FUSED_MOE_NVFP4_WEIGHT_BLOCK_SCALE_DTYPE = torch.int32
FUSED_MOE_MXFP4_WEIGHT_BLOCK_SCALE_DTYPE = torch.int32
# TRTLLM-Gen MatrixLayout enum values.
TRTLLM_GEN_WEIGHT_LAYOUT_MAJOR_K = 0
TRTLLM_GEN_WEIGHT_LAYOUT_MAJOR_MN = 1
TRTLLM_GEN_WEIGHT_LAYOUT_BLOCK_MAJOR_K = 2
# The NVFP4 AWQ loader keeps one pre_quant_scale per MoE layer, so the experts of
# a layer must agree on it within this tolerance. DWDP setup, where each rank
# loads its own experts, holds the ranks' copies to the same tolerance.
PRE_QUANT_SCALE_RTOL = 1e-5
PRE_QUANT_SCALE_ATOL = 1e-8


class FusedMoEQuantScalesFP8(NamedTuple):
    fc1_dequant: torch.Tensor
    fc2_quant: torch.Tensor
    fc2_dequant: torch.Tensor
    fc1_input_dequant: torch.Tensor


class FusedMoEQuantScalesDeepSeekFP8BlockScales(NamedTuple):
    fc_weight_scales: torch.Tensor
    proj_weight_scales: torch.Tensor


class FusedMoEQuantScalesNVFP4(NamedTuple):
    fc1_act_global: torch.Tensor
    fc1_weight_block: torch.Tensor
    # fc1_global_scale = 1.0 / (fc1_weight_global_scale * fc1_act_global_scale)
    fc1_global: torch.Tensor

    fc2_act_global: torch.Tensor
    fc2_weight_block: torch.Tensor
    # fc2_global_scale = 1.0 / (fc2_weight_global_scale * fc2_act_global_scale)
    fc2_global: torch.Tensor


class FusedMoEQuantScalesW4A8(NamedTuple):
    scale_1_interleaved: torch.Tensor
    scale_2_interleaved: torch.Tensor
    pre_quant_scale_1: torch.Tensor
    pre_quant_scale_2: torch.Tensor
    zero_1: torch.Tensor
    zero_2: torch.Tensor
    alpha_1: torch.Tensor
    alpha_2: torch.Tensor


class FusedMoEQuantScalesINT8WoqPerChannel(NamedTuple):
    fc31_weight_scale: torch.Tensor
    fc2_weight_scale: torch.Tensor


class FusedMoEQuantScalesW4A16MXFP4(NamedTuple):
    scale_1_interleaved: torch.Tensor
    scale_2_interleaved: torch.Tensor


class FusedMoEQuantScalesW4A8MXFP4FP8(NamedTuple):
    fc31_weight_block_scale: torch.Tensor
    fc31_dequant_scale: torch.Tensor
    fc2_input_scale: torch.Tensor
    fc2_weight_block_scale: torch.Tensor
    fc2_dequant_scale: torch.Tensor


class FusedMoEQuantScalesW4A8MXFP4MXFP8(NamedTuple):
    fc31_weight_block_scale: torch.Tensor
    fc31_dequant_scale: torch.Tensor
    fc2_weight_block_scale: torch.Tensor
    fc2_dequant_scale: torch.Tensor


class FusedMoEQuantScalesMXFP8(NamedTuple):
    """MXFP8 (W8A8) MoE block scales.

    Both expert GEMMs (fc31 = w3_w1, fc2 = w2) use MXFP8 weights with UE8M0
    1x32 block scales. Activations are dynamically quantized to MXFP8 at
    runtime, so no static fc31/fc2 dequant scales are required (we still
    register fake unit tensors to keep the quant_scales tuple shape stable
    if the kernel expects a fixed arity).
    """
    fc31_weight_block_scale: torch.Tensor
    fc2_weight_block_scale: torch.Tensor


def trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        dst_w3_w1_weight: torch.Tensor,
        cache_permute_indices: Dict[tuple, torch.Tensor],
        epilogue_tile_m: int,
        num_elts_per_sf: Union[None, int] = None,
        is_gated_act_gemm: bool = True) -> torch.Tensor:
    # The gated flag is part of the key. The quant methods keep one cache per
    # class, so a gated layer and a non-gated one with the same w3/w1 shape
    # would otherwise share an entry, and the second would get the row order
    # of the first.
    gated = bool(is_gated_act_gemm)
    key = (dst_w3_w1_weight.shape, "w31", int(num_elts_per_sf or -1), gated)

    if key not in cache_permute_indices:
        # Get permute indices and chain them together
        if is_gated_act_gemm:
            permute0 = get_reorder_rows_for_gated_act_gemm_row_indices(
                dst_w3_w1_weight)
        else:
            permute0 = torch.arange(dst_w3_w1_weight.shape[0], dtype=torch.long)
        if num_elts_per_sf is None:
            permute1 = get_shuffle_matrix_a_row_indices(
                dst_w3_w1_weight, epilogue_tile_m=epilogue_tile_m)
        else:
            permute1 = get_shuffle_matrix_sf_a_row_indices(
                dst_w3_w1_weight,
                epilogue_tile_m=epilogue_tile_m,
                num_elts_per_sf=num_elts_per_sf)
        # Memoize permute indices as recompute is **very** costly
        cache_permute_indices[key] = permute0[permute1].to(
            dst_w3_w1_weight.device)
    permute_indices = cache_permute_indices[key]
    return permute_indices


def trtllmgen_maybe_get_cached_w2_permute_indices(
        dst_w2_weight: torch.Tensor,
        cache_permute_indices: Dict[tuple[tuple[int, int, int], str],
                                    torch.Tensor],
        epilogue_tile_m: int,
        num_elts_per_sf: Union[None, int] = None) -> torch.Tensor:
    key = (dst_w2_weight.shape, "w2", int(num_elts_per_sf or -1))
    if key not in cache_permute_indices:
        if num_elts_per_sf is None:
            permute_indices = (get_shuffle_matrix_a_row_indices(
                dst_w2_weight, epilogue_tile_m).to(dst_w2_weight.device))
        else:
            permute_indices = (get_shuffle_matrix_sf_a_row_indices(
                dst_w2_weight,
                epilogue_tile_m=epilogue_tile_m,
                num_elts_per_sf=num_elts_per_sf).to(dst_w2_weight.device))
        # Memoize permute indices as recompute is **very** costly
        cache_permute_indices[key] = permute_indices
    permute_indices = cache_permute_indices[key]
    return permute_indices


def maybe_pad_for_mxfp4(weight: torch.Tensor,
                        col_alignment: int,
                        row_alignment: Optional[int] = None) -> torch.Tensor:
    col_pad_size = (col_alignment - weight.shape[-1]) % col_alignment
    if row_alignment:
        row_pad_size = (row_alignment - weight.shape[-2]) % row_alignment
        if col_pad_size > 0 or row_pad_size > 0:
            weight = F.pad(weight, (0, col_pad_size, 0, row_pad_size))
    elif col_pad_size > 0:
        weight = F.pad(weight, (0, col_pad_size))
    return weight


def _pad_tensor_to_shape(tensor: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Pad tensor to match target shape. Used for post-shard alignment."""
    if tensor.numel() == 0:
        return tensor
    if tensor.shape == shape:
        return tensor
    if len(tensor.shape) == 1:
        return F.pad(tensor, (0, shape[0] - tensor.shape[0])).contiguous()
    row_pad = shape[0] - tensor.shape[0]
    col_pad = shape[1] - tensor.shape[1]
    return F.pad(tensor, (0, col_pad, 0, row_pad)).contiguous()


def _requires_rank_local_tp_padding(module: torch.nn.Module,
                                    scaling_vector_size: int,
                                    weight_alignment: int) -> bool:
    """Whether a whole-group logical TP shard needs physical padding."""
    logical_size = module.intermediate_size_per_partition
    return (module.tp_size > 1
            and module.intermediate_size % module.tp_size == 0
            and logical_size % scaling_vector_size == 0
            and logical_size % weight_alignment != 0)


def _slice_logical_tp_shard(module: torch.nn.Module, tensor: torch.Tensor,
                            dst_shape: torch.Size, shard_dim: int,
                            values_per_storage_element: int,
                            device: torch.device) -> torch.Tensor:
    """Slice one rank's logical range, then zero-pad to ``dst_shape``.

    ``values_per_storage_element`` accounts for packed FP4 weights (two
    values per uint8) and block scales (one scale per group).
    """
    logical_size = module.intermediate_size_per_partition
    if logical_size % values_per_storage_element != 0:
        raise ValueError(
            f"FP4 logical TP shard ({logical_size}) must be divisible by "
            f"values_per_storage_element ({values_per_storage_element}).")

    storage_size = logical_size // values_per_storage_element
    start = module.tp_rank * storage_size
    stop = start + storage_size
    if not 0 <= module.tp_rank < module.tp_size:
        raise ValueError(
            f"tp_rank ({module.tp_rank}) must be in [0, {module.tp_size}).")
    if stop > tensor.shape[shard_dim]:
        raise ValueError(
            f"FP4 tensor shape {tuple(tensor.shape)} does not contain the "
            f"logical TP shard [{start}:{stop}] on dim {shard_dim}.")

    shard = tensor.narrow(shard_dim, start, storage_size).contiguous()
    if len(shard.shape) != len(dst_shape) or any(
            src > dst for src, dst in zip(shard.shape, dst_shape)):
        raise ValueError(
            f"FP4 logical TP shard shape {tuple(shard.shape)} cannot be "
            f"padded to destination shape {tuple(dst_shape)}.")
    return _pad_tensor_to_shape(shard, tuple(dst_shape)).to(device)


def interleave_linear_and_gate(x: torch.Tensor,
                               group_size: int = 64,
                               dim: int = -1) -> torch.Tensor:
    sizes = x.size()
    dim = dim % x.dim()
    assert sizes[dim] % (group_size * 2) == 0
    prev_sizes = sizes[:dim]
    post_sizes = sizes[dim + 1:]
    x = x.view(*prev_sizes, 2, sizes[dim] // (group_size * 2), group_size,
               *post_sizes)
    x = x.transpose(dim, dim + 1).contiguous().view(*sizes)
    return x


def interleave_gate_and_linear(x: torch.Tensor,
                               group_size: int = 16,
                               dim: int = -1) -> torch.Tensor:
    """Interleave a ``[linear | gate]`` FC1 tensor into ``[gate, linear]`` groups.

    Same input contract as ``interleave_linear_and_gate`` (the two halves of
    ``dim`` are the linear/up and gate projections), but every group of
    ``group_size`` rows leads with the gate half. ``group_size=16`` is the FC1
    B / block-scale row order the Rubin (SM107) NVFP4 CuTe DSL kernels read.
    """
    sizes = x.size()
    dim = dim % x.dim()
    assert sizes[dim] % (group_size * 2) == 0
    prev_sizes = sizes[:dim]
    post_sizes = sizes[dim + 1:]
    x = x.view(*prev_sizes, 2, sizes[dim] // (group_size * 2), group_size,
               *post_sizes)
    x = x.flip(dim).transpose(dim, dim + 1).contiguous().view(*sizes)
    return x


class EplbSupportStatus(Enum):
    """EPLB support status for FusedMoEMethod classes."""
    SUPPORTED = auto()
    NOT_SUPPORTED = auto()
    NOT_VERIFIED = auto()


def _host_weight_pageout_mode() -> Optional[str]:
    """Select how a consumed expert's host weight pages are reclaimed.

    A loaded MoE layer leaves its source weight pages resident on the host,
    charged to the cgroup the ranks share, so on a large checkpoint they pile
    up long after the device weights are ready. This picks the ``madvise`` mode
    applied once an expert's weights have been consumed; it covers only
    contiguous CPU expert projections and biases, and ``madvise`` is a hint,
    not a free or an unmap.

    Integrated GPUs share memory with the CPU and always get ``"dontneed"``;
    ``TLLM_PAGEOUT_HOST_WEIGHTS`` does not affect them. Discrete GPUs default
    to ``None``, because ranks loading the same shards reuse those cached
    pages; setting the variable (``True``/``true``/``1``/``yes``/``y``) opts
    into ``"pageout"``.

    The opt-in path must use ``MADV_PAGEOUT`` rather than ``MADV_DONTNEED``:
    a mapper can rebuild a weight into anonymous memory, where ``DONTNEED``
    discards the contents and a later read sees zeros. ``MADV_PAGEOUT`` is
    non-destructive for file-backed and anonymous pages alike.

    Enable it when ranks share a constrained cgroup and host memory is what
    runs out. It complements the worker limit rather than replacing it, and
    does not pay off everywhere: one measured layout saw a large drop in node
    peak, another saw none and loaded slightly slower. Hence opt-in.
    """
    if is_device_integrated():
        return "dontneed"
    if os.environ.get("TLLM_PAGEOUT_HOST_WEIGHTS",
                      "False") in ["True", "true", "1", "yes", "y"]:
        logger.info_once("Releasing host weight pages after each expert load",
                         key="moe_host_weight_pageout")
        return "pageout"
    return None


class FusedMoEMethodBase(ABC):
    """
    Base class for all fused MoE methods.
    """
    weight_alignment: int = 1
    """int: Required byte alignment for MoE weight tensors."""

    quantizes_nvfp4_activations: bool = False
    """Whether this method converts high-precision activations to NVFP4."""

    eplb_support_status: EplbSupportStatus = EplbSupportStatus.NOT_SUPPORTED
    """EplbSupportStatus: Online EPLB support status for this quantization method.

    Defaults to NOT_SUPPORTED for safety so that new subclasses do not
    silently claim EPLB compatibility.  Subclasses that have been verified
    to work with online EPLB should override this to SUPPORTED; those that
    have not yet been tested may set it to NOT_VERIFIED.
    """

    @classmethod
    def supports_online_eplb(cls) -> bool:
        """
        Check if this FusedMoEMethod supports online EPLB.

        Returns:
            True if online EPLB is supported, False otherwise.
        """
        return cls.eplb_support_status == EplbSupportStatus.SUPPORTED

    @classmethod
    def need_load_shared_weights(cls, module):
        if hasattr(
                module, "layer_load_balancer"
        ) and module.layer_load_balancer and module.layer_load_balancer.need_load_shared_weights(
        ):
            return True
        else:
            return False

    @classmethod
    def _online_eplb_not_supported(cls, module):
        if cls.need_load_shared_weights(module):
            raise NotImplementedError(
                f'{cls.__name__} doesn\'t support online EPLB now')

    @classmethod
    def _online_eplb_not_verified(cls, module):
        if cls.need_load_shared_weights(module):
            logger.warning(f'{cls.__name__} online EPLB is not verified yet')

    def create_weights(
        self,
        module: torch.nn.Module,
        weight_dtype: torch.dtype,
        w3_w1_weight_shape: tuple[int, int, int],
        w2_weight_shape: tuple[int, int, int],
        bias_dtype: Optional[torch.dtype] = None,
        w3_w1_bias_shape: Optional[tuple[int, int]] = None,
        w2_bias_shape: Optional[tuple[int, int]] = None,
    ):
        from ...locality_domain_utils import get_current_locality_domain
        is_locality_domain_weights = get_current_locality_domain() is not None
        device = torch.device('cuda') if is_locality_domain_weights else None
        # Fused gate_up_proj (column parallel)
        w3_w1_weight = nn.Parameter(torch.empty(w3_w1_weight_shape,
                                                dtype=weight_dtype,
                                                device=device),
                                    requires_grad=False)
        module.register_parameter("w3_w1_weight", w3_w1_weight)

        # down_proj (row parallel)
        w2_weight = nn.Parameter(torch.empty(w2_weight_shape,
                                             dtype=weight_dtype,
                                             device=device),
                                 requires_grad=False)
        module.register_parameter("w2_weight", w2_weight)

        # bias
        if module.bias:
            # The shape might be padded so we use weight shape[:2]
            if w3_w1_bias_shape is None:
                w3_w1_bias_shape = w3_w1_weight_shape[:2]
            if w2_bias_shape is None:
                w2_bias_shape = w2_weight_shape[:2]
            bias_dtype = bias_dtype or module.dtype
            w3_w1_bias = nn.Parameter(torch.empty(w3_w1_bias_shape,
                                                  dtype=bias_dtype,
                                                  device=device),
                                      requires_grad=False)
            module.register_parameter("w3_w1_bias", w3_w1_bias)

            w2_bias = nn.Parameter(torch.empty(w2_bias_shape,
                                               dtype=bias_dtype,
                                               device=device),
                                   requires_grad=False)
            module.register_parameter("w2_bias", w2_bias)
        else:
            module.w3_w1_bias = None
            module.w2_bias = None

        module.rebuild_tensor_metadata = {}

    def load_expert_weights_to_dst(
            self,
            module: torch.nn.Module,
            weights: List[Dict],
            weight_loading_mode: MoEWeightLoadingMode,
            load_expert_ids: List[int],
            dst_w3_w1_weights_tensor: torch.Tensor,
            dst_w2_weights_tensor: torch.Tensor,
            dst_w3_w1_bias_tensor: Optional[torch.Tensor],
            dst_w2_bias_tensor: Optional[torch.Tensor],
            allow_partial_loading: bool = False):
        w3_w1_kargs = {}
        w2_kargs = {}
        w3_w1_args = inspect.getfullargspec(self.load_expert_w3_w1_weight).args
        w2_args = inspect.getfullargspec(self.load_expert_w2_weight).args
        if "allow_partial_loading" in w3_w1_args:
            w3_w1_kargs["allow_partial_loading"] = allow_partial_loading
        if "allow_partial_loading" in w2_args:
            w2_kargs["allow_partial_loading"] = allow_partial_loading
        pass_expert_idx_w3w1 = "expert_idx" in w3_w1_args

        pageout_mode = _host_weight_pageout_mode()

        def maybe_pageout_mmapped_cpu_weights(
                weight_tensors: List[object]) -> None:
            # Once an expert's weights have been copied to the device, advise
            # the kernel to release the host pages backing them.
            if pageout_mode is None:
                return
            for weight in weight_tensors:
                if (isinstance(weight, torch.Tensor)
                        and weight.device.type == "cpu"
                        and weight.is_contiguous()):
                    advise_tensor_pageout(weight, mode=pageout_mode)

        # Multithread weight load is superseded by prefetch_files() in model_engine.py
        # Also, threading adds overhead in order to protect shuffle index cache with critical section.
        for local_slot_id, expert_id in enumerate(load_expert_ids):
            # expert_idx is the local slot index of current rank
            expert_idx = local_slot_id

            if weight_loading_mode in [
                    MoEWeightLoadingMode.VANILLA,
                    MoEWeightLoadingMode.W4A8_CUSTOM
            ]:
                w1_weight = weights[
                    f"{expert_id}.w1.weight"] if f"{expert_id}.w1.weight" in weights else None
                w3_weight = weights[
                    f"{expert_id}.w3.weight"] if f"{expert_id}.w3.weight" in weights else None
                w2_weight = weights[
                    f"{expert_id}.w2.weight"] if f"{expert_id}.w2.weight" in weights else None
                if module.bias:
                    w1_bias = weights[
                        f"{expert_id}.w1.bias"] if f"{expert_id}.w1.bias" in weights else None
                    w3_bias = weights[
                        f"{expert_id}.w3.bias"] if f"{expert_id}.w3.bias" in weights else None
                    w2_bias = weights[
                        f"{expert_id}.w2.bias"] if f"{expert_id}.w2.bias" in weights else None
            elif weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_weight, w3_weight = None, None
                if "gate_up_proj" in weights:
                    w1_w3_weight = weights["gate_up_proj"][expert_id].transpose(
                        0, 1)
                    w1_weight, w3_weight = w1_w3_weight.chunk(2, dim=0)
                w2_weight = weights["down_proj"][expert_id].transpose(
                    0, 1).contiguous() if "down_proj" in weights else None
                if module.bias:
                    w1_bias, w3_bias = None, None
                    if "gate_up_proj.bias" in weights:
                        w1_w3_bias = weights["gate_up_proj.bias"][expert_id]
                        w1_bias, w3_bias = w1_w3_bias.chunk(2, dim=0)
                    if "down_proj.bias" in weights:
                        w2_bias = weights["down_proj.bias"][expert_id]
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {weight_loading_mode}"
                )

            if pass_expert_idx_w3w1:
                w3_w1_kargs["expert_idx"] = expert_idx
            self.load_expert_w3_w1_weight(module, w1_weight, w3_weight,
                                          dst_w3_w1_weights_tensor[expert_idx],
                                          **w3_w1_kargs)

            self.load_expert_w2_weight(module, w2_weight,
                                       dst_w2_weights_tensor[expert_idx],
                                       **w2_kargs)
            unmap_weights = [
                weight for weight in [w1_weight, w3_weight, w2_weight]
                if weight is not None
            ]
            module._add_raw_shared_weights_for_unmap(unmap_weights)
            maybe_pageout_mmapped_cpu_weights(unmap_weights)

            if module.bias:
                self.load_expert_w3_w1_weight(
                    module, w1_bias, w3_bias,
                    dst_w3_w1_bias_tensor.data[expert_idx], **w3_w1_kargs)

                self.load_expert_w2_weight(module, w2_bias,
                                           dst_w2_bias_tensor.data[expert_idx],
                                           **w2_kargs)
                unmap_weights = [
                    weight for weight in [w1_bias, w3_bias, w2_bias]
                    if weight is not None
                ]
                module._add_raw_shared_weights_for_unmap(unmap_weights)
                maybe_pageout_mmapped_cpu_weights(unmap_weights)

    def load_weights(self,
                     module: torch.nn.Module,
                     weights: List[Dict],
                     weight_loading_mode: MoEWeightLoadingMode,
                     allow_partial_loading: bool = False):
        if allow_partial_loading:
            if not isinstance(
                    self, (UnquantizedFusedMoEMethod, FP8QDQFusedMoEMethod,
                           DeepSeekFP8BlockScalesFusedMoEMethod,
                           DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm,
                           NVFP4FusedMoEMethod, MXFP8CutlassFusedMoEMethod)):
                raise NotImplementedError(
                    f"Partial loading is not supported for {type(self).__name__}"
                )
        self._check_checkpoint_weights(module, weights, allow_partial_loading)

        additional_kargs = {}
        if "allow_partial_loading" in inspect.getfullargspec(
                self.load_expert_weights_to_dst).args:
            additional_kargs["allow_partial_loading"] = allow_partial_loading

        self.load_expert_weights_to_dst(
            module, weights, weight_loading_mode,
            module.initial_local_expert_ids, module.w3_w1_weight.data,
            module.w2_weight.data,
            module.w3_w1_bias.data if module.bias else None,
            module.w2_bias.data if module.bias else None, **additional_kargs)

        self.load_quant_scales(module, weights)
        if weights:
            module._weights_transformed = False

        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            if getattr(module, 'local_shared_w3_w1_tensors', None) is not None:
                local_shared_w3_w1_tensors = getattr(
                    module, 'local_shared_w3_w1_tensors')
            else:
                local_shared_w3_w1_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w3_w1_weight.data.shape[1:],
                    dtype=module.w3_w1_weight.data.dtype,
                    device='cpu')
                setattr(module, 'local_shared_w3_w1_tensors',
                        local_shared_w3_w1_tensors)
            if getattr(module, 'local_shared_w2_tensors', None) is not None:
                local_shared_w2_tensors = getattr(module,
                                                  'local_shared_w2_tensors')
            else:
                local_shared_w2_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w2_weight.data.shape[1:],
                    dtype=module.w2_weight.data.dtype,
                    device='cpu')
                setattr(module, 'local_shared_w2_tensors',
                        local_shared_w2_tensors)
            if module.bias:
                if getattr(module, 'local_shared_w3_w1_bias_tensors',
                           None) is not None:
                    local_shared_w3_w1_bias_tensors = getattr(
                        module, 'local_shared_w3_w1_bias_tensors')
                else:
                    local_shared_w3_w1_bias_tensors = torch.empty(
                        (len(local_shared_load_expert_ids), ) +
                        module.w3_w1_bias.data.shape[1:],
                        dtype=module.w3_w1_bias.data.dtype,
                        device='cpu')
                    setattr(module, 'local_shared_w3_w1_bias_tensors',
                            local_shared_w3_w1_bias_tensors)
                if getattr(module, 'local_shared_w2_bias_tensors',
                           None) is not None:
                    local_shared_w2_bias_tensors = getattr(
                        module, 'local_shared_w2_bias_tensors')
                else:
                    local_shared_w2_bias_tensors = torch.empty(
                        (len(local_shared_load_expert_ids), ) +
                        module.w2_bias.data.shape[1:],
                        dtype=module.w2_bias.data.dtype,
                        device='cpu')
                    setattr(module, 'local_shared_w2_bias_tensors',
                            local_shared_w2_bias_tensors)
            self.load_expert_weights_to_dst(
                module, weights, weight_loading_mode,
                local_shared_load_expert_ids, local_shared_w3_w1_tensors,
                local_shared_w2_tensors,
                local_shared_w3_w1_bias_tensors if module.bias else None,
                local_shared_w2_bias_tensors if module.bias else None,
                **additional_kargs)

        if not allow_partial_loading:
            self.process_weights_after_loading(module)

            # Finalize shared weights eagerly so each layer's CPU tensors are freed
            # before the next layer is loaded. This prevents accumulation of all
            # layers' shared weight tensors in host memory simultaneously.
            # Partial-loading callers (e.g. RLHF reload) instead rely on
            # ``transform_weights`` to finalize once the loading sequence ends.
            self._finalize_shared_weights(module)

    def _prepare_shared_weights_for_finalization(self, module: torch.nn.Module):
        """Hook for subclasses to transform shared weight tensors before
        they are copied into shared memory and freed.

        Called by ``_finalize_shared_weights`` just before the tensors stored
        as ``local_shared_*`` module attributes are registered with the load
        balancer and written into POSIX shared-memory segments.  Subclasses
        may override this to apply weight transformations (e.g. resmoothing)
        while the tensors are still in private process memory.
        """

    def _finalize_shared_weights(self, module: torch.nn.Module):
        """Register shared weights with the load balancer and copy them into
        shared memory, then delete the private CPU tensor copies.

        Calling this at the end of each layer's ``load_weights`` (rather than
        deferring to ``transform_weights``) prevents all layers' CPU tensors
        from accumulating in host memory simultaneously.  With fewer GPUs per
        node each rank is responsible for more experts, so the accumulated
        private tensors can easily exceed available host memory.

        This method is idempotent: if the per-layer ``local_shared_*`` tensors
        have already been finalized (and deleted), it is a no-op.  This lets
        ``transform_weights`` invoke it as a safety net for callers that pass
        ``allow_partial_loading=True`` (e.g. the RLHF reload path), without
        double-finalizing in the eager path.
        """
        if not self.need_load_shared_weights(module):
            return
        if not hasattr(module, 'local_shared_w3_w1_tensors'):
            return
        self._prepare_shared_weights_for_finalization(module)
        weight_fns = {
            'w3_w1_weight': getattr(module, 'local_shared_w3_w1_tensors'),
            'w2_weight': getattr(module, 'local_shared_w2_tensors')
        }
        delattr(module, 'local_shared_w3_w1_tensors')
        delattr(module, 'local_shared_w2_tensors')
        if module.bias:
            weight_fns.update({
                'w3_w1_bias':
                getattr(module, 'local_shared_w3_w1_bias_tensors'),
                'w2_bias':
                getattr(module, 'local_shared_w2_bias_tensors')
            })
            delattr(module, 'local_shared_w3_w1_bias_tensors')
            delattr(module, 'local_shared_w2_bias_tensors')
        module.register_all_parameter_slot_and_to_fix_weight_fns(weight_fns)
        module.layer_load_balancer.host_tensor_sharer.finalize_layer_weights()

    def transform_weights(self, module: torch.nn.Module) -> None:
        # Safety net for deferred-finalization callers (e.g. RLHF reload, which
        # passes allow_partial_loading=True and so skips the eager per-layer
        # finalization in load_weights).  Idempotent when finalization already
        # ran eagerly.
        self._finalize_shared_weights(module)

    def cache_derived_state(self, module: torch.nn.Module) -> None:
        if hasattr(module,
                   "layer_load_balancer") and module.layer_load_balancer:
            module.layer_load_balancer.set_initial_weight_assignments(
                module.initial_global_assignments)
        # Re-setup quant scales after loading weights as the tensors may have been modified.
        self.setup_quant_scales(module)

    def post_load_weights(self, module: torch.nn.Module) -> None:
        self.transform_weights(module)
        self.cache_derived_state(module)

    def _check_checkpoint_weights(self, module: torch.nn.Module, weights: Dict,
                                  allow_partial_loading: bool) -> None:
        """Refuse a checkpoint bucket this method cannot load.

        ``load_weights`` calls it before it writes anything, so a refused
        bucket leaves the module's weights and scales as they were. Raises
        ``ValueError``; accepts every bucket here.

        Args:
            module: The MoE module being loaded.
            weights: The checkpoint tensors of this bucket.
            allow_partial_loading: Whether the bucket may hold only part of
                each expert.
        """

    def load_quant_scales(self, module: torch.nn.Module, weights: List[Dict]):
        pass

    def process_weights_after_loading(self, module: torch.nn.Module):
        pass

    @abstractmethod
    def setup_quant_scales(self, module: torch.nn.Module):
        raise NotImplementedError

    def apply(self, module: torch.nn.Module, input: torch.Tensor, *args,
              **kwargs) -> torch.Tensor:
        """
        Apply the quantization method to the input tensor.
        This isn't necessary for all quantization methods, but it's useful for
        certain backends that can encapsulate the MoE forward function.
        """
        raise NotImplementedError

    # Helper function
    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False):
        """
        Load w1 and w3 weights for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        # device don't have to be 'cuda', e.g. 'cpu' for online EPLB
        device = dst_w3_w1_weight.device
        if not allow_partial_loading:
            assert w1_weight is not None and w3_weight is not None
        w1_weight_shard = load_weight_shard(
            w1_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w1_weight is not None else None
        w3_weight_shard = load_weight_shard(
            w3_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w3_weight is not None else None

        if w1_weight_shard is not None and w1_weight_shard.shape[0] != 0:
            w1_weight_shard_viewed = w1_weight_shard.contiguous().view(
                dst_w3_w1_weight.dtype)
            if w1_weight_shard_viewed.shape[0] == dst_w3_w1_weight.shape[0]:
                # w3_weight (gate_proj) should be empty for Nemotron-H MoE model.
                dst_w3_w1_weight.copy_(w1_weight_shard_viewed,
                                       non_blocking=True)
            else:
                _, dst_w1_weight = dst_w3_w1_weight.chunk(2, dim=0)
                if w1_weight_shard_viewed.shape[0] == dst_w1_weight.shape[0]:
                    dst_w1_weight.copy_(w1_weight_shard_viewed,
                                        non_blocking=True)
                else:
                    raise ValueError(
                        f"Shape mismatch between w1_weight_shard and dst_w1_weight! w1_weight_shard.shape: {w1_weight_shard_viewed.shape}, dst_w1_weight.shape: {dst_w1_weight.shape}"
                    )
        if w3_weight_shard is not None and w3_weight_shard.shape[0] != 0:
            dst_w3_weight, _ = dst_w3_w1_weight.chunk(2, dim=0)
            dst_w3_weight.copy_(w3_weight_shard.contiguous().view(
                dst_w3_w1_weight.dtype),
                                non_blocking=True)

    # Helper function
    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False):
        """
        Load w2 weight for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        # device don't have to be 'cuda', e.g. 'cpu' for online EPLB
        device = dst_w2_weight.device
        if not allow_partial_loading:
            assert w2_weight is not None
        w2_weight_shard = load_weight_shard(
            w2_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.ROW,
            device=device) if w2_weight is not None else None
        if w2_weight is not None:
            dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                                non_blocking=True)

    def pre_reload_weights(self, module: torch.nn.Module):
        for param_name, metadata in module.rebuild_tensor_metadata.items():
            # Extract meta tensor from metadata dict
            meta_tensor = metadata['meta']
            param = torch.nn.Parameter(torch.empty_like(meta_tensor,
                                                        device="cuda"),
                                       requires_grad=False)
            module.register_parameter(param_name, param)


class UnquantizedFusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.SUPPORTED

    def create_weights(self, module: torch.nn.Module):
        weight_dtype = module.dtype
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.expand_intermediate_size_per_partition,
                              module.hidden_size)
        w2_weight_shape = (
            module.expert_size_per_partition,
            module.hidden_size,
            module.intermediate_size_per_partition,
        )
        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)
        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = tuple()


class BF16CuteDslFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Weight loading for BF16/FP16 CuTE DSL MoE on Rubin (SM107).

    Extends UnquantizedFusedMoEMethod by interleaving FC1 (w3_w1) weights
    for the fused gather + grouped GEMM + SwiGLU kernel. The SwiGLU fusion
    requires gate/up weights to be interleaved with granularity=32 along
    the intermediate dimension (dim=1).
    """

    def load_expert_w3_w1_weight(
        self,
        module: torch.nn.Module,
        w1_weight: torch.Tensor,
        w3_weight: torch.Tensor,
        dst_w3_w1_weight: torch.Tensor,
        allow_partial_loading: bool = False,
    ) -> None:
        super().load_expert_w3_w1_weight(
            module,
            w1_weight,
            w3_weight,
            dst_w3_w1_weight,
            allow_partial_loading,
        )
        # Interleave gate/up weights for GEMM + SwiGLU fusion.
        # Per-expert weight layout after super(): [w3(up), w1(gate)] along dim=0.
        # interleave produces [up_0:32, gate_0:32, up_32:64, gate_32:64, ...].
        w3_w1 = dst_w3_w1_weight.cuda()
        w3_w1_interleaved = interleave_linear_and_gate(w3_w1,
                                                       group_size=32,
                                                       dim=0)
        dst_w3_w1_weight.copy_(w3_w1_interleaved)


class BF16TRTLLMGenFusedMoEMethod(UnquantizedFusedMoEMethod):
    # BlockMajorK uses 128-byte K blocks. BF16 has 2 bytes per element.
    block_k = 64
    use_shuffled_weight = True
    weight_layout = TRTLLM_GEN_WEIGHT_LAYOUT_BLOCK_MAJOR_K
    # One cache for the class, shared by every layer, keyed by shape (and, for
    # w3/w1, by the gated flag).
    _cache_permute_indices: Dict[tuple, torch.Tensor] = {}

    def create_weights(self, module: torch.nn.Module):
        super().create_weights(module)
        module._trtllm_gen_layout_transform_pending = True

    def _get_w3_w1_permute_indices(
            self,
            w3_w1_weight: torch.Tensor,
            is_gated_act_gemm: bool = True) -> torch.Tensor:
        return trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            w3_w1_weight.view(torch.uint8),
            self._cache_permute_indices,
            epilogue_tile_m=128,
            is_gated_act_gemm=is_gated_act_gemm)

    def _get_w2_permute_indices(self, w2_weight: torch.Tensor) -> torch.Tensor:
        return trtllmgen_maybe_get_cached_w2_permute_indices(
            w2_weight.view(torch.uint8),
            self._cache_permute_indices,
            epilogue_tile_m=128)

    def _block_major_k_view(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.dim() != 2:
            raise ValueError(
                f"input_tensor must be 2D for BlockMajorK conversion, got shape={tuple(input_tensor.shape)}"
            )
        m, k = input_tensor.shape
        if k % self.block_k != 0:
            raise ValueError(
                f"K dimension ({k}) must be divisible by block_k ({self.block_k}) for BlockMajorK layout."
            )
        return input_tensor.view(m, k // self.block_k,
                                 self.block_k).permute(1, 0, 2)

    def _kernel_layout_view(self, weight: torch.Tensor,
                            permute_indices: torch.Tensor) -> torch.Tensor:
        """One expert's ``[M, K]`` weight in the kernel layout, as a view.

        Rows are shuffled by ``permute_indices``, then split into BlockMajorK
        (``[K / 64, M, 64]``).
        """
        if self.weight_layout != TRTLLM_GEN_WEIGHT_LAYOUT_BLOCK_MAJOR_K:
            raise ValueError(
                f"Unsupported TRTLLM-Gen BF16 weight_layout={self.weight_layout}"
            )
        return self._block_major_k_view(weight[permute_indices.to(
            weight.device)])

    def _w3_w1_to_kernel_layout(self, module: torch.nn.Module,
                                expert: torch.Tensor) -> torch.Tensor:
        """One expert's w3/w1 ``[M, K]`` in the kernel layout, as a view.

        The single definition of that layout for the first load, an in-place
        refit and the online-EPLB host copies, which must all hold the same
        bytes. A gated activation also reorders the rows for its fused GEMM.
        The permute indices are cached per shape, so a call per expert costs a
        lookup.
        """
        permute_indices = self._get_w3_w1_permute_indices(
            expert, is_gated_act_gemm=module.is_gated_activation)
        return self._kernel_layout_view(expert, permute_indices)

    def _w2_to_kernel_layout(self, expert: torch.Tensor) -> torch.Tensor:
        """One expert's w2 ``[M, K]`` in the kernel layout, as a view. The w2
        counterpart of ``_w3_w1_to_kernel_layout``."""
        return self._kernel_layout_view(expert,
                                        self._get_w2_permute_indices(expert))

    def _use_inplace_refit(self, module: torch.nn.Module) -> bool:
        """Whether a weight reload can write each expert straight into the
        kernel-layout tensors the layer already holds.

        The kernel layout of an expert depends on that expert alone, so it can
        be converted as soon as its tensors arrive. Two cases are not updated
        in place. A layer that is not in the kernel layout yet (no experts on
        this rank, or not finalized yet) has no converted tensors, so the
        reload writes its creation-layout tensors and finalize converts them.
        A gated activation interleaves the w3 and w1 rows of an expert, which
        a partial reload may deliver in different calls, so a gated layer is
        re-created in the creation layout, a second copy of the routed experts
        until finalize.
        """
        metadata = module.rebuild_tensor_metadata
        if "w3_w1_weight" not in metadata or "w2_weight" not in metadata:
            return False
        if module.is_gated_activation:
            logger.info_once(
                "BF16 TRTLLM-Gen MoE weight reload re-creates the routed "
                "experts of a gated layer in the creation layout (a second "
                "copy until finalize): a gated activation interleaves w3 and w1 "
                "of an expert, which a reload may deliver in different calls.",
                key="bf16_trtllm_gen_refit_recreate_gated")
            return False
        return True

    def pre_reload_weights(self, module: torch.nn.Module) -> None:
        """Prepare the expert weights for a reload.

        When ``_use_inplace_refit`` allows it, the kernel-layout tensors
        (``[experts, K / 64, M, 64]``) stay registered: CUDA graphs captured
        their addresses, and ``load_expert_*`` overwrite one expert slot at a
        time, so an expert the reload does not deliver keeps its weights.
        Otherwise the base class re-creates, in its creation shape, every
        tensor that ``rebuild_tensor_metadata`` lists (the expert stacks of a
        converted gated layer; none for a layer not converted yet), and
        ``process_weights_after_loading`` converts the layer again. Experts a
        reload does not deliver into a re-created stack are left
        uninitialized.
        """
        if not self._use_inplace_refit(module):
            super().pre_reload_weights(module)
            return
        for param_name in ("w3_w1_weight", "w2_weight"):
            module.register_parameter(
                param_name, module.rebuild_tensor_metadata[param_name]['param'])

    def _empty_expert_in_creation_layout(self, module: torch.nn.Module,
                                         param_name: str,
                                         device: torch.device) -> torch.Tensor:
        meta = module.rebuild_tensor_metadata[param_name]['meta']
        return torch.empty(meta.shape[1:], dtype=meta.dtype, device=device)

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor | None,
                                 w3_weight: torch.Tensor | None,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False) -> None:
        if dst_w3_w1_weight.dim() == 2:
            # Creation layout [M, K]: the first load, or a re-created layer.
            super().load_expert_w3_w1_weight(module, w1_weight, w3_weight,
                                             dst_w3_w1_weight,
                                             allow_partial_loading)
            return
        # Kernel-layout slot [K / 64, M, 64], kept by pre_reload_weights.
        if module.is_gated_activation and ((w1_weight is None) != (w3_weight
                                                                   is None)):
            # The slot interleaves both halves, so one half alone cannot be
            # written; pre_reload_weights re-creates a gated layer instead.
            raise ValueError(
                "A gated BF16 TRTLLM-Gen MoE layer in the kernel layout needs "
                "w1 and w3 of an expert in one load; call pre_reload_weights() "
                "before a partial reload")
        if w1_weight is None:
            if not allow_partial_loading:
                raise ValueError(
                    "w1_weight is missing for an expert of a BF16 TRTLLM-Gen "
                    "MoE layer, and allow_partial_loading is not set")
            return
        expert = self._empty_expert_in_creation_layout(module, "w3_w1_weight",
                                                       dst_w3_w1_weight.device)
        super().load_expert_w3_w1_weight(module, w1_weight, w3_weight, expert,
                                         allow_partial_loading)
        dst_w3_w1_weight.copy_(self._w3_w1_to_kernel_layout(module, expert))

    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor | None,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False) -> None:
        if dst_w2_weight.dim() == 2:
            # Creation layout [M, K]: the first load, or a re-created layer.
            super().load_expert_w2_weight(module, w2_weight, dst_w2_weight,
                                          allow_partial_loading)
            return
        # Kernel-layout slot [K / 64, M, 64], kept by pre_reload_weights.
        if w2_weight is None:
            if not allow_partial_loading:
                raise ValueError(
                    "w2_weight is missing for an expert of a BF16 TRTLLM-Gen "
                    "MoE layer, and allow_partial_loading is not set")
            return
        expert = self._empty_expert_in_creation_layout(module, "w2_weight",
                                                       dst_w2_weight.device)
        super().load_expert_w2_weight(module, w2_weight, expert,
                                      allow_partial_loading)
        dst_w2_weight.copy_(self._w2_to_kernel_layout(expert))

    def _transform_expert_stacks_for_trtllm_gen(
            self, module: torch.nn.Module, w3_w1: torch.Tensor,
            w2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rewrite stacked expert weights into shuffled BlockMajorK.

        Each expert goes through the per-expert conversion an in-place refit
        uses (``_w3_w1_to_kernel_layout`` / ``_w2_to_kernel_layout``), so the
        two cannot drift apart. An empty stack (a rank that stages no shared
        experts) is returned unchanged.
        """
        if w3_w1.shape[0] == 0 or w2.shape[0] == 0:
            return w3_w1, w2

        # The module's slots live on its GPU; transform there rather than on
        # whatever the current CUDA device happens to be.
        compute_device = module.w3_w1_weight.device

        def transform(weights: torch.Tensor,
                      to_kernel_layout: Callable) -> torch.Tensor:
            # One expert at a time on the GPU: the gather is far cheaper there,
            # while a host-resident stack never needs a device-sized allocation
            # of its own. Each expert returns to the stack's original device.
            return torch.stack([
                to_kernel_layout(expert.to(compute_device)).contiguous().to(
                    weights.device) for expert in weights
            ])

        def w3_w1_to_kernel_layout(expert: torch.Tensor) -> torch.Tensor:
            return self._w3_w1_to_kernel_layout(module, expert)

        return (transform(w3_w1, w3_w1_to_kernel_layout),
                transform(w2, self._w2_to_kernel_layout))

    def process_weights_after_loading(self, module: torch.nn.Module):
        if module.w3_w1_weight.dim() == 4:
            # Already in the kernel layout [experts, K / 64, M, 64], from an
            # earlier conversion or an in-place reload that wrote each
            # delivered expert as it arrived; converting again would shuffle
            # the rows twice.
            return
        if module.w3_w1_weight.numel() == 0 or module.w2_weight.numel() == 0:
            module._trtllm_gen_layout_transform_pending = False
            return

        processed_w3_w1, processed_w2 = self._transform_expert_stacks_for_trtllm_gen(
            module, module.w3_w1_weight.data, module.w2_weight.data)
        replace_parameter_and_save_metadata(module, "w3_w1_weight",
                                            processed_w3_w1,
                                            module.rebuild_tensor_metadata)
        replace_parameter_and_save_metadata(module, "w2_weight", processed_w2,
                                            module.rebuild_tensor_metadata)
        module._trtllm_gen_layout_transform_pending = False

    def _prepare_shared_weights_for_finalization(self, module: torch.nn.Module):
        """Put the online-EPLB host copies in the same layout as the slots.

        A migration copies an expert's host copy into a slot byte for byte, so
        both must hold the same layout. The host copies are staged in the
        layout the slots had when ``load_weights`` ran, the checkpoint's MajorK
        on a first load, and ``process_weights_after_loading`` has rewritten
        the slots into shuffled BlockMajorK since. Like that device transform,
        this goes by rank: a stack of BlockMajorK experts is 4-D, a stack of
        MajorK experts 3-D, so the host copies are never converted twice.
        """
        if module.w3_w1_weight.dim() != 4:
            # The device transform skips empty weights, so the slots are still
            # MajorK and the host copies must stay MajorK as well.
            return
        if module.local_shared_w3_w1_tensors.dim() == 4:
            # Already BlockMajorK, like the slots.
            return
        (module.local_shared_w3_w1_tensors, module.local_shared_w2_tensors) = (
            self._transform_expert_stacks_for_trtllm_gen(
                module, module.local_shared_w3_w1_tensors,
                module.local_shared_w2_tensors))

    def transform_weights(self, module: torch.nn.Module) -> None:
        if getattr(module, "_trtllm_gen_layout_transform_pending", False):
            self.process_weights_after_loading(module)
        super().transform_weights(module)


class UnquantizedMegaMoECuteDslMethod(UnquantizedFusedMoEMethod):
    """BF16 weight lifecycle for the unquantized MegaMoE CuteDSL backend.

    The fused kernel reads its weights in the shapes the unquantized parent
    already registers -- ``w3_w1_weight`` ``(slots, expand_intermediate,
    hidden)`` and ``w2_weight`` ``(slots, hidden, intermediate)``, K
    innermost -- through ``transpose(1, 2)`` views, so unlike
    :class:`NVFP4MegaMoECuteDslMethod` there are no derived ``mega_fc*``
    buffers and the routed weights are not held twice. ``expand_intermediate``
    is ``2 * intermediate`` for a gated activation and ``intermediate`` for
    the non-gated Relu2.

    The one transform is the FC1 row order of a gated activation. The gated
    epilogue reads each warp's 32 TMEM lanes as 16 gate rows followed by 16
    up rows, so the loaded ``[w3 (up) | w1 (gate)]`` rows are regrouped into
    ``[gate16, up16]`` blocks: the permutation
    ``NVFP4MegaMoECuteDslMethod._build_mega_format_buffers`` applies to its
    NVFP4 rows, which ``interleave_gate_and_linear(group_size=16)`` is pinned
    against in test_cutedsl_fc1_weight_layout.py. It runs per expert right
    after the expert is copied in, on the routed weights and the EPLB host
    staging alike, so both hold the kernel layout and dynamic EPLB migrates
    kernel-ready rows. That needs both halves of an expert in one call, hence
    full loading only for a gated activation. Relu2 has one FC1 row per
    feature (w1 alone; w3 is empty), which the kernel reads as loaded, so a
    partial load (an RL weight sync streams experts in buckets) overwrites
    exactly the rows it carries; with no derived buffers, that is a complete
    hot reload (``TrtllmCutedslMegaMoeBf16Impl._hot_reload_refusal``).
    """

    # Rows per gate block and per up block of the gated FC1 epilogue.
    FC1_GATE_UP_INTERLEAVE = 16

    def create_weights(self, module: torch.nn.Module):
        # bf16 is the only operand type of the kernel's kind::f16 mainloop. A
        # None module dtype is read as bf16, as the backend reads it for its
        # output.
        if module.dtype not in (None, torch.bfloat16):
            raise ValueError(
                "UnquantizedMegaMoECuteDslMethod requires bfloat16 weights; "
                f"got dtype={module.dtype}.")
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.expand_intermediate_size_per_partition,
                              module.hidden_size)
        w2_weight_shape = (
            module.expert_size_per_partition,
            module.hidden_size,
            module.intermediate_size_per_partition,
        )
        FusedMoEMethodBase.create_weights(self, module, torch.bfloat16,
                                          w3_w1_weight_shape, w2_weight_shape)
        self.setup_quant_scales(module)

    def load_weights(self,
                     module: torch.nn.Module,
                     weights: List[Dict],
                     weight_loading_mode: MoEWeightLoadingMode,
                     allow_partial_loading: bool = False):
        if allow_partial_loading and module.is_gated_activation:
            raise NotImplementedError(
                "MegaMoE-CuteDSL loads a gated activation's experts whole: the "
                "FC1 gate/up interleave needs both halves of an expert in one "
                "load.")
        super().load_weights(module,
                             weights,
                             weight_loading_mode,
                             allow_partial_loading=allow_partial_loading)

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False):
        super().load_expert_w3_w1_weight(module, w1_weight, w3_weight,
                                         dst_w3_w1_weight,
                                         allow_partial_loading)
        # Gated: [w3 (up) | w1 (gate)] -> [gate16, up16, gate16, up16, ...]
        # along the rows. Relu2's rows are w1's, in the order the kernel
        # reads them. See the class docstring.
        if module.is_gated_activation:
            dst_w3_w1_weight.copy_(
                interleave_gate_and_linear(
                    dst_w3_w1_weight,
                    group_size=self.FC1_GATE_UP_INTERLEAVE,
                    dim=0))


def load_expert_fc31_input_scale_fp8_qdq(w1_input_scale, w3_input_scale,
                                         dst_fc31_input_scale: torch.Tensor):
    if w1_input_scale is not None and w1_input_scale.numel() != 0:
        w1_input_scale = w1_input_scale[...].reshape([])
        dst_fc31_input_scale[0].copy_(w1_input_scale)
    if w3_input_scale is not None and w3_input_scale.numel() != 0:
        w3_input_scale = w3_input_scale[...].reshape([])
        dst_fc31_input_scale[1].copy_(w3_input_scale)


def load_expert_fc2_input_scale_fp8_qdq(w2_input_scale,
                                        dst_fc2_input_scale: torch.Tensor):
    dst_fc2_input_scale.copy_(w2_input_scale[...].reshape([]))


def load_activation_scales_fp8_qdq(module: torch.nn.Module, weights: Dict):
    if not hasattr(module, 'tmp_fc31_input_scale'):
        module.tmp_fc31_input_scale = torch.empty(
            (module.num_experts, 2),
            dtype=torch.float32,
            device=module.fc31_dequant.device)
    tmp_fc31_input_scale = module.tmp_fc31_input_scale
    if not hasattr(module, 'tmp_fc2_input_scale'):
        module.tmp_fc2_input_scale = torch.empty(
            module.num_experts,
            dtype=torch.float32,
            device=module.fc2_dequant.device)
    tmp_fc2_input_scale = module.tmp_fc2_input_scale
    for expert_id in range(module.num_experts):
        if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            w1_input_scale = weights[
                f"{expert_id}.w1.input_scale"] if f"{expert_id}.w1.input_scale" in weights else None
            w3_input_scale = weights[
                f"{expert_id}.w3.input_scale"] if f"{expert_id}.w3.input_scale" in weights else None
            w2_input_scale = weights[
                f"{expert_id}.w2.input_scale"] if f"{expert_id}.w2.input_scale" in weights else None
        elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
            w1_input_scale = weights[
                f"gate_up_proj_input_scale"] if f"gate_up_proj_input_scale" in weights else None
            w3_input_scale = weights[
                f"gate_up_proj_input_scale"] if f"gate_up_proj_input_scale" in weights else None
            w2_input_scale = weights[
                f"down_proj_input_scale"] if f"down_proj_input_scale" in weights else None
        else:
            raise NotImplementedError(
                f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
            )

        if w1_input_scale is not None or w3_input_scale is not None:
            load_expert_fc31_input_scale_fp8_qdq(
                w1_input_scale, w3_input_scale, tmp_fc31_input_scale[expert_id])

        if w2_input_scale is not None:
            load_expert_fc2_input_scale_fp8_qdq(w2_input_scale,
                                                tmp_fc2_input_scale[expert_id])

    return tmp_fc31_input_scale.max(), tmp_fc2_input_scale.max()


def requantize_expert_w3_w1_weight_fp8_qdq(module: torch.nn.Module,
                                           w1_weight_scale, w3_weight_scale,
                                           dst_w3_w1_weight: torch.Tensor):
    w1_weight_scale = w1_weight_scale[...].reshape([])
    w3_weight_scale = w3_weight_scale[...].reshape([])
    max_w3_w1_weight_scale = max(w1_weight_scale, w3_weight_scale)

    split_length = module.expand_intermediate_size_per_partition // 2
    w3_weight = dst_w3_w1_weight.narrow(
        dim=0, start=0, length=split_length).to(dtype=module.dtype)
    w1_weight = dst_w3_w1_weight.narrow(
        dim=0, start=split_length, length=split_length).to(dtype=module.dtype)
    dequant_w3_weight = w3_weight * w3_weight_scale
    dequant_w1_weight = w1_weight * w1_weight_scale
    requant_w3_weight = (dequant_w3_weight / max_w3_w1_weight_scale).to(
        torch.float8_e4m3fn)
    requant_w1_weight = (dequant_w1_weight / max_w3_w1_weight_scale).to(
        torch.float8_e4m3fn)

    dst_w3_w1_weight.narrow(dim=0, start=0,
                            length=split_length).copy_(requant_w3_weight)
    dst_w3_w1_weight.narrow(dim=0, start=split_length,
                            length=split_length).copy_(requant_w1_weight)


class FP8QDQFusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def create_weights(self, module: torch.nn.Module):
        weight_dtype = torch.float8_e4m3fn

        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.expand_intermediate_size_per_partition,
                              module.hidden_size)
        w2_weight_shape = (
            module.expert_size_per_partition,
            module.hidden_size,
            module.intermediate_size_per_partition,
        )
        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)

        fc31_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                    requires_grad=False)
        module.register_parameter("fc31_dequant", fc31_dequant)

        fc2_dequant = nn.Parameter(torch.empty(module.expert_size_per_partition,
                                               dtype=torch.float32),
                                   requires_grad=False)
        module.register_parameter("fc2_dequant", fc2_dequant)

        fc2_quant = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                 requires_grad=False)
        module.register_parameter("fc2_quant", fc2_quant)

        fc31_input_dequant = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                          requires_grad=False)
        module.register_parameter("fc31_input_dequant", fc31_input_dequant)

        self._online_eplb_not_supported(module)

        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesFP8(
            fc1_dequant=module.fc31_dequant,
            fc2_quant=module.fc2_quant,
            fc2_dequant=module.fc2_dequant,
            fc1_input_dequant=module.fc31_input_dequant,
        )

    def load_expert_w3_w1_weight_scale_fp8_qdq(
            self, w1_weight_scale, w3_weight_scale,
            dst_w3_w1_weight_scale: torch.Tensor):
        if w1_weight_scale is not None and w1_weight_scale.numel() != 0:
            w1_weight_scale = w1_weight_scale[...].reshape([])
            dst_w3_w1_weight_scale[0].copy_(w1_weight_scale)
        if w3_weight_scale is not None and w3_weight_scale.numel() != 0:
            w3_weight_scale = w3_weight_scale[...].reshape([])
            dst_w3_w1_weight_scale[1].copy_(w3_weight_scale)

    def load_expert_w2_weight_scale_fp8(self, w2_weight_scale,
                                        dst_w2_weight_scale: torch.Tensor):
        dst_w2_weight_scale.copy_(w2_weight_scale[...].reshape([]))

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Step1: Load input scales.
        load_activation_scales_fp8_qdq(module, weights)

        # Step2: Load weight scales
        if not hasattr(module, 'tmp_w3_w1_weight_scale'):
            module.tmp_w3_w1_weight_scale = torch.empty(
                (module.expert_size_per_partition, 2),
                dtype=torch.float32,
                device=module.fc31_dequant.device)
        if not hasattr(module, 'tmp_w2_weight_scale'):
            module.tmp_w2_weight_scale = torch.empty(
                module.expert_size_per_partition,
                dtype=torch.float32,
                device=module.fc2_dequant.device)
        tmp_w3_w1_weight_scale = module.tmp_w3_w1_weight_scale
        tmp_w2_weight_scale = module.tmp_w2_weight_scale

        for local_slot_id, expert_id in enumerate(
                module.initial_local_expert_ids):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_weight_scale = weights[
                    f"{expert_id}.w1.weight_scale"] if f"{expert_id}.w1.weight_scale" in weights else None
                w3_weight_scale = weights[
                    f"{expert_id}.w3.weight_scale"] if f"{expert_id}.w3.weight_scale" in weights else None
                w2_weight_scale = weights[
                    f"{expert_id}.w2.weight_scale"] if f"{expert_id}.w2.weight_scale" in weights else None
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_weight_scale = weights[
                    f"gate_up_proj_weight_scale"] if f"gate_up_proj_weight_scale" in weights else None
                w3_weight_scale = weights[
                    f"gate_up_proj_weight_scale"] if f"gate_up_proj_weight_scale" in weights else None
                w2_weight_scale = weights[
                    f"down_proj_weight_scale"] if f"down_proj_weight_scale" in weights else None
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            expert_idx = local_slot_id

            if w1_weight_scale is not None or w3_weight_scale is not None:
                self.load_expert_w3_w1_weight_scale_fp8_qdq(
                    w1_weight_scale, w3_weight_scale,
                    tmp_w3_w1_weight_scale[expert_idx])

            if w2_weight_scale is not None:
                self.load_expert_w2_weight_scale_fp8(
                    w2_weight_scale, tmp_w2_weight_scale[expert_idx])

    def process_weights_after_loading(self, module: torch.nn.Module):
        # max_fc31_input_scale is the maximum of all w1 input scales and w3 input scales.
        # It's used to quantize fc31 input inside the MOE op
        max_fc31_input_scale = module.tmp_fc31_input_scale.max()
        # max_fc2_input_scale is the maximum of all w2 input scales.
        max_fc2_input_scale = module.tmp_fc2_input_scale.max()
        # Requantize w3_w1_weight
        for local_slot_id, _ in enumerate(module.initial_local_expert_ids):
            expert_idx = local_slot_id
            requantize_expert_w3_w1_weight_fp8_qdq(
                module, module.tmp_w3_w1_weight_scale[expert_idx][0],
                module.tmp_w3_w1_weight_scale[expert_idx][1],
                module.w3_w1_weight.data[expert_idx])

        # Calculate and store final loaded weights
        max_w3_w1_weight_scale = module.tmp_w3_w1_weight_scale.max(dim=1).values
        module.fc31_dequant.data.copy_(max_w3_w1_weight_scale *
                                       max_fc31_input_scale)
        module.fc2_quant.data.copy_(max_fc2_input_scale.reciprocal())
        module.fc2_dequant.data.copy_(module.tmp_w2_weight_scale *
                                      max_fc2_input_scale)
        module.fc31_input_dequant.data.copy_(max_fc31_input_scale)

        self.setup_quant_scales(module)

        delattr(module, 'tmp_w3_w1_weight_scale')
        delattr(module, 'tmp_w2_weight_scale')
        delattr(module, 'tmp_fc31_input_scale')
        delattr(module, 'tmp_fc2_input_scale')

    def transform_weights(self, module: torch.nn.Module) -> None:
        super().transform_weights(module)

        # Padding weights to meet FP8 GEMM alignment requirements.
        def _maybe_padding_weights(tensor: torch.Tensor, row_alignment: int,
                                   col_alignment: int):
            row_pad_size = (row_alignment - tensor.size(1)) % row_alignment
            col_pad_size = (col_alignment - tensor.size(2)) % col_alignment
            is_padded = row_pad_size != 0 or col_pad_size != 0
            if is_padded:
                return F.pad(tensor, (0, col_pad_size, 0, row_pad_size),
                             mode='constant',
                             value=0), is_padded
            return tensor, is_padded

        if getattr(module, "moe_backend", None) == "CUTLASS":
            cutlass_fp8_row_alignment, cutlass_fp8_col_alignment = 32, 16
            padded_w3_w1_weight, is_padded_w3_w1_weight = _maybe_padding_weights(
                module.w3_w1_weight, cutlass_fp8_row_alignment,
                cutlass_fp8_col_alignment)
            # Use `row_alignment` for `w2_weight.shape[2]` to match the shape of `w3_w1_weight.shape[1]`.
            padded_w2_weight, is_padded_w2_weight = _maybe_padding_weights(
                module.w2_weight, cutlass_fp8_row_alignment,
                cutlass_fp8_row_alignment)
            if is_padded_w3_w1_weight:
                replace_parameter_and_save_metadata(
                    module, "w3_w1_weight",
                    nn.Parameter(padded_w3_w1_weight, requires_grad=False),
                    module.rebuild_tensor_metadata)
            if is_padded_w2_weight:
                replace_parameter_and_save_metadata(
                    module, "w2_weight",
                    nn.Parameter(padded_w2_weight, requires_grad=False),
                    module.rebuild_tensor_metadata)


class DeepSeekFP8BlockScalesFusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.NOT_VERIFIED
    FP8_QUANT_BLOCK_SIZE = 128

    def create_weights(self, module: torch.nn.Module, n_shared_experts=0):
        weight_dtype = torch.float8_e4m3fn

        w3_w1_weight_shape = (module.expert_size_per_partition +
                              n_shared_experts,
                              module.intermediate_size_per_partition * 2,
                              module.hidden_size)
        w2_weight_shape = (
            module.expert_size_per_partition + n_shared_experts,
            module.hidden_size,
            module.intermediate_size_per_partition,
        )
        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)

        cell_div = lambda x, y: (x + y - 1) // y
        w3_w1_weight_scaling_factor = nn.Parameter(torch.empty(
            (module.expert_size_per_partition + n_shared_experts,
             cell_div(module.intermediate_size_per_partition,
                      self.FP8_QUANT_BLOCK_SIZE) * 2,
             cell_div(w3_w1_weight_shape[2], self.FP8_QUANT_BLOCK_SIZE)),
            dtype=torch.float32),
                                                   requires_grad=False)
        module.register_parameter("w3_w1_weight_scaling_factor",
                                  w3_w1_weight_scaling_factor)

        w2_weight_scaling_factor = nn.Parameter(torch.empty(
            (module.expert_size_per_partition + n_shared_experts,
             cell_div(w2_weight_shape[1], self.FP8_QUANT_BLOCK_SIZE),
             cell_div(w2_weight_shape[2], self.FP8_QUANT_BLOCK_SIZE)),
            dtype=torch.float32),
                                                requires_grad=False)
        module.register_parameter("w2_weight_scaling_factor",
                                  w2_weight_scaling_factor)

        self._online_eplb_not_verified(module)

        self.setup_quant_scales(module)

    def load_weights(self,
                     module: torch.nn.Module,
                     weights: List[Dict],
                     weight_loading_mode: MoEWeightLoadingMode,
                     allow_partial_loading: bool = False):
        super().load_weights(module, weights, weight_loading_mode,
                             allow_partial_loading)

    def fuse_shared_expert(self, module: torch.nn.Module,
                           shared_experts: GatedMLP, n_shared_experts: int):
        # Fuse the shared expert(s) into the trailing routed-expert slots
        # (module.expert_size_per_partition + i). On this trtllm-gen FP8 block-scale path the
        # routed-expert weights are stored in plain (non-shuffled) layout, so the shared expert
        # weights are reshaped and copied without any extra layout transform.
        # gate_up_proj stores [gate(w1); up(w3)]; the routed expert tensor stores [w3; w1].
        w1_weight, w3_weight = shared_experts.gate_up_proj.weight.data.chunk(
            2, dim=0)
        w1_weight = w1_weight.view(n_shared_experts,
                                   module.w3_w1_weight.shape[1] // 2,
                                   module.w3_w1_weight.shape[2])
        w3_weight = w3_weight.view(n_shared_experts,
                                   module.w3_w1_weight.shape[1] // 2,
                                   module.w3_w1_weight.shape[2])
        w2_weight = shared_experts.down_proj.weight.view(
            module.w2_weight.shape[1], n_shared_experts,
            module.w2_weight.shape[2]).permute(1, 0, 2).contiguous()

        w1_w3_weight_scale = shared_experts.gate_up_proj.weight_scale.data
        w1_weight_scale, w3_weight_scale = w1_w3_weight_scale.chunk(2, dim=0)
        w1_weight_scale = w1_weight_scale.view(
            n_shared_experts, module.w3_w1_weight_scaling_factor.shape[1] // 2,
            module.w3_w1_weight_scaling_factor.shape[2])
        w3_weight_scale = w3_weight_scale.view(
            n_shared_experts, module.w3_w1_weight_scaling_factor.shape[1] // 2,
            module.w3_w1_weight_scaling_factor.shape[2])
        # down_proj weight_scale is (hidden_blocks, n_shared * intermediate_blocks);
        # the per-expert intermediate blocks are the trailing dim, so split there and
        # move the expert axis to the front (mirrors the w2 weight reshape above).
        w2_weight_scale = shared_experts.down_proj.weight_scale.data.view(
            module.w2_weight_scaling_factor.shape[1], n_shared_experts,
            module.w2_weight_scaling_factor.shape[2]).permute(1, 0,
                                                              2).contiguous()

        for i in range(n_shared_experts):
            slot = module.expert_size_per_partition + i
            # Routed-expert layout is [w3; w1] along dim 0 (see load_expert_w3_w1_weight).
            dst_w3_weight, dst_w1_weight = module.w3_w1_weight[slot].chunk(
                2, dim=0)
            dst_w3_weight.copy_(w3_weight[i].view(dst_w3_weight.dtype),
                                non_blocking=True)
            dst_w1_weight.copy_(w1_weight[i].view(dst_w1_weight.dtype),
                                non_blocking=True)
            module.w2_weight[slot].copy_(w2_weight[i].view(
                module.w2_weight.dtype),
                                         non_blocking=True)

            dst_w3_scale, dst_w1_scale = module.w3_w1_weight_scaling_factor[
                slot].chunk(2, dim=0)
            dst_w3_scale.copy_(w3_weight_scale[i].view(dst_w3_scale.dtype))
            dst_w1_scale.copy_(w1_weight_scale[i].view(dst_w1_scale.dtype))
            module.w2_weight_scaling_factor[slot].copy_(w2_weight_scale[i].view(
                module.w2_weight_scaling_factor.dtype))

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesDeepSeekFP8BlockScales(
            fc_weight_scales=module.w3_w1_weight_scaling_factor,
            proj_weight_scales=module.w2_weight_scaling_factor,
        )

    def load_expert_all_weight_scale_fp8_block_scale(
            self, module: torch.nn.Module, weights: Dict,
            load_expert_ids: List[int], dst_w3_w1_weight_scale: torch.Tensor,
            dst_w2_weight_scale: torch.Tensor, device):
        for local_slot_id, expert_id in enumerate(load_expert_ids):
            if module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w3_scale = weights['gate_up_proj_weight_scale'][
                    expert_id].transpose(0, 1).contiguous(
                    ) if "gate_up_proj_weight_scale" in weights else None
                w2_scale = weights['down_proj_weight_scale'][
                    expert_id].transpose(0, 1).contiguous(
                    ) if "down_proj_weight_scale" in weights else None
                w3_w1_scale_shard = load_weight_shard(w3_scale,
                                                      module.tp_size,
                                                      module.tp_rank,
                                                      TensorParallelMode.COLUMN,
                                                      device=device)
                dst_w3_w1_weight_scale[local_slot_id].copy_(w3_w1_scale_shard)
            elif module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w3_scale = weights[
                    f"{expert_id}.w3.weight_scale_inv"] if f"{expert_id}.w3.weight_scale_inv" in weights else None
                w1_scale = weights[
                    f"{expert_id}.w1.weight_scale_inv"] if f"{expert_id}.w1.weight_scale_inv" in weights else None
                w2_scale = weights[
                    f"{expert_id}.w2.weight_scale_inv"] if f"{expert_id}.w2.weight_scale_inv" in weights else None
                dst_w3_weight_scale, dst_w1_weight_scale = dst_w3_w1_weight_scale[
                    local_slot_id].chunk(2, dim=0)
                assert module.intermediate_size_per_partition % self.FP8_QUANT_BLOCK_SIZE == 0, "For DeepSeekFP8BlockScalesFusedMoEMethod, intermediate_size_per_partition should be divisible by FP8_QUANT_BLOCK_SIZE."
                if w1_scale is not None:
                    w1_scale_shard = load_weight_shard(
                        w1_scale,
                        module.tp_size,
                        module.tp_rank,
                        TensorParallelMode.COLUMN,
                        device=device)
                    dst_w1_weight_scale.copy_(w1_scale_shard)
                if w3_scale is not None:
                    w3_scale_shard = load_weight_shard(
                        w3_scale,
                        module.tp_size,
                        module.tp_rank,
                        TensorParallelMode.COLUMN,
                        device=device)
                    dst_w3_weight_scale.copy_(w3_scale_shard)
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )
            if w2_scale is not None:
                w2_scale_shard = load_weight_shard(w2_scale,
                                                   module.tp_size,
                                                   module.tp_rank,
                                                   TensorParallelMode.ROW,
                                                   device=device)
                dst_w2_weight_scale[local_slot_id].copy_(w2_scale_shard)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        self.load_expert_all_weight_scale_fp8_block_scale(
            module,
            weights,
            module.initial_local_expert_ids,
            module.w3_w1_weight_scaling_factor.data,
            module.w2_weight_scaling_factor.data,
            device=torch.device("cuda"))
        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            if getattr(module, 'local_shared_w3_w1_scale_tensors',
                       None) is not None:
                local_shared_w3_w1_scale_tensors = getattr(
                    module, 'local_shared_w3_w1_scale_tensors')
            else:
                local_shared_w3_w1_scale_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w3_w1_weight_scaling_factor.data.shape[1:],
                    dtype=module.w3_w1_weight_scaling_factor.data.dtype,
                    device='cpu')
                setattr(module, 'local_shared_w3_w1_scale_tensors',
                        local_shared_w3_w1_scale_tensors)
            if getattr(module, 'local_shared_w2_scale_tensors',
                       None) is not None:
                local_shared_w2_scale_tensors = getattr(
                    module, 'local_shared_w2_scale_tensors')
            else:
                local_shared_w2_scale_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w2_weight_scaling_factor.data.shape[1:],
                    dtype=module.w2_weight_scaling_factor.data.dtype,
                    device='cpu')
                setattr(module, 'local_shared_w2_scale_tensors',
                        local_shared_w2_scale_tensors)
            self.load_expert_all_weight_scale_fp8_block_scale(
                module,
                weights,
                local_shared_load_expert_ids,
                local_shared_w3_w1_scale_tensors,
                local_shared_w2_scale_tensors,
                device=torch.device("cpu"))

    def _prepare_shared_weights_for_finalization(self, module: torch.nn.Module):
        weight_fns = {}
        if hasattr(module, 'local_shared_w3_w1_scale_tensors'):
            weight_fns['w3_w1_weight_scaling_factor'] = getattr(
                module, 'local_shared_w3_w1_scale_tensors')
            delattr(module, 'local_shared_w3_w1_scale_tensors')
        if hasattr(module, 'local_shared_w2_scale_tensors'):
            weight_fns['w2_weight_scaling_factor'] = getattr(
                module, 'local_shared_w2_scale_tensors')
            delattr(module, 'local_shared_w2_scale_tensors')
        if weight_fns:
            module.register_all_parameter_slot_and_to_fix_weight_fns(weight_fns)


def resmooth_and_transform_fp8_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resmooth weight/scale to FP8 E8M0 and transform scale to required layout for MoE."""
    resmoothed_weight, resmoothed_scale = resmooth_to_fp8_e8m0(
        weight, weight_scale)
    transformed_scale = transform_sf_into_required_layout(
        resmoothed_scale,
        mn=weight.shape[1],
        k=weight.shape[2],
        recipe=(1, 128, 128),
        num_groups=weight.shape[0],
        is_sfa=False)
    return resmoothed_weight, transformed_scale


class DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm(
        DeepSeekFP8BlockScalesFusedMoEMethod):

    def _needs_e8m0_resmooth(self):
        return is_sm_100f() or is_sm_120f()

    def _prepare_shared_weights_for_finalization(self, module: torch.nn.Module):
        if self._needs_e8m0_resmooth():
            # Resmooth shared experts before registering shared weights
            if self.need_load_shared_weights(module):
                local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
                )
                if getattr(module, 'local_shared_w3_w1_tensors',
                           None) is not None:
                    num_shared_experts = len(local_shared_load_expert_ids)
                    logger.debug(
                        f"Batch resmoothing {num_shared_experts} shared experts"
                    )

                    local_shared_w3_w1_tensors = getattr(
                        module, 'local_shared_w3_w1_tensors')
                    local_shared_w3_w1_scale_tensors = getattr(
                        module, 'local_shared_w3_w1_scale_tensors')
                    local_shared_w2_tensors = getattr(
                        module, 'local_shared_w2_tensors')
                    local_shared_w2_scale_tensors = getattr(
                        module, 'local_shared_w2_scale_tensors')
                    resmoothed_shared_w3_w1_weight, transformed_shared_w3_w1_scale = resmooth_and_transform_fp8_scale(
                        local_shared_w3_w1_tensors,
                        local_shared_w3_w1_scale_tensors)
                    setattr(module, 'local_shared_w3_w1_tensors',
                            resmoothed_shared_w3_w1_weight.cpu())
                    setattr(module, 'local_shared_w3_w1_scale_tensors',
                            transformed_shared_w3_w1_scale.cpu())

                    resmoothed_shared_w2_weight, transformed_shared_w2_scale = resmooth_and_transform_fp8_scale(
                        local_shared_w2_tensors, local_shared_w2_scale_tensors)
                    setattr(module, 'local_shared_w2_tensors',
                            resmoothed_shared_w2_weight.cpu())
                    setattr(module, 'local_shared_w2_scale_tensors',
                            transformed_shared_w2_scale.cpu())
        super()._prepare_shared_weights_for_finalization(module)

    def transform_weights(self, module: torch.nn.Module) -> None:
        super().transform_weights(module)

        if self._needs_e8m0_resmooth():
            logger.debug("Resmoothing FP8 weights in transform_weights")
            resmoothed_w3_w1_weight, transformed_w3_w1_scale = resmooth_and_transform_fp8_scale(
                module.w3_w1_weight, module.w3_w1_weight_scaling_factor)
            module.w3_w1_weight.data.copy_(resmoothed_w3_w1_weight)
            replace_parameter_and_save_metadata(module,
                                                "w3_w1_weight_scaling_factor",
                                                transformed_w3_w1_scale,
                                                module.rebuild_tensor_metadata)

            resmoothed_w2_weight, transformed_w2_scale = resmooth_and_transform_fp8_scale(
                module.w2_weight, module.w2_weight_scaling_factor)
            module.w2_weight.data.copy_(resmoothed_w2_weight)
            replace_parameter_and_save_metadata(module,
                                                "w2_weight_scaling_factor",
                                                transformed_w2_scale,
                                                module.rebuild_tensor_metadata)


class INT8WoqPerChannelFusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def create_weights(self, module: torch.nn.Module):
        module.sm_version = get_sm_version()
        module.sm_version = 80 if module.sm_version >= 90 else module.sm_version
        module.preprocessor = preprocess_weights_for_mixed_gemm

        weight_dtype = torch.int8
        if not module.quant_config.layer_quant_mode.is_int8_weight_only():
            raise NotImplementedError(
                f"Weight Only Quantization currently only supports INT8. Got: {module.quant_config.layer_quant_mode}."
            )

        # The INT8 mixed-GEMM preprocessor packs rows in tiles of 64
        # (preprocess_weights_for_mixed_gemm: rows_per_tile = 128 * 8 //
        # BITS_PER_ELT_A, and BITS_PER_ELT_A = 16 for W8A16). When the per-partition
        # intermediate size is not a multiple of 64 - e.g. moe_intermediate_size
        # = 1856 = 64 * 29 sharded by a power-of-2 tp_size - the sharded rows are not
        # 64-aligned and weight loading fails at TP>1. The FP8/NVFP4/MXFP4/WFP4A16
        # methods round the sharded intermediate up and F.pad; do the same here.
        ALIGN = 64
        inter_padded = ((module.intermediate_size_per_partition + ALIGN - 1) //
                        ALIGN) * ALIGN
        module._int8woq_inter_padded = inter_padded
        # expand_intermediate_size_per_partition is 2*inter (gated) or inter
        # (non-gated); scale the padded width by the same ratio.
        expand_ratio = (module.expand_intermediate_size_per_partition //
                        module.intermediate_size_per_partition)
        expand_padded = inter_padded * expand_ratio

        # notice the weight shape for int8 weight-only is different from the original shape,
        # since the quantized weights have their own layout
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.hidden_size, expand_padded)
        w2_weight_shape = (module.expert_size_per_partition, inter_padded,
                           module.hidden_size)

        fc31_weight_scale = nn.Parameter(
            torch.empty(module.expert_size_per_partition,
                        expand_padded,
                        dtype=module.dtype),
            requires_grad=False)
        module.register_parameter("fc31_weight_scale", fc31_weight_scale)

        fc2_weight_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition,
            module.hidden_size,
            dtype=module.dtype),
                                        requires_grad=False)
        module.register_parameter("fc2_weight_scale", fc2_weight_scale)

        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)

        self._online_eplb_not_supported(module)

        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesINT8WoqPerChannel(
            fc31_weight_scale=module.fc31_weight_scale,
            fc2_weight_scale=module.fc2_weight_scale,
        )

    def load_expert_w3_w1_weight(self, module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor):
        """
        Load w1 and w3 weights for each expert.
        """
        w1_weight_shard = load_weight_shard(w1_weight, module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN)
        # Pad the sharded intermediate rows up to a multiple of 64 (see
        # create_weights); the mixed-GEMM preprocessor requires 64-aligned rows.
        pad = module._int8woq_inter_padded - w1_weight_shard.shape[0]
        if pad:
            w1_weight_shard = F.pad(w1_weight_shard, (0, 0, 0, pad))

        # w3_weight (gate_proj) is empty for non-gated MoE (e.g. Nemotron-H squared-ReLU).
        # Only concatenate the gate projection when present; otherwise the single
        # up-projection fills the (non-doubled) intermediate buffer. The unquantized
        # fused-MoE path handles non-gated experts the same way.
        if w3_weight is not None and w3_weight.numel() > 0:
            w3_weight_shard = load_weight_shard(w3_weight, module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.COLUMN)
            if pad:
                w3_weight_shard = F.pad(w3_weight_shard, (0, 0, 0, pad))
            w31_weight_shard = torch.cat([w3_weight_shard, w1_weight_shard],
                                         dim=0)
        else:
            w31_weight_shard = w1_weight_shard

        weight_dtype = torch.int8

        assert module.dtype in [torch.float16, torch.bfloat16], \
            f"activation dtype should be float16 or bfloat16, got {module.dtype}"
        if not module.quant_config.layer_quant_mode.is_int8_weight_only():
            raise NotImplementedError(
                f"weight dtype should be INT8. Got: {module.quant_config.layer_quant_mode}."
            )
        # preprocess the weights for mixed gemm
        w31_weight_shard = module.preprocessor(w31_weight_shard.T.contiguous(),
                                               weight_dtype, module.dtype,
                                               module.sm_version).contiguous()
        dst_w3_w1_weight.copy_(w31_weight_shard.view(dst_w3_w1_weight.dtype),
                               non_blocking=True)

    def load_expert_w2_weight(self, module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor):
        """
        Load w2 weight for each expert.
        """
        w2_weight_shard = load_weight_shard(w2_weight, module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW)
        # Pad the row-sharded intermediate up to a multiple of 64 (see
        # create_weights) so the mixed-GEMM preprocessor sees 64-aligned rows.
        pad = module._int8woq_inter_padded - w2_weight_shard.shape[1]
        if pad:
            w2_weight_shard = F.pad(w2_weight_shard, (0, pad))

        weight_dtype = torch.int8
        if not module.quant_config.layer_quant_mode.is_int8_weight_only():
            raise NotImplementedError(
                f"Weight Only Quantization currently only supports INT8. Got: {module.quant_config.layer_quant_mode}."
            )

        # preprocess the weights for mixed gemm
        w2_weight_shard = module.preprocessor(w2_weight_shard.T.contiguous(),
                                              weight_dtype, module.dtype,
                                              module.sm_version).contiguous()
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=True)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # fc31 scales. w1 (up_proj) is always present; w3 (gate_proj) is absent
        # for non-gated MoE (e.g. Nemotron-H squared-ReLU). Only concatenate the
        # gate-projection scales when the gate weights are present; otherwise the
        # up-projection scales alone fill the (non-doubled) fc31 scale buffer.
        # Pad each per-channel scale shard to the 64-aligned intermediate size
        # (value=1.0 is inert: the padded weight rows are zero, so 0 * scale = 0;
        # 1.0 merely avoids any downstream reciprocal producing NaN/Inf).
        def _pad_scale(t):
            p = module._int8woq_inter_padded - t.shape[-1]
            return F.pad(t, (0, p), value=1.0) if p else t

        all_w1_scales = [
            _pad_scale(
                load_weight_shard(weights[f"{expert_id}.w1.weight_scale"],
                                  module.tp_size, module.tp_rank,
                                  TensorParallelMode.COLUMN))
            for expert_id in module.initial_local_expert_ids
        ]
        has_w3_scales = all(f"{expert_id}.w3.weight_scale" in weights
                            for expert_id in module.initial_local_expert_ids)
        if module.is_gated_activation and has_w3_scales:
            all_w3_scales = [
                _pad_scale(
                    load_weight_shard(weights[f"{expert_id}.w3.weight_scale"],
                                      module.tp_size, module.tp_rank,
                                      TensorParallelMode.COLUMN))
                for expert_id in module.initial_local_expert_ids
            ]
            w3_w1_scales = torch.cat(
                [torch.stack(all_w3_scales),
                 torch.stack(all_w1_scales)],
                dim=-1)
        else:
            w3_w1_scales = torch.stack(all_w1_scales)
        w3_w1_scales = w3_w1_scales.to(module.dtype)
        module.fc31_weight_scale.data.copy_(w3_w1_scales.contiguous())
        # fc2 scales
        all_w2_scales = [
            load_weight_shard(weights[f"{expert_id}.w2.weight_scale"],
                              module.tp_size, module.tp_rank,
                              TensorParallelMode.ROW)
            for expert_id in module.initial_local_expert_ids
        ]
        w2_scales = torch.stack(all_w2_scales).to(module.dtype)
        module.fc2_weight_scale.data.copy_(w2_scales.contiguous())


class WInt4AFP8FusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def create_weights(self, module: torch.nn.Module):
        module.sm_version = get_sm_version()
        if module.sm_version == 89:
            module.interleave = [1, 1]
        elif module.sm_version == 90:
            module.interleave = []
            for k_shape in [
                    module.hidden_size, module.intermediate_size_per_partition
            ]:
                if k_shape % 512 == 0:
                    module.interleave.append(4)
                elif k_shape % 256 == 0:
                    module.interleave.append(2)
                elif k_shape % 128 == 0:
                    module.interleave.append(1)
                else:
                    raise NotImplementedError(
                        f"K shape is required to be multiple of 128, received {k_shape}."
                    )
        else:
            raise NotImplementedError(
                f"W4AFP8 MoE is unsupported on SM{module.sm_version}.")
        weight_dtype = torch.int8
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.intermediate_size_per_partition * 2,
                              module.hidden_size // 2)
        w2_weight_shape = (module.expert_size_per_partition, module.hidden_size,
                           module.intermediate_size_per_partition // 2)

        # Multiply act with reciprocal of per-channel pre_quant_scale * per-tensor input_scale
        fc31_act_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition,
            module.hidden_size,
            dtype=module.dtype),
                                      requires_grad=False)
        module.register_parameter("fc31_act_scale", fc31_act_scale)

        fc2_act_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition,
            module.intermediate_size_per_partition,
            1,
            dtype=module.dtype),
                                     requires_grad=False)
        module.register_parameter("fc2_act_scale", fc2_act_scale)

        # col parallel
        fc31_weight_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition,
            module.hidden_size // (128 * module.interleave[0]),
            module.intermediate_size_per_partition * 2 * module.interleave[0],
            dtype=module.dtype),
                                         requires_grad=False)
        module.register_parameter("fc31_weight_scale", fc31_weight_scale)

        # row parallel
        fc2_weight_scale = nn.Parameter(
            torch.empty(module.expert_size_per_partition,
                        module.intermediate_size_per_partition //
                        (128 * module.interleave[1]),
                        module.hidden_size * module.interleave[1],
                        dtype=module.dtype),
            requires_grad=False)
        module.register_parameter("fc2_weight_scale", fc2_weight_scale)

        # Multiply W@X with per-tensor weight_scale_2 * per-tensor input_scale.
        fc31_alpha = nn.Parameter(torch.empty(module.expert_size_per_partition,
                                              1,
                                              dtype=torch.float32),
                                  requires_grad=False)
        module.register_parameter("fc31_alpha", fc31_alpha)

        fc2_alpha = nn.Parameter(torch.empty(module.expert_size_per_partition,
                                             1,
                                             dtype=torch.float32),
                                 requires_grad=False)
        module.register_parameter("fc2_alpha", fc2_alpha)

        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)

        self._online_eplb_not_supported(module)

        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesW4A8(
            scale_1_interleaved=module.fc31_weight_scale,
            scale_2_interleaved=module.fc2_weight_scale,
            pre_quant_scale_1=module.fc31_act_scale,
            pre_quant_scale_2=module.fc2_act_scale,
            zero_1=torch.Tensor(),
            zero_2=torch.Tensor(),
            alpha_1=module.fc31_alpha,
            alpha_2=module.fc2_alpha,
        )

    def load_expert_w3_w1_weight(self, module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor):
        """
        Load w1 and w3 weights for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        device = dst_w3_w1_weight.device
        self.device = device

        w1_weight_shard = load_weight_shard(w1_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w3_weight_shard = load_weight_shard(w3_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w31_weight_shard = torch.cat([w3_weight_shard, w1_weight_shard], dim=0)

        packer = torch.ops.trtllm.pack_int8_tensor_to_packed_int4
        unpacker = torch.ops.trtllm.unpack_int4_packed_tensor_to_int8
        # SM89
        if module.sm_version == 89:
            preprocessor = preprocess_weights_for_mixed_gemm

            w31_weight_shard = packer(
                unpacker(w31_weight_shard.cpu()).T.contiguous()).to(
                    w31_weight_shard.device)
            w31_weight_shard = preprocessor(w31_weight_shard, torch.quint4x2,
                                            torch.float8_e4m3fn,
                                            89).view(dst_w3_w1_weight.shape)
        # SM90 ModelOpt quantized weights
        elif module.sm_version == 90 and module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            # Original:  [(N//2)*I4x2, K] which is two int4 elts in output dim packed into one
            # Transpose: [K, (N//2)*I4x2]
            transposed = w31_weight_shard.cpu().T.contiguous()
            # Unpack:    [K, N*I8]
            unpacked = unpacker(transposed.view(torch.int8))
            # Transpose: [N, K*I8]
            transposed = unpacked.T.contiguous()
            # Pack:      [N, (K//2)*I4x2]
            w31_weight_shard = packer(transposed)
        elif module.sm_version == 90 and module.weight_loading_mode == MoEWeightLoadingMode.W4A8_CUSTOM:
            pass
        else:
            raise NotImplementedError(
                f"Unsupported configuration: SM{module.sm_version} and {module.weight_loading_mode}."
            )

        dst_w3_w1_weight.copy_(w31_weight_shard.view(dst_w3_w1_weight.dtype),
                               non_blocking=True)

    def load_expert_w2_weight(self, module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor):
        """
        Load w2 weight for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        device = dst_w2_weight.device
        w2_weight_shard = load_weight_shard(w2_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)

        packer = torch.ops.trtllm.pack_int8_tensor_to_packed_int4
        unpacker = torch.ops.trtllm.unpack_int4_packed_tensor_to_int8
        if module.sm_version == 89:
            preprocessor = preprocess_weights_for_mixed_gemm

            w2_weight_shard = packer(
                unpacker(w2_weight_shard.cpu().contiguous()).T.contiguous()).to(
                    w2_weight_shard.device)
            w2_weight_shard = preprocessor(w2_weight_shard, torch.quint4x2,
                                           torch.float8_e4m3fn,
                                           89).view(dst_w2_weight.shape)
        # SM90 ModelOpt quantized weights
        elif module.sm_version == 90 and module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            # Original:  [(N//2)*I4x2, K] which is two int4 elts in output dim packed into one
            # Transpose: [K, (N//2)*I4x2]
            transposed = w2_weight_shard.cpu().T.contiguous()
            # Unpack:    [K, N*I8]
            unpacked = unpacker(transposed.view(torch.int8))
            # Transpose: [N, K*I8]
            transposed = unpacked.T.contiguous()
            # Pack:      [N, (K//2)*I4x2]
            w2_weight_shard = packer(transposed)
        elif module.sm_version == 90 and module.weight_loading_mode == MoEWeightLoadingMode.W4A8_CUSTOM:
            pass
        else:
            raise NotImplementedError(
                f"Unsupported configuration: SM{module.sm_version} and {module.weight_loading_mode}."
            )
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=True)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        assert self.device.type == "cuda"

        # fc31 scales
        w4a8_custom = module.weight_loading_mode == MoEWeightLoadingMode.W4A8_CUSTOM
        has_pre_quant_scale = (module.sm_version != 90
                               or module.quant_config.pre_quant_scale
                               or 'pre_quant_scale'
                               not in module.quant_config.model_fields_set)
        if w4a8_custom:
            weight_scale_name = "weight_scale_inv"
        else:
            weight_scale_name = "weight_scale"

        assert (len(module.interleave) == 2)

        # Ensure that the input_scale remains aligned across all ranks for W4A8 custom.
        input_scale_expert_ids = module.initial_local_expert_ids if not w4a8_custom else range(
            module.num_experts)
        # fc31 scales
        all_w3_input_scales = [
            load_weight_shard(weights[f"{expert_id}.w3.input_scale"],
                              device=self.device)
            for expert_id in input_scale_expert_ids
        ]
        all_w1_input_scales = [
            load_weight_shard(weights[f"{expert_id}.w1.input_scale"],
                              device=self.device)
            for expert_id in input_scale_expert_ids
        ]
        all_w3_w1_input_scales_max = torch.max(
            torch.stack(all_w3_input_scales),
            torch.stack(all_w1_input_scales)).max()
        if w4a8_custom:
            # In custom W4A8 ckpt, per-tensor input_scale and per-channel pre_quant_scale are fused into input_scale
            module.fc31_act_scale.data.copy_(
                torch.ones_like(module.fc31_act_scale, device=self.device) *
                (1 / all_w3_w1_input_scales_max))
            module.fc31_alpha.data.copy_(
                (torch.ones_like(module.fc31_alpha, device=self.device) *
                 all_w3_w1_input_scales_max).float())
        else:
            all_w3_w1_input_scales_greater = torch.max(
                torch.stack([
                    torch.stack(all_w3_input_scales),
                    torch.stack(all_w1_input_scales)
                ]).to(module.dtype),
                dim=0,
            ).values
            input_scale_reciprocals = 1 / all_w3_w1_input_scales_greater.reshape(
                module.expert_size_per_partition, 1).float()
            if has_pre_quant_scale:
                all_w3_pre_quant_scales = [
                    load_weight_shard(
                        weights[f"{expert_id}.w3.pre_quant_scale"],
                        module.tp_size,
                        module.tp_rank,
                        TensorParallelMode.ROW,
                        device=self.device)
                    for expert_id in module.initial_local_expert_ids
                ]
                all_w1_pre_quant_scales = [
                    load_weight_shard(
                        weights[f"{expert_id}.w1.pre_quant_scale"],
                        module.tp_size,
                        module.tp_rank,
                        TensorParallelMode.ROW,
                        device=self.device)
                    for expert_id in module.initial_local_expert_ids
                ]
                all_w3_w1_pre_quant_scales_greater = torch.max(
                    torch.stack([
                        torch.stack(all_w3_pre_quant_scales),
                        torch.stack(all_w1_pre_quant_scales)
                    ]).to(module.dtype),
                    dim=0,
                ).values
                module.fc31_act_scale.data.copy_(
                    all_w3_w1_pre_quant_scales_greater *
                    input_scale_reciprocals)
            else:
                module.fc31_act_scale.data.copy_(input_scale_reciprocals)
            # In vanilla ckpt (at least from ModelOpt), per-tensor weight_scale_2 is separately stored
            all_w3_weight_scale_2 = [
                load_weight_shard(weights[f"{expert_id}.w3.weight_scale_2"],
                                  device=self.device)
                for expert_id in module.initial_local_expert_ids
            ]
            all_w1_weight_scale_2 = [
                load_weight_shard(weights[f"{expert_id}.w1.weight_scale_2"],
                                  device=self.device)
                for expert_id in module.initial_local_expert_ids
            ]
            all_w3_w1_weight_scale_2 = torch.stack([
                torch.stack(all_w3_weight_scale_2),
                torch.stack(all_w1_weight_scale_2)
            ]).to(module.dtype)
            all_w3_w1_weight_scale_2_greater = torch.max(
                all_w3_w1_weight_scale_2, dim=0).values

            all_w3_w1_weight_scale_2_mul_input_scales = (
                all_w3_w1_weight_scale_2_greater.reshape(
                    module.expert_size_per_partition, 1).float() *
                all_w3_w1_input_scales_greater.reshape(
                    module.expert_size_per_partition, 1).float())
            module.fc31_alpha.data.copy_(
                all_w3_w1_weight_scale_2_mul_input_scales.reshape(
                    module.expert_size_per_partition, 1).float())

        # Per-group weight_scale
        all_w3_scales = [
            load_weight_shard(weights[f"{expert_id}.w3.{weight_scale_name}"],
                              module.tp_size,
                              module.tp_rank,
                              TensorParallelMode.COLUMN,
                              device=self.device)
            for expert_id in module.initial_local_expert_ids
        ]
        all_w1_scales = [
            load_weight_shard(weights[f"{expert_id}.w1.{weight_scale_name}"],
                              module.tp_size,
                              module.tp_rank,
                              TensorParallelMode.COLUMN,
                              device=self.device)
            for expert_id in module.initial_local_expert_ids
        ]
        all_w3_w1_scales = torch.cat(
            [torch.stack(all_w3_scales),
             torch.stack(all_w1_scales)], dim=-2)
        if module.sm_version == 89:
            w3_w1_scales = all_w3_w1_scales.to(torch.float16).view(module.dtype)
        else:
            w3_w1_scales = all_w3_w1_scales.to(torch.bfloat16).view(
                module.dtype)
        if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            w3_w1_scales = w3_w1_scales.permute(1, 2, 0)
            w3_w1_scales /= all_w3_w1_weight_scale_2_greater.reshape(
                module.expert_size_per_partition).float()
            w3_w1_scales = w3_w1_scales.permute(2, 0, 1)

        w3_w1_s_shape = w3_w1_scales.shape
        w3_w1_scales_interleaved = w3_w1_scales.reshape(
            w3_w1_s_shape[0], w3_w1_s_shape[1],
            (w3_w1_s_shape[2] // module.interleave[0]), module.interleave[0])
        w3_w1_scales_interleaved = w3_w1_scales_interleaved.permute(0, 2, 1, 3)
        w3_w1_scales_interleaved = w3_w1_scales_interleaved.reshape(
            w3_w1_s_shape[0], w3_w1_s_shape[2] // module.interleave[0],
            w3_w1_s_shape[1] * module.interleave[0])
        module.fc31_weight_scale.data.copy_(
            w3_w1_scales_interleaved.contiguous())

        # fc2 scales
        all_w2_input_scales = [
            load_weight_shard(weights[f"{expert_id}.w2.input_scale"],
                              device=self.device)
            for expert_id in module.initial_local_expert_ids
        ]
        all_w2_input_scales_max = torch.stack(all_w2_input_scales).to(
            module.dtype).max()

        if w4a8_custom:
            # In custom W4A8 ckpt, per-tensor input_scale and per-channel pre_quant_scale are fused into input_scale
            module.fc2_act_scale.data.copy_(
                torch.ones_like(module.fc2_act_scale, device=self.device) *
                (1 / all_w2_input_scales_max))
            # In custom W4A8 ckpt, per-tensor weight_scale_2 is fused into alpha
            module.fc2_alpha.data.copy_(
                (torch.ones_like(module.fc2_alpha, device=self.device) *
                 all_w2_input_scales_max).float())
        else:
            all_w2_input_scales = torch.stack(all_w2_input_scales).to(
                module.dtype)
            input_scale_reciprocals = 1 / all_w2_input_scales.reshape(
                module.expert_size_per_partition, 1, 1).float()
            if has_pre_quant_scale:
                all_w2_pre_quant_scales = [
                    load_weight_shard(
                        weights[f"{expert_id}.w2.pre_quant_scale"],
                        module.tp_size,
                        module.tp_rank,
                        TensorParallelMode.COLUMN,
                        device=self.device)
                    for expert_id in module.initial_local_expert_ids
                ]
                all_w2_pre_quant_scales = torch.stack(
                    all_w2_pre_quant_scales).to(module.dtype)
                module.fc2_act_scale.data.copy_(
                    all_w2_pre_quant_scales.unsqueeze(-1) *
                    input_scale_reciprocals)
            else:
                module.fc2_act_scale.data.copy_(input_scale_reciprocals)
            # In vanilla ckpt (at least from ModelOpt), per-tensor weight_scale_2 is separately stored
            all_w2_weight_scale_2 = [
                load_weight_shard(weights[f"{expert_id}.w2.weight_scale_2"],
                                  device=self.device)
                for expert_id in module.initial_local_expert_ids
            ]
            all_w2_weight_scale_2 = torch.stack(all_w2_weight_scale_2).to(
                module.dtype)
            all_w2_weight_scale_2_mul_input_scales = (
                all_w2_weight_scale_2.reshape(module.expert_size_per_partition,
                                              1) *
                all_w2_input_scales.reshape(module.expert_size_per_partition,
                                            1))
            module.fc2_alpha.data.copy_(all_w2_weight_scale_2_mul_input_scales)

        # Per-group weight_scale
        all_w2_scales = [
            load_weight_shard(weights[f"{expert_id}.w2.{weight_scale_name}"],
                              module.tp_size,
                              module.tp_rank,
                              TensorParallelMode.ROW,
                              device=self.device)
            for expert_id in module.initial_local_expert_ids
        ]
        if module.sm_version == 89:
            w2_scales = torch.stack(all_w2_scales).to(torch.float16).view(
                module.dtype)
        else:
            w2_scales = torch.stack(all_w2_scales).to(torch.bfloat16).view(
                module.dtype)

        if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            w2_scales = w2_scales.permute(1, 2, 0)
            all_w2_weight_scale_2 = all_w2_weight_scale_2.reshape(
                module.expert_size_per_partition)
            w2_scales /= (all_w2_weight_scale_2.float())
            w2_scales = w2_scales.permute(2, 0, 1)
        w2_s_shape = w2_scales.shape
        w2_scales_interleaved = w2_scales.reshape(
            w2_s_shape[0], w2_s_shape[1],
            (w2_s_shape[2] // module.interleave[1]), module.interleave[1])
        w2_scales_interleaved = w2_scales_interleaved.permute(0, 2, 1, 3)
        w2_scales_interleaved = w2_scales_interleaved.reshape(
            w2_s_shape[0], w2_s_shape[2] // module.interleave[1],
            w2_s_shape[1] * module.interleave[1])
        module.fc2_weight_scale.data.copy_(w2_scales_interleaved.contiguous())


class WFP4A16FusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    group_size = 32

    def create_weights(self, module: torch.nn.Module):
        module.sm_version = get_sm_version()
        if module.sm_version == 90:
            module.interleave = []
            for k_shape in [
                    module.hidden_size, module.intermediate_size_per_partition
            ]:
                module.interleave.append(128 // self.group_size)
        else:
            raise NotImplementedError(
                f"WFP4A16 MoE is unsupported on SM{module.sm_version}.")
        weight_dtype = torch.uint8
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.intermediate_size_per_partition * 2,
                              module.hidden_size // 2)
        w2_weight_shape = (module.expert_size_per_partition, module.hidden_size,
                           module.intermediate_size_per_partition // 2)

        # col parallel
        assert module.hidden_size % (self.group_size *
                                     module.interleave[0]) == 0
        scale_dtype = torch.uint8
        fc31_weight_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition,
            module.hidden_size // (self.group_size * module.interleave[0]),
            module.intermediate_size_per_partition * 2 * module.interleave[0],
            dtype=scale_dtype),
                                         requires_grad=False)
        module.register_parameter("fc31_weight_scale", fc31_weight_scale)

        # row parallel
        assert module.intermediate_size_per_partition % (
            self.group_size * module.interleave[1]) == 0
        fc2_weight_scale = nn.Parameter(
            torch.empty(module.expert_size_per_partition,
                        module.intermediate_size_per_partition //
                        (self.group_size * module.interleave[1]),
                        module.hidden_size * module.interleave[1],
                        dtype=scale_dtype),
            requires_grad=False)
        module.register_parameter("fc2_weight_scale", fc2_weight_scale)

        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape)

        self._online_eplb_not_supported(module)

        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesW4A16MXFP4(
            scale_1_interleaved=module.fc31_weight_scale,
            scale_2_interleaved=module.fc2_weight_scale)

    def load_expert_w3_w1_weight(self, module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor):
        """
        Load w1 and w3 weights for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        device = dst_w3_w1_weight.device
        w1_weight_shard = load_weight_shard(w1_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w3_weight_shard = load_weight_shard(w3_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)

        pad_size_inter = module.intermediate_size_per_partition - w3_weight_shard.shape[
            0]
        if w3_weight_shard.ndim == 2:
            pad_size_hidden = module.hidden_size // 2 - w3_weight_shard.shape[1]
            pad_shape = (0, pad_size_hidden, 0, pad_size_inter)
        elif w3_weight_shard.ndim == 1:
            pad_shape = (0, pad_size_inter)
        else:
            raise NotImplementedError(
                f"Invalid shape of w1_weight_shard {w1_weight_shard.shape} and w3_weight_shard {w1_weight_shard.shape}"
            )

        w1_weight_shard = torch.nn.functional.pad(w1_weight_shard, pad_shape)
        w3_weight_shard = torch.nn.functional.pad(w3_weight_shard, pad_shape)

        w31_weight_shard = torch.cat([w3_weight_shard, w1_weight_shard], dim=0)

        dst_w3_w1_weight.copy_(w31_weight_shard.view(dst_w3_w1_weight.dtype),
                               non_blocking=True)

    def load_expert_w2_weight(self, module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor):
        """
        Load w2 weight for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        device = dst_w2_weight.device
        w2_weight_shard = load_weight_shard(w2_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)

        pad_size_hidden = module.hidden_size - w2_weight_shard.shape[0]
        if w2_weight_shard.ndim == 2:
            pad_size_inter = module.intermediate_size_per_partition // 2 - w2_weight_shard.shape[
                1]
            pad_shape = (0, pad_size_inter, 0, pad_size_hidden)
        elif w2_weight_shard.ndim == 1:
            pad_shape = (0, pad_size_hidden)
        else:
            raise NotImplementedError(
                f"Invalid shape of w2_weight_shard {w2_weight_shard.shape}")

        w2_weight_shard = torch.nn.functional.pad(w2_weight_shard, pad_shape)
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=True)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        device = module.fc31_weight_scale.data.device

        # fc31 scales
        assert (len(module.interleave) == 2)

        all_w3_scales = []
        all_w1_scales = []
        for expert_id in module.initial_local_expert_ids:
            w3_scale_shard = load_weight_shard(
                weights[f"{expert_id}.w3.weight_scale_inv"],
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.COLUMN,
                device=device)
            w1_scale_shard = load_weight_shard(
                weights[f"{expert_id}.w1.weight_scale_inv"],
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.COLUMN,
                device=device)

            pad_size_hidden = module.hidden_size // self.group_size - w3_scale_shard.shape[
                1]
            pad_size_inter = module.intermediate_size_per_partition - w3_scale_shard.shape[
                0]
            w3_scale_shard = torch.nn.functional.pad(
                w3_scale_shard, (0, pad_size_hidden, 0, pad_size_inter))
            w1_scale_shard = torch.nn.functional.pad(
                w1_scale_shard, (0, pad_size_hidden, 0, pad_size_inter))

            all_w3_scales.append(w3_scale_shard)
            all_w1_scales.append(w1_scale_shard)

        all_w3_w1_scales = torch.cat(
            [torch.stack(all_w3_scales),
             torch.stack(all_w1_scales)], dim=-2)

        w3_w1_scales = all_w3_w1_scales.to(torch.bfloat16)
        w3_w1_s_shape = w3_w1_scales.shape
        w3_w1_scales_interleaved = w3_w1_scales.reshape(
            w3_w1_s_shape[0], w3_w1_s_shape[1],
            (w3_w1_s_shape[2] // module.interleave[0]), module.interleave[0])
        w3_w1_scales_interleaved = w3_w1_scales_interleaved.permute(0, 2, 1, 3)
        w3_w1_scales_interleaved = w3_w1_scales_interleaved.reshape(
            w3_w1_s_shape[0], w3_w1_s_shape[2] // module.interleave[0],
            w3_w1_s_shape[1] * module.interleave[0])
        module.fc31_weight_scale.data.copy_(
            w3_w1_scales_interleaved.contiguous())

        # fc2 scales
        all_w2_scales = []
        for expert_id in module.initial_local_expert_ids:
            w2_scales_shard = load_weight_shard(
                weights[f"{expert_id}.w2.weight_scale_inv"],
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.ROW,
                device=device)
            pad_size_hidden = module.hidden_size - w2_scales_shard.shape[0]
            pad_size_inter = module.intermediate_size_per_partition // self.group_size - w2_scales_shard.shape[
                1]
            w2_scales_shard = torch.nn.functional.pad(
                w2_scales_shard, (0, pad_size_inter, 0, pad_size_hidden))
            all_w2_scales.append(w2_scales_shard)

        w2_scales = torch.stack(all_w2_scales).to(torch.bfloat16)
        w2_s_shape = w2_scales.shape
        w2_scales_interleaved = w2_scales.reshape(
            w2_s_shape[0], w2_s_shape[1],
            (w2_s_shape[2] // module.interleave[1]), module.interleave[1])
        w2_scales_interleaved = w2_scales_interleaved.permute(0, 2, 1, 3)
        w2_scales_interleaved = w2_scales_interleaved.reshape(
            w2_s_shape[0], w2_s_shape[2] // module.interleave[1],
            w2_s_shape[1] * module.interleave[1])
        module.fc2_weight_scale.data.copy_(w2_scales_interleaved.contiguous())


class NVFP4FusedMoEMethod(FusedMoEMethodBase):
    """
    Base class for NVFP4 fused MoE methods for all backends.
    """
    eplb_support_status = EplbSupportStatus.SUPPORTED
    quantizes_nvfp4_activations = True

    # Whether raw per-expert block-scale staging is an EPLB migration
    # target. Children that migrate derived formats and free the raw
    # sources (MegaMoE-CuteDSL) set this False.
    _eplb_migrate_raw_block_scales = True

    def get_weights_shapes(self, module: torch.nn.Module, weight_vec_size: int,
                           block_scales_vec_size: int):
        # Divide by 16 because we use int64 to pack 16 fp4 values
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.expand_intermediate_size_per_partition,
                              module.hidden_size // weight_vec_size)
        w2_weight_shape = (module.expert_size_per_partition, module.hidden_size,
                           module.intermediate_size_per_partition //
                           weight_vec_size)

        w3_w1_weight_scale_shape = (
            module.expert_size_per_partition,
            module.expand_intermediate_size_per_partition, module.hidden_size //
            module.scaling_vector_size // block_scales_vec_size)
        w2_weight_scale_shape = (module.expert_size_per_partition,
                                 module.hidden_size,
                                 module.intermediate_size_per_partition //
                                 module.scaling_vector_size //
                                 block_scales_vec_size)

        if module.bias:
            w3_w1_bias_shape = (module.expert_size_per_partition,
                                module.expand_intermediate_size_per_partition)
            w2_bias_shape = (module.expert_size_per_partition,
                             module.hidden_size)
        else:
            w3_w1_bias_shape = None
            w2_bias_shape = None

        return (w3_w1_weight_shape, w2_weight_shape, w3_w1_bias_shape,
                w2_bias_shape, w3_w1_weight_scale_shape, w2_weight_scale_shape)

    def create_weights(self,
                       module: torch.nn.Module,
                       weight_dtype: torch.dtype,
                       weight_vec_size: int,
                       block_scales_dtype: torch.dtype,
                       block_scales_vec_size: int,
                       scaling_vector_size: int = 16,
                       bias_dtype: Optional[torch.dtype] = None) -> None:
        # W4A8_NVFP4_FP8 uses a backend-fixed width of 32, independent of
        # QuantConfig.group_size. Only these algorithms declare an NVFP4 width.
        if module.quant_config is not None and module.quant_config.quant_algo in (
                QuantAlgo.NVFP4, QuantAlgo.NVFP4_ARC, QuantAlgo.W4A16_NVFP4):
            declared_scaling_vector_size = nvfp4_scaling_vector_size(
                module.quant_config)
            if declared_scaling_vector_size != scaling_vector_size:
                raise NotImplementedError(
                    f"{type(self).__name__} supports {scaling_vector_size}-element "
                    "NVFP4 scale blocks, but the checkpoint declares group_size="
                    f"{declared_scaling_vector_size}; wider blocks are only "
                    "supported by the dense W4A16_NVFP4 Linear path.")
        from ...locality_domain_utils import get_current_locality_domain
        is_locality_domain_weights = get_current_locality_domain() is not None
        locality_domain_factor = 2 if is_locality_domain_weights else 1
        device = torch.device('cuda') if is_locality_domain_weights else None

        module.scaling_vector_size = scaling_vector_size

        (w3_w1_weight_shape, w2_weight_shape, w3_w1_bias_shape, w2_bias_shape,
         w3_w1_weight_scale_shape,
         w2_weight_scale_shape) = self.get_weights_shapes(
             module, weight_vec_size, block_scales_vec_size)

        # Apply locality_domain_factor to divide weight and scale shapes
        if locality_domain_factor > 1:
            w3_w1_weight_shape = (w3_w1_weight_shape[0],
                                  w3_w1_weight_shape[1] //
                                  locality_domain_factor, w3_w1_weight_shape[2])
            w2_weight_shape = (w2_weight_shape[0],
                               w2_weight_shape[1] // locality_domain_factor,
                               w2_weight_shape[2])
            w3_w1_weight_scale_shape = (w3_w1_weight_scale_shape[0],
                                        w3_w1_weight_scale_shape[1] //
                                        locality_domain_factor,
                                        w3_w1_weight_scale_shape[2])
            w2_weight_scale_shape = (w2_weight_scale_shape[0],
                                     w2_weight_scale_shape[1] //
                                     locality_domain_factor,
                                     w2_weight_scale_shape[2])

        # Divide by 4 because we use int32 to pack 4 fp8 values
        # column parallel
        w3_w1_weight_scale = nn.Parameter(torch.ones(w3_w1_weight_scale_shape,
                                                     dtype=block_scales_dtype,
                                                     device=device),
                                          requires_grad=False)
        module.register_parameter("w3_w1_weight_scale", w3_w1_weight_scale)

        # row parallel
        w2_weight_scale = nn.Parameter(torch.ones(w2_weight_scale_shape,
                                                  dtype=block_scales_dtype,
                                                  device=device),
                                       requires_grad=False)
        module.register_parameter("w2_weight_scale", w2_weight_scale)

        fc31_input_scale = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                        requires_grad=False)
        module.register_parameter("fc31_input_scale", fc31_input_scale)

        fc2_input_scale = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.register_parameter("fc2_input_scale", fc2_input_scale)

        fc31_alpha = nn.Parameter(torch.ones(module.expert_size_per_partition,
                                             dtype=torch.float32),
                                  requires_grad=False)
        module.register_parameter("fc31_alpha", fc31_alpha)

        fc2_alpha = nn.Parameter(torch.ones(module.expert_size_per_partition,
                                            dtype=torch.float32),
                                 requires_grad=False)
        module.register_parameter("fc2_alpha", fc2_alpha)

        # Per-expert weight_scale_2 is only needed for dynamic quantization.
        if getattr(module, 'force_dynamic_quantization', False):
            fc31_weight_scale_2 = nn.Parameter(torch.ones(
                module.expert_size_per_partition, dtype=torch.float32),
                                               requires_grad=False)
            module.register_parameter("fc31_weight_scale_2",
                                      fc31_weight_scale_2)

            fc2_weight_scale_2 = nn.Parameter(torch.ones(
                module.expert_size_per_partition, dtype=torch.float32),
                                              requires_grad=False)
            module.register_parameter("fc2_weight_scale_2", fc2_weight_scale_2)

        # Optional per-channel act scale for NVFP4_AWQ (pre_quant_scale support)
        # This will be initialized in load_quant_scales if pre_quant_scale exists
        module.register_parameter("fc31_act_scale", None)

        super().create_weights(module,
                               weight_dtype,
                               w3_w1_weight_shape=w3_w1_weight_shape,
                               w2_weight_shape=w2_weight_shape,
                               w3_w1_bias_shape=w3_w1_bias_shape,
                               w2_bias_shape=w2_bias_shape,
                               bias_dtype=bias_dtype)

        self.setup_quant_scales(module)

    @abstractmethod
    def load_expert_w3_w1_weight_scale_nvfp4(
            self, module: torch.nn.Module, w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor):
        pass

    @abstractmethod
    def load_expert_w2_weight_scale_nvfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        pass

    def load_expert_fc31_input_scale_nvfp4(self, w1_input_scale, w3_input_scale,
                                           dst_fc31_input_scale: torch.Tensor):
        w1_input_scale = w1_input_scale[...].reshape([])
        w3_input_scale = w3_input_scale[...].reshape([])
        assert torch.allclose(
            w1_input_scale, w3_input_scale), "w1_input_scale != w3_input_scale"
        dst_fc31_input_scale.copy_(w1_input_scale)

    def load_expert_fc2_input_scale_nvfp4(self, w2_input_scale,
                                          dst_fc2_input_scale: torch.Tensor):
        dst_fc2_input_scale.copy_(w2_input_scale[...].reshape([]))

    def load_expert_fc31_alpha_nvfp4(self, w1_weight_scale_2, w3_weight_scale_2,
                                     final_fc31_input_scale: torch.Tensor,
                                     dst_fc31_alpha: torch.Tensor):
        w1_weight_scale_2 = w1_weight_scale_2[...].reshape([])
        w3_weight_scale_2 = w3_weight_scale_2[...].reshape([])
        assert torch.allclose(
            w1_weight_scale_2,
            w3_weight_scale_2), "w1_weight_scale_2 != w3_weight_scale_2"

        w3_w1_weight_scale_2 = 1.0 / w1_weight_scale_2
        dst_fc31_alpha.copy_(1.0 /
                             (final_fc31_input_scale * w3_w1_weight_scale_2))

    def load_expert_fc2_alpha_nvfp4(self, w2_weight_scale_2,
                                    final_fc2_input_scale: torch.Tensor,
                                    dst_w2_alpha: torch.Tensor):
        w2_weight_scale_2 = 1.0 / w2_weight_scale_2[...].reshape([])
        dst_w2_alpha.copy_(1.0 / (final_fc2_input_scale * w2_weight_scale_2))

    def _get_fc2_alpha_input_scale(
        self,
        module: torch.nn.Module,
        local_slot_id: int,
        expert_id: int,
    ) -> torch.Tensor:
        """Return the reciprocal/global-scale input scale used for fc2 alpha.

        Most NVFP4 backends quantize the FC2 input with one layer-level
        ``module.fc2_input_scale`` scalar. Backends whose kernels support and
        produce per-expert FC2-input quantization can override this hook.
        """
        del local_slot_id, expert_id
        return module.fc2_input_scale.data

    def prepare_streaming_expert_load(self, module: torch.nn.Module) -> None:
        """Pre-create every staging container ``load_streaming_nvfp4_expert``
        mutates, before any loader thread starts.

        The whole-checkpoint path creates these lazily with
        ``if not hasattr(module, ...)`` / ``getattr(module, ..., {})``, which is
        a read-modify-write and therefore loses entries when a model streams
        experts from several threads. Creating them up front keeps the
        per-expert mutations to ``dict.__setitem__`` / ``set.add``, which are
        atomic.
        """
        module.tmp_raw_input_scales = {}
        module.tmp_weight_scale_2 = {}
        # Created unconditionally even though only an NVFP4_AWQ / NVFP4_ARC
        # checkpoint fills it: whether this checkpoint carries a pre-quant
        # scale is not known until the first expert arrives, by which time
        # several loader threads are already running.
        module.tmp_pre_quant_scales = {}
        module._streamed_expert_slots = set()

    def _finalize_staged_w3_w1_expert(
        self,
        module: torch.nn.Module,
        local_slot_id: int,
        weight_resolver: Callable[[Dict[str, torch.Tensor]], None],
        weight_scale_resolver: Callable[[Dict[str, torch.Tensor]], None],
    ) -> None:
        """Drain one expert's staged w3/w1 weights and block scales."""
        # The key must be built exactly as the staging site builds it. The two
        # sites do not agree on the accessor -- the weight one uses
        # untyped_storage(), the scale one the deprecated storage() -- so
        # mirror each rather than assume they return the same address.
        for attr, dst_base, resolve in (
            ('tmp_cutlass_w3_w1_weights', lambda: module.w3_w1_weight.data[
                local_slot_id].untyped_storage().data_ptr(), weight_resolver),
            ('tmp_cutlass_w3_w1_weight_scales',
             lambda: module.w3_w1_weight_scale.data[local_slot_id].storage(
             ).data_ptr(), weight_scale_resolver),
        ):
            staged = getattr(module, attr, None)
            if not staged:
                continue
            entry = staged.pop((dst_base(), local_slot_id), None)
            if entry is not None:
                resolve(entry)

    def finalize_streamed_expert(self, module: torch.nn.Module,
                                 local_slot_id: int) -> None:
        """Resolve any per-expert staging left by ``load_streaming_nvfp4_expert``.

        No-op by default: a backend that writes straight through to its
        destination has nothing to drain. Backends that stage (the Cutlass
        child, and MegaMoE CuteDSL) override this so a streaming loader does
        not accumulate a second copy of the routed-expert weights.
        """

    def load_streaming_nvfp4_expert(
        self,
        module: torch.nn.Module,
        *,
        global_expert_id: int,
        local_slot_id: int,
        w1_weight: torch.Tensor,
        w1_weight_scale: torch.Tensor,
        w1_weight_scale_2: torch.Tensor,
        w1_input_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w2_weight_scale_2: torch.Tensor,
        w2_input_scale: torch.Tensor,
        w3_weight: torch.Tensor,
        w3_weight_scale: torch.Tensor,
        w3_weight_scale_2: torch.Tensor,
        w3_input_scale: torch.Tensor,
        w1_pre_quant_scale: Optional[torch.Tensor] = None,
        w3_pre_quant_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """Load one NVFP4 checkpoint expert into a local slot.

        Per-expert counterpart of the ``load_weights`` /
        ``load_quant_scales`` pair, for models whose checkpoint is too large to
        keep mapped while the whole layer loads. It calls exactly the same
        primitives on exactly the same destinations and leaves the same staging
        state behind, so ``process_weights_after_loading`` finalizes a streamed
        layer and a whole-checkpoint layer identically.

        ``prepare_streaming_expert_load`` must have run first, and
        ``module.process_weights_after_loading()`` must run once the layer's
        last slot is in — nothing else calls it on this path.

        ``w1_pre_quant_scale`` / ``w3_pre_quant_scale`` are the per-channel
        pre-quant scale an NVFP4_AWQ / NVFP4_ARC checkpoint carries and a plain
        NVFP4 one does not; passing them stages them exactly as
        ``load_quant_scales`` does, so ``_finalize_pre_quant_scales`` lands the
        same ``fc31_act_scale`` on either path. Leaving them out of such a
        checkpoint's load is silently wrong rather than merely unoptimized: the
        activation would be quantized unsmoothed against an ``input_scale``
        calibrated on ``x * pre_quant_scale``.

        One deliberate difference from ``load_quant_scales``: it reduces the
        activation ``input_scale`` over every expert in the checkpoint, whereas
        a streaming caller only ever holds its own rank's experts, so the
        reduction is over the rank-local slice. The two agree only while
        ``input_scale`` is uniform across experts — which is what a
        static-activation-scale checkpoint (e.g. ``nvidia/Kimi-K3-NVFP4``, all
        1.0) gives. A checkpoint with genuinely per-expert activation scales
        would make expert-parallel ranks disagree, so such a checkpoint needs a
        cross-rank reduction added here first.
        """
        if not 0 <= local_slot_id < module.expert_size_per_partition:
            raise IndexError(f"local_slot_id={local_slot_id} is outside "
                             f"[0, {module.expert_size_per_partition}).")
        expected_expert_id = module.initial_local_expert_ids[local_slot_id]
        if global_expert_id != expected_expert_id:
            raise ValueError(
                f"local slot {local_slot_id} expects global expert "
                f"{expected_expert_id}, got {global_expert_id}.")
        if not hasattr(module, "_streamed_expert_slots"):
            raise RuntimeError(
                "prepare_streaming_expert_load() must run before "
                "load_streaming_nvfp4_expert().")
        if local_slot_id in module._streamed_expert_slots:
            raise ValueError(
                f"NVFP4 local slot {local_slot_id} was loaded twice.")

        for name, value in (("w1_weight", w1_weight), ("w2_weight", w2_weight),
                            ("w3_weight", w3_weight)):
            if value.dtype != torch.uint8:
                raise TypeError(f"{name} must contain packed NVFP4 uint8 data, "
                                f"got {value.dtype}.")

        has_pre_quant_scale = (w1_pre_quant_scale is not None
                               or w3_pre_quant_scale is not None)
        if has_pre_quant_scale:
            if w1_pre_quant_scale is None or w3_pre_quant_scale is None:
                raise ValueError(
                    "w1_pre_quant_scale and w3_pre_quant_scale must be loaded "
                    "together; fc31_act_scale is their elementwise maximum.")
            if not module.is_gated_activation:
                raise ValueError(
                    "pre_quant_scale (NVFP4_AWQ / NVFP4_ARC) is not supported "
                    "with non-gated activations.")

        self._check_expert_scales(module,
                                  global_expert_id,
                                  block_scales={
                                      "w1": w1_weight_scale,
                                      "w2": w2_weight_scale,
                                      "w3": w3_weight_scale
                                  },
                                  has_global_scale={
                                      "w1": w1_weight_scale_2 is not None,
                                      "w2": w2_weight_scale_2 is not None,
                                      "w3": w3_weight_scale_2 is not None
                                  },
                                  complete=("w1", "w2", "w3"))

        # Cutlass stages the two halves of w3_w1 per expert and needs the slot
        # id as the staging key; other backends write straight through.
        w3_w1_weight_kargs = {}
        if "expert_idx" in inspect.getfullargspec(
                self.load_expert_w3_w1_weight).args:
            w3_w1_weight_kargs["expert_idx"] = local_slot_id
        w3_w1_scale_kargs = {}
        if "expert_idx" in inspect.getfullargspec(
                self.load_expert_w3_w1_weight_scale_nvfp4).args:
            w3_w1_scale_kargs["expert_idx"] = local_slot_id

        self.load_expert_w3_w1_weight(module, w1_weight, w3_weight,
                                      module.w3_w1_weight.data[local_slot_id],
                                      **w3_w1_weight_kargs)
        self.load_expert_w2_weight(module, w2_weight,
                                   module.w2_weight.data[local_slot_id])
        self.load_expert_w3_w1_weight_scale_nvfp4(
            module, w1_weight_scale, w3_weight_scale,
            module.w3_w1_weight_scale.data[local_slot_id], **w3_w1_scale_kargs)
        self.load_expert_w2_weight_scale_nvfp4(
            module, w2_weight_scale, module.w2_weight_scale.data[local_slot_id])

        # ``_reconcile_and_compute_alphas`` keys weight_scale_2 by local slot
        # and ``process_weights_after_loading`` keys the input scales by global
        # expert id; both are only reduced, never indexed positionally.
        module.tmp_weight_scale_2[local_slot_id] = {
            'w1': w1_weight_scale_2,
            'w3': w3_weight_scale_2,
            'w2': w2_weight_scale_2,
        }
        module.tmp_raw_input_scales[global_expert_id] = {
            'w1': w1_input_scale[...].reshape([]),
            'w3': w3_input_scale[...].reshape([]),
            'w2': w2_input_scale[...].reshape([]),
        }

        # Per-channel pre-quant scale (NVFP4_AWQ / NVFP4_ARC), keyed by global
        # expert id like the input scales above and for the same reason: it is
        # only cross-checked and reduced, never indexed positionally. Sharded
        # with the same ROW mode ``load_quant_scales`` uses, which for this
        # 1-D per-channel tensor leaves it whole. Staged on the host
        # (``load_weight_shard``'s default), where a streaming checkpoint's
        # tensors already are, so nothing holds device memory for the length of
        # the layer load; ``_finalize_pre_quant_scales`` moves the reduction's
        # result onto ``fc31_act_scale``.
        if has_pre_quant_scale:
            module.tmp_pre_quant_scales[global_expert_id] = {
                'w1':
                load_weight_shard(w1_pre_quant_scale, module.tp_size,
                                  module.tp_rank, TensorParallelMode.ROW),
                'w3':
                load_weight_shard(w3_pre_quant_scale, module.tp_size,
                                  module.tp_rank, TensorParallelMode.ROW),
            }

        # Backends that only stage their input here resolve this slot right
        # away, so the staged footprint stays proportional to the experts in
        # flight rather than growing with the load.
        self.finalize_streamed_expert(module, local_slot_id)

        # MegaMoE backends assert this in transform_weights; it is normally set
        # by the load_weights this path replaces.
        module._weights_loaded = True
        module._streamed_expert_slots.add(local_slot_id)

    def _check_expert_scales(self, module: torch.nn.Module, expert_id: int,
                             block_scales: Dict[str, Optional[torch.Tensor]],
                             has_global_scale: Dict[str, bool],
                             complete: Tuple[str, ...]) -> None:
        """Refuse a checkpoint expert whose scales this method would misload.

        The scale loaders take what they are given without a shape check:
        most of them zero-pad a block scale that is narrower than its
        destination, which leaves the blocks past its end with a zero scale,
        so an expert stored in another format (an MXFP4 expert has one E8M0
        scale per 32 inputs and no global scales) would load without an error
        and compute garbage.

        Args:
            module: The MoE module being loaded.
            expert_id: The checkpoint expert, for the messages.
            block_scales: ``{projection: block scale or None}`` of what the
                load carries; every block scale given must be a 2-D tensor
                with one column per ``module.scaling_vector_size`` inputs.
            has_global_scale: ``{projection: whether the load carries its
                weight_scale_2}``.
            complete: The projections that must carry their block scale and,
                when the checkpoint has global scales, their weight_scale_2,
                which every alpha is computed from.
        """
        projections = {"w1": module.hidden_size, "w2": module.intermediate_size}
        if module.is_gated_activation:
            projections["w3"] = module.hidden_size
        method = type(self).__name__
        svs = module.scaling_vector_size
        for proj, in_features in projections.items():
            name = f"{expert_id}.{proj}.weight_scale"
            scale = block_scales.get(proj)
            if scale is None:
                if proj in complete:
                    raise ValueError(
                        f"MoE layer {module.layer_idx}: the checkpoint has no "
                        f"{name}; {method} needs one block scale per {svs} "
                        f"inputs.")
            else:
                needed = ceil_div(in_features, svs)
                if scale.dim() != 2:
                    raise ValueError(
                        f"MoE layer {module.layer_idx}: {name} has shape "
                        f"{tuple(scale.shape)}; {method} expects a 2-D block "
                        f"scale with {needed} columns.")
                if scale.shape[-1] < needed:
                    raise ValueError(
                        f"MoE layer {module.layer_idx}: {name} has shape "
                        f"{tuple(scale.shape)}; {method} expects one scale "
                        f"per {svs} inputs, {needed} columns for {in_features} "
                        f"inputs. The checkpoint stores these experts in a "
                        f"different quantization format (e.g. MXFP4, one "
                        f"scale per 32 inputs) than the one configured for "
                        f"this layer.")
            if (proj in complete and self.checkpoint_has_global_scales
                    and not has_global_scale.get(proj, False)):
                raise ValueError(
                    f"MoE layer {module.layer_idx}: the checkpoint has no "
                    f"{expert_id}.{proj}.weight_scale_2; {method} needs the "
                    f"global weight scale of every projection.")

    def _check_checkpoint_expert(self,
                                 module: torch.nn.Module,
                                 weights: Dict,
                                 expert_id: int,
                                 require_complete: bool = True) -> None:
        """``_check_expert_scales`` for one expert of a checkpoint dict.

        Every block scale ``weights`` carries is checked. With
        ``require_complete``, as on a full load, each projection whose weight
        ``weights`` carries also needs its block scale and global scale; a
        partial reload may send a weight and its scales in different buckets,
        so it only has the widths of its scales checked.
        """
        if module.weight_loading_mode != MoEWeightLoadingMode.VANILLA:
            return
        projections = ("w1", "w2", "w3")
        self._check_expert_scales(
            module,
            expert_id,
            block_scales={
                proj: weights.get(f"{expert_id}.{proj}.weight_scale")
                for proj in projections
            },
            has_global_scale={
                proj: f"{expert_id}.{proj}.weight_scale_2" in weights
                for proj in projections
            },
            complete=tuple(proj for proj in projections if require_complete
                           and f"{expert_id}.{proj}.weight" in weights))

    def _check_checkpoint_weights(self, module: torch.nn.Module, weights: Dict,
                                  allow_partial_loading: bool) -> None:
        """``_check_checkpoint_expert`` for every expert this rank loads."""
        expert_ids = list(module.initial_local_expert_ids)
        if self.need_load_shared_weights(module):
            expert_ids += module.layer_load_balancer.get_load_expert_ids()
        for expert_id in dict.fromkeys(expert_ids):
            self._check_checkpoint_expert(
                module,
                weights,
                expert_id,
                require_complete=not allow_partial_loading)

    def load_fp4_weight_block_scales(
            self,
            module: torch.nn.Module,
            weights: Dict,
            load_expert_ids: List[int],
            dst_w3_w1_weight_scale: Optional[torch.Tensor],
            dst_w2_weight_scale: Optional[torch.Tensor],
            tmp_weight_scale_2: Dict,
            ignore_weight_scale=False):
        """Load weight block scales and store raw weight_scale_2 per expert.

        Block scales are loaded directly into destination tensors.
        weight_scale_2 values are stored in tmp_weight_scale_2 for deferred
        alpha computation in process_weights_after_loading().
        """
        w1_weight_scale = None
        w2_weight_scale = None
        w3_weight_scale = None
        if not ignore_weight_scale:
            assert dst_w3_w1_weight_scale is not None
            assert dst_w2_weight_scale is not None
        for local_slot_id, expert_id in enumerate(load_expert_ids):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                if not ignore_weight_scale:
                    w1_weight_scale = weights.get(
                        f"{expert_id}.w1.weight_scale")
                    w3_weight_scale = weights.get(
                        f"{expert_id}.w3.weight_scale")
                    w2_weight_scale = weights.get(
                        f"{expert_id}.w2.weight_scale")
                w1_weight_scale_2 = weights.get(
                    f"{expert_id}.w1.weight_scale_2")
                w3_weight_scale_2 = weights.get(
                    f"{expert_id}.w3.weight_scale_2")
                w2_weight_scale_2 = weights.get(
                    f"{expert_id}.w2.weight_scale_2")
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                if not ignore_weight_scale:
                    if "gate_up_proj_weight_scale" in weights:
                        w1_w3_weight_scale = weights[
                            "gate_up_proj_weight_scale"][expert_id].transpose(
                                0, 1).contiguous()
                        w1_weight_scale, w3_weight_scale = w1_w3_weight_scale.chunk(
                            2, dim=0)
                    else:
                        w1_weight_scale = None
                        w3_weight_scale = None
                    w2_weight_scale = weights["down_proj_weight_scale"][
                        expert_id].transpose(0, 1).contiguous(
                        ) if "down_proj_weight_scale" in weights else None
                w1_weight_scale_2 = weights.get("gate_up_proj_weight_scale_2")
                w3_weight_scale_2 = weights.get("gate_up_proj_weight_scale_2")
                w2_weight_scale_2 = weights.get("down_proj_weight_scale_2")
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            expert_idx = local_slot_id

            if not ignore_weight_scale:
                if w1_weight_scale is not None or w3_weight_scale is not None:
                    scale_kargs = {}
                    if "expert_idx" in inspect.getfullargspec(
                            self.load_expert_w3_w1_weight_scale_nvfp4).args:
                        scale_kargs["expert_idx"] = expert_idx
                    self.load_expert_w3_w1_weight_scale_nvfp4(
                        module, w1_weight_scale, w3_weight_scale,
                        dst_w3_w1_weight_scale[expert_idx], **scale_kargs)
                    unmap_scales = [
                        s for s in [w1_weight_scale, w3_weight_scale]
                        if s is not None
                    ]
                    module._add_raw_shared_weights_for_unmap(unmap_scales)
                if w2_weight_scale is not None:
                    self.load_expert_w2_weight_scale_nvfp4(
                        module, w2_weight_scale,
                        dst_w2_weight_scale[expert_idx])
                    module._add_raw_shared_weights_for_unmap([w2_weight_scale])

            # Store raw weight_scale_2 for deferred computation in process_weights_after_loading()
            if w1_weight_scale_2 is not None:
                tmp_weight_scale_2.setdefault(expert_idx, {})
                tmp_weight_scale_2[expert_idx]['w1'] = w1_weight_scale_2
            if w3_weight_scale_2 is not None:
                tmp_weight_scale_2.setdefault(expert_idx, {})
                tmp_weight_scale_2[expert_idx]['w3'] = w3_weight_scale_2
            if w2_weight_scale_2 is not None:
                tmp_weight_scale_2.setdefault(expert_idx, {})
                tmp_weight_scale_2[expert_idx]['w2'] = w2_weight_scale_2

    def _ensure_fc31_act_scale(self, module: torch.nn.Module) -> None:
        """Register the per-channel act scale an AWQ checkpoint needs.

        ``create_weights`` registers the slot as ``None`` because only a
        checkpoint carrying ``*.pre_quant_scale`` (NVFP4_AWQ / NVFP4_ARC) has a
        value for it. The whole-checkpoint loader creates it as soon as it sees
        those keys; the streaming loader has no such single point, so it
        creates it from ``_finalize_pre_quant_scales`` instead, which is the
        first place after a layer's experts are all in.
        """
        if getattr(module, "fc31_act_scale", None) is not None:
            return
        # Shape: (1, hidden_size) - single vector for all experts (they share
        # the same input).
        #
        # Named device, unlike the staging tensors around it, because this is
        # a forward operand rather than load scratch: ``quantize_input``
        # multiplies the activation by it on every call, so it belongs on the
        # compute device whichever loader allocates it. The current device is
        # the right one for both callers -- the whole-checkpoint loader runs
        # on it, and each streaming loader thread calls
        # ``torch.cuda.set_device`` before it loads an expert. This is the one
        # place the device is chosen: ``_finalize_pre_quant_scales`` moves the
        # staged scales onto this parameter.
        fc31_act_scale = nn.Parameter(torch.empty(1,
                                                  module.hidden_size,
                                                  dtype=module.dtype,
                                                  device='cuda'),
                                      requires_grad=False)
        module.register_parameter("fc31_act_scale", fc31_act_scale)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Check if pre_quant_scale exists in the checkpoint (for NVFP4_AWQ)
        has_pre_quant_scale = False
        if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            # Check if any expert has pre_quant_scale
            has_pre_quant_scale = f"0.w1.pre_quant_scale" in weights

        # If pre_quant_scale exists, we need a per-channel act scale for fc31
        # All experts share the same input, so pre_quant_scale should be identical across experts
        if has_pre_quant_scale:
            self._ensure_fc31_act_scale(module)

        # Step1: Store raw per-expert input scales individually into tmp dict.
        # Consistency check + global max computation deferred to process_weights_after_loading().
        if not hasattr(module, 'tmp_raw_input_scales'):
            module.tmp_raw_input_scales = {}
        for expert_id in range(module.num_experts):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_input_scale = weights.get(f"{expert_id}.w1.input_scale")
                w3_input_scale = weights.get(f"{expert_id}.w3.input_scale")
                w2_input_scale = weights.get(f"{expert_id}.w2.input_scale")
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_input_scale = weights.get("gate_up_proj_input_scale")
                w3_input_scale = weights.get("gate_up_proj_input_scale")
                w2_input_scale = weights.get("down_proj_input_scale")
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            entry = module.tmp_raw_input_scales.setdefault(expert_id, {})
            if w1_input_scale is not None:
                entry['w1'] = w1_input_scale[...].reshape([])
            if w3_input_scale is not None:
                entry['w3'] = w3_input_scale[...].reshape([])
            if w2_input_scale is not None:
                entry['w2'] = w2_input_scale[...].reshape([])

        # Load pre_quant_scale if it exists (for NVFP4_AWQ)
        if has_pre_quant_scale:

            assert module.is_gated_activation, (
                "pre_quant_scale (NVFP4_AWQ) is not supported with non-gated activations"
            )

            device = module.fc31_act_scale.device
            # Load fc31 (w3/w1) pre_quant_scales
            # All experts should have identical pre_quant_scale since they share the same input
            # Store raw pre_quant_scale per expert into tmp for deferred
            # consistency check + max(w3, w1) in process_weights_after_loading()
            if not hasattr(module, 'tmp_pre_quant_scales'):
                module.tmp_pre_quant_scales = {}
            for expert_id in module.initial_local_expert_ids:
                w3_pqs_key = f"{expert_id}.w3.pre_quant_scale"
                w1_pqs_key = f"{expert_id}.w1.pre_quant_scale"
                entry = module.tmp_pre_quant_scales.setdefault(expert_id, {})
                if w3_pqs_key in weights:
                    entry['w3'] = load_weight_shard(weights[w3_pqs_key],
                                                    module.tp_size,
                                                    module.tp_rank,
                                                    TensorParallelMode.ROW,
                                                    device=device)
                if w1_pqs_key in weights:
                    entry['w1'] = load_weight_shard(weights[w1_pqs_key],
                                                    module.tp_size,
                                                    module.tp_rank,
                                                    TensorParallelMode.ROW,
                                                    device=device)

        # Step2: Load weight block scales and store raw weight_scale_2.
        # Alphas are computed in process_weights_after_loading() using global input_scale.
        if not hasattr(module, 'tmp_weight_scale_2'):
            module.tmp_weight_scale_2 = {}
        self.load_fp4_weight_block_scales(module, weights,
                                          module.initial_local_expert_ids,
                                          module.w3_w1_weight_scale.data,
                                          module.w2_weight_scale.data,
                                          module.tmp_weight_scale_2)

        # Step 3: if needed, load into shared
        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            if getattr(module, 'local_shared_w3_w1_scale_tensors',
                       None) is not None:
                local_shared_w3_w1_scale_tensors = module.local_shared_w3_w1_scale_tensors
            else:
                local_shared_w3_w1_scale_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w3_w1_weight_scale.data.shape[1:],
                    dtype=module.w3_w1_weight_scale.data.dtype,
                    device='cpu')
                module.local_shared_w3_w1_scale_tensors = local_shared_w3_w1_scale_tensors
            if getattr(module, 'local_shared_w2_scale_tensors',
                       None) is not None:
                local_shared_w2_scale_tensors = module.local_shared_w2_scale_tensors
            else:
                local_shared_w2_scale_tensors = torch.empty(
                    (len(local_shared_load_expert_ids), ) +
                    module.w2_weight_scale.data.shape[1:],
                    dtype=module.w2_weight_scale.data.dtype,
                    device='cpu')
                module.local_shared_w2_scale_tensors = local_shared_w2_scale_tensors
            if not hasattr(module, 'tmp_shared_weight_scale_2'):
                module.tmp_shared_weight_scale_2 = {}
            self.load_fp4_weight_block_scales(module, weights,
                                              local_shared_load_expert_ids,
                                              local_shared_w3_w1_scale_tensors,
                                              local_shared_w2_scale_tensors,
                                              module.tmp_shared_weight_scale_2)

    # Whether the checkpoint carries the NVFP4 global scales (weight_scale_2
    # and input_scale).
    checkpoint_has_global_scales = True

    # Whether this backend's kernel consumes the gate and up global weight
    # scales as two separate scalars. trtllm-gen does
    # (``output1_scale_gate_scalar`` for the gate half,
    # ``output1_scale_scalar`` for the gated intermediate), so a checkpoint
    # that stores them per half can be reproduced exactly. Single-alpha
    # kernels (Cutlass) have to reconcile the two into one value.
    supports_split_gate_up_weight_scale_2 = False

    def _resolve_gate_up_weight_scale_2(
            self, w1_ws2: torch.Tensor,
            w3_ws2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the (gate, up) global weight scales this backend will use."""
        if torch.allclose(w1_ws2, w3_ws2):
            return w1_ws2, w3_ws2
        if self.supports_split_gate_up_weight_scale_2:
            return w1_ws2, w3_ws2
        logger.warning(
            f"w1_weight_scale_2 != w3_weight_scale_2 ({w1_ws2} != {w3_ws2}), "
            f"selecting the larger value. Accuracy may be affected.")
        reconciled = torch.max(w1_ws2, w3_ws2)
        return reconciled, reconciled

    def _reconcile_and_compute_alphas(
            self,
            module: torch.nn.Module,
            tmp_weight_scale_2: Dict,
            dst_fc31_alpha: torch.Tensor,
            dst_fc2_alpha: torch.Tensor,
            dst_fc31_weight_scale_2: Optional[torch.Tensor] = None,
            dst_fc2_weight_scale_2: Optional[torch.Tensor] = None,
            load_expert_ids: Optional[List[int]] = None,
            dst_fc31_up_alpha: Optional[torch.Tensor] = None):
        """Reconcile w1/w3 weight_scale_2 and compute alphas for each expert.

        For each expert, resolves the gate/up weight_scale_2 pair (see
        ``_resolve_gate_up_weight_scale_2``), then computes fc31_alpha and
        fc2_alpha using the finalized global input_scale values. When
        ``dst_fc31_up_alpha`` is given, the up half's alpha is written there so
        a split-scale backend can derive its GEMM2-input scale from the up
        column instead of the gate column.
        """
        for expert_idx, scales in tmp_weight_scale_2.items():
            expert_id = (load_expert_ids[expert_idx]
                         if load_expert_ids is not None else expert_idx)
            w1_ws2 = scales.get('w1')
            w3_ws2 = scales.get('w3')
            w2_ws2 = scales.get('w2')
            if w1_ws2 is None or w3_ws2 is None or w2_ws2 is None:
                continue

            w1_ws2, w3_ws2 = self._resolve_gate_up_weight_scale_2(
                w1_ws2, w3_ws2)

            if dst_fc31_up_alpha is not None:
                self.load_expert_fc31_alpha_nvfp4(w3_ws2, w3_ws2,
                                                  module.fc31_input_scale.data,
                                                  dst_fc31_up_alpha[expert_idx])

            self.load_expert_fc31_alpha_nvfp4(w1_ws2, w1_ws2,
                                              module.fc31_input_scale.data,
                                              dst_fc31_alpha[expert_idx])
            fc2_alpha_input_scale = self._get_fc2_alpha_input_scale(
                module, expert_idx, expert_id)
            self.load_expert_fc2_alpha_nvfp4(w2_ws2, fc2_alpha_input_scale,
                                             dst_fc2_alpha[expert_idx])

            if dst_fc31_weight_scale_2 is not None:
                dst_fc31_weight_scale_2[expert_idx] = w1_ws2[...].reshape(
                    []).float()
            if dst_fc2_weight_scale_2 is not None:
                dst_fc2_weight_scale_2[expert_idx] = w2_ws2[...].reshape(
                    []).float()

    def _finalize_pre_quant_scales(self, module: torch.nn.Module):
        """Verify pre_quant_scale consistency across experts and compute fc31_act_scale."""
        if not hasattr(module, 'tmp_pre_quant_scales'):
            return
        if not module.tmp_pre_quant_scales:
            # Only the streaming loader gets here: it pre-creates the container
            # before it knows whether the checkpoint carries a pre-quant scale,
            # and a plain NVFP4 one leaves it empty. The whole-checkpoint loader
            # creates it only after finding the keys, so an empty-but-present
            # container never means "the scales went missing" there either.
            delattr(module, 'tmp_pre_quant_scales')
            return
        self._ensure_fc31_act_scale(module)
        # Collect all loaded w3/w1 pre_quant_scales
        all_w3 = []
        all_w1 = []
        for expert_id, entry in module.tmp_pre_quant_scales.items():
            if 'w3' in entry:
                all_w3.append(entry['w3'])
            if 'w1' in entry:
                all_w1.append(entry['w1'])

        if not all_w3 or not all_w1:
            raise ValueError(
                "Missing pre_quant_scale data: all experts must have both "
                "w3.pre_quant_scale and w1.pre_quant_scale loaded before "
                "calling process_weights_after_loading().")

        # Verify consistency (all experts should have identical pre_quant_scale)
        w3_reference = all_w3[0]
        w1_reference = all_w1[0]
        expert_ids = list(module.tmp_pre_quant_scales.keys())
        for i in range(1, len(all_w3)):
            for scale, ref, name in [
                (all_w3[i], w3_reference, "w3.pre_quant_scale"),
                (all_w1[i], w1_reference, "w1.pre_quant_scale")
            ]:
                if not torch.allclose(scale,
                                      ref,
                                      rtol=PRE_QUANT_SCALE_RTOL,
                                      atol=PRE_QUANT_SCALE_ATOL):
                    max_diff = (scale - ref).abs().max()
                    msg = (
                        f"MoE pre_quant_scale: expert {expert_ids[i]} {name} "
                        f"differs from expert {expert_ids[0]}! Max diff: {max_diff:.6e}. "
                        f"All experts should have identical pre_quant_scale since they share the same input."
                    )
                    logger.error(msg)
                    raise ValueError(msg)

        # Take the max of w3 and w1 from the first expert, moved onto the
        # destination parameter's device: the staged scales sit wherever the
        # loader that staged them put them -- the host for the streaming
        # loader, ``fc31_act_scale.device`` for ``load_quant_scales``, which
        # keys its own staging off this same parameter -- and
        # ``_ensure_fc31_act_scale`` is the one place that chooses the device.
        fc31_checkpoint_scale = torch.max(w3_reference, w1_reference)
        # The cast below drops the dtype the checkpoint stores the scale in;
        # DWDP setup compares the ranks' copies by it.
        module.fc31_act_scale_checkpoint_dtype = fc31_checkpoint_scale.dtype
        fc31_pre_quant_scale = fc31_checkpoint_scale.to(
            dtype=module.dtype, device=module.fc31_act_scale.device)
        module.fc31_act_scale.data.copy_(fc31_pre_quant_scale.unsqueeze(0))

        delattr(module, 'tmp_pre_quant_scales')

    def _prepare_shared_weight_scales_for_finalization(
            self, module: torch.nn.Module) -> None:
        """Hook for subclasses to transform the shared weight-scale tensors
        before they are registered with the load balancer and freed.

        Mirrors ``FusedMoEMethodBase._prepare_shared_weights_for_finalization``
        but for the NVFP4 block-scale tensors, which are finalized and
        registered here in ``process_weights_after_loading`` (not in
        ``_finalize_shared_weights``).  Backends whose kernels expect a
        backend-specific scale layout (e.g. CuteDsl) must override this so that
        experts migrated by online EPLB receive correctly-laid-out scales.
        """

    def process_weights_after_loading(self, module: torch.nn.Module):
        if not hasattr(module, 'tmp_raw_input_scales'):
            return  # No quant scales were loaded, nothing to finalize

        # Step 1: Verify w1/w3 input_scale consistency per expert,
        # then compute global input scales from per-expert max.
        fc31_values = []
        fc2_values = []
        for expert_id, entry in module.tmp_raw_input_scales.items():
            w1_is = entry.get('w1')
            w3_is = entry.get('w3')
            w2_is = entry.get('w2')
            if w1_is is not None and w3_is is not None:
                assert torch.allclose(
                    w1_is, w3_is
                ), f"Expert {expert_id}: w1_input_scale != w3_input_scale"
                fc31_values.append(w1_is)
            if w2_is is not None:
                fc2_values.append(w2_is)

        if fc31_values:
            module.fc31_input_scale.data.copy_(
                torch.stack(fc31_values).max().reciprocal())
        if fc2_values:
            module.fc2_input_scale.data.copy_(
                torch.stack(fc2_values).max().reciprocal())

        # Step 2: Finalize pre_quant_scale (NVFP4_AWQ)
        self._finalize_pre_quant_scales(module)

        # Step 3: Reconcile weight_scale_2 and compute alphas
        fc31_up_alpha = None
        if self.supports_split_gate_up_weight_scale_2:
            # Derived, not checkpoint state: consumed by the backend's
            # fc31_scale_c computation later in this load and then dropped.
            fc31_up_alpha = module.fc31_alpha.data.clone()
            module.fc31_up_alpha = fc31_up_alpha
        self._reconcile_and_compute_alphas(
            module,
            module.tmp_weight_scale_2,
            module.fc31_alpha.data,
            module.fc2_alpha.data,
            module.fc31_weight_scale_2.data
            if hasattr(module, 'fc31_weight_scale_2') else None,
            module.fc2_weight_scale_2.data
            if hasattr(module, 'fc2_weight_scale_2') else None,
            module.initial_local_expert_ids,
            dst_fc31_up_alpha=fc31_up_alpha)
        delattr(module, 'tmp_weight_scale_2')

        # Step 4: Finalize shared weight alphas if needed
        if hasattr(module, 'tmp_shared_weight_scale_2'):
            # One entry per host-staged expert. A checkpoint without global
            # scales (an MXFP4 checkpoint served as NVFP4_PLUS) has no
            # weight_scale_2 entries and keeps alphas of 1.
            if self.checkpoint_has_global_scales:
                num_shared = len(module.tmp_shared_weight_scale_2)
            else:
                num_shared = len(
                    module.layer_load_balancer.get_load_expert_ids())
            shared_fc31_alpha = torch.ones(
                (num_shared, ) + module.fc31_alpha.data.shape[1:],
                dtype=module.fc31_alpha.data.dtype,
                device='cpu')
            shared_fc2_alpha = torch.ones(
                (num_shared, ) + module.fc2_alpha.data.shape[1:],
                dtype=module.fc2_alpha.data.dtype,
                device='cpu')
            shared_fc31_weight_scale_2 = None
            shared_fc2_weight_scale_2 = None
            if hasattr(module, 'fc31_weight_scale_2'):
                shared_fc31_weight_scale_2 = torch.empty(
                    (num_shared, ) + module.fc31_weight_scale_2.data.shape[1:],
                    dtype=module.fc31_weight_scale_2.data.dtype,
                    device='cpu')
            if hasattr(module, 'fc2_weight_scale_2'):
                shared_fc2_weight_scale_2 = torch.empty(
                    (num_shared, ) + module.fc2_weight_scale_2.data.shape[1:],
                    dtype=module.fc2_weight_scale_2.data.dtype,
                    device='cpu')
            self._reconcile_and_compute_alphas(
                module, module.tmp_shared_weight_scale_2, shared_fc31_alpha,
                shared_fc2_alpha, shared_fc31_weight_scale_2,
                shared_fc2_weight_scale_2,
                module.layer_load_balancer.get_load_expert_ids())
            # Let subclasses transform the shared scale tensors into their
            # backend-specific layout BEFORE they are registered with the load
            # balancer for online EPLB migration (see hook docstring). Must run
            # before register_all_parameter_slot_and_to_fix_weight_fns below.
            self._prepare_shared_weight_scales_for_finalization(module)
            weight_fns = {
                'fc31_alpha': shared_fc31_alpha,
                'fc2_alpha': shared_fc2_alpha,
            }
            if self._eplb_migrate_raw_block_scales:
                weight_fns['w3_w1_weight_scale'] = (
                    module.local_shared_w3_w1_scale_tensors)
                weight_fns['w2_weight_scale'] = (
                    module.local_shared_w2_scale_tensors)
            if shared_fc31_weight_scale_2 is not None:
                weight_fns['fc31_weight_scale_2'] = shared_fc31_weight_scale_2
            if shared_fc2_weight_scale_2 is not None:
                weight_fns['fc2_weight_scale_2'] = shared_fc2_weight_scale_2
            module.register_all_parameter_slot_and_to_fix_weight_fns(weight_fns)
            delattr(module, 'tmp_shared_weight_scale_2')
            delattr(module, 'local_shared_w3_w1_scale_tensors')
            delattr(module, 'local_shared_w2_scale_tensors')

        delattr(module, 'tmp_raw_input_scales')

        # Step 5: Setup quant scales and clean up temp data
        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesNVFP4(
            fc1_act_global=module.fc31_input_scale,
            fc1_weight_block=module.w3_w1_weight_scale,
            fc1_global=module.fc31_alpha,
            fc2_act_global=module.fc2_input_scale,
            fc2_weight_block=module.w2_weight_scale,
            fc2_global=module.fc2_alpha,
        )


class NVFP4CutlassFusedMoEMethod(NVFP4FusedMoEMethod):
    weight_dtype = FUSED_MOE_NVFP4_WEIGHT_DTYPE
    block_scales_dtype = FUSED_MOE_NVFP4_WEIGHT_BLOCK_SCALE_DTYPE
    # Values sharing one block scale along K.
    scaling_vector_size = NVFP4_SF_VEC_SIZE
    NVFP4_ROW_ALIGNMENT = 128
    NVFP4_COL_ALIGNMENT = 4

    def prepare_streaming_expert_load(self, module: torch.nn.Module) -> None:
        # This backend defers the cat + pad + interleave of w3_w1 to
        # process_weights_after_loading, so it stages both halves per expert in
        # two more dicts that a streaming loader writes from several threads.
        super().prepare_streaming_expert_load(module)
        module.tmp_cutlass_w3_w1_weights = {}
        module.tmp_cutlass_w3_w1_weight_scales = {}

    def get_weights_shapes(self, module: torch.nn.Module, weight_vec_size: int,
                           block_scales_vec_size: int):
        """Override the base method to get aligned weights shapes for Cutlass nvfp4 alignment."""
        intermediate_size_expand_aligned = (
            module.expand_intermediate_size_per_partition +
            self.NVFP4_ROW_ALIGNMENT -
            1) // self.NVFP4_ROW_ALIGNMENT * self.NVFP4_ROW_ALIGNMENT

        if module.hidden_size % self.NVFP4_COL_ALIGNMENT != 0:
            raise ValueError(
                f"hidden_size {module.hidden_size} must be divisible by {self.NVFP4_COL_ALIGNMENT}"
            )
        hidden_size_aligned = module.hidden_size

        w3_w1_weight_shape = (module.expert_size_per_partition,
                              intermediate_size_expand_aligned,
                              hidden_size_aligned // weight_vec_size)
        w2_weight_shape = (module.expert_size_per_partition,
                           hidden_size_aligned,
                           intermediate_size_expand_aligned //
                           module.intermediate_size_expand_ratio //
                           weight_vec_size)

        w3_w1_weight_scale_shape = (module.expert_size_per_partition,
                                    intermediate_size_expand_aligned,
                                    hidden_size_aligned //
                                    module.scaling_vector_size //
                                    block_scales_vec_size)
        w2_weight_scale_shape = (module.expert_size_per_partition,
                                 hidden_size_aligned,
                                 intermediate_size_expand_aligned //
                                 module.intermediate_size_expand_ratio //
                                 module.scaling_vector_size //
                                 block_scales_vec_size)

        if module.bias:
            w3_w1_bias_shape = (module.expert_size_per_partition,
                                intermediate_size_expand_aligned)
            w2_bias_shape = (module.expert_size_per_partition,
                             hidden_size_aligned)
        else:
            w3_w1_bias_shape = None
            w2_bias_shape = None

        return (w3_w1_weight_shape, w2_weight_shape, w3_w1_bias_shape,
                w2_bias_shape, w3_w1_weight_scale_shape, w2_weight_scale_shape)

    def create_weights(self, module: torch.nn.Module):
        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        self.block_scales_vec_size = torch.iinfo(
            self.block_scales_dtype).bits // 8

        super().create_weights(module,
                               self.weight_dtype,
                               weight_vec_size,
                               self.block_scales_dtype,
                               self.block_scales_vec_size,
                               scaling_vector_size=self.scaling_vector_size)

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            expert_idx: int = -1):
        # device don't have to be 'cuda', e.g. 'cpu' for online EPLB
        device = dst_w3_w1_weight_scale.device
        w1_weight_scale = load_weight_shard(
            w1_weight_scale,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w1_weight_scale is not None else None
        w3_weight_scale = load_weight_shard(
            w3_weight_scale,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w3_weight_scale is not None else None

        # Store raw shards in tmp. Cat + pad + interleave always done in
        # process_weights_after_loading() because padding the whole buffer
        # differs from padding each half independently.
        # Use (id(dst_base), expert_idx) as key to distinguish regular vs shared experts,
        # since both use local_slot_id starting from 0 but point to different dst buffers.
        if not hasattr(module, 'tmp_cutlass_w3_w1_weight_scales'):
            module.tmp_cutlass_w3_w1_weight_scales = {}
        assert expert_idx >= 0, "expert_idx must be provided for stable dict key"
        dst_base = dst_w3_w1_weight_scale.storage().data_ptr()
        dict_key = (dst_base, expert_idx)
        expert_entry = module.tmp_cutlass_w3_w1_weight_scales.setdefault(
            dict_key, {})
        expert_entry['dst'] = dst_w3_w1_weight_scale
        if w3_weight_scale is not None:
            expert_entry['w3'] = w3_weight_scale.contiguous().view(
                dst_w3_w1_weight_scale.dtype)
        if w1_weight_scale is not None:
            expert_entry['w1'] = w1_weight_scale.contiguous().view(
                dst_w3_w1_weight_scale.dtype)

    def _interleave_w3_w1_weight_scale(self,
                                       dst_w3_w1_weight_scale: torch.Tensor):
        """Apply block_scale_interleave to w3_w1 weight scale buffer."""
        orig_shape = dst_w3_w1_weight_scale.shape
        dst_w3_w1_weight_scale_interleaved = torch.ops.trtllm.block_scale_interleave(
            dst_w3_w1_weight_scale.view(float4_sf_dtype)).view(
                self.block_scales_dtype).reshape(orig_shape)
        torch.cuda.synchronize()
        dst_w3_w1_weight_scale.copy_(dst_w3_w1_weight_scale_interleaved)

    def load_expert_w2_weight_scale_nvfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        # device don't have to be 'cuda', e.g. 'cpu' for online EPLB
        device = dst_w2_weight_scale.device
        w2_weight_scale = load_weight_shard(w2_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)
        # Padding w2_weight_scale (dtype=float8_e4m3fn) to match the shape of dst_w2_weight_scale (dtype=float32)
        src_w2_scale_size = w2_weight_scale.shape[1]
        adjusted_dst_w2_scale_size = dst_w2_weight_scale.shape[
            1] * self.block_scales_vec_size
        assert adjusted_dst_w2_scale_size >= src_w2_scale_size, "adjusted_dst_w2_scale_size must be greater than or equal to src_w2_scale_size"
        if adjusted_dst_w2_scale_size > src_w2_scale_size:
            w2_weight_scale = torch.nn.functional.pad(
                w2_weight_scale,
                (0, adjusted_dst_w2_scale_size - src_w2_scale_size), "constant",
                0).contiguous()

        cast_w2_weight_scale = w2_weight_scale.view(dst_w2_weight_scale.dtype)
        cast_w2_weight_scale = self._maybe_padding_shape(
            cast_w2_weight_scale, dst_w2_weight_scale)
        # Keep weights in device buffer. Interleave done in process_weights_after_loading().
        dst_w2_weight_scale.copy_(cast_w2_weight_scale)

    def _interleave_w2_weight_scale(self, dst_w2_weight_scale: torch.Tensor):
        """Apply block_scale_interleave to w2 weight scale buffer."""
        orig_shape = dst_w2_weight_scale.shape
        dst_w2_weight_scale_interleaved = torch.ops.trtllm.block_scale_interleave(
            dst_w2_weight_scale.view(float4_sf_dtype)).view(
                self.block_scales_dtype).reshape(orig_shape)
        torch.cuda.synchronize()
        dst_w2_weight_scale.copy_(dst_w2_weight_scale_interleaved)

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False,
                                 expert_idx: int = -1):
        """Load and pad w1 and w3 weights for each expert, to match shape requirements for Cutlass nvfp4 alignment."""
        if not allow_partial_loading:
            assert w1_weight is not None and w3_weight is not None
        if w1_weight is None and w3_weight is None:
            return
        device = dst_w3_w1_weight.device
        w1_weight_shard = load_weight_shard(
            w1_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w1_weight is not None else None
        w3_weight_shard = load_weight_shard(
            w3_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w3_weight is not None else None

        # Store raw shards in tmp. Cat + pad always done in process_weights_after_loading()
        # because padding the whole buffer differs from padding each half independently.
        # Use (id(dst_base), expert_idx) as key to distinguish regular vs shared experts,
        # since both use local_slot_id starting from 0 but point to different dst buffers.
        if not hasattr(module, 'tmp_cutlass_w3_w1_weights'):
            module.tmp_cutlass_w3_w1_weights = {}
        assert expert_idx >= 0, "expert_idx must be provided for stable dict key"
        dst_base = dst_w3_w1_weight.untyped_storage().data_ptr()
        dict_key = (dst_base, expert_idx)
        expert_entry = module.tmp_cutlass_w3_w1_weights.setdefault(dict_key, {})
        expert_entry['dst'] = dst_w3_w1_weight
        if w1_weight_shard is not None:
            expert_entry['w1'] = w1_weight_shard.contiguous().view(
                dst_w3_w1_weight.dtype)
        if w3_weight_shard is not None:
            expert_entry['w3'] = w3_weight_shard.contiguous().view(
                dst_w3_w1_weight.dtype)

    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False):
        """Load and pad w2 weight for each expert, to match shape requirements for Cutlass nvfp4 alignment."""
        if not allow_partial_loading:
            assert w2_weight is not None
        if w2_weight is None:
            return
        device = dst_w2_weight.device
        w2_weight_shard = load_weight_shard(w2_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)
        cast_w2_weight_shard = w2_weight_shard.contiguous().view(
            dst_w2_weight.dtype)
        cast_w2_weight_shard = self._maybe_padding_shape(
            cast_w2_weight_shard, dst_w2_weight)
        dst_w2_weight.copy_(cast_w2_weight_shard, non_blocking=True)

    def _maybe_padding_shape(self, source_tensor, dst_tensor):
        """Pad the source tensor to match the shape of the destination tensor."""
        # In `get_weights_shapes` method, the shape of `weights` and `weight_scales` might be tuned to align with `NVFP4_ROW_ALIGNMENT`.
        # Padding the `source_tensor` to match the shape of `dst_tensor` here.
        assert len(source_tensor.shape) == 2 and len(
            dst_tensor.shape) == 2, "Only support 2D weights padding for now."
        dst_row, dst_col = dst_tensor.shape
        _row, _col = source_tensor.shape
        if _row != dst_row or _col != dst_col:
            source_tensor = torch.nn.functional.pad(
                source_tensor, (0, dst_col - _col, 0, dst_row - _row),
                "constant", 0).contiguous()
        return source_tensor

    def _resolve_staged_w3_w1_weight(self, entry: Dict) -> None:
        """Cat + pad one staged expert's w3_w1 halves into its destination."""
        w3 = entry.get('w3')
        w1 = entry.get('w1')
        dst = entry['dst']
        if w3 is not None and w1 is not None:
            cat_weight = torch.cat([w3, w1], dim=0)
            cat_weight = self._maybe_padding_shape(cat_weight, dst)
            dst.copy_(cat_weight, non_blocking=True)
        elif w1 is not None:
            # Non-gated MoE (e.g. Relu2): dst holds only w1; w3 source is empty.
            w1 = self._maybe_padding_shape(w1, dst)
            dst.copy_(w1, non_blocking=True)

    def _resolve_staged_w3_w1_weight_scale(self, entry: Dict) -> None:
        """Cat + pad + interleave one staged expert's w3_w1 block scales."""
        w3_scale = entry.get('w3')
        w1_scale = entry.get('w1')
        dst = entry['dst']
        if w3_scale is not None and w1_scale is not None:
            cat_scale = torch.cat([w3_scale, w1_scale], dim=0)
            cat_scale = self._maybe_padding_shape(cat_scale, dst)
            dst.copy_(cat_scale)
            self._interleave_w3_w1_weight_scale(dst)
        elif w1_scale is not None:
            # Non-gated MoE (e.g. Relu2): dst holds only w1; w3 source is empty.
            w1_scale = self._maybe_padding_shape(w1_scale, dst)
            dst.copy_(w1_scale)
            self._interleave_w3_w1_weight_scale(dst)

    def finalize_streamed_expert(self, module: torch.nn.Module,
                                 local_slot_id: int) -> None:
        """Resolve just this slot's staged halves, as soon as it is loaded.

        Staging is per-expert, so it can be drained per-expert. Doing so bounds
        the staged footprint to the few experts in flight instead of letting it
        grow with the load: the halves are a second copy of the routed-expert
        weights, and a streaming loader that groups its work by shard FILE
        (Kimi K3 does) finishes a given layer only when the last of its slots
        happens to land, which can be arbitrarily late.

        ``dict.pop`` is atomic, so concurrent loader threads draining different
        slots need no lock.
        """
        self._finalize_staged_w3_w1_expert(
            module,
            local_slot_id,
            self._resolve_staged_w3_w1_weight,
            self._resolve_staged_w3_w1_weight_scale,
        )

    def process_weights_after_loading(self, module: torch.nn.Module):
        # Finalize w3_w1 weights: cat + pad. Streamed loads drain these
        # per-expert in finalize_streamed_expert, so this handles whatever is
        # left -- everything, for a whole-checkpoint load; nothing, for a fully
        # streamed one.
        if hasattr(module, 'tmp_cutlass_w3_w1_weights'):
            for entry in module.tmp_cutlass_w3_w1_weights.values():
                self._resolve_staged_w3_w1_weight(entry)
            delattr(module, 'tmp_cutlass_w3_w1_weights')

        # Finalize w3_w1 weight scales: cat + pad + interleave
        if hasattr(module, 'tmp_cutlass_w3_w1_weight_scales'):
            for entry in module.tmp_cutlass_w3_w1_weight_scales.values():
                self._resolve_staged_w3_w1_weight_scale(entry)
            delattr(module, 'tmp_cutlass_w3_w1_weight_scales')

        # Finalize w2 weight scales: interleave (regular experts)
        num_experts = module.w2_weight_scale.data.shape[0]
        for expert_idx in range(num_experts):
            self._interleave_w2_weight_scale(
                module.w2_weight_scale.data[expert_idx])

        # Finalize w2 weight scales: interleave (shared experts for online EPLB)
        if hasattr(module, 'local_shared_w2_scale_tensors'):
            num_shared = module.local_shared_w2_scale_tensors.shape[0]
            for expert_idx in range(num_shared):
                self._interleave_w2_weight_scale(
                    module.local_shared_w2_scale_tensors[expert_idx])

        super().process_weights_after_loading(module)


class NVFP4MarlinFusedMoEMethod(NVFP4CutlassFusedMoEMethod):
    """NVFP4 MoE quantization method for the Marlin backend.

    Inherits weight loading from the CUTLASS method, then transforms the loaded
    weights to Marlin tiled format in ``transform_weights``.

    The Marlin kernel is W4A16 (BF16 activations, no activation quantization),
    so global_scale must be the raw ``weight_scale_2`` — not the CUTLASS alpha
    which folds in ``input_scale``.  We intercept alpha loading to save the
    raw ``weight_scale_2`` values.
    """

    # BF16 activations in, so the NVFP4FusedMoEMethod default does not hold.
    quantizes_nvfp4_activations = False

    # Marlin's ``transform_weights`` repacks weights into Marlin tiled format
    # and rebuilds the module parameters, which is incompatible with dynamic
    # EPLB weight migration.
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def load_expert_fc31_alpha_nvfp4(self, w1_weight_scale_2, w3_weight_scale_2,
                                     final_fc31_input_scale, dst_fc31_alpha):
        # Store raw weight_scale_2 for Marlin (W4A16: no input_scale needed).
        w1_ws2 = w1_weight_scale_2[...].reshape([])
        dst_fc31_alpha.copy_(w1_ws2)

    def load_expert_fc2_alpha_nvfp4(self, w2_weight_scale_2,
                                    final_fc2_input_scale, dst_w2_alpha):
        w2_ws2 = w2_weight_scale_2[...].reshape([])
        dst_w2_alpha.copy_(w2_ws2)

    def transform_weights(self, module: torch.nn.Module) -> None:
        """Transform CUTLASS-format NVFP4 weights to Marlin tiled format."""
        from tensorrt_llm.quantization.utils import marlin_utils

        # An AWQ-style checkpoint carries a per-channel pre-quant scale, which
        # ``load_quant_scales`` turns into ``fc31_act_scale``. CutlassFusedMoE
        # pre-multiplies the input by it; the Marlin kernel takes no activation
        # scale and this family's ``run_moe`` never applies one, so serving such
        # a checkpoint here would be silently wrong rather than merely slower.
        # Checked at this stage because that parameter does not exist until the
        # weights have been loaded, and refused rather than ignored.
        if getattr(module, "fc31_act_scale", None) is not None:
            raise ValueError(
                f"{type(module).__name__} cannot serve a checkpoint with a "
                "pre-quant activation scale (NVFP4_AWQ / NVFP4_ARC): the Marlin "
                "kernel applies no activation scale. Select a backend that does, "
                "e.g. moe_backend=CUTLASS.")

        # Standard CUTLASS loading (swizzles scales, computes alpha, etc.)
        super().transform_weights(module)

        num_experts = module.expert_size_per_partition
        hidden_size = module.hidden_size
        intermediate_size = module.intermediate_size_per_partition
        is_act_and_mul = module.intermediate_size_expand_ratio == 2
        group_size = module.scaling_vector_size  # 16

        # Actual (unpadded) dimensions
        N1 = intermediate_size * (2 if is_act_and_mul else 1)
        K1 = hidden_size
        N2 = hidden_size
        K2 = intermediate_size

        def unswizzle_scales(scale_3d, N_actual, K_actual):
            """Unswizzle packed int32 scales -> FP8 [num_experts, N, num_groups]."""
            num_groups = K_actual // group_size
            result = []
            for i in range(num_experts):
                # [N_padded, K//64] int32 -> float4_sf_dtype -> reverse -> FP8
                s_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                    scale_3d[i].view(float4_sf_dtype))
                s_fp8 = s_unswizzled.view(
                    torch.float8_e4m3fn)[:N_actual, :num_groups]
                result.append(s_fp8.unsqueeze(0))
            return torch.cat(result, 0)

        w13_scale = unswizzle_scales(module.w3_w1_weight_scale, N1, K1)
        w2_scale = unswizzle_scales(module.w2_weight_scale, N2, K2)
        w13_weight = module.w3_w1_weight.view(torch.uint8)[:, :N1, :K1 //
                                                           2].contiguous()
        w2_weight = module.w2_weight.view(torch.uint8)[:, :N2, :K2 //
                                                       2].contiguous()

        w13_gs = module.fc31_alpha.data.clone()
        w2_gs = module.fc2_alpha.data.clone()

        (w13, w13_s, w13_gs, w2, w2_s,
         w2_gs) = marlin_utils.prepare_nvfp4_moe_weights_for_marlin(
             w13=w13_weight,
             w13_scale=w13_scale,
             w13_global_scale=w13_gs,
             w2=w2_weight,
             w2_scale=w2_scale,
             w2_global_scale=w2_gs,
             hidden_size=hidden_size,
             intermediate_size_per_partition=intermediate_size,
             num_experts=num_experts,
             is_act_and_mul=is_act_and_mul,
             param_dtype=torch.bfloat16,
         )

        for name in (
                "w3_w1_weight",
                "w2_weight",
                "w3_w1_weight_scale",
                "w2_weight_scale",
                "fc31_alpha",
                "fc2_alpha",
        ):
            getattr(module, name).data.untyped_storage().resize_(0)

        module.w3_w1_weight = nn.Parameter(w13.view(torch.int64),
                                           requires_grad=False)
        module.w3_w1_weight_scale = nn.Parameter(w13_s.view(torch.int32),
                                                 requires_grad=False)
        module.fc31_alpha = nn.Parameter(w13_gs, requires_grad=False)
        module.w2_weight = nn.Parameter(w2.view(torch.int64),
                                        requires_grad=False)
        module.w2_weight_scale = nn.Parameter(w2_s.view(torch.int32),
                                              requires_grad=False)
        module.fc2_alpha = nn.Parameter(w2_gs, requires_grad=False)


class W4A16NVFP4CutlassFusedMoEMethod(NVFP4CutlassFusedMoEMethod):
    """Dequantize active NVFP4 experts into a BF16/FP16 workspace for CUTLASS."""

    quantizes_nvfp4_activations = False

    def _interleave_w3_w1_weight_scale(
            self, dst_w3_w1_weight_scale: torch.Tensor) -> None:
        # Dequantization reads linear scales, including host copies migrated
        # into resident slots by online EPLB.
        pass

    def _interleave_w2_weight_scale(self,
                                    dst_w2_weight_scale: torch.Tensor) -> None:
        # FC2 uses the same linear layout for resident and host copies.
        pass

    def dequant_active_experts_to_hp(
        self,
        module: torch.nn.Module,
        token_selected_experts: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Active-only dequant via Triton: static [E_total, N, K] workspace,
        active-mask kernel skips dequant for experts with no routed tokens.
        CUDA-graph capturable.

        Per-expert weight scale recovered as ``alpha * input_scale`` (NVFP4
        MoE loader stores alpha = amax_in*amax_w/(448*6)**2 and
        input_scale = (448*6)/amax_in).
        """
        from .triton_dequant_nvfp4 import (build_active_expert_mask,
                                           dequant_nvfp4_active_triton)

        fc31_w_scale_2 = module.fc31_alpha * module.fc31_input_scale
        fc2_w_scale_2 = module.fc2_alpha * module.fc2_input_scale

        sf_vec_size = module.scaling_vector_size
        E_total = module.w3_w1_weight.shape[0]

        active_mask = build_active_expert_mask(token_selected_experts, E_total)

        # FP4 weights as uint8 (2 fp4/byte); per-block scales as uint8 to
        # expose the unswizzled [E, N_pad, K_sf_pad] e4m3 bit layout.
        w3_w1_packed = module.w3_w1_weight.view(torch.uint8)
        w2_packed = module.w2_weight.view(torch.uint8)
        w3_w1_scale = module.w3_w1_weight_scale.view(torch.uint8)
        w2_scale = module.w2_weight_scale.view(torch.uint8)

        w3_w1_hp = dequant_nvfp4_active_triton(
            w3_w1_packed,
            w3_w1_scale,
            fc31_w_scale_2,
            active_mask,
            target_dtype=out_dtype,
            sf_vec_size=sf_vec_size,
        )
        w2_hp = dequant_nvfp4_active_triton(
            w2_packed,
            w2_scale,
            fc2_w_scale_2,
            active_mask,
            target_dtype=out_dtype,
            sf_vec_size=sf_vec_size,
        )

        return w3_w1_hp, w2_hp


class NVFP4CuteDslFusedMoEMethod(NVFP4CutlassFusedMoEMethod):

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False,
                                 expert_idx: int = -1):
        if not allow_partial_loading:
            assert w1_weight is not None and w3_weight is not None
        if w1_weight is None and w3_weight is None:
            return
        super().load_expert_w3_w1_weight(module,
                                         w1_weight,
                                         w3_weight,
                                         dst_w3_w1_weight,
                                         allow_partial_loading,
                                         expert_idx=expert_idx)
        # CuteDsl interleave deferred to process_weights_after_loading().

    @staticmethod
    def _interleave_fc1_rows(x: torch.Tensor) -> torch.Tensor:
        """Reorder FC1 rows (dim 0) into the gate/up interleave the fused
        gather+GEMM+activation kernel of this GPU reads.

        The Rubin (SM107) kernels consume ``[gate16, up16]`` groups; the
        Blackwell kernels consume ``[up64, gate64]`` groups. Weights and their
        block scales go through the same permutation.
        """
        if get_sm_version() == 107:
            return interleave_gate_and_linear(x, group_size=16, dim=0)
        return interleave_linear_and_gate(x, group_size=64, dim=0)

    @staticmethod
    def _interleave_w3_w1_weight(dst_w3_w1_weight: torch.Tensor):
        """Interleave FC1 weight for GEMM1 + SwiGLU fusion."""
        w3_w1_weight = dst_w3_w1_weight.cuda().view(float4_e2m1x2)
        w3_w1_weight_interleaved = (
            NVFP4CuteDslFusedMoEMethod._interleave_fc1_rows(w3_w1_weight))
        dst_w3_w1_weight.copy_(
            w3_w1_weight_interleaved.view(dst_w3_w1_weight.dtype))

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            expert_idx: int = -1):
        super().load_expert_w3_w1_weight_scale_nvfp4(module,
                                                     w1_weight_scale,
                                                     w3_weight_scale,
                                                     dst_w3_w1_weight_scale,
                                                     expert_idx=expert_idx)
        from ...locality_domain_utils import get_current_locality_domain
        is_locality_domain_weights = get_current_locality_domain() is not None
        locality_domain_factor = 2 if is_locality_domain_weights else 1
        # Interleave FC1 scales for GEMM1 + SwiGLU fusion.
        module.intermediate_size_per_partition * 2 // locality_domain_factor

        # CuteDsl interleave deferred to process_weights_after_loading().

    def _interleave_w3_w1_weight_scale_cute_dsl(
            self, module: torch.nn.Module,
            dst_w3_w1_weight_scale: torch.Tensor):
        """Interleave FC1 scales for GEMM1 + SwiGLU fusion (CuteDsl-specific)."""
        n = module.intermediate_size_per_partition * 2
        k = module.hidden_size
        sf_vec_size = module.scaling_vector_size
        w3_w1_weight_scale = dst_w3_w1_weight_scale.cuda().view(float4_sf_dtype)
        w3_w1_weight_scale_unswizzled = unswizzle_sf(w3_w1_weight_scale, n, k,
                                                     sf_vec_size).view(
                                                         n, k // sf_vec_size)
        w3_w1_weight_scale_unswizzled_interleaved = self._interleave_fc1_rows(
            w3_w1_weight_scale_unswizzled)
        w3_w1_weight_scale_interleaved = swizzle_sf(
            w3_w1_weight_scale_unswizzled_interleaved, n, k,
            sf_vec_size).view(n, k // sf_vec_size)
        dst_w3_w1_weight_scale.copy_(
            w3_w1_weight_scale_interleaved.view(dst_w3_w1_weight_scale.dtype))

    def _prepare_shared_weights_for_finalization(
            self, module: torch.nn.Module) -> None:
        # The base hook registers the shared (host) w3_w1 weights with the load
        # balancer for online EPLB migration. Apply the same gate/up interleave
        # that process_weights_after_loading() applies to the on-device weights,
        # so experts migrated into a slot land in the layout the fused CuteDsl
        # kernel expects (otherwise migrated slots are silently corrupted).
        super()._prepare_shared_weights_for_finalization(module)
        if not module.is_gated_activation:
            return
        shared = getattr(module, 'local_shared_w3_w1_tensors', None)
        if shared is None:
            return
        for expert_idx in range(shared.shape[0]):
            self._interleave_w3_w1_weight(shared[expert_idx])

    def _prepare_shared_weight_scales_for_finalization(
            self, module: torch.nn.Module) -> None:
        # Same as _prepare_shared_weights_for_finalization above, for the shared
        # (host) w3_w1 block scales.
        super()._prepare_shared_weight_scales_for_finalization(module)
        if not module.is_gated_activation:
            return
        shared = getattr(module, 'local_shared_w3_w1_scale_tensors', None)
        if shared is None:
            return
        for expert_idx in range(shared.shape[0]):
            self._interleave_w3_w1_weight_scale_cute_dsl(
                module, shared[expert_idx])

    def process_weights_after_loading(self, module: torch.nn.Module):
        # First let Cutlass parent do cat + pad + block_scale_interleave
        super().process_weights_after_loading(module)

        # Only interleave for gated activations (SwiGLU) where the fused
        # gather+GEMM+SwiGLU kernel expects interleaved gate/up weights.
        # For non-gated, the parent's block_scale_interleave format is already
        # the swizzled layout expected by the CuTe DSL grouped GEMM kernels.
        if not module.is_gated_activation:
            return

        # Then apply CuteDsl-specific interleave_linear_and_gate on the finalized buffers
        num_experts = module.w3_w1_weight.data.shape[0]
        for expert_idx in range(num_experts):
            self._interleave_w3_w1_weight(module.w3_w1_weight.data[expert_idx])
            self._interleave_w3_w1_weight_scale_cute_dsl(
                module, module.w3_w1_weight_scale.data[expert_idx])


class NVFP4PlusCuteDslFusedMoEMethod(NVFP4CuteDslFusedMoEMethod):
    """NVFP4_PLUS: E2M1 weights with one UE5M3 scale per 32 values, no global scale.

    Loads MXFP4 checkpoints. The E2M1 payload is kept as is, and every E8M0
    block scale becomes the UE5M3 code of the same power of two. Such a
    checkpoint has no ``weight_scale_2`` or ``input_scale``, so the NVFP4 flow
    leaves the per-expert alphas and the activation global scales at 1.
    """

    scaling_vector_size = NVFP4_PLUS_SF_VEC_SIZE
    checkpoint_has_global_scales = False
    # Scales an MXFP4 checkpoint never has. The kernels apply no global scale
    # and no AWQ pre-quant scale, so serving a checkpoint with them would
    # silently drop them.
    unsupported_scale_suffixes = ("input_scale", "weight_scale_2",
                                  "pre_quant_scale")

    def _check_checkpoint_weights(self, module: torch.nn.Module, weights: Dict,
                                  allow_partial_loading: bool) -> None:
        unsupported = sorted(key for key in weights
                             if key.endswith(self.unsupported_scale_suffixes))
        if unsupported:
            raise ValueError(
                "NVFP4_PLUS loads MXFP4 checkpoints, which have no "
                "input_scale, weight_scale_2 or pre_quant_scale, but this "
                f"checkpoint has {', '.join(unsupported[:3])}"
                f"{' ...' if len(unsupported) > 3 else ''}")
        super()._check_checkpoint_weights(module, weights,
                                          allow_partial_loading)

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            expert_idx: int = -1) -> None:
        super().load_expert_w3_w1_weight_scale_nvfp4(
            module,
            None if w1_weight_scale is None else e8m0_to_ue5m3(w1_weight_scale),
            None if w3_weight_scale is None else e8m0_to_ue5m3(w3_weight_scale),
            dst_w3_w1_weight_scale,
            expert_idx=expert_idx)

    def load_expert_w2_weight_scale_nvfp4(
            self, module: torch.nn.Module, w2_weight_scale: torch.Tensor,
            dst_w2_weight_scale: torch.Tensor) -> None:
        super().load_expert_w2_weight_scale_nvfp4(
            module, e8m0_to_ue5m3(w2_weight_scale), dst_w2_weight_scale)


class NVFP4CuteDslB12xFusedMoEMethod(NVFP4CutlassFusedMoEMethod):
    """NVFP4 quant method for the FlashInfer B12x MoE backend (SM120 / SM121).

    Inherits the full CUTLASS NVFP4 weight pipeline (cat + pad +
    block_scale_interleave) so the backend's
    hybrid prefill path can continue to consume the standard CUTLASS
    NVFP4 GroupGEMM layout via the inherited ``TrtllmCutlassNvfp4Impl.run_moe``.

    On top of that base layout, ``transform_weights`` materialises the
    b12x-specific weight tensors: SF un-normalization (multiply per-block
    FP8 scales by ``weight_scale_2 = fc_alpha * fc_input_scale``),
    ``convert_sf_to_mma_layout`` reshape, per-expert ``w*_alpha = 1 /
    fc_input_scale`` vectors, and a ``B12xMoEWrapper`` instance with a
    shared cross-layer output buffer. The wrapper and the bundled
    weight dict are attached to the MoE module as ``module.b12x_wrapper``
    / ``module._b12x_weights`` so the backend's ``run_moe`` can dispatch
    to them on decode-shape inputs without holding any kernel-prep logic
    of its own.
    """

    # b12x exposes two activation strings today: ``relu2`` (Nemotron-style
    # ``x * relu(x)``) and ``silu`` (SwiGLU-style ``x * silu(gate)``).
    _ACTIVATION_MAP = {
        ActivationType.Relu2: "relu2",
        ActivationType.Swiglu: "silu",
    }

    def transform_weights(self, module: torch.nn.Module) -> None:
        # Base class handles shared-weight finalization. The cache stage
        # handles load-balancer assignments and setup_quant_scales.
        # Leaves the standard CUTLASS NVFP4 weight + SF layout in place
        # for the inherited prefill path.
        super().transform_weights(module)

        try:
            from flashinfer import B12xMoEWrapper
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        except ImportError as e:
            raise RuntimeError(
                "NVFP4CuteDslB12xFusedMoEMethod requires the `flashinfer` package "
                "(B12xMoEWrapper, cute_dsl.utils.convert_sf_to_mma_layout). "
                f"Original import error: {e}") from e

        # ``_SHARED_MOE_OUTPUT_BUF`` lives next to the backend so all MoE
        # layers across the model share one wrapper-owned output buffer.
        from .fused_moe_cute_dsl_b12x import _SHARED_MOE_OUTPUT_BUF

        quant_config = getattr(module, "quant_config", None)
        is_w4a16_nvfp4 = (quant_config is not None
                          and quant_config.quant_algo == QuantAlgo.W4A16_NVFP4)

        num_local_experts = module.w3_w1_weight.shape[0]
        # Tensor shapes use the *padded* per-rank dims because TP partitions
        # may pad ``intermediate_size`` up to a kernel-friendly boundary.
        # Recover them from the actual stored tensors rather than the logical
        # model config so reshapes stay valid under TP > 1.
        _, w3w1_out_dim, _ = module.w3_w1_weight.shape  # (E, 2*I_pad, H//16)
        _, w2_out_dim, w2_in_packed = module.w2_weight.shape  # (E, H, I_pad//16)
        w3w1_in_dim = module.hidden_size
        w2_in_dim = w2_in_packed * 16

        # b12x reuses the per-expert ``w1_alpha`` tensor as both (a) the
        # online activation-quant ``global_scale`` and (b) the FC1 epilogue
        # output-dequant multiplier. That dual use is only self-consistent
        # when the FP4 weight block scales are stored in their *unnormalized*
        # form (raw ``max_block / FP4_MAX``), not divided out by the
        # per-tensor ``weight_scale_2``. HF / ModelOpt NVFP4 checkpoints
        # store the normalized variant so the FP8 block scales fit in range,
        # and TRT-LLM's NVFP4 loader preserves that form. To match b12x's
        # convention we recover ``weight_scale_2 = fc_alpha * fc_input_scale``
        # and multiply each expert's FP8 block scales by it before handing
        # them to ``convert_sf_to_mma_layout``. With the un-normalized scales
        # in place we pass ``w1_alpha = w2_alpha = 1 / fc_input_scale``
        # (== ``s_in``) so the kernel's dual-use cancels algebraically and
        # the stored input-side block scales remain FP8-representable.
        w1_w_scale_2 = (module.fc31_alpha * module.fc31_input_scale).to(
            torch.float32)
        w2_w_scale_2 = (module.fc2_alpha * module.fc2_input_scale).to(
            torch.float32)

        w1_sf_fp8_src = module.w3_w1_weight_scale.view(torch.float8_e4m3fn)
        w2_sf_fp8_src = module.w2_weight_scale.view(torch.float8_e4m3fn)
        w1_sf_fp8_norm = w1_sf_fp8_src.float()
        w2_sf_fp8_norm = w2_sf_fp8_src.float()

        if is_w4a16_nvfp4:
            w1_sf_fp8 = w1_sf_fp8_src
            w2_sf_fp8 = w2_sf_fp8_src
        else:
            # Broadcast per-expert scalar over the trailing dims (E, *).
            bcast1 = w1_w_scale_2.view(-1, *([1] * (w1_sf_fp8_norm.dim() - 1)))
            bcast2 = w2_w_scale_2.view(-1, *([1] * (w2_sf_fp8_norm.dim() - 1)))
            w1_sf_fp8 = (w1_sf_fp8_norm * bcast1).to(torch.float8_e4m3fn)
            w2_sf_fp8 = (w2_sf_fp8_norm * bcast2).to(torch.float8_e4m3fn)

        w1_sf_b12x = convert_sf_to_mma_layout(w1_sf_fp8,
                                              m=w3w1_out_dim,
                                              k=w3w1_in_dim,
                                              num_groups=num_local_experts)
        w2_sf_b12x = convert_sf_to_mma_layout(w2_sf_fp8,
                                              m=w2_out_dim,
                                              k=w2_in_dim,
                                              num_groups=num_local_experts)

        if is_w4a16_nvfp4:
            # W4A16 path: BF16 activations multiplied by FP4 weights.
            # FlashInfer's W4A16 packer expects the ModelOpt scale contract:
            # normalized FP8 block scales plus per-expert ``weight_global_scale``.
            w1_alpha_b12x = w1_w_scale_2.to(torch.float32).contiguous()
            w2_alpha_b12x = w2_w_scale_2.to(torch.float32).contiguous()
            fc2_input_scale_b12x = None
        else:
            w1_alpha_b12x = ((1.0 / module.fc31_input_scale).expand(
                module.num_experts).to(torch.float32).contiguous())
            w2_alpha_b12x = ((1.0 / module.fc2_input_scale).expand(
                module.num_experts).to(torch.float32).contiguous())
            fc2_input_scale_b12x = (1.0 / module.fc2_input_scale).to(
                torch.float32)

        # TRT-LLM packs 16 FP4 values per int64. flashinfer's internal
        # ``view(torch.float4_e2m1fn_x2)`` requires byte-contiguous storage
        # (stride[-1] == 1 in bytes); a uint8 view of the int64 tensor
        # provides that without copying.
        module._b12x_weights = dict(
            w1_weight=module.w3_w1_weight.view(torch.uint8),
            w1_weight_sf=w1_sf_b12x,
            w1_alpha=w1_alpha_b12x,
            w2_weight=module.w2_weight.view(torch.uint8),
            w2_weight_sf=w2_sf_b12x,
            w2_alpha=w2_alpha_b12x,
            fc2_input_scale=fc2_input_scale_b12x,
        )

        if module.activation_type not in self._ACTIVATION_MAP:
            supported = ", ".join(a.name for a in self._ACTIVATION_MAP)
            raise ValueError(
                f"NVFP4CuteDslB12xFusedMoEMethod does not support activation "
                f"{ActivationType(module.activation_type).name}; "
                f"supported: {supported}.")

        # The model config may carry the logical intermediate size while the
        # NVFP4 weight tensors are padded for kernel alignment. FlashInfer's
        # CUDA-graph workspace must match the stored tensors.
        b12x_intermediate_size = w2_in_dim

        module.b12x_wrapper = B12xMoEWrapper(
            num_experts=module.num_experts,
            top_k=module.routing_method.experts_per_token,
            hidden_size=module.hidden_size,
            intermediate_size=b12x_intermediate_size,
            use_cuda_graph=getattr(module, "_b12x_use_cuda_graph", False),
            max_num_tokens=module.moe_max_num_tokens,
            activation=self._ACTIVATION_MAP[module.activation_type],
            quant_mode="w4a16" if is_w4a16_nvfp4 else "nvfp4",
        )

        # Replace the wrapper's per-instance output buffer with a shared one.
        # Layers run sequentially on a single stream, and a multi-chunk forward
        # copies every chunk but the last out of it, the trailing ``torch.cat``
        # the last (the backend declares ``run_moe_reuses_buffers``), so a
        # single buffer of the right shape is correct and saves
        # ``(num_moe_layers - 1) * max_num_tokens * hidden_size * 2`` bytes —
        # ~2.5 GB on Nemotron-Super-120B with ``max_num_tokens=2048``,
        # ``hidden=8192``, bf16, 80 MoE layers.
        if module.b12x_wrapper._moe_output is not None:
            buf = module.b12x_wrapper._moe_output
            key = (buf.shape[0], buf.shape[1], buf.dtype, str(buf.device))
            shared = _SHARED_MOE_OUTPUT_BUF.get(key)
            if shared is None:
                _SHARED_MOE_OUTPUT_BUF[key] = buf
            else:
                # Free the freshly allocated buffer; reuse the existing one.
                module.b12x_wrapper._moe_output = shared

        logger.info_once(
            f"NVFP4CuteDslB12xFusedMoEMethod active: hidden={module.hidden_size}, "
            f"intermediate={b12x_intermediate_size}, "
            f"experts={module.num_experts}, top_k="
            f"{module.routing_method.experts_per_token}, "
            f"activation={self._ACTIVATION_MAP[module.activation_type]}, "
            f"quant_mode={'w4a16' if is_w4a16_nvfp4 else 'nvfp4'}.",
            key="cute_dsl_b12x_moe_active",
        )


class NVFP4MegaMoECuteDslMethod(NVFP4FusedMoEMethod):
    """NVFP4 weight lifecycle for the MegaMoE CuteDSL backend.

    Inherits directly from :class:`NVFP4FusedMoEMethod` (NOT from
    :class:`NVFP4CutlassFusedMoEMethod`). The parent raw
    ``w3_w1_weight`` buffer must stay in the natural unpadded NVFP4 byte
    layout ``(slots, expand_intermediate, hidden//2)`` so the
    ``[w3 | w1]`` boundary is stable before MegaMoE's host-side
    transform. The derived ``mega_fc*_weight`` buffers also keep natural
    ``(slots, N, K_bytes)`` storage so K is the innermost stride-1 axis;
    the runner presents them to the kernel as non-contiguous
    ``transpose(1, 2)`` views with logical ``(slots, K_bytes, N)``
    shapes. Cutlass's child overrides ``get_weights_shapes`` to pad
    ``expand_intermediate`` up to ``NVFP4_ROW_ALIGNMENT == 128``; that
    M-axis padding would shift the ``w3 | w1`` boundary inside
    ``w3_w1_weight`` and silently break the host-side gate/up interleave
    for any model where ``expand_intermediate % 128 != 0``. Inheriting
    the grandparent keeps the raw buffer naturally sized and removes the
    latent coupling.

    The lifecycle in this class:

    1. ``create_weights`` registers the standard NVFP4 parameters via
       the grandparent (raw layout, no Cutlass M-axis pad), then adds
       MegaMoE-format derived parameters
       (``mega_fc1_weight`` / ``mega_fc1_weight_sf`` /
       ``mega_fc2_weight`` / ``mega_fc2_weight_sf``).
    2. The four ``load_expert_*`` abstract hooks stash raw checkpoint
       shards in ``tmp_cutlass_*`` dicts keyed by ``(dst_base,
       expert_idx)`` -- identical to the Cutlass loader pattern but
       inlined here so MegaMoE owns the layout contract end-to-end and
       can never accidentally pick up Cutlass-specific interleaves if
       the Cutlass loader evolves.
    3. ``process_weights_after_loading`` cats ``[w3 | w1]`` along M
       WITHOUT applying ``block_scale_interleave`` (the kernel needs
       raw bytes), runs grandparent's
       ``process_weights_after_loading`` for alpha / input_scale reconcile
       (with MegaMoE-specific per-expert FC2 alpha input scales), builds the
       MegaMoE-format derived tensors, and fills the per-slot
       ``fc1_norm_const`` tensor from each expert's raw ``w2.input_scale``.

    EPLB support is ``SUPPORTED`` with DERIVED-ONLY migration (the
    MegaMoE-DeepGemm pattern): dynamic EPLB migrates the ``mega_fc*``
    derived parameters and ``fc1_norm_const`` via CPU shared staging, plus
    the per-expert ``fc*_alpha`` / ``fc*_weight_scale_2`` handled by the
    NVFP4 parent. The RAW source params are NOT migration targets (see
    :meth:`_finalize_shared_weights`, ``_eplb_migrate_raw_block_scales``)
    and are freed unconditionally after packing (``run_moe`` reads only
    the mega buffers). Dynamic EPLB + hot weight RELOAD is unsupported.
    """

    eplb_support_status = EplbSupportStatus.SUPPORTED

    # Raw block scales are freed after packing; migrating them would slice
    # 0-element placeholders (see class docstring).
    _eplb_migrate_raw_block_scales = False

    # On-device NVFP4 byte formats. Same constants the Cutlass child
    # uses; they describe the NVFP4 weight / FP8 block-scale packing,
    # not anything Cutlass-kernel-specific.
    weight_dtype = FUSED_MOE_NVFP4_WEIGHT_DTYPE
    block_scales_dtype = FUSED_MOE_NVFP4_WEIGHT_BLOCK_SCALE_DTYPE

    # How many routed slots the MegaMoE-format transform converts at a time.
    #
    # The transform materializes several contiguous copies of whatever it is
    # handed, so a whole-layer call peaks at a multiple of that layer's routed
    # weights on top of the already-allocated destinations. Bounding the call
    # bounds the peak; it does not change the result, because the transform is
    # per-slot independent (see _build_mega_format_weights).
    #
    # 16 is a compromise, not a tuned value: small enough that the transient
    # stays well under a GiB at EP8 (a whole layer there is ~1.15 GiB, which is
    # precisely the allocation that failed in job 489557), large enough that a
    # 112-slot layer is 7 calls rather than 112. Lower it if a future topology
    # is tighter; there is no correctness constraint on the value, and
    # test_mega_format_transform_is_slot_blockwise covers uneven final chunks.
    MEGA_FORMAT_SLOT_CHUNK = 16

    def prepare_streaming_expert_load(self, module: torch.nn.Module) -> None:
        # Like the Cutlass child this backend stages the w3_w1 halves, and it
        # additionally tracks which w2 rows a partial load covered. Every one of
        # those containers is created lazily on the load path, which a
        # multi-threaded streaming loader cannot do safely.
        super().prepare_streaming_expert_load(module)
        # This backend keeps its raw NVFP4 source params as 0-element
        # placeholders and only rematerializes them inside its own
        # load_weights, which a streaming loader bypasses -- so without this
        # the first per-expert write indexes an empty tensor
        # ("index 0 is out of bounds for dimension 0 with size 0").
        # process_weights_after_loading shrinks them again after packing.
        self._materialize_source_params(module)
        module.tmp_cutlass_w3_w1_weights = {}
        module.tmp_cutlass_w3_w1_weight_scales = {}
        module._streamed_w2_covered = set()
        module._streamed_w2_scale_covered = set()

    def _resolve_staged_w3_w1_weight(self, entry: Dict[str,
                                                       torch.Tensor]) -> None:
        """Cat + pad one staged expert's w3_w1 halves into its destination."""
        w3 = entry.get('w3')
        w1 = entry.get('w1')
        dst = entry['dst']
        if w3 is not None and w1 is not None:
            cat_weight = torch.cat([w3, w1], dim=0)
            cat_weight = self._maybe_padding_shape(cat_weight, dst)
            dst.copy_(cat_weight, non_blocking=True)

    def _resolve_staged_w3_w1_weight_scale(
            self, entry: Dict[str, torch.Tensor]) -> None:
        """Cat + pad one staged expert's w3_w1 block scales.

        Deliberately **no** ``block_scale_interleave``, unlike the Cutlass
        sibling's resolver of the same name: MegaMoE's kernel does its own
        16-atom gate/up interleave and ``to_blocked`` swizzle later, in
        ``_build_mega_format_weights``.
        """
        w3_scale = entry.get('w3')
        w1_scale = entry.get('w1')
        dst = entry['dst']
        if w3_scale is not None and w1_scale is not None:
            cat_scale = torch.cat([w3_scale, w1_scale], dim=0)
            cat_scale = self._maybe_padding_shape(cat_scale, dst)
            dst.copy_(cat_scale)

    def finalize_streamed_expert(self, module: torch.nn.Module,
                                 local_slot_id: int) -> None:
        """Resolve just this slot's staged halves, as soon as it is loaded.

        Without this the staged halves -- a **second copy** of the routed-expert
        weights -- accumulate across the whole load, because a loader that
        groups its work by shard FILE (Kimi K3 does) finishes a given layer only
        when the last of its slots happens to land, which can be arbitrarily
        late. That is survivable at EP16 (56 rank-local experts) and is not at
        EP8 (112): the DEP8 disagg generation worker OOM'd inside
        ``setup_engine`` having had the whole card free beforehand.

        🔴 This override was previously blocked, and the note that stood here
        said why: ``_streamed_coverage`` used to decide which slots a load had
        populated by **counting staged dict entries**, so draining them per
        expert would have reported zero coverage and turned a complete load into
        a spurious "partially covered" error. That accounting now reads
        ``_streamed_expert_slots`` for the streamed case -- which records the
        same fact and survives draining -- so the two concerns are no longer
        entangled. Keep them unentangled: anything that needs to know what a
        streamed load covered should ask ``_streamed_expert_slots``, not the
        staging dicts.

        ``dict.pop`` is atomic, so concurrent loader threads draining different
        slots need no lock.
        """
        self._finalize_staged_w3_w1_expert(
            module,
            local_slot_id,
            self._resolve_staged_w3_w1_weight,
            self._resolve_staged_w3_w1_weight_scale,
        )

    def _get_fc2_alpha_input_scale(
        self,
        module: torch.nn.Module,
        local_slot_id: int,
        expert_id: int,
    ) -> torch.Tensor:
        """Use the per-expert FC2-input scale produced by this backend.

        MegaMoE CuteDSL quantizes the FC1/SwiGLU output inside the kernel using
        ``fc1_norm_const[expert] = 1 / raw_w2.input_scale[expert]``. The FC2
        alpha must use the same per-expert reciprocal scale instead of the
        base-class conservative layer scalar, otherwise the FC2 dequant scale
        no longer matches the actual FC2 input quantization.

        FC1 alpha intentionally stays on the base-class layer scalar because
        ``MegaMoECuteDsl.quantize_input`` quantizes the shared input activation
        once with ``module.fc31_input_scale`` before routing.
        """
        del local_slot_id
        entry = module.tmp_raw_input_scales.get(int(expert_id))
        if entry is None or 'w2' not in entry:
            raise ValueError(
                f"Missing raw w2.input_scale for expert {int(expert_id)} "
                "while building MegaMoE CuteDSL fc2_alpha.")
        return entry['w2'][...].reshape([]).to(dtype=torch.float32).reciprocal()

    # -----------------------------------------------------------------
    # Shape helpers delegate to the seven-plane ABI used by the arena.
    # -----------------------------------------------------------------
    @staticmethod
    def _live_weight_bundle_layout(hidden: int,
                                   intermediate: int,
                                   expand_intermediate: Optional[int] = None):
        from ..kernels.megamoe_scheduler.sami.geometry import BundleLayout

        return BundleLayout.create(
            hidden=int(hidden),
            intermediate=int(intermediate),
            expand_intermediate=(None if expand_intermediate is None else
                                 int(expand_intermediate)),
        )

    @staticmethod
    def _live_weight_plane(bundle, name: str):
        try:
            return next(plane for plane in bundle.planes if plane.name == name)
        except StopIteration as error:
            raise RuntimeError(
                f"canonical live-weight bundle is missing plane {name!r}"
            ) from error

    @classmethod
    def fc1_sf_flat_size(cls, intermediate: int, hidden: int) -> int:
        """Return the canonical FC1 scale-factor elements per slot."""
        bundle = cls._live_weight_bundle_layout(hidden, intermediate)
        plane = cls._live_weight_plane(bundle, "mega_fc1_weight_sf")
        assert plane.storage is not None
        return plane.storage.elements_per_slot

    @classmethod
    def fc2_sf_flat_size(cls, hidden: int, intermediate: int) -> int:
        """Return the canonical FC2 scale-factor elements per slot."""
        bundle = cls._live_weight_bundle_layout(hidden, intermediate)
        plane = cls._live_weight_plane(bundle, "mega_fc2_weight_sf")
        assert plane.storage is not None
        return plane.storage.elements_per_slot

    # Source-checkpoint tensors kept as 0-element placeholders outside the
    # load window so the full source set and the mega buffers never coexist
    # (streaming load: peak = steady set + ONE layer of sources).
    _STREAMED_SOURCE_PARAMS = ("w3_w1_weight", "w3_w1_weight_scale",
                               "w2_weight", "w2_weight_scale")

    # Serializes the transient source-set window (materialize -> load ->
    # eager finalize) across MODULES: the generic loader runs module loads
    # on a ThreadPoolExecutor, and concurrent windows would break the
    # "peak = steady set + ONE layer" bound. Class-level on purpose.
    _streamed_transient_lock = threading.Lock()

    def live_weight_plane_spec(self, module: torch.nn.Module):
        """Return the canonical seven-plane ABI for this quantized module."""
        return self._live_weight_bundle_layout(
            hidden=int(module.hidden_size),
            intermediate=int(module.intermediate_size_per_partition),
            expand_intermediate=int(
                module.expand_intermediate_size_per_partition),
        )

    def assert_live_weight_aliases(self, module: torch.nn.Module,
                                   arena) -> None:
        """Fail if loading or transformation replaced an arena-backed plane."""
        if self.live_weight_plane_spec(module) != arena.bundle:
            raise RuntimeError(
                "MoE rebalance arena does not match the quant-method plane spec"
            )
        if not (len(arena.bundle.planes) == len(arena.local_plane_views) == len(
                arena.tekit_alias_views)):
            raise RuntimeError(
                "MoE rebalance live-plane collections differ in length")
        for plane, arena_view, alias in zip(
                arena.bundle.planes,
                arena.local_plane_views,
                arena.tekit_alias_views,
        ):
            current = getattr(module, plane.name, None)
            if current is None or bool(getattr(current, "is_meta", False)):
                raise RuntimeError(
                    f"MoE rebalance live weight plane {plane.name!r} is not materialized"
                )
            if (tuple(current.shape) != tuple(alias.shape)
                    or tuple(current.stride()) != tuple(alias.stride())
                    or current.dtype != alias.dtype
                    or current.device != alias.device):
                raise RuntimeError(
                    f"MoE rebalance live weight plane {plane.name!r} changed layout after binding"
                )
            pointers = (
                int(current.data_ptr()),
                int(alias.data_ptr()),
                int(arena_view.data_ptr()),
            )
            if pointers[0] != pointers[1] or pointers[1] != pointers[2]:
                raise RuntimeError(
                    f"MoE rebalance live weight plane {plane.name!r} changed storage after binding"
                )

    def _bind_live_weight_planes(self, module: torch.nn.Module, arena) -> None:
        """Alias MegaMoE's seven live parameters onto its rebalance arena."""
        expected_bundle = self.live_weight_plane_spec(module)
        if expected_bundle != arena.bundle:
            raise RuntimeError(
                "MoE rebalance arena does not match the quant-method plane spec"
            )
        expected_names = tuple(plane.name for plane in expected_bundle.planes)
        if tuple(arena.plane_names) != expected_names:
            raise RuntimeError(
                "MoE rebalance arena plane order is not canonical")
        rebound = False
        for name, arena_view, alias in zip(arena.plane_names,
                                           arena.local_plane_views,
                                           arena.tekit_alias_views):
            old = getattr(module, name, None)
            if old is None:
                raise RuntimeError(
                    f"MoE rebalance live weight plane {name!r} was not registered"
                )
            if (tuple(alias.shape) != tuple(old.shape)
                    or tuple(alias.stride()) != tuple(old.stride())
                    or alias.dtype != old.dtype):
                raise RuntimeError(
                    f"MoE rebalance arena alias for {name!r} has an incompatible layout"
                )
            if (not alias.is_cuda
                    or int(alias.data_ptr()) != int(arena_view.data_ptr())):
                raise RuntimeError(
                    f"MoE rebalance arena alias for {name!r} is not its allocator view"
                )
            if old.is_meta:
                setattr(
                    module,
                    name,
                    torch.nn.Parameter(alias, requires_grad=old.requires_grad),
                )
                rebound = True
            else:
                try:
                    old.data = alias
                except RuntimeError as error:
                    raise RuntimeError(
                        f"MoE rebalance failed to bind live plane {name!r}: {error}"
                    ) from error
        if rebound:
            self.setup_quant_scales(module)
        # Arena pages start zeroed. Restore the create-time value of the
        # per-expert scalars on every row, so an expert whose checkpoint leaves
        # them unset computes as it does without the load balancer.
        for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const"):
            plane = getattr(module, name, None)
            if plane is not None:
                plane.data.fill_(1.0)
        self.assert_live_weight_aliases(module, arena)

    # -----------------------------------------------------------------
    # create_weights: register MegaMoE-format parameters in addition to
    # the grandparent's standard NVFP4 parameters.
    # -----------------------------------------------------------------
    def create_weights(self, module: torch.nn.Module):
        # Resolve the seven-plane descriptor before the parent materializes any
        # source or derived Parameters; a per-layer dynamic EPLB arena is
        # allocated from it first.
        bundle = self.live_weight_plane_spec(module)
        # Fail fast: the derived-only EPLB migration path registers no bias
        # staging.
        if module.bias and self.need_load_shared_weights(module):
            raise NotImplementedError(
                "NVFP4MegaMoECuteDslMethod does not support expert bias "
                "together with dynamic-EPLB shared weight loading.")
        layer_load_balancer = getattr(module, "layer_load_balancer", None)
        arena = None
        if (layer_load_balancer is not None
                and layer_load_balancer.produces_replica_plan):
            # Collective over EP: every rank allocates its H + S live-weight
            # arena here.
            arena = layer_load_balancer.allocate_arena(
                bundle=bundle,
                ep_process_group=module.ep_process_group,
                mapping=module.mapping,
                device=int(module.mapping.local_rank),
                layer_idx=module.layer_idx,
            )

        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        self.block_scales_vec_size = torch.iinfo(
            self.block_scales_dtype).bits // 8
        # Grandparent's ``get_weights_shapes`` is the un-padded NVFP4
        # variant, so ``w3_w1_weight.shape[1] == expand_intermediate``
        # exactly. ``_build_mega_format_weights`` relies on this when it
        # slices ``[:intermediate, :]`` and ``[intermediate:, :]`` to
        # separate w3 from w1; a Cutlass-style 128-row M pad would put
        # zero pad rows between w1 and the boundary and break the
        # 16-atom gate/up interleave.
        super().create_weights(module, self.weight_dtype, weight_vec_size,
                               self.block_scales_dtype,
                               self.block_scales_vec_size)

        # Streaming load: shrink the source params to 0-element placeholders
        # (full shapes preserved in rebuild_tensor_metadata); load_weights
        # rematerializes one module at a time. Otherwise init materializes
        # the full source set AND the mega buffers (~229 GB/rank).
        for _name in self._STREAMED_SOURCE_PARAMS:
            _p = getattr(module, _name)
            replace_parameter_and_save_metadata(
                module, _name,
                nn.Parameter(torch.empty(0, dtype=_p.dtype),
                             requires_grad=False),
                module.rebuild_tensor_metadata)
        # Rebind quant_scales to the placeholders so the full-size CPU
        # init tensors are actually released.
        self.setup_quant_scales(module)

        # The generic NVFP4 source/checkpoint Parameters created above use
        # the resident axis H (``expert_size_per_partition``). Only the seven
        # tensors consumed directly by the MegaMoE kernel use M = H + S.
        num_resident_experts = int(module.expert_size_per_partition)
        num_compute_slots = int(module.compute_slot_count)
        if num_compute_slots < num_resident_experts:
            raise ValueError(
                "MegaMoE compute_slot_count must cover every resident expert: "
                f"M={num_compute_slots}, H={num_resident_experts}.")

        planes = {plane.name: plane for plane in bundle.planes}

        def storage_metadata(name: str, slots: int):
            plane = planes[name]
            return plane.storage_metadata(slots)

        def storage_parameter(name: str, factory=torch.empty) -> nn.Parameter:
            shape, stride, dtype_name, _, _ = storage_metadata(
                name, num_compute_slots)
            tensor = factory(shape, dtype=getattr(torch, dtype_name))
            if tuple(tensor.stride()) != stride:
                raise RuntimeError(
                    f"{name} canonical storage descriptor is not contiguous")
            return nn.Parameter(tensor, requires_grad=False)

        # The NVFP4 parent owns alpha construction. Derive the resident and
        # compute shapes from its canonical planes, preserve the resident
        # values, and refresh setup_quant_scales after the final identities are
        # installed.
        for name in ("fc31_alpha", "fc2_alpha"):
            resident = getattr(module, name)
            resident_shape, _, dtype_name, _, _ = storage_metadata(
                name, num_resident_experts)
            target_shape, _, _, _, _ = storage_metadata(name, num_compute_slots)
            if (tuple(resident.shape) != resident_shape
                    or resident.dtype != getattr(torch, dtype_name)):
                raise RuntimeError(
                    f"{name} source layout must be {resident_shape} "
                    f"{dtype_name}; got {tuple(resident.shape)} "
                    f"{resident.dtype}.")
            if target_shape != resident_shape:
                expanded = resident.detach().new_ones(target_shape)
                expanded[:num_resident_experts].copy_(resident.detach())
                module.register_parameter(
                    name, nn.Parameter(expanded, requires_grad=False))

        # Only the four derived weight/SF buffers are newly registered here.
        # Their storage descriptors match the loader; the launch path exposes
        # the two weight buffers as zero-copy transposed kernel views.
        for name in (
                "mega_fc1_weight",
                "mega_fc1_weight_sf",
                "mega_fc2_weight",
                "mega_fc2_weight_sf",
        ):
            module.register_parameter(name, storage_parameter(name))

        # Per-expert FC1-output (= FC2-input) NVFP4 quantization norm_const is
        # initialized to one and populated after loading from w2.input_scale.
        # The ones come from the factory: MetaInitMode keeps torch.ones tensors
        # real but rejects any later write into a meta tensor.
        module.register_parameter(
            "fc1_norm_const", storage_parameter("fc1_norm_const", torch.ones))

        # Alpha Parameters may have been resized or rebound after the parent
        # built its view; refresh it against the final seven-plane identities.
        self.setup_quant_scales(module)
        if arena is not None:
            self._bind_live_weight_planes(module, arena)

    def cache_derived_state(self, module: torch.nn.Module) -> None:
        super().cache_derived_state(module)
        layer_load_balancer = getattr(module, "layer_load_balancer", None)
        if (layer_load_balancer is None
                or not layer_load_balancer.produces_replica_plan):
            return
        # Loading and transformation must leave the seven planes on the arena;
        # the layer handle then builds its HALO-Q/TMA producer against them.
        arena = layer_load_balancer.live_weight_arena
        if arena is None:
            raise RuntimeError(
                "per-layer dynamic EPLB layer has no live-weight arena")
        arena.assert_identity()
        self.assert_live_weight_aliases(module, arena)
        layer_load_balancer.bind_backend(module)

    def _materialize_source_params(self, module: torch.nn.Module):
        """Rematerialize this module's streamed source params (full shape)
        so the loader can fill them; no-op when already materialized.
        """
        for name in self._STREAMED_SOURCE_PARAMS:
            p = getattr(module, name, None)
            if (p is not None and p.data.numel() == 0
                    and name in module.rebuild_tensor_metadata):
                meta = module.rebuild_tensor_metadata[name]['meta']
                module.register_parameter(
                    name,
                    nn.Parameter(torch.empty_like(meta, device="cuda"),
                                 requires_grad=False))

    def _finalize_shared_weights(self, module: torch.nn.Module):
        # Derived-only EPLB migration: skip the base raw-weight
        # registration -- the balancer would IndexError slicing the freed
        # 0-element raw placeholders (see class docstring).
        if not self.need_load_shared_weights(module):
            return
        if not hasattr(module, 'local_shared_w3_w1_tensors'):
            # Already finalized (idempotent, mirroring the base contract).
            return
        if module.bias:
            raise ValueError(
                "MegaMoE-CuteDSL EPLB shared loading does not support "
                "expert bias.")
        delattr(module, 'local_shared_w3_w1_tensors')
        delattr(module, 'local_shared_w2_tensors')
        module.layer_load_balancer.host_tensor_sharer.finalize_layer_weights()

    def load_weights(self,
                     module: torch.nn.Module,
                     weights: List[Dict],
                     weight_loading_mode: MoEWeightLoadingMode,
                     allow_partial_loading: bool = False):
        if allow_partial_loading:
            raise NotImplementedError(
                "MegaMoE-CuteDSL only supports full initial weight loading.")

        # The transient source-set window is serialized across modules
        # (_streamed_transient_lock).
        with NVFP4MegaMoECuteDslMethod._streamed_transient_lock:
            self._materialize_source_params(module)
            super().load_weights(module,
                                 weights,
                                 weight_loading_mode,
                                 allow_partial_loading=allow_partial_loading)

    # -----------------------------------------------------------------
    # Loader overrides (4x @abstractmethod hooks on the grandparent).
    # Each one stashes the raw checkpoint shard in a tmp dict keyed by
    # (dst_base, expert_idx) -- identical pattern to Cutlass's loaders
    # but inlined here so MegaMoE owns the layout end-to-end and never
    # picks up Cutlass-side interleave / alignment changes by accident.
    # -----------------------------------------------------------------
    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False,
                                 expert_idx: int = -1):
        assert w1_weight is not None and w3_weight is not None
        device = dst_w3_w1_weight.device
        w1_weight_shard = load_weight_shard(w1_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w3_weight_shard = load_weight_shard(w3_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)

        if not hasattr(module, 'tmp_cutlass_w3_w1_weights'):
            module.tmp_cutlass_w3_w1_weights = {}
        assert expert_idx >= 0, "expert_idx must be provided for stable dict key"
        dst_base = dst_w3_w1_weight.storage().data_ptr()
        dict_key = (dst_base, expert_idx)
        expert_entry = module.tmp_cutlass_w3_w1_weights.setdefault(dict_key, {})
        expert_entry['dst'] = dst_w3_w1_weight
        expert_entry['w1'] = w1_weight_shard.contiguous().view(
            dst_w3_w1_weight.dtype)
        expert_entry['w3'] = w3_weight_shard.contiguous().view(
            dst_w3_w1_weight.dtype)

    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False):
        assert w2_weight is not None
        device = dst_w2_weight.device
        w2_weight_shard = load_weight_shard(w2_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)
        cast_w2_weight_shard = w2_weight_shard.contiguous().view(
            dst_w2_weight.dtype)
        cast_w2_weight_shard = self._maybe_padding_shape(
            cast_w2_weight_shard, dst_w2_weight)
        dst_w2_weight.copy_(cast_w2_weight_shard, non_blocking=True)
        if not hasattr(module, '_streamed_w2_covered'):
            module._streamed_w2_covered = set()
        module._streamed_w2_covered.add(dst_w2_weight.data_ptr())

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            expert_idx: int = -1):
        device = dst_w3_w1_weight_scale.device
        w1_weight_scale = load_weight_shard(w1_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w3_weight_scale = load_weight_shard(w3_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)

        if not hasattr(module, 'tmp_cutlass_w3_w1_weight_scales'):
            module.tmp_cutlass_w3_w1_weight_scales = {}
        assert expert_idx >= 0, "expert_idx must be provided for stable dict key"
        dst_base = dst_w3_w1_weight_scale.storage().data_ptr()
        dict_key = (dst_base, expert_idx)
        expert_entry = module.tmp_cutlass_w3_w1_weight_scales.setdefault(
            dict_key, {})
        expert_entry['dst'] = dst_w3_w1_weight_scale
        expert_entry['w3'] = w3_weight_scale.contiguous().view(
            dst_w3_w1_weight_scale.dtype)
        expert_entry['w1'] = w1_weight_scale.contiguous().view(
            dst_w3_w1_weight_scale.dtype)

    def load_expert_w2_weight_scale_nvfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        device = dst_w2_weight_scale.device
        w2_weight_scale = load_weight_shard(w2_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)
        src_w2_scale_size = w2_weight_scale.shape[1]
        adjusted_dst_w2_scale_size = (dst_w2_weight_scale.shape[1] *
                                      self.block_scales_vec_size)
        assert adjusted_dst_w2_scale_size >= src_w2_scale_size, (
            "adjusted_dst_w2_scale_size must be >= src_w2_scale_size")
        if adjusted_dst_w2_scale_size > src_w2_scale_size:
            w2_weight_scale = torch.nn.functional.pad(
                w2_weight_scale,
                (0, adjusted_dst_w2_scale_size - src_w2_scale_size), "constant",
                0).contiguous()
        cast_w2_weight_scale = w2_weight_scale.view(dst_w2_weight_scale.dtype)
        cast_w2_weight_scale = self._maybe_padding_shape(
            cast_w2_weight_scale, dst_w2_weight_scale)
        dst_w2_weight_scale.copy_(cast_w2_weight_scale)
        if not hasattr(module, '_streamed_w2_scale_covered'):
            module._streamed_w2_scale_covered = set()
        module._streamed_w2_scale_covered.add(dst_w2_weight_scale.data_ptr())

    @staticmethod
    def _maybe_padding_shape(source_tensor: torch.Tensor,
                             dst_tensor: torch.Tensor) -> torch.Tensor:
        """Pad ``source_tensor`` (2D) to match ``dst_tensor.shape``.

        Defensive symmetry with the Cutlass loader pattern. With the
        grandparent's un-padded ``get_weights_shapes`` the dst/source
        shapes should already match for every MegaMoE-supported shape;
        keeping the helper means any future drift (e.g. a new alignment
        constant on the grandparent) fails loudly only on real
        mismatches instead of producing wrong byte slices.
        """
        assert len(source_tensor.shape) == 2 and len(
            dst_tensor.shape) == 2, ("Only support 2D weights padding for now.")
        dst_row, dst_col = dst_tensor.shape
        src_row, src_col = source_tensor.shape
        if src_row != dst_row or src_col != dst_col:
            source_tensor = torch.nn.functional.pad(
                source_tensor, (0, dst_col - src_col, 0, dst_row - src_row),
                "constant", 0).contiguous()
        return source_tensor

    # -----------------------------------------------------------------
    # process_weights_after_loading: cat raw shards (NO interleave),
    # build EPLB shared-staging mega buffers BEFORE the parent deletes
    # the shared scale staging, reconcile alphas/input scales via
    # parent, build routed MegaMoE-format derived tensors, register
    # mega-format CPU staging with the load balancer. ``fc1_norm_const`` is
    # built before the parent deletes raw input-scale staging.
    # -----------------------------------------------------------------
    def _streamed_coverage(self, module: torch.nn.Module) -> Dict[str, int]:
        """Per-component count of routed local experts that received data.
        A w3_w1 stash entry counts only when BOTH halves arrived; the
        direct-copy w2 paths are tracked via row-pointer sets. Routed
        slots are told apart from EPLB shared staging by storage base.

        🔴 **Streamed loads must not be counted from the stashes.**
        ``finalize_streamed_expert`` drains each slot's stash entry as soon as
        it lands, to keep the staged second copy of the routed weights bounded,
        so by the time this runs the stashes are empty and counting them would
        report 0/N on a load that was in fact complete. ``_streamed_expert_slots``
        records exactly the same fact -- it is added to at the end of
        ``load_streaming_nvfp4_expert``, i.e. only once both halves and w2 have
        been handed over -- and it survives draining.

        The stash count remains correct, and is still used, for a
        whole-checkpoint load: that path never streams, never drains per slot,
        and leaves ``_streamed_expert_slots`` empty.
        """
        streamed_slots = getattr(module, '_streamed_expert_slots', None)

        def _stash_covered(stash_name: str, param) -> int:
            if streamed_slots:
                # Both w3_w1 components are staged in the same
                # load_streaming_nvfp4_expert call, so one slot set covers both.
                return len(streamed_slots)
            base = param.data.storage().data_ptr()
            stash = getattr(module, stash_name, {})
            return sum(1 for (b, _idx), e in stash.items()
                       if b == base and 'w1' in e and 'w3' in e)

        def _rows_covered(set_name: str, param) -> int:
            # Tensor (not storage) base: the recorded row addresses came
            # from ``dst.data_ptr()`` of slices of this tensor.
            base = param.data.data_ptr()
            end = base + param.data.numel() * param.data.element_size()
            ptrs = getattr(module, set_name, ())
            return sum(1 for p in ptrs if base <= p < end)

        return {
            'w3_w1_weight':
            _stash_covered('tmp_cutlass_w3_w1_weights', module.w3_w1_weight),
            'w3_w1_weight_scale':
            _stash_covered('tmp_cutlass_w3_w1_weight_scales',
                           module.w3_w1_weight_scale),
            'w2_weight':
            _rows_covered('_streamed_w2_covered', module.w2_weight),
            'w2_weight_scale':
            _rows_covered('_streamed_w2_scale_covered', module.w2_weight_scale),
        }

    def _check_initial_aux_scale_coverage(self,
                                          module: torch.nn.Module) -> None:
        """Reject partially populated NVFP4 auxiliary-scale families."""
        n_slots = int(module.expert_size_per_partition)
        # A whole-checkpoint load is handed every expert's input_scale, because
        # the weights dict holds the entire checkpoint; a streaming EP load
        # only ever reads its own rank's experts, so its complete answer is
        # expert_size_per_partition, not num_experts. Expecting the latter
        # turns a complete streamed load into a false "partial" report.
        #
        # This is the one place the documented divergence in
        # load_streaming_nvfp4_expert becomes visible: with fewer entries the
        # global input-scale reduction in process_weights_after_loading is over
        # the rank-local slice rather than all experts. The two agree exactly
        # while input_scale is uniform across experts -- which is what a
        # static-activation-scale checkpoint gives. A checkpoint with genuinely
        # per-expert activation scales needs a cross-rank reduction added
        # there; this check is not the place to catch that, because a
        # single-rank load of such a checkpoint would be equally wrong and
        # equally "complete".
        streamed = bool(getattr(module, '_streamed_expert_slots', None))
        n_experts = n_slots if streamed else module.num_experts
        weight_scale_2 = getattr(module, 'tmp_weight_scale_2', None) or {}
        raw_input_scales = getattr(module, 'tmp_raw_input_scales', None) or {}

        families = {
            'weight_scale_2': (
                sum(1 for entry in weight_scale_2.values() if entry),
                sum(1 for entry in weight_scale_2.values()
                    if {'w1', 'w3', 'w2'} <= set(entry)),
                n_slots,
            ),
            'w1/w3 input_scale': (
                sum(1 for entry in raw_input_scales.values()
                    if 'w1' in entry or 'w3' in entry),
                sum(1 for entry in raw_input_scales.values()
                    if 'w1' in entry and 'w3' in entry),
                n_experts,
            ),
            'w2 input_scale': (
                sum(1 for entry in raw_input_scales.values() if 'w2' in entry),
                sum(1 for entry in raw_input_scales.values() if 'w2' in entry),
                n_experts,
            ),
        }
        incomplete = {
            name: (complete, required)
            for name, (present, complete, required) in families.items()
            if present and complete < required
        }
        if incomplete:
            raise RuntimeError(
                "MegaMoE-CuteDSL initial load delivered partial auxiliary "
                "scale families: " +
                ", ".join(f"{name}={complete}/{required}"
                          for name, (complete, required) in incomplete.items()))

        has_weight_scale_2 = families['weight_scale_2'][0] > 0
        has_input_scale = (families['w1/w3 input_scale'][0] > 0
                           or families['w2 input_scale'][0] > 0)
        if has_input_scale and not has_weight_scale_2:
            raise RuntimeError(
                "MegaMoE-CuteDSL initial load provided input_scale without "
                "weight_scale_2; both are required to derive expert alphas.")
        if has_weight_scale_2 and not families['w2 input_scale'][0]:
            raise RuntimeError(
                "MegaMoE-CuteDSL initial load provided weight_scale_2 without "
                "w2 input_scale; both are required to derive fc2 alpha.")

    def process_weights_after_loading(self, module: torch.nn.Module):
        if module.w3_w1_weight.data.numel() == 0:
            return

        n_slots = int(module.expert_size_per_partition)
        coverage = self._streamed_coverage(module)
        incomplete = {k: v for k, v in coverage.items() if v < n_slots}
        if incomplete:
            raise RuntimeError(
                "MegaMoE-CuteDSL initial load left source components "
                f"partially covered ({n_slots} local experts required per "
                "component): " + ", ".join(f"{k}={v}/{n_slots}"
                                           for k, v in incomplete.items()) +
                ". The uncovered rows are uninitialized; full initial "
                "loading must provide w1+w3+w2 weights and block scales for "
                "every local expert.")
        self._check_initial_aux_scale_coverage(module)
        for attr in ('_streamed_w2_covered', '_streamed_w2_scale_covered'):
            if hasattr(module, attr):
                delattr(module, attr)
        # ---- Cat raw w3+w1 weights ----
        # Iterates BOTH routed (module.w3_w1_weight.data) and shared
        # (module.local_shared_w3_w1_tensors) entries: the loader keys
        # the tmp dict by (dst_storage, expert_idx), so a single dict
        # holds entries for both destinations when EPLB shared loading
        # ran. After this loop:
        #   * module.w3_w1_weight.data        contains cat'd [w3|w1] per routed slot
        #   * module.local_shared_w3_w1_tensors  contains cat'd [w3|w1] per shared slot
        # _maybe_padding_shape is a defensive no-op against future
        # alignment drift on the grandparent get_weights_shapes.
        # Streamed loads drain these per expert in finalize_streamed_expert, so
        # this handles whatever is left -- everything for a whole-checkpoint
        # load, nothing for a fully streamed one.
        if hasattr(module, 'tmp_cutlass_w3_w1_weights'):
            for entry in module.tmp_cutlass_w3_w1_weights.values():
                self._resolve_staged_w3_w1_weight(entry)
            delattr(module, 'tmp_cutlass_w3_w1_weights')

        # ---- Cat raw w3+w1 scales (NO block_scale_interleave) ----
        # Same routed + shared cat pattern as weights. MegaMoE's kernel
        # does its own 16-atom gate/up interleave + to_blocked swizzle
        # in _build_mega_format_weights below; the Cutlass parent would
        # call block_scale_interleave here, which we deliberately skip --
        # see _resolve_staged_w3_w1_weight_scale, which both paths share.
        if hasattr(module, 'tmp_cutlass_w3_w1_weight_scales'):
            for entry in module.tmp_cutlass_w3_w1_weight_scales.values():
                self._resolve_staged_w3_w1_weight_scale(entry)
            delattr(module, 'tmp_cutlass_w3_w1_weight_scales')

        # ---- Build EPLB shared-staging mega buffers ----
        # MUST run BEFORE super().process_weights_after_loading, because
        # super() deletes module.local_shared_w*_scale_tensors at the
        # end of its shared-alpha block (see
        # NVFP4FusedMoEMethod.process_weights_after_loading step 4).
        # The routed mega buffers are built after super() so they
        # reflect any in-place parent alpha/scale normalization.
        if self.need_load_shared_weights(module):
            self._build_mega_shared_staging(module)

        # ---- Build per-expert fc1_norm_const from raw w2.input_scale ----
        # ``tmp_raw_input_scales`` still carries per-expert checkpoint values at
        # this point. The parent will collapse them into one per-layer
        # ``fc2_input_scale`` and delete the temporary dict, so capture the
        # per-expert norm_const now.
        self._build_fc1_norm_const(module)

        # ---- Reconcile alpha + input_scale via parent ----
        # super() here is NVFP4FusedMoEMethod: verifies w1/w3
        # input_scale, computes global input scales, runs pre_quant_scale
        # finalization, alpha reconcile, and EPLB shared-alpha
        # registration (which also deletes local_shared_w*_scale_tensors).
        super().process_weights_after_loading(module)

        # ---- Build MegaMoE-format derived tensors (routed slots) ----
        self._build_mega_format_weights(module)

        # ---- Register MegaMoE-format shared staging with load balancer ----
        if self.need_load_shared_weights(module):
            self._register_mega_shared_staging(module)

        # ---- Release the now-dead source NVFP4 routed weights ----
        # run_moe reads only the mega buffers, and EPLB migration targets
        # are mega-format too (see class docstring), so the raw set is
        # freed unconditionally. Rebinding quant_scales inside the shrink
        # matters: otherwise every layer's freed source scales (~11 GB/rank)
        # stay reachable until the model-wide sweep rebinds them.
        self._shrink_streamed_source_params(module)

    def _shrink_streamed_source_params(self, module: torch.nn.Module):
        """Re-shrink materialized streamed sources to 0-element placeholders
        and rebind quant_scales to them. Idempotent.
        """
        for _name in self._STREAMED_SOURCE_PARAMS:
            _p = getattr(module, _name, None)
            if _p is not None and _p.data.numel() > 0:
                # On repeat calls replace_parameter_and_save_metadata
                # re-registers the ORIGINAL saved placeholder; the device
                # of the tensor passed here is effectively ignored.
                replace_parameter_and_save_metadata(
                    module, _name,
                    nn.Parameter(torch.empty(0, dtype=_p.data.dtype),
                                 requires_grad=False),
                    module.rebuild_tensor_metadata)
        self.setup_quant_scales(module)

    @staticmethod
    def _build_fc1_norm_const_tensor(raw_input_scales: Dict,
                                     expert_ids: List[int],
                                     device) -> torch.Tensor:
        """Build per-slot ``fc1_norm_const`` from raw per-expert w2 scales.

        Checkpoints store ``w2.input_scale`` as the non-reciprocal per-expert
        activation scale. The kernel's FC1-output NVFP4 quant expects the
        reciprocal/global-scale form, so each slot gets
        ``1 / raw_w2_input_scale[expert_id]``.
        """
        values: List[torch.Tensor] = []
        for expert_id in expert_ids:
            entry = raw_input_scales.get(int(expert_id))
            if entry is None or 'w2' not in entry:
                raise ValueError(
                    f"Missing raw w2.input_scale for expert {int(expert_id)} "
                    "while building MegaMoE CuteDSL fc1_norm_const.")
            values.append(entry['w2'][...].reshape([]).to(
                device=device, dtype=torch.float32).reciprocal())
        if not values:
            return torch.empty((0, ), dtype=torch.float32, device=device)
        return torch.stack(values).contiguous()

    def _build_fc1_norm_const(self, module: torch.nn.Module) -> None:
        """Fill ``module.fc1_norm_const`` with per-local-slot raw w2 scale
        reciprocals, and prepare CPU shared staging for dynamic EPLB.
        """
        raw_input_scales = getattr(module, 'tmp_raw_input_scales', None)
        if raw_input_scales is None:
            # No quant scales were loaded. Preserve the previous scalar fallback
            # behavior for defensive partial-loading paths.
            num_local_slots = module.fc1_norm_const.data.shape[0]
            scalar = module.fc2_input_scale.data.reshape(()).to(torch.float32)
            module.fc1_norm_const.data.copy_(
                scalar.expand(num_local_slots).contiguous())
            return
        if not any('w2' in e for e in raw_input_scales.values()):
            # Weights-only reload: the stash exists but carries no w2 input
            # scales; keep the previously built values.
            return

        routed_norm_const = self._build_fc1_norm_const_tensor(
            raw_input_scales,
            module.initial_local_expert_ids,
            device=module.fc1_norm_const.device)
        n_home = int(module.expert_size_per_partition)
        if routed_norm_const.numel() != n_home:
            raise RuntimeError(
                "MegaMoE-CuteDSL fc1_norm_const expected one entry per "
                f"resident expert ({n_home}), got {routed_norm_const.numel()}.")
        module.fc1_norm_const.data[:n_home].copy_(routed_norm_const)

        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            module.local_shared_fc1_norm_const_tensors = (
                self._build_fc1_norm_const_tensor(raw_input_scales,
                                                  local_shared_load_expert_ids,
                                                  device='cpu'))

    # -----------------------------------------------------------------
    # MegaMoE-format weight builders
    # -----------------------------------------------------------------
    @staticmethod
    def _build_mega_sf(raw_sf: torch.Tensor, *, num_slots: int,
                       gate_up_interleave_intermediate: Optional[int],
                       n_pairs: Optional[int], expand_intermediate: int,
                       flat_size: int) -> torch.Tensor:
        """Build a flattened, blocked-swizzled NVFP4 SF tensor per slot.

        ``gate_up_interleave_intermediate`` and ``n_pairs`` are non-None
        for the FC1 path (16-atom gate/up interleave is applied first),
        and None for the FC2 path (no gate/up). The result is padded
        along the last axis to ``flat_size`` so the registered Parameter
        shape matches.
        """
        device = raw_sf.device
        # Multi-node EPLB can leave this rank with zero shared-load
        # experts (``len(local_shared_load_expert_ids) == 0``), so
        # short-circuit before stacking the per-slot scales.
        if num_slots == 0:
            return torch.empty((0, flat_size), dtype=torch.uint8, device=device)
        sf_cols = raw_sf.shape[-1]  # int32 units
        if gate_up_interleave_intermediate is not None:
            # FC1: interleave gate/up at 16-atom granularity along M.
            inter = gate_up_interleave_intermediate
            up_sf = raw_sf[:, :inter, :].contiguous()
            gate_sf = raw_sf[:, inter:, :].contiguous()
            gate_p = gate_sf.view(num_slots, n_pairs, 16, sf_cols)
            up_p = up_sf.view(num_slots, n_pairs, 16, sf_cols)
            interleaved = torch.stack([gate_p, up_p], dim=2).contiguous()
            raw_sf = interleaved.view(num_slots, expand_intermediate, sf_cols)
        per_slot: List[torch.Tensor] = []
        for slot_idx in range(num_slots):
            sf = raw_sf[slot_idx].view(torch.uint8)
            rows, cols = sf.shape
            padded = F.pad(sf, (0, -cols % 4, 0, -rows % 128))
            # The kernel consumes 128x4 blocks in 32x4x4 atom order.
            blocked = padded.view((rows + 127) // 128, 4, 32, (cols + 3) // 4,
                                  4)
            per_slot.append(blocked.permute(0, 3, 2, 1, 4).reshape(-1))
        stacked = torch.stack(per_slot, dim=0).contiguous()
        if stacked.shape[-1] == flat_size:
            return stacked
        # Pad zero on the tail so the output shape matches the
        # registered Parameter shape.
        out = torch.zeros((num_slots, flat_size),
                          dtype=stacked.dtype,
                          device=device)
        out[:, :stacked.shape[-1]] = stacked
        return out

    def _build_mega_format_buffers(
        self,
        raw_w3_w1: torch.Tensor,
        raw_w3_w1_sf: torch.Tensor,
        raw_w2: torch.Tensor,
        raw_w2_sf: torch.Tensor,
        *,
        num_slots: int,
        intermediate: int,
        hidden: int,
        expand_intermediate: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure helper: run the MegaMoE-format transform pipeline.

        Returns four fresh contiguous tensors on the same device as
        the inputs (any device, any slot count):

        * ``mega_fc1`` ``(num_slots, expand_intermediate, hidden//2)``
          uint8 with the 16-atom gate/up interleave along expand_intermediate
          (K = hidden//2 innermost). The kernel-input prep transposes the
          last two dims to a K-major ``(slots, hidden//2, expand_intermediate)``
          VIEW before the kernel call.
        * ``mega_fc1_sf`` ``(num_slots, fc1_sf_flat_size)`` uint8 --
          16-atom interleave + per-slot ``to_blocked`` swizzle, padded.
        * ``mega_fc2`` ``(num_slots, hidden, intermediate//2)`` uint8,
          byte-equivalent clone of ``raw_w2`` (transposed to a view at
          kernel-input prep).
        * ``mega_fc2_sf`` ``(num_slots, fc2_sf_flat_size)`` uint8 --
          per-slot ``to_blocked`` swizzle, padded.

        Reads only its arguments (no module access); the routed path
        passes ``module.w3_w1_weight.data`` etc., the EPLB staging
        path passes ``module.local_shared_w3_w1_tensors`` etc.
        """
        bundle = self._live_weight_bundle_layout(hidden, intermediate,
                                                 expand_intermediate)
        planes = {plane.name: plane for plane in bundle.planes}

        def storage(name: str):
            view = planes[name].storage
            if view is None:
                raise RuntimeError(
                    f"canonical live-weight plane {name!r} has no storage view")
            return view

        if intermediate % 16 != 0:
            raise ValueError(
                f"MegaMoE NVFP4 FC1 transform requires intermediate % 16 == 0"
                f" (Fc1GateUpInterleave); got intermediate={intermediate}.")
        expand_intermediate = bundle.expand_intermediate
        assert expand_intermediate is not None
        h_bytes = storage("mega_fc1_weight").shape[1]
        n_pairs = intermediate // 16

        # The parent NVFP4 layout stores raw weight tensors as int64
        # (16 NVFP4 packed per int64 along the K axis); the MegaMoE
        # kernel boundary works in uint8 (hidden // 2), so re-view
        # before slicing if needed.
        if raw_w3_w1.dtype != torch.uint8:
            raw_w3_w1 = raw_w3_w1.view(torch.uint8).contiguous()
        if raw_w2.dtype != torch.uint8:
            raw_w2 = raw_w2.view(torch.uint8).contiguous()

        # ----- FC1 weight: 16-atom gate/up interleave along M -----
        # raw_w3_w1 is (num_slots, expand_intermediate, hidden//2) with
        # [w3 | w1] cat'd along M. Per design: gate = w1, up = w3.
        # Result pairs gate/up at 16-atom granularity along M:
        #   [gate[0:16], up[0:16], gate[16:32], up[16:32], ...]
        up_part = raw_w3_w1[:, :intermediate, :].contiguous()
        gate_part = raw_w3_w1[:, intermediate:, :].contiguous()
        gate_p = gate_part.view(num_slots, n_pairs, 16, h_bytes)
        up_p = up_part.view(num_slots, n_pairs, 16, h_bytes)
        interleaved = torch.stack([gate_p, up_p], dim=2).contiguous()
        # Store the natural ``(slots, expand_intermediate, hidden//2)`` layout
        # (K = hidden//2 innermost / stride-1). The kernel-input prep in
        # ``mega_moe_cute_dsl`` presents it to the kernel as a ``.transpose(1,
        # 2)`` view ``(slots, hidden//2, expand_intermediate)`` so the kernel
        # sees K-major with K stride-1 -- WITHOUT materializing a contiguous
        # copy (which would move K off the innermost axis and corrupt the GEMM).
        fc1_storage_shape = (num_slots, *storage("mega_fc1_weight").shape)
        mega_fc1 = interleaved.view(fc1_storage_shape).contiguous()

        # ----- FC2 weight: byte-equivalent clone -----
        # ``raw_w2`` is ``(slots, hidden, intermediate//2)`` (N, K_bytes) with
        # K = intermediate//2 innermost; the kernel-input prep transposes the
        # last two dims to expose K-major as a view (see fc1 note above).
        fc2_storage_shape = (num_slots, *storage("mega_fc2_weight").shape)
        if tuple(raw_w2.shape) != fc2_storage_shape:
            raise ValueError(
                "raw FC2 weight does not match canonical storage shape: "
                f"got {tuple(raw_w2.shape)}, expected {fc2_storage_shape}")
        mega_fc2 = raw_w2.detach().clone().contiguous()

        # ----- FC1 weight SF: same 16-atom interleave + to_blocked -----
        mega_fc1_sf = self._build_mega_sf(
            raw_w3_w1_sf,
            num_slots=num_slots,
            gate_up_interleave_intermediate=intermediate,
            n_pairs=n_pairs,
            expand_intermediate=expand_intermediate,
            flat_size=storage("mega_fc1_weight_sf").elements_per_slot,
        )

        # ----- FC2 weight SF: per-slot to_blocked only (no gate/up) -----
        mega_fc2_sf = self._build_mega_sf(
            raw_w2_sf,
            num_slots=num_slots,
            gate_up_interleave_intermediate=None,
            n_pairs=None,
            expand_intermediate=expand_intermediate,
            flat_size=storage("mega_fc2_weight_sf").elements_per_slot,
        )

        return mega_fc1, mega_fc1_sf, mega_fc2, mega_fc2_sf

    def _build_mega_format_weights(self, module: torch.nn.Module):
        """Build the routed-slot MegaMoE-format Parameter buffers.

        Reads ``module.{w3_w1_weight, w3_w1_weight_scale, w2_weight,
        w2_weight_scale}`` (routed GPU) and writes
        ``module.{mega_fc1_weight, mega_fc1_weight_sf, mega_fc2_weight,
        mega_fc2_weight_sf}`` via :meth:`_build_mega_format_buffers`
        (the transform pipeline itself).
        """

        # CPU-staged reload sources: upload ONE slot chunk transiently so the
        # pack pipeline runs on GPU (see _materialize_source_params).
        def _on_cuda(t: torch.Tensor) -> torch.Tensor:
            return t if t.is_cuda else t.cuda()

        # 🔴 Run the transform in slot chunks rather than on the whole layer.
        #
        # _build_mega_format_buffers materializes several contiguous copies of
        # what it is given (gate_part, up_part, the stacked interleave, and the
        # final view), so a whole-layer call peaks at a multiple of that layer's
        # routed weights ON TOP of the destination buffers, which are already
        # allocated. At EP16 that fits; at EP8 a layer's rank-local experts are
        # twice as many and it does not -- the DEP8 disagg gen worker OOM'd
        # right here (job 489557), asking for 1.15 GiB with ~50 MiB free.
        #
        # Chunking is exactly equivalent, not an approximation: the transform is
        # a pure function documented for "any slot count", and every step in it
        # is per-slot (dim-0) independent -- slicing dim 1, viewing with
        # num_slots, stacking on an inner axis. Slot i's output depends only on
        # slot i's input, which test_mega_format_transform_is_slot_blockwise
        # asserts bitwise rather than leaving to inspection. The transform
        # itself is deliberately NOT modified: its 16-atom gate/up interleave is
        # exactly the kind of layout code where an error is silent.
        n_slots = module.expert_size_per_partition
        for lo in range(0, n_slots, self.MEGA_FORMAT_SLOT_CHUNK):
            hi = min(lo + self.MEGA_FORMAT_SLOT_CHUNK, n_slots)
            mega_fc1, mega_fc1_sf, mega_fc2, mega_fc2_sf = (
                self._build_mega_format_buffers(
                    raw_w3_w1=_on_cuda(module.w3_w1_weight.data[lo:hi]),
                    raw_w3_w1_sf=_on_cuda(
                        module.w3_w1_weight_scale.data[lo:hi]),
                    raw_w2=_on_cuda(module.w2_weight.data[lo:hi]),
                    raw_w2_sf=_on_cuda(module.w2_weight_scale.data[lo:hi]),
                    num_slots=hi - lo,
                    intermediate=module.intermediate_size_per_partition,
                    hidden=module.hidden_size,
                    expand_intermediate=module.
                    expand_intermediate_size_per_partition,
                ))
            module.mega_fc1_weight.data[lo:hi].copy_(mega_fc1,
                                                     non_blocking=True)
            module.mega_fc1_weight_sf.data[lo:hi].copy_(mega_fc1_sf,
                                                        non_blocking=True)
            module.mega_fc2_weight.data[lo:hi].copy_(mega_fc2,
                                                     non_blocking=True)
            module.mega_fc2_weight_sf.data[lo:hi].copy_(mega_fc2_sf,
                                                        non_blocking=True)
            # Drop this chunk's intermediates before building the next one;
            # otherwise the peak is unchanged and the chunking buys nothing.
            del mega_fc1, mega_fc1_sf, mega_fc2, mega_fc2_sf

    def _build_mega_shared_staging(self, module: torch.nn.Module):
        """Allocate + populate CPU shared-staging tensors for the four
        MegaMoE-format derived parameters.

        Reads ``module.local_shared_{w3_w1, w3_w1_scale, w2, w2_scale}_tensors``
        (CPU, sized ``num_shared = len(local_shared_load_expert_ids)``)
        and writes ``module.local_shared_mega_{fc1_weight, fc1_weight_sf,
        fc2_weight, fc2_weight_sf}_tensors``. Used only when
        :meth:`need_load_shared_weights` is True; deleted after
        registration in :meth:`_register_mega_shared_staging` so they
        do not survive past load.

        IMPORTANT: must be called BEFORE
        ``super().process_weights_after_loading``, because that step
        deletes ``module.local_shared_w*_scale_tensors`` as part of the
        shared-alpha EPLB registration. The mega bytes only depend on
        raw weight + raw scale (no alpha), so order independence is
        safe.
        """
        mega_fc1, mega_fc1_sf, mega_fc2, mega_fc2_sf = (
            self._build_mega_format_buffers(
                raw_w3_w1=module.local_shared_w3_w1_tensors,
                raw_w3_w1_sf=module.local_shared_w3_w1_scale_tensors,
                raw_w2=module.local_shared_w2_tensors,
                raw_w2_sf=module.local_shared_w2_scale_tensors,
                num_slots=module.local_shared_w3_w1_tensors.shape[0],
                intermediate=module.intermediate_size_per_partition,
                hidden=module.hidden_size,
                expand_intermediate=module.
                expand_intermediate_size_per_partition,
            ))
        # ``.cpu()`` is a no-op when the source is already CPU; explicit
        # so the shm registration below never trips on a CUDA tensor if
        # a caller mistakenly passes routed GPU shared buffers.
        module.local_shared_mega_fc1_weight_tensors = mega_fc1.cpu().contiguous(
        )
        module.local_shared_mega_fc1_weight_sf_tensors = mega_fc1_sf.cpu(
        ).contiguous()
        module.local_shared_mega_fc2_weight_tensors = mega_fc2.cpu().contiguous(
        )
        module.local_shared_mega_fc2_weight_sf_tensors = mega_fc2_sf.cpu(
        ).contiguous()

    def _register_mega_shared_staging(self, module: torch.nn.Module):
        """Hand MegaMoE-format CPU staging tensors to the load balancer,
        then drop the module attrs so they do not double-keep the host memory.

        Each per-expert ``nn.Parameter`` on the module must have
        a corresponding CPU staging tensor in the ``weight_fns`` dict
        passed to ``register_all_parameter_slot_and_to_fix_weight_fns``;
        otherwise the load balancer either crashes on the first
        cross-rank sync or silently leaves stale slots after migration.
        """
        weight_fns = {
            'mega_fc1_weight': module.local_shared_mega_fc1_weight_tensors,
            'mega_fc1_weight_sf':
            module.local_shared_mega_fc1_weight_sf_tensors,
            'mega_fc2_weight': module.local_shared_mega_fc2_weight_tensors,
            'mega_fc2_weight_sf':
            module.local_shared_mega_fc2_weight_sf_tensors,
        }
        if hasattr(module, 'local_shared_fc1_norm_const_tensors'):
            weight_fns['fc1_norm_const'] = (
                module.local_shared_fc1_norm_const_tensors)
        module.register_all_parameter_slot_and_to_fix_weight_fns(weight_fns)
        for attr in ('local_shared_mega_fc1_weight_tensors',
                     'local_shared_mega_fc1_weight_sf_tensors',
                     'local_shared_mega_fc2_weight_tensors',
                     'local_shared_mega_fc2_weight_sf_tensors',
                     'local_shared_fc1_norm_const_tensors'):
            if hasattr(module, attr):
                delattr(module, attr)


def _fc31_scale_c_omits_dequant(module: torch.nn.Module) -> bool:
    """Whether the FC1 kernel's scaleC must be quantScaleC alone.

    Mirrors the trtllm-gen host-side rule in
    ``kernels/BatchedGemm/BatchedGemmTestUtils.h`` (the
    ``!isLinearInX0(mActType) && mFusedAct`` branch) and ``getKernelScaleC``'s
    ``doesEltwiseAct`` argument: scaleC carries a ``dequantScaleAb`` factor
    only when the activation is linear in x0 *and* fused into the GEMM
    epilogue. Two cases must drop that factor, or the kernel applies it twice:

    * Relu2/Silu are element-wise, so dequantScaleAb reaches the kernel
      through ptrScaleAct and is applied before the activation.
    * SiTuGlu is not linear in x0 -- x0 feeds ``tanh(x0 / beta)`` -- so the
      kernel folds dequantScaleAb into the tanh/sigmoid arguments via
      scaleGate and applies scaleC to the activation *output* instead (see
      the ``isLinearInX0`` branches in ``GemmGatedAct/GmemGatedAct.h``).

    SwiGlu and GeGlu are linear in x0 and do need the combined scale.

    Getting this wrong for SiTuGlu is not a small numeric error: the extra
    dequantScaleAb factor (~6e-8) drives the FC1 output's per-block E4M3
    scale factors below their smallest subnormal, so the NVFP4 intermediate
    quantizes to exactly zero and the whole MoE returns zeros.
    """
    if getattr(module, "is_situ_activation", False):
        return True
    return getattr(module, "activation_type",
                   None) in (ActivationType.Relu2, ActivationType.Silu)


class NVFP4TRTLLMGenFusedMoEBaseMethod(NVFP4FusedMoEMethod):
    weight_dtype = float4_sf_dtype
    block_scales_dtype = torch.float8_e4m3fn

    # trtllm-gen takes the gate and up global scales as two separate scalars
    # (output1_scale_gate_scalar / output1_scale_scalar), so a checkpoint that
    # stores them per half needs no reconciliation.
    supports_split_gate_up_weight_scale_2 = True

    # Cache the permute indices during weight loading to avoid recompute
    # This assumes the same input shape always results in the same permute indices
    _cache_permute_indices: Dict[torch.Size, torch.Tensor] = {}

    def create_weights(self,
                       module: torch.nn.Module,
                       bias_dtype: Optional[torch.dtype] = None):
        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        block_scales_vec_size = 1

        super().create_weights(module,
                               self.weight_dtype,
                               weight_vec_size,
                               self.block_scales_dtype,
                               block_scales_vec_size,
                               bias_dtype=bias_dtype)

        fc31_scale_c = nn.Parameter(torch.ones(module.expert_size_per_partition,
                                               dtype=torch.float32),
                                    requires_grad=False)
        module.register_parameter("fc31_scale_c", fc31_scale_c)

        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = tuple()

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False):
        if not allow_partial_loading:
            assert w1_weight is not None
        if w1_weight is None and w3_weight is None:
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        w1_weight_shard = load_weight_shard(
            w1_weight,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w1_weight is not None else None

        # Handle gated vs non-gated activations
        if module.is_gated_activation:
            # Gated activation: buffer contains both w3 and w1
            w3_weight_shard = load_weight_shard(
                w3_weight,
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.COLUMN,
                device=device) if w3_weight is not None else None

            if dst_w3_w1_weight.shape[
                    0] != module.intermediate_size_per_partition * 2:
                # If padded, we can't just use split directly if we want to fill the padded area correctly or ignore it.
                # But here we just want to fill the first N rows.
                dst_w3_weight = dst_w3_w1_weight.narrow(
                    0, 0, module.intermediate_size_per_partition)
                dst_w1_weight = dst_w3_w1_weight.narrow(
                    0, module.intermediate_size_per_partition,
                    module.intermediate_size_per_partition)
            else:
                # Keep weights in device buffer
                dst_w3_weight, dst_w1_weight = dst_w3_w1_weight.split(
                    module.intermediate_size_per_partition, dim=0)

            if w3_weight_shard is not None:
                dst_w3_weight.copy_(w3_weight_shard.view(dst_w3_weight.dtype))
            if w1_weight_shard is not None:
                dst_w1_weight.copy_(w1_weight_shard.view(dst_w1_weight.dtype))
        else:
            # Non-gated activation (e.g., ReLU2): buffer only contains w1
            if w1_weight_shard is not None:
                dst_w3_w1_weight.copy_(
                    w1_weight_shard.view(dst_w3_w1_weight.dtype))

        # Shuffle deferred to process_weights_after_loading().

    def _shuffle_w3_w1_weight(self, module: torch.nn.Module,
                              dst_w3_w1_weight: torch.Tensor):
        """Apply trtllm-gen specific shuffle to the w3_w1 weight buffer."""
        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        dst_on_gpu = dst_w3_w1_weight.device.type == "cuda"
        dst_w3_w1_weight_gpu = dst_w3_w1_weight if dst_on_gpu else dst_w3_w1_weight.cuda(
        )

        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight_gpu, self._cache_permute_indices, epilogue_tile_m)

        # Shuffle the weight according to permute indices
        processed_w31_weight_shard = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight_gpu,
            permute_indices.to(dst_w3_w1_weight_gpu.device))

        # Copy the result into device buffer
        dst_w3_w1_weight_gpu.copy_(
            processed_w31_weight_shard.view(dst_w3_w1_weight_gpu.dtype))
        if not dst_on_gpu:
            dst_w3_w1_weight.copy_(dst_w3_w1_weight_gpu)

    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False):
        if not allow_partial_loading:
            assert w2_weight is not None
        if w2_weight is None:
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        dst_on_gpu = dst_w2_weight.device.type == "cuda"
        w2_weight_shard = load_weight_shard(w2_weight,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)

        # Keep weights in device buffer. Shuffle deferred to process_weights_after_loading().
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=dst_on_gpu)

    def _shuffle_w2_weight(self, dst_w2_weight: torch.Tensor):
        """Apply trtllm-gen specific shuffle to the w2 weight buffer."""
        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        dst_on_gpu = dst_w2_weight.device.type == "cuda"
        dst_w2_weight_gpu = dst_w2_weight if dst_on_gpu else dst_w2_weight.cuda(
        )

        permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
            dst_w2_weight_gpu, self._cache_permute_indices, epilogue_tile_m)

        processed = torch.ops.trtllm.shuffle_matrix(
            dst_w2_weight_gpu, permute_indices.to(dst_w2_weight_gpu.device))

        dst_w2_weight_gpu.copy_(processed.view(dst_w2_weight_gpu.dtype))
        if not dst_on_gpu:
            dst_w2_weight.copy_(dst_w2_weight_gpu)

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            num_elts_per_sf: int = 16):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        w1_weight_scale = load_weight_shard(
            w1_weight_scale,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w1_weight_scale is not None else None
        w3_weight_scale = load_weight_shard(
            w3_weight_scale,
            module.tp_size,
            module.tp_rank,
            TensorParallelMode.COLUMN,
            device=device) if w3_weight_scale is not None else None

        # Check if w3 is empty (for non-gated activations like ReLU2 in Nemotron H)
        w3_size = w3_weight_scale.shape[
            0] if w3_weight_scale is not None and w3_weight_scale.numel(
            ) > 0 else 0

        # Keep weights in device buffer
        if module.is_gated_activation:
            # Gated activation: buffer contains both w3 and w1 scales
            # w3
            dst_w3_weight_scale = dst_w3_w1_weight_scale.narrow(
                dim=0, start=0, length=module.intermediate_size_per_partition)

            # w1
            dst_w1_weight_scale = dst_w3_w1_weight_scale.narrow(
                dim=0,
                start=module.intermediate_size_per_partition,
                length=module.intermediate_size_per_partition)

            if w3_weight_scale is not None:
                if w3_size == 0:
                    # Special case: w3 is empty (shouldn't happen for gated activation)
                    dst_w3_weight_scale.zero_()
                else:
                    dst_w3_weight_scale.copy_(
                        w3_weight_scale.view(dst_w3_weight_scale.dtype))
            if w1_weight_scale is not None:
                dst_w1_weight_scale.copy_(
                    w1_weight_scale.view(dst_w1_weight_scale.dtype))
        else:
            # Non-gated activation (e.g., ReLU2): buffer only contains w1 scale
            if w1_weight_scale is not None:
                dst_w3_w1_weight_scale.copy_(
                    w1_weight_scale.view(dst_w3_w1_weight_scale.dtype))

        # Shuffle + interleave deferred to process_weights_after_loading().

    def _shuffle_and_interleave_w3_w1_weight_scale(
            self,
            dst_w3_w1_weight_scale: torch.Tensor,
            num_elts_per_sf: int = 16,
            is_gated_act_gemm: bool = True):
        """Apply trtllm-gen specific shuffle + interleave to w3_w1 weight scale buffer."""
        orig_shape = dst_w3_w1_weight_scale.shape
        epilogue_tile_m = 128  # FIXME

        dst_on_gpu = dst_w3_w1_weight_scale.device.type == "cuda"
        dst_w3_w1_weight_scale_gpu = dst_w3_w1_weight_scale if dst_on_gpu else dst_w3_w1_weight_scale.cuda(
        )

        # Get permute indices
        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=num_elts_per_sf,
            is_gated_act_gemm=is_gated_act_gemm)

        # Shuffle the weight according to permute indices
        w3_w1_weight_scale = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype), permute_indices)

        processed = torch.ops.trtllm.block_scale_interleave(
            w3_w1_weight_scale.view(float4_sf_dtype).reshape(orig_shape))

        dst_w3_w1_weight_scale_gpu.copy_(
            processed.view(self.block_scales_dtype).reshape(orig_shape))
        if not dst_on_gpu:
            dst_w3_w1_weight_scale.copy_(dst_w3_w1_weight_scale_gpu)

    def load_expert_w2_weight_scale_nvfp4(self,
                                          module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor,
                                          num_elts_per_sf: int = 16):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        w2_weight_scale = load_weight_shard(w2_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)
        # Keep weights in device buffer. Shuffle + interleave deferred to process_weights_after_loading().
        dst_w2_weight_scale.copy_(
            w2_weight_scale.view(dst_w2_weight_scale.dtype))

    def _shuffle_and_interleave_w2_weight_scale(self,
                                                dst_w2_weight_scale: torch.
                                                Tensor,
                                                num_elts_per_sf: int = 16):
        """Apply trtllm-gen specific shuffle + interleave to w2 weight scale buffer."""
        orig_shape = dst_w2_weight_scale.shape
        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        dst_on_gpu = dst_w2_weight_scale.device.type == "cuda"
        dst_w2_weight_scale_gpu = dst_w2_weight_scale if dst_on_gpu else dst_w2_weight_scale.cuda(
        )

        # Get permute indices
        permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
            dst_w2_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=num_elts_per_sf)

        # Shuffle the weight according to permute indices
        w_shuffled = torch.ops.trtllm.shuffle_matrix(
            dst_w2_weight_scale_gpu.view(dtype=float4_sf_dtype),
            permute_indices)
        # Interleave the weight.
        processed_w2_weight_scale = torch.ops.trtllm.block_scale_interleave(
            w_shuffled)
        # Copy the result into device buffer
        dst_w2_weight_scale_gpu.copy_(
            processed_w2_weight_scale.view(
                self.block_scales_dtype).reshape(orig_shape))
        if not dst_on_gpu:
            dst_w2_weight_scale.copy_(dst_w2_weight_scale_gpu)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        super().load_quant_scales(module, weights)

        # Store raw shared weight_scale_2 for deferred alpha + fc31_scale_c computation
        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            if not hasattr(module, 'tmp_trtllmgen_shared_weight_scale_2'):
                module.tmp_trtllmgen_shared_weight_scale_2 = {}
            self.load_fp4_weight_block_scales(
                module,
                weights,
                local_shared_load_expert_ids,
                None,
                None,
                module.tmp_trtllmgen_shared_weight_scale_2,
                ignore_weight_scale=True)

    def process_weights_after_loading(self,
                                      module: torch.nn.Module,
                                      num_elts_per_sf: int = 16):
        # Shuffle/interleave shared expert tensors BEFORE super() call,
        # because super().process_weights_after_loading() will delattr these tensors
        # after registering them with EPLB.
        self._shuffle_shared_expert_tensors(module, num_elts_per_sf)

        # Call parent to compute global input scales and main alphas first
        super().process_weights_after_loading(module)

        # Apply shuffle/interleave to all regular expert weights and weight scales.
        self._shuffle_all_experts(module, num_elts_per_sf)

        # Compute fc31_scale_c from finalized scales and alphas
        self._compute_fc31_scale_c(module)

        # Finalize shared expert alphas and fc31_scale_c for online EPLB
        self._finalize_shared_expert_alphas(module)

        # Cubin clamp / GLU bias inputs are consumed in the pre-dequant GEMM
        # output domain (i.e. divided by fc31_alpha / fc2_alpha). The ``act_*``
        # slots are per-expert tensors on every path this method class serves.
        #
        # The bias division is gated on module.bias to stay consistent with
        # _shuffle_all_experts() below. Hoisting this block into the base method
        # deliberately widens it to W4A8NVFP4FP8TRTLLMGenFusedMoEMethod, which
        # auto-creates all-zero bias tensors that its kernel
        # (fp8_fp4_block_scale_moe_runner) never consumes; those must not be
        # divided, because a zero alpha would turn them into NaN.
        if module.bias:
            module.w3_w1_bias.data.div_((module.fc31_alpha.data).view(-1, 1))
            module.w2_bias.data.div_((module.fc2_alpha.data).view(-1, 1))
        if getattr(module, 'act_beta', None) is not None:
            module.act_beta.data.div_((module.fc31_alpha.data))
        if getattr(module, 'act_clamp', None) is not None:
            module.act_clamp.data.div_((module.fc31_alpha.data))

    def _shuffle_shared_expert_tensors(self,
                                       module: torch.nn.Module,
                                       num_elts_per_sf: int = 16):
        """Shuffle/interleave shared expert tensors for online EPLB.

        Must be called BEFORE super().process_weights_after_loading() which
        delattrs these tensors after registering them with EPLB.
        These are CPU tensors - must move to GPU for CUDA shuffle ops, then copy back.
        """
        shared_tensor_attrs = [
            ('local_shared_w3_w1_tensors',
             lambda t: self._shuffle_w3_w1_weight(module, t)),
            ('local_shared_w2_tensors', self._shuffle_w2_weight),
            ('local_shared_w3_w1_scale_tensors',
             lambda t: self._shuffle_and_interleave_w3_w1_weight_scale(
                 t,
                 num_elts_per_sf=num_elts_per_sf,
                 is_gated_act_gemm=module.is_gated_activation)),
            ('local_shared_w2_scale_tensors',
             lambda t: self._shuffle_and_interleave_w2_weight_scale(
                 t, num_elts_per_sf=num_elts_per_sf)),
        ]
        for attr_name, shuffle_fn in shared_tensor_attrs:
            shared_tensors = getattr(module, attr_name, None)
            if shared_tensors is None:
                continue
            for i in range(shared_tensors.shape[0]):
                gpu_tensor = shared_tensors[i].cuda()
                shuffle_fn(gpu_tensor)
                shared_tensors[i].copy_(gpu_tensor.cpu())

    def _shuffle_all_experts(self,
                             module: torch.nn.Module,
                             num_elts_per_sf: int = 16):
        """Apply shuffle/interleave to all regular experts' weights and weight scales."""
        num_experts = module.w3_w1_weight.data.shape[0]
        for expert_idx in range(num_experts):
            self._shuffle_w3_w1_weight(module,
                                       module.w3_w1_weight.data[expert_idx])
            self._shuffle_w2_weight(module.w2_weight.data[expert_idx])
            self._shuffle_and_interleave_w3_w1_weight_scale(
                module.w3_w1_weight_scale.data[expert_idx],
                num_elts_per_sf=num_elts_per_sf)
            self._shuffle_and_interleave_w2_weight_scale(
                module.w2_weight_scale.data[expert_idx],
                num_elts_per_sf=num_elts_per_sf)
            # Shuffle biases (same shuffle as weights, deferred from load)
            if module.bias:
                self._shuffle_w3_w1_weight(module,
                                           module.w3_w1_bias.data[expert_idx])
                self._shuffle_w2_weight(module.w2_bias.data[expert_idx])

    def _compute_fc31_scale_c(self, module: torch.nn.Module):
        # Compute fc31_scale_c now that global input_scale and alphas are finalized
        # c_global_sf: fc2_input_scale
        # For gated activations (SwiGlu), scale_c_fc1 includes both input and weight scales
        # For non-gated activations (Relu2 or Silu), scale_c_fc1 is just the input scale
        if _fc31_scale_c_omits_dequant(module):
            # scale_c_fc1 = quantScaleC only, broadcast to all experts.
            module.fc31_scale_c.data.copy_(module.fc2_input_scale.data.expand(
                module.expert_size_per_partition),
                                           non_blocking=True)
        else:
            # For SwiGlu (default): scale_c_fc1 = fc2_input_scale * fc31_alpha.
            # fc31_scale_c rescales the *gated intermediate* before the GEMM2
            # input quantization, so on a checkpoint that stores separate
            # gate/up global scales it must come from the up (w3) column while
            # fc31_alpha keeps the gate (w1) column. fc31_up_alpha carries that
            # value; when the two halves agree it equals fc31_alpha.
            up_alpha = getattr(module, 'fc31_up_alpha', None)
            if up_alpha is None:
                up_alpha = module.fc31_alpha.data
            module.fc31_scale_c.data.copy_(module.fc2_input_scale.data *
                                           up_alpha,
                                           non_blocking=True)
        if hasattr(module, 'fc31_up_alpha'):
            delattr(module, 'fc31_up_alpha')

    def _finalize_shared_expert_alphas(self, module: torch.nn.Module):
        """Finalize shared weight alphas and fc31_scale_c for online EPLB."""
        if hasattr(module, 'tmp_trtllmgen_shared_weight_scale_2'):
            num_shared = len(module.tmp_trtllmgen_shared_weight_scale_2)
            local_shared_fc31_alpha = torch.empty(
                (num_shared, ) + module.fc31_alpha.data.shape[1:],
                dtype=module.fc31_alpha.data.dtype,
                device='cpu')
            local_shared_fc2_alpha = torch.empty(
                (num_shared, ) + module.fc2_alpha.data.shape[1:],
                dtype=module.fc2_alpha.data.dtype,
                device='cpu')
            local_shared_fc31_up_alpha = (
                torch.empty_like(local_shared_fc31_alpha)
                if self.supports_split_gate_up_weight_scale_2 else None)
            self._reconcile_and_compute_alphas(
                module,
                module.tmp_trtllmgen_shared_weight_scale_2,
                local_shared_fc31_alpha,
                local_shared_fc2_alpha,
                dst_fc31_up_alpha=local_shared_fc31_up_alpha)

            # The shared host copy of fc31_scale_c is consumed by online EPLB
            # when an expert is migrated into a local slot, so it must match
            # the main-slot formula exactly (see _compute_fc31_scale_c above),
            # including its use of the up-half global scale.
            if _fc31_scale_c_omits_dequant(module):
                local_shared_fc31_scale_c = module.fc2_input_scale.data.cpu(
                ).expand(num_shared).contiguous()
            else:
                local_shared_fc31_scale_c = module.fc2_input_scale.data.cpu(
                ) * (local_shared_fc31_up_alpha if local_shared_fc31_up_alpha
                     is not None else local_shared_fc31_alpha)

            module.register_all_parameter_slot_and_to_fix_weight_fns({
                'fc31_scale_c':
                local_shared_fc31_scale_c,
            })

            delattr(module, 'tmp_trtllmgen_shared_weight_scale_2')


class NVFP4TRTLLMGenFusedMoEMethod(NVFP4TRTLLMGenFusedMoEBaseMethod):
    scaling_vector_size = 16
    # Starting point only: create_weights resolves both from the layer shape
    # via resolve_alignments() below. Read the class attributes directly only
    # when you mean "the unresolved default".
    weight_alignment = 32
    input_hidden_alignment = 32

    @classmethod
    def resolve_alignments(cls, hidden_size: int,
                           intermediate_size_per_partition: int):
        """The alignments create_weights will select for this shape.

        These are physical storage alignments. MoE-TP validation only requires
        a logical shard to contain whole group-16 scaling vectors; the loader
        pads such a shard to the resolved storage shape after slicing it.

        Returns ``(weight_alignment, input_hidden_alignment)``.
        """
        # Padding is only enabled for hidden_size > 1024, since there are
        # small unit tests that expect no padding.
        if hidden_size > 1024 and hidden_size % 256 != 0:
            # For now let's keep input alignment same as weight alignment.
            # There are practical reasons that this might be a different
            # value. See the comment in MXFP4WeightTRTLLMGenFusedMoEMethod
            # for more details.
            return 256, 256
        # Weight scales require M % 128 in
        # get_shuffle_matrix_sf_a_row_indices. If the intermediate size after
        # padding does not satisfy that, drop to a 128 weight alignment.
        padded = (
            (intermediate_size_per_partition + cls.weight_alignment - 1) //
            cls.weight_alignment * cls.weight_alignment)
        if padded % 128 != 0:
            return 128, cls.input_hidden_alignment
        return cls.weight_alignment, cls.input_hidden_alignment

    def get_weights_shapes(self, module: torch.nn.Module, weight_vec_size: int,
                           block_scales_vec_size: int):

        def round_up(x, alignment):
            return (x + alignment - 1) // alignment * alignment

        # Compute padded sizes
        intermediate_size_per_partition_padded = round_up(
            module.intermediate_size_per_partition, self.weight_alignment)
        w3_w1_hidden_size_padded = round_up(module.hidden_size,
                                            self.input_hidden_alignment)
        w2_hidden_size_padded = round_up(module.hidden_size,
                                         self.weight_alignment)

        # Divide by 16 because we use int64 to pack 16 fp4 values
        w3_w1_weight_shape = (module.expert_size_per_partition,
                              intermediate_size_per_partition_padded *
                              module.intermediate_size_expand_ratio,
                              w3_w1_hidden_size_padded // weight_vec_size)
        w2_weight_shape = (module.expert_size_per_partition,
                           w2_hidden_size_padded,
                           intermediate_size_per_partition_padded //
                           weight_vec_size)

        w3_w1_weight_scale_shape = (module.expert_size_per_partition,
                                    intermediate_size_per_partition_padded *
                                    module.intermediate_size_expand_ratio,
                                    w3_w1_hidden_size_padded //
                                    module.scaling_vector_size //
                                    block_scales_vec_size)
        w2_weight_scale_shape = (module.expert_size_per_partition,
                                 w2_hidden_size_padded,
                                 intermediate_size_per_partition_padded //
                                 module.scaling_vector_size //
                                 block_scales_vec_size)

        if module.bias:
            w3_w1_bias_shape = (module.expert_size_per_partition,
                                intermediate_size_per_partition_padded *
                                module.intermediate_size_expand_ratio)
            w2_bias_shape = (module.expert_size_per_partition,
                             w2_hidden_size_padded)
        else:
            w3_w1_bias_shape = None
            w2_bias_shape = None

        return (w3_w1_weight_shape, w2_weight_shape, w3_w1_bias_shape,
                w2_bias_shape, w3_w1_weight_scale_shape, w2_weight_scale_shape)

    def _round_up(self, x, alignment):
        return (x + alignment - 1) // alignment * alignment

    def create_weights(self, module: torch.nn.Module):
        self.weight_alignment, self.input_hidden_alignment = (
            self.resolve_alignments(module.hidden_size,
                                    module.intermediate_size_per_partition))
        super().create_weights(module, bias_dtype=torch.float32)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = tuple()

    def _uses_logical_tp_sharding(self, module: torch.nn.Module) -> bool:
        """Whether to shard group-16 checkpoint data before kernel padding."""
        return _requires_rank_local_tp_padding(module, self.scaling_vector_size,
                                               self.weight_alignment)

    def _load_logical_tp_shard(self, module: torch.nn.Module,
                               tensor: torch.Tensor, dst_shape: torch.Size,
                               shard_dim: int, values_per_storage_element: int,
                               device: torch.device) -> torch.Tensor:
        return _slice_logical_tp_shard(module, tensor, dst_shape, shard_dim,
                                       values_per_storage_element, device)

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False):
        if not allow_partial_loading:
            assert w1_weight is not None
        if w1_weight is None and w3_weight is None:
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        dst_on_gpu = dst_w3_w1_weight.device.type == "cuda"
        dst_w3_w1_weight_gpu = dst_w3_w1_weight if dst_on_gpu else dst_w3_w1_weight.cuda(
        )

        if module.is_gated_activation:
            dst_w3_weight, dst_w1_weight = dst_w3_w1_weight_gpu.chunk(2, dim=0)
        else:
            dst_w1_weight = dst_w3_w1_weight_gpu
            dst_w3_weight = None

        if self._uses_logical_tp_sharding(module):
            if w1_weight is not None:
                if len(w1_weight.shape) == 1:
                    w1_weight = w1_weight.float()
                else:
                    assert len(w1_weight.shape) == 2
                    assert w1_weight.dtype == torch.uint8
                w1_weight_shard = self._load_logical_tp_shard(
                    module, w1_weight,
                    dst_w1_weight.view(w1_weight.dtype).shape, 0, 1, device)
            else:
                w1_weight_shard = None

            if module.is_gated_activation and w3_weight is not None:
                if len(w3_weight.shape) == 1:
                    w3_weight = w3_weight.float()
                else:
                    assert len(w3_weight.shape) == 2
                    assert w3_weight.dtype == torch.uint8
                w3_weight_shard = self._load_logical_tp_shard(
                    module, w3_weight,
                    dst_w3_weight.view(w3_weight.dtype).shape, 0, 1, device)
            else:
                w3_weight_shard = None
        else:
            if w1_weight is not None:
                alignment = _get_weight_alignment(self.weight_alignment,
                                                  module.scaling_vector_size,
                                                  module.tp_size,
                                                  w1_weight.shape[0])
                if len(w1_weight.shape) == 2:
                    assert w1_weight.dtype == torch.uint8
                    w1_weight = maybe_pad_for_mxfp4(
                        w1_weight, self.input_hidden_alignment // 2, alignment)
                    if module.is_gated_activation and w3_weight is not None:
                        assert w3_weight.dtype == torch.uint8
                        w3_weight = maybe_pad_for_mxfp4(
                            w3_weight, self.input_hidden_alignment // 2,
                            alignment)
                else:
                    assert len(w1_weight.shape) == 1
                    w1_weight = maybe_pad_for_mxfp4(w1_weight,
                                                    alignment).float()
                    if module.is_gated_activation and w3_weight is not None:
                        assert len(w3_weight.shape) == 1
                        w3_weight = maybe_pad_for_mxfp4(w3_weight,
                                                        alignment).float()

            w1_weight_shard = load_weight_shard(
                w1_weight,
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.COLUMN,
                device=device) if w1_weight is not None else None
            w3_weight_shard = None
            if module.is_gated_activation and w3_weight is not None:
                w3_weight_shard = load_weight_shard(w3_weight,
                                                    module.tp_size,
                                                    module.tp_rank,
                                                    TensorParallelMode.COLUMN,
                                                    device=device)
        # FIXME: this depends on the kernel internals

        if module.is_gated_activation:
            if w3_weight_shard is not None:
                dst_w3_weight.copy_(w3_weight_shard.view(dst_w3_weight.dtype))
            if w1_weight_shard is not None:
                dst_w1_weight.copy_(w1_weight_shard.view(dst_w1_weight.dtype))
        else:
            if w1_weight_shard is not None:
                w1_weight_shard = _pad_tensor_to_shape(
                    w1_weight_shard, dst_w3_w1_weight_gpu.shape)
                dst_w3_w1_weight_gpu.copy_(
                    w1_weight_shard.view(dst_w3_w1_weight_gpu.dtype))

        # Shuffle deferred to process_weights_after_loading().
        if not dst_on_gpu:
            dst_w3_w1_weight.copy_(dst_w3_w1_weight_gpu)

    def _shuffle_w3_w1_weight(self, module: torch.nn.Module,
                              dst_w3_w1_weight_gpu: torch.Tensor):
        """Apply trtllm-gen specific shuffle to the w3_w1 weight buffer (with gated act support)."""
        epilogue_tile_m = 128

        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight_gpu,
            self._cache_permute_indices,
            epilogue_tile_m,
            is_gated_act_gemm=module.is_gated_activation)

        processed = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight_gpu,
            permute_indices.to(dst_w3_w1_weight_gpu.device))

        dst_w3_w1_weight_gpu.copy_(processed.view(dst_w3_w1_weight_gpu.dtype))

    def load_expert_w2_weight(self,
                              module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor,
                              allow_partial_loading: bool = False):
        if not allow_partial_loading:
            assert w2_weight is not None
        if w2_weight is None:
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        shard_w2_weight_dim = 2 * w2_weight.shape[1] if len(
            w2_weight.shape) == 2 else w2_weight.shape[0]
        if (len(w2_weight.shape) == 2
                and self._uses_logical_tp_sharding(module)):
            assert w2_weight.dtype == torch.uint8
            w2_weight_shard = self._load_logical_tp_shard(
                module, w2_weight,
                dst_w2_weight.view(w2_weight.dtype).shape, 1, 2, device)
        else:
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              shard_w2_weight_dim)
            if len(w2_weight.shape) == 2:
                assert w2_weight.dtype == torch.uint8
                w2_weight = maybe_pad_for_mxfp4(w2_weight, alignment // 2,
                                                self.weight_alignment)
            else:
                assert len(w2_weight.shape) == 1
                w2_weight = maybe_pad_for_mxfp4(w2_weight,
                                                self.weight_alignment)

                # Divide bias by tp_size as we shard along the hidden dimension.
                # The bias is applied at each TP rank before the final accumulation.
                w2_weight = w2_weight / module.tp_size

            w2_weight_shard = load_weight_shard(w2_weight,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.ROW,
                                                device=device)

        # Keep weights in device buffer. Shuffle deferred to process_weights_after_loading().
        w2_weight_shard = _pad_tensor_to_shape(
            w2_weight_shard,
            dst_w2_weight.view(w2_weight_shard.dtype).shape)
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype))

    def load_expert_w3_w1_weight_scale_nvfp4(
            self,
            module: torch.nn.Module,
            w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor,
            num_elts_per_sf: int = 16):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        if module.is_gated_activation:
            dst_w3_weight_scale, dst_w1_weight_scale = dst_w3_w1_weight_scale.chunk(
                2, dim=0)
        else:
            dst_w1_weight_scale = dst_w3_w1_weight_scale
            dst_w3_weight_scale = None

        if self._uses_logical_tp_sharding(module):
            w1_weight_scale = self._load_logical_tp_shard(
                module, w1_weight_scale, dst_w1_weight_scale.shape, 0, 1,
                device) if w1_weight_scale is not None else None
            w3_weight_scale = self._load_logical_tp_shard(
                module, w3_weight_scale, dst_w3_weight_scale.shape, 0, 1,
                device) if (module.is_gated_activation
                            and w3_weight_scale is not None) else None
        else:
            if w1_weight_scale is not None:
                alignment = _get_weight_alignment(self.weight_alignment,
                                                  module.scaling_vector_size,
                                                  module.tp_size,
                                                  w1_weight_scale.shape[0])
                w1_weight_scale = maybe_pad_for_mxfp4(
                    w1_weight_scale,
                    self.input_hidden_alignment // module.scaling_vector_size,
                    alignment)
                if module.is_gated_activation and w3_weight_scale is not None:
                    w3_weight_scale = maybe_pad_for_mxfp4(
                        w3_weight_scale, self.input_hidden_alignment //
                        module.scaling_vector_size, alignment)

            w1_weight_scale = load_weight_shard(
                w1_weight_scale,
                module.tp_size,
                module.tp_rank,
                TensorParallelMode.COLUMN,
                device=device) if w1_weight_scale is not None else None
            if module.is_gated_activation:
                w3_weight_scale = load_weight_shard(
                    w3_weight_scale,
                    module.tp_size,
                    module.tp_rank,
                    TensorParallelMode.COLUMN,
                    device=device) if w3_weight_scale is not None else None

        # Keep weights in device buffer
        if module.is_gated_activation:
            if w3_weight_scale is not None:
                dst_w3_weight_scale.copy_(
                    w3_weight_scale.view(dst_w3_weight_scale.dtype))
            if w1_weight_scale is not None:
                dst_w1_weight_scale.copy_(
                    w1_weight_scale.view(dst_w1_weight_scale.dtype))
        else:
            # Non-gated activation (e.g., ReLU2): buffer only contains w1 scale
            if w1_weight_scale is not None:
                w1_weight_scale = _pad_tensor_to_shape(
                    w1_weight_scale, dst_w3_w1_weight_scale.shape)
                dst_w3_w1_weight_scale.copy_(
                    w1_weight_scale.view(dst_w3_w1_weight_scale.dtype))

        # Shuffle + interleave deferred to process_weights_after_loading().

    def _shuffle_and_interleave_w3_w1_weight_scale(
            self,
            dst_w3_w1_weight_scale: torch.Tensor,
            num_elts_per_sf: int = 16,
            is_gated_act_gemm: bool = True):
        """Apply trtllm-gen specific shuffle + interleave to w3_w1 weight scale buffer (with gated act support)."""
        orig_shape = dst_w3_w1_weight_scale.shape
        epilogue_tile_m = 128

        dst_on_gpu = dst_w3_w1_weight_scale.device.type == "cuda"
        dst_w3_w1_weight_scale_gpu = dst_w3_w1_weight_scale if dst_on_gpu else dst_w3_w1_weight_scale.cuda(
        )

        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=num_elts_per_sf,
            is_gated_act_gemm=is_gated_act_gemm)

        w3_w1_weight_scale = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype), permute_indices)

        processed = torch.ops.trtllm.block_scale_interleave(
            w3_w1_weight_scale.view(float4_sf_dtype).reshape(orig_shape))

        dst_w3_w1_weight_scale_gpu.copy_(
            processed.view(self.block_scales_dtype).reshape(orig_shape))
        if not dst_on_gpu:
            dst_w3_w1_weight_scale.copy_(dst_w3_w1_weight_scale_gpu)

    def load_expert_w2_weight_scale_nvfp4(self,
                                          module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor,
                                          num_elts_per_sf: int = 16):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        if self._uses_logical_tp_sharding(module):
            w2_weight_scale = self._load_logical_tp_shard(
                module, w2_weight_scale, dst_w2_weight_scale.shape, 1,
                self.scaling_vector_size, device)
        else:
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              w2_weight_scale.shape[-1])
            w2_weight_scale = maybe_pad_for_mxfp4(
                w2_weight_scale, alignment // module.scaling_vector_size,
                self.weight_alignment)

            w2_weight_scale = load_weight_shard(w2_weight_scale,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.ROW,
                                                device=device)
        # Keep weights in device buffer
        w2_weight_scale = _pad_tensor_to_shape(w2_weight_scale,
                                               dst_w2_weight_scale.shape)
        # Shuffle + interleave deferred to process_weights_after_loading().
        dst_w2_weight_scale.copy_(
            w2_weight_scale.view(dst_w2_weight_scale.dtype))

    def _shuffle_and_interleave_w2_weight_scale(self,
                                                dst_w2_weight_scale: torch.
                                                Tensor,
                                                num_elts_per_sf: int = 16):
        """Apply trtllm-gen specific shuffle + interleave to w2 weight scale buffer."""
        orig_shape = dst_w2_weight_scale.shape
        epilogue_tile_m = 128

        dst_on_gpu = dst_w2_weight_scale.device.type == "cuda"
        dst_w2_weight_scale_gpu = dst_w2_weight_scale if dst_on_gpu else dst_w2_weight_scale.cuda(
        )

        permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
            dst_w2_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=num_elts_per_sf)

        w_shuffled = torch.ops.trtllm.shuffle_matrix(
            dst_w2_weight_scale_gpu.view(dtype=float4_sf_dtype),
            permute_indices)

        processed = torch.ops.trtllm.block_scale_interleave(w_shuffled)

        dst_w2_weight_scale_gpu.copy_(
            processed.view(self.block_scales_dtype).reshape(orig_shape))
        if not dst_on_gpu:
            dst_w2_weight_scale.copy_(dst_w2_weight_scale_gpu)

    def _shuffle_all_experts(self,
                             module: torch.nn.Module,
                             num_elts_per_sf: int = 16):
        """Override to pass is_gated_act_gemm for w3_w1 weight scale shuffle."""
        num_experts = module.w3_w1_weight.data.shape[0]
        for expert_idx in range(num_experts):
            self._shuffle_w3_w1_weight(module,
                                       module.w3_w1_weight.data[expert_idx])
            self._shuffle_w2_weight(module.w2_weight.data[expert_idx])
            self._shuffle_and_interleave_w3_w1_weight_scale(
                module.w3_w1_weight_scale.data[expert_idx],
                num_elts_per_sf=num_elts_per_sf,
                is_gated_act_gemm=module.is_gated_activation)
            self._shuffle_and_interleave_w2_weight_scale(
                module.w2_weight_scale.data[expert_idx],
                num_elts_per_sf=num_elts_per_sf)
            # Shuffle biases (same shuffle as weights)
            if module.bias:
                self._shuffle_w3_w1_weight(module,
                                           module.w3_w1_bias.data[expert_idx])
                self._shuffle_w2_weight(module.w2_bias.data[expert_idx])


class W4A8NVFP4FP8TRTLLMGenFusedMoEMethod(NVFP4TRTLLMGenFusedMoEBaseMethod):
    eplb_support_status = EplbSupportStatus.NOT_VERIFIED

    def create_weights(self, module: torch.nn.Module):
        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        block_scales_vec_size = 1

        NVFP4FusedMoEMethod.create_weights(self, module, self.weight_dtype,
                                           weight_vec_size,
                                           self.block_scales_dtype,
                                           block_scales_vec_size, 32)

        fc31_scale_c = nn.Parameter(torch.ones(module.expert_size_per_partition,
                                               dtype=torch.float32),
                                    requires_grad=False)
        module.register_parameter("fc31_scale_c", fc31_scale_c)

        self._online_eplb_not_verified(module)

        self.setup_quant_scales(module)

    def load_expert_w3_w1_weight_scale_nvfp4(
            self, module: torch.nn.Module, w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor):
        return super().load_expert_w3_w1_weight_scale_nvfp4(
            module, w1_weight_scale, w3_weight_scale, dst_w3_w1_weight_scale,
            32)

    def load_expert_w2_weight_scale_nvfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        return super().load_expert_w2_weight_scale_nvfp4(
            module, w2_weight_scale, dst_w2_weight_scale)

    def process_weights_after_loading(self, module: torch.nn.Module):
        return super().process_weights_after_loading(module, num_elts_per_sf=32)


def _get_weight_alignment(weight_alignment, scaling_vector_size, tp_size,
                          shard_dim_size):

    def lcm(a, b):
        return abs(a * b) // math.gcd(a, b)

    # The alignment should be the least common multiple of weight_alignment, scaling_vector_size,
    # and tp_size. scaling_vector_size and tp_size must be considered
    # to avoid fractional scaling factors.
    alignment = lcm(weight_alignment, scaling_vector_size)
    alignment = lcm(alignment, tp_size)

    # If after the alignment, the sharding dim per shard is not a multiple of weight_alignment,
    # we need to pad the weights to make it a multiple of weight_alignment.
    padded_weights_dim = math.ceil(shard_dim_size / alignment) * alignment
    per_shard = padded_weights_dim // tp_size
    if per_shard % weight_alignment != 0:
        alignment = weight_alignment * math.ceil(
            per_shard / weight_alignment) * tp_size

    return alignment


class MXFP4WeightFusedMoEMethod(FusedMoEMethodBase):
    eplb_support_status = EplbSupportStatus.SUPPORTED

    def create_weights(self,
                       module: torch.nn.Module,
                       weight_dtype,
                       weight_vec_size,
                       block_scales_dtype,
                       block_scales_vec_size,
                       weight_alignment=1,
                       input_hidden_alignment=1,
                       bias_dtype=None):

        def round_up(x, alignment):
            return (x + alignment - 1) // alignment * alignment

        module.scaling_vector_size = 32
        intermediate_size_per_partition_padded = round_up(
            module.intermediate_size_per_partition, weight_alignment)

        w3_w1_hidden_size_padded = round_up(module.hidden_size,
                                            input_hidden_alignment)
        w2_hidden_size_padded = round_up(module.hidden_size, weight_alignment)

        w3_w1_weight_shape = (module.expert_size_per_partition,
                              intermediate_size_per_partition_padded * 2,
                              w3_w1_hidden_size_padded // weight_vec_size)
        w2_weight_shape = (module.expert_size_per_partition,
                           w2_hidden_size_padded,
                           intermediate_size_per_partition_padded //
                           weight_vec_size)

        # column parallel
        assert w3_w1_hidden_size_padded % (module.scaling_vector_size *
                                           block_scales_vec_size) == 0
        w3_w1_weight_scale = nn.Parameter(
            torch.empty(module.expert_size_per_partition,
                        intermediate_size_per_partition_padded * 2,
                        w3_w1_hidden_size_padded //
                        module.scaling_vector_size // block_scales_vec_size,
                        dtype=block_scales_dtype),
            requires_grad=False)
        module.register_parameter("w3_w1_weight_scale", w3_w1_weight_scale)

        # row parallel
        assert intermediate_size_per_partition_padded % (
            module.scaling_vector_size * block_scales_vec_size) == 0
        w2_weight_scale = nn.Parameter(
            torch.empty(module.expert_size_per_partition,
                        w2_hidden_size_padded,
                        intermediate_size_per_partition_padded //
                        module.scaling_vector_size // block_scales_vec_size,
                        dtype=block_scales_dtype),
            requires_grad=False)
        module.register_parameter("w2_weight_scale", w2_weight_scale)

        w3_w1_bias_shape = (module.expert_size_per_partition,
                            intermediate_size_per_partition_padded * 2)
        w2_bias_shape = (module.expert_size_per_partition,
                         w2_hidden_size_padded)

        super().create_weights(module, weight_dtype, w3_w1_weight_shape,
                               w2_weight_shape, bias_dtype, w3_w1_bias_shape,
                               w2_bias_shape)

        self.setup_quant_scales(module)

    @abstractmethod
    def load_expert_w3_w1_weight_scale_mxfp4(
            self, module: torch.nn.Module, w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor):
        pass

    @abstractmethod
    def load_expert_w2_weight_scale_mxfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        pass

    def load_all_mxfp4_weight_scales(self, module: torch.nn.Module,
                                     weights: Dict, load_expert_ids: List[int],
                                     dst_w3_w1_weight_scale: torch.Tensor,
                                     dst_w2_weight_scale: torch.Tensor):
        for local_slot_id, expert_id in enumerate(load_expert_ids):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_weight_scale = weights[f"{expert_id}.w1.weight_scale"]
                w3_weight_scale = weights[f"{expert_id}.w3.weight_scale"]
                w2_weight_scale = weights[f"{expert_id}.w2.weight_scale"]
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_w3_weight_scale = weights["gate_up_proj_weight_scale"][
                    expert_id].transpose(0, 1).contiguous()
                w1_weight_scale, w3_weight_scale = w1_w3_weight_scale.chunk(
                    2, dim=0)
                w2_weight_scale = weights["down_proj_weight_scale"][
                    expert_id].transpose(0, 1).contiguous()
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            expert_idx = local_slot_id

            self.load_expert_w3_w1_weight_scale_mxfp4(
                module, w1_weight_scale, w3_weight_scale,
                dst_w3_w1_weight_scale[expert_idx])
            self.load_expert_w2_weight_scale_mxfp4(
                module, w2_weight_scale, dst_w2_weight_scale[expert_idx])

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Step1: Load weight block scales.
        self.load_all_mxfp4_weight_scales(module, weights,
                                          module.initial_local_expert_ids,
                                          module.w3_w1_weight_scale.data,
                                          module.w2_weight_scale.data)

        # Step 2: if needed, load into shared
        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            local_shared_w3_w1_scale_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w3_w1_weight_scale.data.shape[1:],
                dtype=module.w3_w1_weight_scale.data.dtype,
                device='cpu')
            local_shared_w2_scale_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w2_weight_scale.data.shape[1:],
                dtype=module.w2_weight_scale.data.dtype,
                device='cpu')

            self.load_all_mxfp4_weight_scales(module, weights,
                                              local_shared_load_expert_ids,
                                              local_shared_w3_w1_scale_tensors,
                                              local_shared_w2_scale_tensors)

            module.register_all_parameter_slot_and_to_fix_weight_fns({
                'w3_w1_weight_scale':
                local_shared_w3_w1_scale_tensors,
                'w2_weight_scale':
                local_shared_w2_scale_tensors,
            })

    @abstractmethod
    def setup_quant_scales(self, module: torch.nn.Module):
        pass


class MXFP4WeightCutlassFusedMoEMethod(MXFP4WeightFusedMoEMethod):
    eplb_support_status = EplbSupportStatus.NOT_VERIFIED
    weight_dtype = FUSED_MOE_MXFP4_WEIGHT_DTYPE
    block_scales_dtype = FUSED_MOE_MXFP4_WEIGHT_BLOCK_SCALE_DTYPE
    # Cutlass MoE backend requires weight elements to be 128 aligned.
    weight_alignment = 128

    def create_weights(self, module: torch.nn.Module):
        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        block_scales_vec_size = torch.iinfo(self.block_scales_dtype).bits // 8

        super().create_weights(module, self.weight_dtype, weight_vec_size,
                               self.block_scales_dtype, block_scales_vec_size,
                               self.weight_alignment, self.weight_alignment)

        self._online_eplb_not_verified(module)

    def load_expert_w3_w1_weight(self, module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor):
        # We pad before the sharding. This is done to avoid fractional scaling factors
        # per shard.
        #
        # E.g. if we pad after the sharding, with intermediate_size = 2880,
        # tp_size = 4, scaling_vector_size = 32, each shard gets 720 elements and
        # 22.5 scaling factors. After padding, each shard gets 768 in
        # intermediate_size, and 24 in scaling factors's intermediate_size.
        # The 2nd rank will start loading the 23rd scaling factor,
        # while it should've loaded 22nd for the first 16 elements only.
        # We pad the weights before the sharding to avoid this issue.
        alignment = _get_weight_alignment(self.weight_alignment,
                                          module.scaling_vector_size,
                                          module.tp_size, w1_weight.shape[0])
        if len(w1_weight.shape) == 2:
            # Pad weights
            # We already satisfy alignment factor of 2 for we pack two MXFP4 into Uint8.
            assert w1_weight.dtype == torch.uint8
            w1_weight = maybe_pad_for_mxfp4(w1_weight,
                                            self.weight_alignment // 2,
                                            alignment)
            assert w3_weight.dtype == torch.uint8
            w3_weight = maybe_pad_for_mxfp4(w3_weight,
                                            self.weight_alignment // 2,
                                            alignment)
        else:
            # Pad bias.
            assert len(w1_weight.shape) == 1
            assert len(w3_weight.shape) == 1
            w1_weight = maybe_pad_for_mxfp4(w1_weight, alignment)
            w3_weight = maybe_pad_for_mxfp4(w3_weight, alignment)

        w1_weight_shard = load_weight_shard(w1_weight, module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN)
        w3_weight_shard = load_weight_shard(w3_weight, module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN)

        w31_weight_shard = torch.cat([w3_weight_shard, w1_weight_shard], dim=0)
        dst_w3_w1_weight.copy_(w31_weight_shard.view(dst_w3_w1_weight.dtype),
                               non_blocking=True)

    # Helper function
    def load_expert_w2_weight(self, module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor):
        """
        Load w2 weight for each expert.
        Override this method if you need to preprocess the weights differently.
        """
        shard_w2_weight_dim = 2 * w2_weight.shape[1] if len(
            w2_weight.shape) == 2 else w2_weight.shape[0]
        alignment = _get_weight_alignment(self.weight_alignment,
                                          module.scaling_vector_size,
                                          module.tp_size, shard_w2_weight_dim)

        if len(w2_weight.shape) == 2:
            assert w2_weight.dtype == torch.uint8
            w2_weight = maybe_pad_for_mxfp4(w2_weight, alignment // 2,
                                            self.weight_alignment)
        else:
            # Pad bias.
            assert len(w2_weight.shape) == 1
            w2_weight = maybe_pad_for_mxfp4(w2_weight, self.weight_alignment)

        w2_weight_shard = load_weight_shard(w2_weight, module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW)

        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=True)

    def load_expert_w3_w1_weight_scale_mxfp4(
            self, module: torch.nn.Module, w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor):
        device = dst_w3_w1_weight_scale.device

        alignment = _get_weight_alignment(self.weight_alignment,
                                          module.scaling_vector_size,
                                          module.tp_size,
                                          w3_weight_scale.shape[0])

        w1_weight_scale = maybe_pad_for_mxfp4(
            w1_weight_scale,
            self.weight_alignment // module.scaling_vector_size, alignment)
        w3_weight_scale = maybe_pad_for_mxfp4(
            w3_weight_scale,
            self.weight_alignment // module.scaling_vector_size, alignment)

        w1_weight_scale = load_weight_shard(w1_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)
        w3_weight_scale = load_weight_shard(w3_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.COLUMN,
                                            device=device)

        # Keep weights in device buffer
        dst_w3_weight_scale, dst_w1_weight_scale = dst_w3_w1_weight_scale.chunk(
            2, dim=0)
        dst_w3_weight_scale.copy_(
            w3_weight_scale.view(dst_w3_weight_scale.dtype))
        dst_w1_weight_scale.copy_(
            w1_weight_scale.view(dst_w1_weight_scale.dtype))

        orig_shape = dst_w3_w1_weight_scale.shape

        dst_w3_w1_weight_scale.copy_(
            torch.ops.trtllm.block_scale_interleave(
                dst_w3_w1_weight_scale.view(float4_sf_dtype)).view(
                    self.block_scales_dtype).reshape(orig_shape))

    def load_expert_w2_weight_scale_mxfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        device = dst_w2_weight_scale.device

        alignment = _get_weight_alignment(self.weight_alignment,
                                          module.scaling_vector_size,
                                          module.tp_size,
                                          w2_weight_scale.shape[-1])

        w2_weight_scale = maybe_pad_for_mxfp4(
            w2_weight_scale, alignment // module.scaling_vector_size,
            self.weight_alignment)

        w2_weight_scale = load_weight_shard(w2_weight_scale,
                                            module.tp_size,
                                            module.tp_rank,
                                            TensorParallelMode.ROW,
                                            device=device)

        # Keep weights in device buffer
        dst_w2_weight_scale.copy_(
            w2_weight_scale.view(dst_w2_weight_scale.dtype))

        orig_shape = dst_w2_weight_scale.shape

        dst_w2_weight_scale.copy_(
            torch.ops.trtllm.block_scale_interleave(
                dst_w2_weight_scale.view(float4_sf_dtype)).view(
                    self.block_scales_dtype).reshape(orig_shape))


class W4A16MXFP4CutlassFusedMoEMethod(MXFP4WeightCutlassFusedMoEMethod):
    pass


class W4A8MXFP4MXFP8CutlassFusedMoEMethod(MXFP4WeightCutlassFusedMoEMethod):
    eplb_support_status = EplbSupportStatus.NOT_VERIFIED

    def create_weights(self, module: torch.nn.Module):
        fake_input_scale = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                        requires_grad=False)
        module.register_parameter("fake_input_scale", fake_input_scale)

        super().create_weights(module)

        self._online_eplb_not_verified(module)

        self.setup_quant_scales(module)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Step1: Load input scales.
        module.fake_input_scale.fill_(1.)

        # Step2: Load weight block scales.
        super().load_quant_scales(module, weights)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesW4A8MXFP4MXFP8(
            fc31_weight_block_scale=module.w3_w1_weight_scale,
            fc31_dequant_scale=module.fake_input_scale,
            fc2_weight_block_scale=module.w2_weight_scale,
            fc2_dequant_scale=module.fake_input_scale,
        )


class W4A8MXFP4FP8CutlassFusedMoEMethod(MXFP4WeightCutlassFusedMoEMethod):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def create_weights(self, module: torch.nn.Module):
        fc31_input_scale = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                        requires_grad=False)
        module.register_parameter("fc31_input_scale", fc31_input_scale)

        fc31_input_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                          requires_grad=False)
        module.register_parameter("fc31_input_dequant", fc31_input_dequant)

        fc2_input_scale = nn.Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.register_parameter("fc2_input_scale", fc2_input_scale)

        fc2_input_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                         requires_grad=False)
        module.register_parameter("fc2_input_dequant", fc2_input_dequant)

        super().create_weights(module)

        self._online_eplb_not_supported(module)

        self.setup_quant_scales(module)

    def load_expert_fc31_input_scale_w4a8_mxfp4_fp8(
            self, w1_input_scale, w3_input_scale,
            dst_fc31_input_scale: torch.Tensor):
        w1_input_scale = w1_input_scale[...].reshape([])
        assert torch.allclose(
            w1_input_scale, w3_input_scale), "w1_input_scale != w3_input_scale"
        dst_fc31_input_scale.copy_(w1_input_scale)

    def load_expert_fc2_input_scale_w4a8_mxfp4_fp8(
            self, w2_input_scale, dst_fc2_input_scale: torch.Tensor):
        dst_fc2_input_scale.copy_(w2_input_scale[...].reshape([]))

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Step1: Load input scales.
        tmp_fc31_input_scale = torch.empty(module.num_experts,
                                           dtype=torch.float32)
        tmp_fc2_input_scale = torch.empty(module.num_experts,
                                          dtype=torch.float32)

        for expert_id in range(module.num_experts):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_input_scale = weights[f"{expert_id}.w1.input_scale"]
                w3_input_scale = weights[f"{expert_id}.w3.input_scale"]
                w2_input_scale = weights[f"{expert_id}.w2.input_scale"]
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_input_scale = weights["gate_up_proj_input_scale"]
                w3_input_scale = weights["gate_up_proj_input_scale"]
                w2_input_scale = weights["down_proj_input_scale"]
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            self.load_expert_fc31_input_scale_w4a8_mxfp4_fp8(
                w1_input_scale, w3_input_scale, tmp_fc31_input_scale[expert_id])
            self.load_expert_fc2_input_scale_w4a8_mxfp4_fp8(
                w2_input_scale, tmp_fc2_input_scale[expert_id])

        # fc31_input_scale is the reciprocal of the maximum of all w1 input scales and w3 input scales.
        module.fc31_input_scale.data.copy_(
            tmp_fc31_input_scale.max().reciprocal())
        module.fc31_input_dequant.data.copy_(tmp_fc31_input_scale.max())
        # fc2_input_scale is the reciprocal of the maximum of all w2 input scales.
        module.fc2_input_scale.data.copy_(
            tmp_fc2_input_scale.max().reciprocal())
        module.fc2_input_dequant.data.copy_(tmp_fc2_input_scale.max())

        # Step2: Load weight block scales.
        super().load_quant_scales(module, weights)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesW4A8MXFP4FP8(
            fc31_weight_block_scale=module.w3_w1_weight_scale,
            fc31_dequant_scale=module.fc31_input_dequant,
            fc2_input_scale=module.fc2_input_scale,
            fc2_weight_block_scale=module.w2_weight_scale,
            fc2_dequant_scale=module.fc2_input_dequant,
        )


class MXFP8CutlassFusedMoEMethod(FusedMoEMethodBase):
    """MXFP8 weights (e4m3 + UE8M0 1x32 block scales) x dynamic MXFP8 acts MoE.

    M3.1 scope (this class): create the weight + block-scale parameters, load
    them from the checkpoint (e4m3 weights + uint8 UE8M0 scales), and wire
    dispatch so the CutlassFusedMoE backend can be constructed for MXFP8
    models. The actual forward kernel path (M3.2) lives in C++ MoE kernel
    instantiations + a `use_mxfp8_weight_scaling` flag in `torch.ops.trtllm.
    fused_moe`; until that lands `setup_quant_scales` will register a
    `FusedMoEQuantScalesMXFP8` tuple but the forward will raise a clear
    NotImplementedError pointing at the follow-up.
    """
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED
    weight_alignment = 128
    BLOCK_SIZE = 32
    # Match the MXFP4 MoE storage convention: scales are stored as int32 with
    # 4 UE8M0 (uint8) values packed per int32 along the K dim. The MoE TMA
    # descriptor and per-expert SF stride math both assume int32 SF buffers
    # (see MXFP4WeightFusedMoEMethod). Storing as raw uint8 leads to wrong
    # per-expert SF offsets and tcgen05.mma reading invalid SF descriptors
    # -> cudaErrorIllegalInstruction. Total byte count is identical.
    BLOCK_SCALES_DTYPE = torch.int32
    BLOCK_SCALES_VEC_SIZE = 4  # sizeof(int32) / sizeof(uint8)

    def create_weights(self, module: torch.nn.Module):
        module.scaling_vector_size = self.BLOCK_SIZE

        w3_w1_weight_shape = (module.expert_size_per_partition,
                              module.expand_intermediate_size_per_partition,
                              module.hidden_size)
        w2_weight_shape = (module.expert_size_per_partition, module.hidden_size,
                           module.intermediate_size_per_partition)

        super().create_weights(module, torch.float8_e4m3fn, w3_w1_weight_shape,
                               w2_weight_shape)

        # K must divide evenly into 32 * 4 = 128 element groups so we can
        # repack 4 UE8M0 scales per int32 along the K (SF) dim. For modern
        # MoE checkpoints with 128-aligned hidden/intermediate, this is
        # naturally satisfied.
        sf_pack_k = self.BLOCK_SIZE * self.BLOCK_SCALES_VEC_SIZE  # = 128
        assert module.hidden_size % sf_pack_k == 0, (
            f"hidden_size={module.hidden_size} must be a multiple of "
            f"{sf_pack_k} for MXFP8 MoE int32 SF packing")
        assert module.intermediate_size_per_partition % sf_pack_k == 0

        w3_w1_weight_scale = nn.Parameter(torch.empty(
            (module.expert_size_per_partition,
             module.expand_intermediate_size_per_partition,
             module.hidden_size // sf_pack_k),
            dtype=self.BLOCK_SCALES_DTYPE),
                                          requires_grad=False)
        module.register_parameter("w3_w1_weight_scale", w3_w1_weight_scale)

        w2_weight_scale = nn.Parameter(torch.empty(
            (module.expert_size_per_partition, module.hidden_size,
             module.intermediate_size_per_partition // sf_pack_k),
            dtype=self.BLOCK_SCALES_DTYPE),
                                       requires_grad=False)
        module.register_parameter("w2_weight_scale", w2_weight_scale)

        # Local slots whose staged UE8M0 bytes still need the CUTLASS swizzle.
        # The swizzle is deferred to ``process_weights_after_loading`` because
        # it is a read-modify-write on the destination buffer and therefore
        # NOT an involution: under partial loading every bucket that touches
        # this module calls ``load_quant_scales``, so applying it during
        # staging would re-swizzle slots written by an earlier bucket (e.g. a
        # down_proj-only bucket following a gate_up bucket) and scramble them.
        # Tracking slots rather than a single flag keeps expert-sharded
        # buckets correct, and clearing them makes repeated finalize a no-op.
        # The w3_w1 entries are (slot, "w3" | "w1") so that a partial refit of
        # one projection swizzles only the half that was rewritten.
        module._mxfp8_w3_w1_sf_pending_slots = set()
        module._mxfp8_w2_sf_pending_slots = set()

        self._online_eplb_not_verified(module)
        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = FusedMoEQuantScalesMXFP8(
            fc31_weight_block_scale=module.w3_w1_weight_scale,
            fc2_weight_block_scale=module.w2_weight_scale,
        )

    @staticmethod
    def _get_scale_key(weights, expert_id: int, leaf: str) -> Optional[str]:
        # Producers either ship `weight_scale_inv` (MiniMax M3 / DeepSeek-style)
        # or `weight_scale`. Probe both.
        for suffix in ("weight_scale_inv", "weight_scale"):
            key = f"{expert_id}.{leaf}.{suffix}"
            if key in weights:
                return key
        return None

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        device = module.w3_w1_weight_scale.device
        for local_slot_id, expert_id in enumerate(
                module.initial_local_expert_ids):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_key = self._get_scale_key(weights, expert_id, "w1")
                w3_key = self._get_scale_key(weights, expert_id, "w3")
                w2_key = self._get_scale_key(weights, expert_id, "w2")
                w1_sf = weights[w1_key] if w1_key is not None else None
                w3_sf = weights[w3_key] if w3_key is not None else None
                w2_sf = weights[w2_key] if w2_key is not None else None
            elif (module.weight_loading_mode ==
                  MoEWeightLoadingMode.FUSED_GATE_UP_PROJ):
                # Stacked [E, K/32, N] scales, mirroring how the weights
                # themselves are read in load_expert_weights_to_dst: transpose
                # into [N, K/32] and split gate/up. Either key may be absent
                # when a partial bucket carries only one of the projections.
                w1_sf, w3_sf, w2_sf = None, None, None
                gate_up_sf = weights.get("gate_up_proj_weight_scale")
                if gate_up_sf is not None:
                    w1_w3_sf = gate_up_sf[expert_id].transpose(0,
                                                               1).contiguous()
                    w1_sf, w3_sf = w1_w3_sf.chunk(2, dim=0)
                down_sf = weights.get("down_proj_weight_scale")
                if down_sf is not None:
                    w2_sf = down_sf[expert_id].transpose(0, 1).contiguous()
            else:
                raise NotImplementedError(
                    f"MXFP8 MoE: weight loading mode {module.weight_loading_mode} "
                    "not supported (VANILLA and FUSED_GATE_UP_PROJ only).")

            # View the int32-packed storage as raw uint8 [E_slot, 2*N, K/32]
            # so we can write per-row UE8M0 scales naturally. The byte layout
            # is identical to int32 [E_slot, 2*N, K/(32*4)]; this is just a
            # reinterpret cast, not a copy.
            dst_w3_w1_u8 = module.w3_w1_weight_scale.data[local_slot_id].view(
                torch.uint8)
            dst_w2_u8 = module.w2_weight_scale.data[local_slot_id].view(
                torch.uint8)

            # w3_w1_weight is [2*N_int, K]; the scale axis 0 is also 2*N_int.
            # Layout: top half = w3, bottom half = w1 (matches the weight
            # load order in FusedMoEMethodBase.load_expert_w3_w1_weight).
            dst_w3_u8, dst_w1_u8 = dst_w3_w1_u8.chunk(2, dim=0)
            if w1_sf is not None:
                w1_shard = load_weight_shard(w1_sf,
                                             module.tp_size,
                                             module.tp_rank,
                                             TensorParallelMode.COLUMN,
                                             device=device)
                dst_w1_u8.copy_(w1_shard.to(torch.uint8))
            if w3_sf is not None:
                w3_shard = load_weight_shard(w3_sf,
                                             module.tp_size,
                                             module.tp_rank,
                                             TensorParallelMode.COLUMN,
                                             device=device)
                dst_w3_u8.copy_(w3_shard.to(torch.uint8))
            if w2_sf is not None:
                w2_shard = load_weight_shard(w2_sf,
                                             module.tp_size,
                                             module.tp_rank,
                                             TensorParallelMode.ROW,
                                             device=device)
                dst_w2_u8.copy_(w2_shard.to(torch.uint8))

            # Only stage raw UE8M0 bytes here and record which slots still owe
            # the swizzle; process_weights_after_loading applies it exactly
            # once. Arm a slot only when its bytes actually arrived, so a
            # bucket that carries no scale for this tensor cannot re-swizzle a
            # slot that a previous finalize already converted.
            if w1_sf is not None:
                module._mxfp8_w3_w1_sf_pending_slots.add((local_slot_id, "w1"))
            if w3_sf is not None:
                module._mxfp8_w3_w1_sf_pending_slots.add((local_slot_id, "w3"))
            if w2_sf is not None:
                module._mxfp8_w2_sf_pending_slots.add(local_slot_id)

    def _swizzle_scale(self, scale: torch.Tensor) -> None:
        """Swizzle a block-scale tensor into the CUTLASS Mxf8f6f4 layout.

        The op operates on the uint8 view; the result is re-viewed back to
        int32 (same bytes, new dtype interpretation matching what the MoE TMA
        descriptor reads).
        """
        orig_int32_shape = scale.shape
        swizzled = torch.ops.trtllm.block_scale_interleave(
            scale.view(torch.uint8))
        scale.copy_(
            swizzled.view(self.BLOCK_SCALES_DTYPE).reshape(orig_int32_shape))

    def _swizzle_w3_w1_slot(self, scale_data: torch.Tensor, local_slot_id: int,
                            halves: set) -> None:
        slot = scale_data[local_slot_id]
        if len(halves) == 2:
            self._swizzle_scale(slot)
            return
        # The swizzle works on 128-row tiles, so a single projection can be
        # swizzled on its own only when it is a whole number of tiles; the
        # result is then identical to swizzling the full slot.
        half_rows = slot.shape[0] // 2
        if half_rows % 128 != 0:
            raise RuntimeError(
                "MXFP8 MoE partial refit of a single w1/w3 projection needs "
                f"intermediate size per partition to be a multiple of 128, got "
                f"{half_rows}")
        w3, w1 = slot.chunk(2, dim=0)
        self._swizzle_scale(w1 if "w1" in halves else w3)

    def process_weights_after_loading(self, module: torch.nn.Module):
        # Apply the deferred swizzle once per load/refit sequence. Draining the
        # pending sets keeps the RLHF finalize walk -- which invokes both
        # process_weights_after_loading and post_load_weights -- from
        # double-swizzling.
        pending_w3_w1 = getattr(module, "_mxfp8_w3_w1_sf_pending_slots", None)
        if pending_w3_w1:
            scale_data = module.w3_w1_weight_scale.data
            halves_by_slot: Dict[int, set] = {}
            for local_slot_id, half in pending_w3_w1:
                halves_by_slot.setdefault(local_slot_id, set()).add(half)
            for local_slot_id in sorted(halves_by_slot):
                self._swizzle_w3_w1_slot(scale_data, local_slot_id,
                                         halves_by_slot[local_slot_id])
            pending_w3_w1.clear()
        pending_w2 = getattr(module, "_mxfp8_w2_sf_pending_slots", None)
        if pending_w2:
            scale_data = module.w2_weight_scale.data
            for local_slot_id in sorted(pending_w2):
                self._swizzle_scale(scale_data[local_slot_id])
            pending_w2.clear()


class MXFP8CuteDslFusedMoEMethod(MXFP8CutlassFusedMoEMethod):
    """MXFP8 weights for the fused FC1+FC2 CuTe DSL MoE kernel.

    Parameter storage, checkpoint loading, and the deferred 128x4 block-scale
    swizzle are inherited from ``MXFP8CutlassFusedMoEMethod``: the fused
    kernel views its weight scales through ``tile_atom_to_shape_SF``, whose
    byte layout for a ``[rows, K/32]`` UE8M0 matrix is exactly what
    ``block_scale_interleave`` produces (the NVFP4 CuTe DSL path relies on the
    same equivalence with vector size 16).

    The one additional transform is the SwiGLU gate/up interleave of the FC1
    weight *and* its block scales at granularity 64 along the expanded
    intermediate dim: the fused epilogue reads the accumulator as
    ``[up 0:64, gate 64:128, up 128:192, ...]``, i.e. the ``[w3, w1]`` halves
    interleaved.

    The FC1 weight needs no pass of its own: each projection is copied
    straight into its interleaved rows at load time, so a slot is always in
    the kernel layout and a refit of one projection overwrites only its rows.

    The block scales cannot be written that way because the parent swizzles
    them in ``process_weights_after_loading``, and the interleave is a
    non-involutive read-modify-write like the swizzle, so it is staged per
    local slot and applied exactly once there: RLHF partial refit streams
    weights bucket by bucket and its finalize walk calls both post-load hooks.
    A slot whose two scale halves both arrive (always the case for
    ``FUSED_GATE_UP_PROJ``) is interleaved while still raw and then swizzled
    once. A refit of one projection's scales keeps the other half's bytes, so
    a slot already in the kernel layout is first returned to the parent's
    layout, and the interleave is reapplied to the whole slot at the next
    finalize. Finalize runs every scale pass on contiguous slot runs.
    """
    # The fused kernel gathers per-token FC1 scales in 16-byte chunks, i.e.
    # 16 UE8M0 scales covering 16 * 32 = 512 K elements per row.
    FC1_K_ALIGNMENT = 16 * MXFP8CutlassFusedMoEMethod.BLOCK_SIZE
    # Gate/up interleave granularity expected by the fused SwiGLU epilogue.
    INTERLEAVE_GROUP_SIZE = 64
    # Largest transient one finalize batch may allocate (each layout pass
    # materializes its input once); a refit runs next to a live KV cache.
    FINALIZE_BATCH_BYTES = 256 << 20

    def create_weights(self, module: torch.nn.Module) -> None:
        if module.hidden_size % self.FC1_K_ALIGNMENT != 0:
            raise ValueError(
                f"hidden_size={module.hidden_size} must be a multiple of "
                f"{self.FC1_K_ALIGNMENT} for the CuTe DSL MXFP8 fused FC12 "
                "MoE kernel (16-byte FC1 scale-factor gather).")
        if module.bias:
            raise ValueError(
                "The CuTe DSL MXFP8 fused FC12 MoE kernel has no bias input.")
        super().create_weights(module)
        if module.expand_intermediate_size_per_partition % (
                2 * self.INTERLEAVE_GROUP_SIZE) != 0:
            raise ValueError(
                "expand_intermediate_size_per_partition="
                f"{module.expand_intermediate_size_per_partition} must be a "
                f"multiple of {2 * self.INTERLEAVE_GROUP_SIZE} for the CuTe "
                "DSL MXFP8 gate/up interleave.")
        self._reset_interleave_state(module)

    @staticmethod
    def _reset_interleave_state(module: torch.nn.Module) -> None:
        # Local slots whose FC1 block scales are in the kernel layout.
        module._cute_dsl_mxfp8_w3_w1_scale_interleaved = set()

    @staticmethod
    def mark_all_slots_in_kernel_layout(module: torch.nn.Module) -> None:
        """Record every local slot's FC1 block scales as interleaved.

        For a module that has just written its full FC1 block scales in the
        kernel layout itself (gate/up interleaved, swizzled), as a finalize
        leaves them, so that a later refit of one projection's scales
        deinterleaves a slot before overwriting half of it. The FC1 weight
        needs no record: it is always in the kernel layout.
        """
        module._cute_dsl_mxfp8_w3_w1_scale_interleaved = set(
            range(module.expert_size_per_partition))

    def load_expert_w3_w1_weight(self,
                                 module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor,
                                 allow_partial_loading: bool = False) -> None:
        """Copy w3 and w1 straight into their gate/up interleaved rows.

        Seen through ``plain``, the interleaved ``[2N, K]`` slot is the
        parent's ``[w3; w1]`` layout, so each projection lands in one strided
        copy and the other projection's rows are left as they are.
        """
        device = dst_w3_w1_weight.device
        if not allow_partial_loading:
            assert w1_weight is not None and w3_weight is not None
        group = self.INTERLEAVE_GROUP_SIZE
        # [2N/(2g), 2, g, K] -> [2, N/g, g, K]: plain[0] = w3, plain[1] = w1.
        plain = dst_w3_w1_weight.unflatten(0, (-1, 2, group)).transpose(0, 1)
        for half, weight in ((1, w1_weight), (0, w3_weight)):
            if weight is None:
                continue
            shard = load_weight_shard(weight,
                                      module.tp_size,
                                      module.tp_rank,
                                      TensorParallelMode.COLUMN,
                                      device=device)
            if shard.shape[0] == 0:
                continue
            if shard.dtype != dst_w3_w1_weight.dtype:
                shard = shard.contiguous().view(dst_w3_w1_weight.dtype)
            if half == 1 and shard.shape[0] == dst_w3_w1_weight.shape[0]:
                # A w1 without a gate (Nemotron-H) fills the whole slot.
                plain.copy_(shard.unflatten(0, (2, -1, group)),
                            non_blocking=True)
            elif shard.shape[0] == plain.shape[1] * group:
                plain[half].copy_(shard.unflatten(0, (-1, group)),
                                  non_blocking=True)
            else:
                raise ValueError(
                    f"Shape mismatch between {('w3', 'w1')[half]} shard "
                    f"{tuple(shard.shape)} and the FC1 slot "
                    f"{tuple(dst_w3_w1_weight.shape)}")

    def _w3_w1_scale_halves(self, module: torch.nn.Module, weights: Dict,
                            expert_id: int) -> set[str]:
        """The FC1 projections whose block scales ``weights`` holds."""
        if module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
            if weights.get("gate_up_proj_weight_scale") is None:
                return set()
            return {"w1", "w3"}
        halves = set()
        for leaf in ("w1", "w3"):
            key = self._get_scale_key(weights, expert_id, leaf)
            if key is not None and weights[key] is not None:
                halves.add(leaf)
        return halves

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict) -> None:
        interleaved = module._cute_dsl_mxfp8_w3_w1_scale_interleaved
        if interleaved:
            scale_data = module.w3_w1_weight_scale.data
            for local_slot_id, expert_id in enumerate(
                    module.initial_local_expert_ids):
                if local_slot_id not in interleaved:
                    continue
                halves = self._w3_w1_scale_halves(module, weights, expert_id)
                if not halves:
                    continue
                # Only a one-projection write keeps the other half's bytes,
                # which must be back in the parent's layout first.
                if len(halves) == 1:
                    self._deinterleave_w3_w1_weight_scale(
                        module, scale_data[local_slot_id])
                interleaved.discard(local_slot_id)
        super().load_quant_scales(module, weights)

    @classmethod
    def _interleave_w3_w1_rows(cls,
                               x: torch.Tensor,
                               dim: int = 0) -> torch.Tensor:
        """``[w3; w1]`` rows -> ``[up 0:64, gate 64:128, ...]`` on ``dim``."""
        return interleave_linear_and_gate(x,
                                          group_size=cls.INTERLEAVE_GROUP_SIZE,
                                          dim=dim)

    @classmethod
    def _deinterleave_w3_w1_rows(cls,
                                 x: torch.Tensor,
                                 dim: int = 0) -> torch.Tensor:
        """The inverse of :meth:`_interleave_w3_w1_rows`."""
        sizes = x.size()
        group = cls.INTERLEAVE_GROUP_SIZE
        grouped = x.view(*sizes[:dim], sizes[dim] // (2 * group), 2, group,
                         *sizes[dim + 1:])
        return grouped.transpose(dim, dim + 1).contiguous().view(sizes)

    @classmethod
    def _slot_batches(cls, slots: Iterable[int],
                      slot_data: torch.Tensor) -> Iterator[Tuple[int, int]]:
        """Contiguous ``[lo, hi)`` runs of ``slots`` within the batch budget."""
        per_slot_bytes = slot_data[0].numel() * slot_data.element_size()
        max_slots = max(1, cls.FINALIZE_BATCH_BYTES // max(1, per_slot_bytes))
        run_start = prev = None
        for slot in sorted(slots):
            if run_start is not None and (slot != prev + 1
                                          or slot - run_start >= max_slots):
                yield run_start, prev + 1
                run_start = None
            if run_start is None:
                run_start = slot
            prev = slot
        if run_start is not None:
            yield run_start, prev + 1

    def _permute_w3_w1_weight_scale_rows(
            self, module: torch.nn.Module, block: torch.Tensor,
            permute: Callable[..., torch.Tensor]) -> None:
        """Reorder the rows of a slot run's swizzled [2N, K/32] UE8M0 scales.

        ``block`` is ``[slots, 2N, K/128]`` int32-packed and swizzled, so
        unswizzle -> permute rows -> swizzle, then write the same bytes back
        through the int32 view.
        """
        rows = module.expand_intermediate_size_per_partition
        k = module.hidden_size
        unswizzled = unswizzle_sf(block.view(torch.uint8), rows, k,
                                  self.BLOCK_SIZE).view(block.shape[0], rows,
                                                        k // self.BLOCK_SIZE)
        swizzled = swizzle_sf(permute(unswizzled, dim=1), rows, k,
                              self.BLOCK_SIZE)
        block.copy_(swizzled.view(self.BLOCK_SCALES_DTYPE).reshape(block.shape))

    def _swizzle_raw_w3_w1_weight_scale(self, module: torch.nn.Module,
                                        block: torch.Tensor) -> None:
        """Bring a slot run's raw plain-layout FC1 scales to the kernel layout.

        Interleaving the raw rows and then swizzling once replaces the
        parent's swizzle followed by unswizzle -> interleave -> swizzle.
        """
        rows = module.expand_intermediate_size_per_partition
        k = module.hidden_size
        interleaved = self._interleave_w3_w1_rows(block.view(torch.uint8),
                                                  dim=1)
        swizzled = swizzle_sf(interleaved, rows, k, self.BLOCK_SIZE)
        block.copy_(swizzled.view(self.BLOCK_SCALES_DTYPE).reshape(block.shape))

    def _interleave_w3_w1_weight_scale(
            self, module: torch.nn.Module,
            dst_w3_w1_weight_scale: torch.Tensor) -> None:
        self._permute_w3_w1_weight_scale_rows(
            module, dst_w3_w1_weight_scale.unsqueeze(0),
            self._interleave_w3_w1_rows)

    def _deinterleave_w3_w1_weight_scale(
            self, module: torch.nn.Module,
            dst_w3_w1_weight_scale: torch.Tensor) -> None:
        self._permute_w3_w1_weight_scale_rows(
            module, dst_w3_w1_weight_scale.unsqueeze(0),
            self._deinterleave_w3_w1_rows)

    def process_weights_after_loading(self, module: torch.nn.Module) -> None:
        # The slots whose FC1 scales were (re)staged owe the interleave. Every
        # pass below runs on contiguous slot runs, not one slot per launch.
        pending = getattr(module, "_mxfp8_w3_w1_sf_pending_slots", None)
        halves_by_slot: Dict[int, set[str]] = {}
        for local_slot_id, half in pending or ():
            halves_by_slot.setdefault(local_slot_id, set()).add(half)
        # A slot with both halves restaged holds raw bytes in the plain layout
        # throughout: its rows are interleaved before a single swizzle, done
        # here, and the parent swizzles the rest. A slot with one half
        # restaged mixes raw and swizzled bytes; the parent swizzles its new
        # half and the interleave follows.
        whole_slots = {s for s, h in halves_by_slot.items() if len(h) == 2}
        partial_slots = set(halves_by_slot) - whole_slots
        scale_data = module.w3_w1_weight_scale.data
        if whole_slots:
            pending.difference_update(
                (s, half) for s in whole_slots for half in ("w1", "w3"))
            for lo, hi in self._slot_batches(whole_slots, scale_data):
                self._swizzle_raw_w3_w1_weight_scale(module, scale_data[lo:hi])
            module._cute_dsl_mxfp8_w3_w1_scale_interleaved.update(whole_slots)
        super().process_weights_after_loading(module)
        if partial_slots:
            for lo, hi in self._slot_batches(partial_slots, scale_data):
                self._permute_w3_w1_weight_scale_rows(
                    module, scale_data[lo:hi], self._interleave_w3_w1_rows)
            module._cute_dsl_mxfp8_w3_w1_scale_interleaved.update(partial_slots)

    def pre_reload_weights(self, module: torch.nn.Module) -> None:
        rebuilt = set(module.rebuild_tensor_metadata)
        super().pre_reload_weights(module)
        # A recreated scale parameter holds no slot in either layout; one left
        # in place keeps its slots' layout for a partial refit to build on.
        if "w3_w1_weight_scale" in rebuilt:
            module._cute_dsl_mxfp8_w3_w1_scale_interleaved.clear()


# Serializes the duplicate-check + slot-claim step of
# ``load_packed_mxfp4_expert`` across the loader thread pool.
_PACKED_MXFP4_SLOT_CLAIM_LOCK = threading.Lock()


class MXFP4WeightTRTLLMGenFusedMoEMethod(MXFP4WeightFusedMoEMethod):
    weight_dtype = torch.uint8
    block_scales_dtype = torch.uint8
    scaling_vector_size = 32
    # TRTLLM-Gen backend requires weight elements to be 128 aligned in intermediate dimension
    weight_alignment = 128
    # Due to kernel implementation, we enforce the input hidden dimension to be multiple of 512,
    # to allow as many kernel candidates as possible. We will relax alignment constraints in the future,
    # but should be no less than 128-aligned as TMA hardware requires.
    input_hidden_alignment = 512
    intermediate_size_per_partition_lean: int = None

    # Cache the permute indices during weight loading to avoid recompute
    # This assumes the same input shape always results in the same permute indices
    _cache_permute_indices: Dict[torch.Size, torch.Tensor] = {}

    def create_weights(self, module: torch.nn.Module):
        weight_vec_size = torch.iinfo(self.weight_dtype).bits // 4
        block_scales_vec_size = torch.iinfo(self.block_scales_dtype).bits // 8

        super().create_weights(module,
                               self.weight_dtype,
                               weight_vec_size,
                               self.block_scales_dtype,
                               block_scales_vec_size,
                               self.weight_alignment,
                               self.input_hidden_alignment,
                               bias_dtype=torch.float32)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = tuple()

    def _uses_logical_tp_sharding(self, module: torch.nn.Module) -> bool:
        """Whether this TP shape must be sliced before kernel padding.

        The checkpoint's MXFP4 scale groups contain 32 logical values.  When
        a per-rank shard contains whole groups but is not 128-aligned, padding
        the full tensor before TP slicing changes rank ownership.  Slice the
        original logical range first and pad that local range instead.
        """
        return _requires_rank_local_tp_padding(module, self.scaling_vector_size,
                                               self.weight_alignment)

    def _load_logical_tp_shard(self, module: torch.nn.Module,
                               tensor: torch.Tensor, dst_shape: torch.Size,
                               shard_dim: int, values_per_storage_element: int,
                               device: torch.device) -> torch.Tensor:
        """Slice one rank's logical range, then zero-pad to ``dst_shape``.

        ``values_per_storage_element`` accounts for packed MXFP4 weights (two
        values per uint8) and group-32 scales (32 values per uint8).
        """
        return _slice_logical_tp_shard(module, tensor, dst_shape, shard_dim,
                                       values_per_storage_element, device)

    def cache_derived_state(self, module: torch.nn.Module) -> None:
        super().cache_derived_state(module)
        if self._uses_logical_tp_sharding(module):
            # The physical buffer is padded to weight_alignment, but only the
            # original logical values belong to this rank.
            self.intermediate_size_per_partition_lean = (
                module.intermediate_size_per_partition)
            return

        # Create a proxy weight of unpadded size; dtype does not matter
        w1_weight = torch.empty([module.intermediate_size, module.hidden_size])
        # Calculate alignment
        alignment = _get_weight_alignment(self.weight_alignment,
                                          module.scaling_vector_size,
                                          module.tp_size, w1_weight.shape[0])
        # Pad the proxy weight
        w1_weight = maybe_pad_for_mxfp4(w1_weight, self.input_hidden_alignment,
                                        alignment)
        # Get the slice range of each tp rank
        _, w1_weight_shard_slice = load_weight_shard(w1_weight,
                                                     module.tp_size,
                                                     module.tp_rank,
                                                     TensorParallelMode.COLUMN,
                                                     return_slice_indices=True)

        def slice_stop(slice: slice) -> int:
            return slice.stop

        def slice_start(slice: slice) -> int:
            return slice.start or 0

        # Keep the unpadded shape of each shard to be leveraged by kernels to avoid BW waste
        shard_slice_indices = list(
            zip(
                w1_weight_shard_slice,
                [module.intermediate_size, module.hidden_size],
            ))
        # Clamp the unpadded shape after shard
        w1_weight_shard_shape_lean = [
            min(dim_bound, slice_stop(dim)) - slice_start(dim)
            for dim, dim_bound, in shard_slice_indices
        ]
        self.intermediate_size_per_partition_lean = w1_weight_shard_shape_lean[
            0]

    def load_expert_w3_w1_weight(self, module: torch.nn.Module,
                                 w1_weight: torch.Tensor,
                                 w3_weight: torch.Tensor,
                                 dst_w3_w1_weight: torch.Tensor):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        non_blocking = dst_w3_w1_weight.device.type == "cuda"

        dst_w3_weight, dst_w1_weight = dst_w3_w1_weight.chunk(2, dim=0)
        if self._uses_logical_tp_sharding(module):
            w1_weight_shard = self._load_logical_tp_shard(
                module, w1_weight, dst_w1_weight.shape, 0, 1, device)
            w3_weight_shard = self._load_logical_tp_shard(
                module, w3_weight, dst_w3_weight.shape, 0, 1, device)
            if len(w1_weight.shape) == 1:
                w1_weight_shard = w1_weight_shard.float()
                w3_weight_shard = w3_weight_shard.float()
            else:
                assert len(w1_weight.shape) == 2
                assert w1_weight.dtype == torch.uint8
                assert w3_weight.dtype == torch.uint8
        else:
            # We pad before the sharding. This is done to avoid fractional scaling factors
            # per shard.
            #
            # E.g. if we pad after the sharding, with intermediate_size = 2880,
            # tp_size = 4, scaling_vector_size = 32, each shard gets 720 elements and
            # 22.5 scaling factors. After padding, each shard gets 768 in
            # intermediate_size, and 24 in scaling factors's intermediate_size.
            # The 2nd rank will start loading the 23rd scaling factor,
            # while it should've loaded 22nd for the first 16 elements only.
            # We pad the weights before the sharding to avoid this issue.
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              w1_weight.shape[0])
            if len(w1_weight.shape) == 2:
                # Pad weights
                # We already satisfy alignment factor of 2 for we pack two MXFP4 into Uint8.
                assert w1_weight.dtype == torch.uint8
                w1_weight = maybe_pad_for_mxfp4(
                    w1_weight, self.input_hidden_alignment // 2, alignment)
                assert w3_weight.dtype == torch.uint8
                w3_weight = maybe_pad_for_mxfp4(
                    w3_weight, self.input_hidden_alignment // 2, alignment)
            else:
                # Pad bias, TRTLLM backend expects float32 bias.
                assert len(w1_weight.shape) == 1
                assert len(w3_weight.shape) == 1
                w1_weight = maybe_pad_for_mxfp4(w1_weight, alignment).float()
                w3_weight = maybe_pad_for_mxfp4(w3_weight, alignment).float()

            w1_weight_shard = load_weight_shard(w1_weight,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.COLUMN,
                                                device=device)
            w3_weight_shard = load_weight_shard(w3_weight,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.COLUMN,
                                                device=device)
        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        # Keep weights in device buffer
        dst_w3_weight.copy_(w3_weight_shard.view(dst_w3_weight.dtype))
        dst_w1_weight.copy_(w1_weight_shard.view(dst_w1_weight.dtype))

        # Get permute indices
        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight, self._cache_permute_indices, epilogue_tile_m)

        # Shuffle the weight according to permute indices
        processed_w31_weight_shard = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight, permute_indices.to(dst_w3_w1_weight.device))

        # Copy the result into device buffer
        dst_w3_w1_weight.copy_(processed_w31_weight_shard.view(
            dst_w3_w1_weight.dtype),
                               non_blocking=non_blocking)

    def load_expert_w2_weight(self, module: torch.nn.Module,
                              w2_weight: torch.Tensor,
                              dst_w2_weight: torch.Tensor):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        non_blocking = dst_w2_weight.device.type == "cuda"

        shard_w2_weight_dim = 2 * w2_weight.shape[1] if len(
            w2_weight.shape) == 2 else w2_weight.shape[0]
        if (len(w2_weight.shape) == 2
                and self._uses_logical_tp_sharding(module)):
            assert w2_weight.dtype == torch.uint8
            w2_weight_shard = self._load_logical_tp_shard(
                module, w2_weight, dst_w2_weight.shape, 1, 2, device)
        else:
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              shard_w2_weight_dim)
            if len(w2_weight.shape) == 2:
                assert w2_weight.dtype == torch.uint8
                w2_weight = maybe_pad_for_mxfp4(w2_weight, alignment // 2,
                                                self.weight_alignment)
            else:
                # Pad bias, TRTLLM backend expects float32 bias.
                # Divide bias by tp_size as we shard along the hidden dimension.
                # The bias is applied at each TP rank before the final accumulation.
                assert len(w2_weight.shape) == 1
                w2_weight = maybe_pad_for_mxfp4(
                    w2_weight, self.weight_alignment).float() / module.tp_size

            w2_weight_shard = load_weight_shard(w2_weight,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.ROW,
                                                device=device)

        # FIXME: this depends on the kernel internals
        epilogue_tile_m = 128

        # Keep weights in device buffer
        dst_w2_weight.copy_(w2_weight_shard.view(dst_w2_weight.dtype),
                            non_blocking=non_blocking)
        # Get permuted indices
        permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
            dst_w2_weight, self._cache_permute_indices, epilogue_tile_m)

        # Shuffle the weight according to permute indices
        processed_w2_weight = torch.ops.trtllm.shuffle_matrix(
            dst_w2_weight, permute_indices.to(dst_w2_weight.device))

        # Copy the result into device buffer
        dst_w2_weight.copy_(processed_w2_weight.view(dst_w2_weight.dtype),
                            non_blocking=non_blocking)

    def load_expert_w3_w1_weight_scale_mxfp4(
            self, module: torch.nn.Module, w1_weight_scale: torch.Tensor,
            w3_weight_scale: torch.Tensor,
            dst_w3_w1_weight_scale: torch.Tensor):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        dst_on_gpu = dst_w3_w1_weight_scale.device.type == "cuda"
        dst_w3_w1_weight_scale_gpu = dst_w3_w1_weight_scale if dst_on_gpu else dst_w3_w1_weight_scale.cuda(
        )

        # Keep weights in device buffer
        dst_w3_weight_scale, dst_w1_weight_scale = dst_w3_w1_weight_scale_gpu.chunk(
            2, dim=0)
        if self._uses_logical_tp_sharding(module):
            w1_weight_scale = self._load_logical_tp_shard(
                module, w1_weight_scale, dst_w1_weight_scale.shape, 0, 1,
                device)
            w3_weight_scale = self._load_logical_tp_shard(
                module, w3_weight_scale, dst_w3_weight_scale.shape, 0, 1,
                device)
        else:
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              w3_weight_scale.shape[0])

            w1_weight_scale = maybe_pad_for_mxfp4(
                w1_weight_scale,
                self.input_hidden_alignment // module.scaling_vector_size,
                alignment)
            w3_weight_scale = maybe_pad_for_mxfp4(
                w3_weight_scale,
                self.input_hidden_alignment // module.scaling_vector_size,
                alignment)

            w1_weight_scale = load_weight_shard(w1_weight_scale,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.COLUMN,
                                                device=device)
            w3_weight_scale = load_weight_shard(w3_weight_scale,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.COLUMN,
                                                device=device)

        dst_w3_weight_scale.copy_(
            w3_weight_scale.view(dst_w3_weight_scale.dtype))
        dst_w1_weight_scale.copy_(
            w1_weight_scale.view(dst_w1_weight_scale.dtype))

        orig_shape = dst_w3_w1_weight_scale_gpu.shape

        # trtllm-gen specific block scales preprocessing logics
        epilogue_tile_m = 128  # FIXME

        # Get permute indices
        permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=32)

        # Shuffle the weight according to permute indices
        w3_w1_weight_scale = torch.ops.trtllm.shuffle_matrix(
            dst_w3_w1_weight_scale_gpu.view(float4_sf_dtype), permute_indices)

        # Assert should only be removed during debugging
        assert w3_w1_weight_scale.is_cuda, "w3_w1_weight_scale.is_cuda should be true or suffer from slow speed"
        # Interleave the weight.
        processed_w3_w1_weight_scale = torch.ops.trtllm.block_scale_interleave(
            w3_w1_weight_scale.view(float4_sf_dtype).reshape(orig_shape))
        # Copy the result into device buffer
        dst_w3_w1_weight_scale_gpu.copy_(
            processed_w3_w1_weight_scale.view(
                self.block_scales_dtype).reshape(orig_shape))

        if not dst_on_gpu:
            dst_w3_w1_weight_scale.copy_(dst_w3_w1_weight_scale_gpu)

    def load_expert_w2_weight_scale_mxfp4(self, module: torch.nn.Module,
                                          w2_weight_scale: torch.Tensor,
                                          dst_w2_weight_scale: torch.Tensor):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        dst_on_gpu = dst_w2_weight_scale.device.type == "cuda"
        dst_w2_weight_scale_gpu = dst_w2_weight_scale if dst_on_gpu else dst_w2_weight_scale.cuda(
        )

        if self._uses_logical_tp_sharding(module):
            w2_weight_scale = self._load_logical_tp_shard(
                module, w2_weight_scale, dst_w2_weight_scale_gpu.shape, 1,
                self.scaling_vector_size, device)
        else:
            alignment = _get_weight_alignment(self.weight_alignment,
                                              module.scaling_vector_size,
                                              module.tp_size,
                                              w2_weight_scale.shape[-1])

            w2_weight_scale = maybe_pad_for_mxfp4(
                w2_weight_scale, alignment // module.scaling_vector_size,
                self.weight_alignment)

            w2_weight_scale = load_weight_shard(w2_weight_scale,
                                                module.tp_size,
                                                module.tp_rank,
                                                TensorParallelMode.ROW,
                                                device=device)

        # Keep weights in device buffer
        dst_w2_weight_scale_gpu.copy_(
            w2_weight_scale.view(dst_w2_weight_scale.dtype))

        orig_shape = dst_w2_weight_scale_gpu.shape

        # trtllm-gen specific block scales preprocessing logics
        epilogue_tile_m = 128  # FIXME: read from kernel

        # Assert should only be removed during debugging
        assert dst_w2_weight_scale_gpu.is_cuda, "dst_w2_weight_scale.is_cuda should be true or suffer from slow speed"

        # Get permute indices
        permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
            dst_w2_weight_scale_gpu.view(float4_sf_dtype),
            self._cache_permute_indices,
            epilogue_tile_m,
            num_elts_per_sf=32)

        # Shuffle the weight according to permute indices
        w_shuffled = torch.ops.trtllm.shuffle_matrix(
            dst_w2_weight_scale_gpu.view(dtype=float4_sf_dtype),
            permute_indices)
        # Interleave the weight.
        processed_w2_weight_scale = torch.ops.trtllm.block_scale_interleave(
            w_shuffled)
        # Copy the result into device buffer
        dst_w2_weight_scale_gpu.copy_(
            processed_w2_weight_scale.view(
                self.block_scales_dtype).reshape(orig_shape))

        if not dst_on_gpu:
            dst_w2_weight_scale.copy_(dst_w2_weight_scale_gpu)

    def load_packed_mxfp4_expert(
        self,
        module: torch.nn.Module,
        *,
        global_expert_id: int,
        local_slot_id: int,
        w1_weight: torch.Tensor,
        w1_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w3_weight: torch.Tensor,
        w3_weight_scale: torch.Tensor,
    ) -> None:
        """Load one group-32 packed MXFP4 checkpoint expert into a local slot.

        This adapter is intentionally per-expert so model-specific streaming
        loaders can keep safetensors mappings short-lived while reusing the
        TRTLLM-Gen padding, sharding, shuffle, and scale-interleave lifecycle.
        """
        if not 0 <= local_slot_id < module.expert_size_per_partition:
            raise IndexError(f"local_slot_id={local_slot_id} is outside "
                             f"[0, {module.expert_size_per_partition}).")
        expected_expert_id = module.initial_local_expert_ids[local_slot_id]
        if global_expert_id != expected_expert_id:
            raise ValueError(
                f"local slot {local_slot_id} expects global expert "
                f"{expected_expert_id}, got {global_expert_id}.")

        tensors = {
            "w1_weight": w1_weight,
            "w1_weight_scale": w1_weight_scale,
            "w2_weight": w2_weight,
            "w2_weight_scale": w2_weight_scale,
            "w3_weight": w3_weight,
            "w3_weight_scale": w3_weight_scale,
        }
        for name, value in tensors.items():
            if value.dtype != torch.uint8:
                raise TypeError(
                    f"{name} must contain packed MXFP4 uint8 data, got "
                    f"{value.dtype}.")

        # Callers stream experts from a thread pool, so the duplicate check
        # and slot claim must be one atomic step. The slot is claimed BEFORE
        # the loaders run: a failed load leaves the destination buffer
        # partially transformed, and a retry must not transform it again.
        with _PACKED_MXFP4_SLOT_CLAIM_LOCK:
            loaded_slots = getattr(module, "_packed_mxfp4_loaded_slots", None)
            if loaded_slots is None:
                loaded_slots = set()
                module._packed_mxfp4_loaded_slots = loaded_slots
            if local_slot_id in loaded_slots:
                raise ValueError(
                    f"Packed MXFP4 local slot {local_slot_id} was loaded twice."
                )
            loaded_slots.add(local_slot_id)

        self.load_expert_w3_w1_weight(module, w1_weight, w3_weight,
                                      module.w3_w1_weight.data[local_slot_id])
        self.load_expert_w2_weight(module, w2_weight,
                                   module.w2_weight.data[local_slot_id])
        self.load_expert_w3_w1_weight_scale_mxfp4(
            module, w1_weight_scale, w3_weight_scale,
            module.w3_w1_weight_scale.data[local_slot_id])
        self.load_expert_w2_weight_scale_mxfp4(
            module, w2_weight_scale, module.w2_weight_scale.data[local_slot_id])


class W4A16MXFP4TRTLLMGenFusedMoEMethod(MXFP4WeightTRTLLMGenFusedMoEMethod):
    pass


class W4A8MXFP4FP8TRTLLMGenFusedMoEMethod(MXFP4WeightTRTLLMGenFusedMoEMethod):
    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED

    def create_weights(self, module: torch.nn.Module) -> None:
        # GEMM1 ScaleC stores FC1 input scale / FC2 input scale; ScaleGate
        # stores the raw FC1 dequant scale, also used to quantize the input.
        fc31_input_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                          requires_grad=False)
        module.register_parameter("fc31_input_dequant", fc31_input_dequant)
        fc31_input_gate_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                               requires_grad=False)
        module.register_parameter("fc31_input_gate_dequant",
                                  fc31_input_gate_dequant)

        fc2_input_dequant = nn.Parameter(torch.empty(
            module.expert_size_per_partition, dtype=torch.float32),
                                         requires_grad=False)
        module.register_parameter("fc2_input_dequant", fc2_input_dequant)

        super().create_weights(module)

        self._online_eplb_not_supported(module)

    def load_expert_fc31_input_scale_w4a8_mxfp4_fp8(
            self, w1_input_scale, w3_input_scale, w2_input_scale,
            dst_fc31_input_scale: torch.Tensor,
            dst_fc2_input_scale: torch.Tensor):
        w1_input_scale = w1_input_scale[...].reshape([])
        w2_input_scale = w2_input_scale[...].reshape([])
        assert torch.allclose(
            w1_input_scale, w3_input_scale), "w1_input_scale != w3_input_scale"
        dst_fc31_input_scale.copy_(w1_input_scale)
        dst_fc2_input_scale.copy_(w2_input_scale)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict) -> None:
        # Step1: Load input scales.
        tmp_fc31_input_scale = torch.empty(module.num_experts,
                                           dtype=torch.float32)

        tmp_fc2_input_scale = torch.empty(module.num_experts,
                                          dtype=torch.float32)

        for expert_id in range(module.num_experts):
            if module.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                w1_input_scale = weights[f"{expert_id}.w1.input_scale"]
                w3_input_scale = weights[f"{expert_id}.w3.input_scale"]
                w2_input_scale = weights[f"{expert_id}.w2.input_scale"]
            elif module.weight_loading_mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
                w1_input_scale = weights["gate_up_proj_input_scale"]
                w3_input_scale = weights["gate_up_proj_input_scale"]
                w2_input_scale = weights["down_proj_input_scale"]
            else:
                raise NotImplementedError(
                    f"Unknown weight loading mode in MoE: {module.weight_loading_mode}"
                )

            self.load_expert_fc31_input_scale_w4a8_mxfp4_fp8(
                w1_input_scale, w3_input_scale, w2_input_scale,
                tmp_fc31_input_scale[expert_id], tmp_fc2_input_scale[expert_id])

        # Keep GEMM1's output-scale ratio separate from the raw input scale.
        module.fc31_input_dequant.data.copy_(tmp_fc31_input_scale.max() /
                                             tmp_fc2_input_scale.max())
        module.fc31_input_gate_dequant.data.copy_(tmp_fc31_input_scale.max())
        module.fc2_input_dequant.data.copy_(tmp_fc2_input_scale.max())

        # Step2: Load weight block scales.
        super().load_quant_scales(module, weights)

        # Bias is consumed before the GEMM dequant scale.
        # FC1's output scale includes FC2 quantization, so use its gate scale
        # (the FC1 dequant scale alone) for the accumulator-unit conversion.
        if module.bias:
            module.w3_w1_bias.data.div_(
                module.fc31_input_gate_dequant.view(-1, 1))
            module.w2_bias.data.div_(module.fc2_input_dequant.view(-1, 1))

    def cache_derived_state(self, module: torch.nn.Module) -> None:
        """Restore activation registers after materialization or weight transfer.

        Args:
            module: Weight owner holding the semantic activation configuration
                and the loaded FC1 gate dequantization scales.
        """
        super().cache_derived_state(module)
        params = materialize_activation_params(
            module.activation,
            resolve_activation_support(module),
            num_local_experts=module.expert_size_per_partition,
            device=module.fc31_input_gate_dequant.device,
            owner=type(module).__name__,
        )
        if params.alpha is not None:
            module.act_alpha.data.copy_(params.alpha)
        for target, value in ((module.act_beta, params.beta), (module.act_clamp,
                                                               params.clamp)):
            if value is not None:
                target.data.copy_(value / module.fc31_input_gate_dequant)


class W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod(MXFP4WeightTRTLLMGenFusedMoEMethod):

    def create_weights(self, module: torch.nn.Module):
        super().create_weights(module)

    def load_quant_scales(self, module: torch.nn.Module, weights: Dict):
        # Load weight block scales.
        super().load_quant_scales(module, weights)


class _MegaMoEUnavailable(RuntimeError):
    """Bundled DeepGEMM does not expose the full MegaMoE API."""


def _import_deep_gemm():
    """Return the bundled ``tensorrt_llm.deep_gemm`` module."""
    try:
        from tensorrt_llm import deep_gemm as _dg
    except ImportError as e:
        # An ImportError chained to an AttributeError (from
        # tensorrt_llm.__getattr__) means deep_gemm raised while importing;
        # surface it instead of turning it into _MegaMoEUnavailable.
        if isinstance(e.__cause__, AttributeError):
            raise
        raise _MegaMoEUnavailable(
            f"tensorrt_llm.deep_gemm not importable: {e}") from e

    missing = [
        name for name in (
            "fp8_fp4_mega_moe",
            "get_block_m_for_mega_moe",
            "get_symm_buffer_for_mega_moe",
            "transform_sf_into_required_layout",
            "transform_weights_for_mega_moe",
        ) if not hasattr(_dg, name)
    ]
    if missing:
        raise _MegaMoEUnavailable(
            f"tensorrt_llm.deep_gemm missing mega_moe symbols {missing}; "
            f"upgrade the TRT-LLM bundled DeepGEMM to a release that "
            f"includes fp8_fp4_mega_moe.")
    if not hasattr(_dg, "set_barrier_timeout_seconds"):
        raise _MegaMoEUnavailable(
            "tensorrt_llm.deep_gemm lacks set_barrier_timeout_seconds; rebuild "
            "so the bundled DeepGEMM carries "
            "3rdparty/patches/deepgemm_configurable_barrier_timeout.patch.")

    mega_moe_params = inspect.signature(_dg.fp8_fp4_mega_moe).parameters
    missing_situ_params = [
        name for name in ("situ_beta", "situ_linear_beta")
        if name not in mega_moe_params
    ]
    if missing_situ_params:
        raise _MegaMoEUnavailable(
            "tensorrt_llm.deep_gemm.fp8_fp4_mega_moe does not accept "
            f"{missing_situ_params}; upgrade the bundled DeepGEMM.")

    p_fp8 = getattr(_dg, "per_token_cast_to_fp8", None)
    if p_fp8 is None or "use_packed_ue8m0" not in inspect.signature(
            p_fp8).parameters:
        raise _MegaMoEUnavailable(
            "tensorrt_llm.deep_gemm.per_token_cast_to_fp8 does not accept "
            "use_packed_ue8m0=; upgrade the bundled DeepGEMM.")
    return _dg


def _ue8m0_uint8_to_fp32(sf_uint8: torch.Tensor) -> torch.Tensor:
    """Convert UE8M0 stored as uint8 to fp32 with matching numeric value.

    Shifting left by 23 places each uint8 scale into the IEEE-754 fp32
    exponent field; the final view reinterprets those bits as fp32.
    """
    assert sf_uint8.dtype == torch.uint8
    return (sf_uint8.to(torch.int32) << 23).contiguous().view(torch.float32)


class W4A8MXFP4MXFP8MegaMoEDeepGemmMethod(FusedMoEMethodBase):
    """Weight lifecycle for DeepGEMM MegaMoE W4A8_MXFP4_MXFP8 weights.

    The NVLink SymmBuffer (forward-time activation workspace, not
    weight storage) is owned by ``MegaMoEDeepGemm`` itself and
    allocated in its ``__init__`` because the allocation is a build-time
    EP collective; this class only handles weight tensors and DG
    weight transforms.
    """

    eplb_support_status = EplbSupportStatus.SUPPORTED
    weight_dtype = torch.uint8
    block_scales_dtype = torch.uint8
    weight_alignment = 128
    input_hidden_alignment = 128

    def create_weights(self, module: torch.nn.Module) -> None:
        expert_count = module.expert_size_per_partition
        hidden_size = module.hidden_size
        intermediate_size = module.intermediate_size

        # Packed UE8M0 SF reinterprets H / 32 bytes as H / 128 int32 values,
        # so H / 32 must be divisible by 4.
        assert hidden_size % self.input_hidden_alignment == 0, (
            f"hidden {hidden_size} must be divisible by "
            f"{self.input_hidden_alignment}")
        assert intermediate_size % self.weight_alignment == 0, (
            f"intermediate {intermediate_size} must be divisible by "
            f"{self.weight_alignment}")

        module.register_parameter(
            "w3_w1_weight",
            nn.Parameter(torch.empty(expert_count,
                                     intermediate_size * 2,
                                     hidden_size // 2,
                                     dtype=self.weight_dtype),
                         requires_grad=False),
        )
        module.register_parameter(
            "w3_w1_weight_scale",
            nn.Parameter(torch.empty(expert_count,
                                     intermediate_size * 2,
                                     hidden_size // 32,
                                     dtype=self.block_scales_dtype),
                         requires_grad=False),
        )
        module.register_parameter(
            "w2_weight",
            nn.Parameter(torch.empty(expert_count,
                                     hidden_size,
                                     intermediate_size // 2,
                                     dtype=self.weight_dtype),
                         requires_grad=False),
        )
        module.register_parameter(
            "w2_weight_scale",
            nn.Parameter(torch.empty(expert_count,
                                     hidden_size,
                                     intermediate_size // 32,
                                     dtype=self.block_scales_dtype),
                         requires_grad=False),
        )
        # Downstream reload/EPLB metadata path; populated lazily when parameter
        # replacement records tensors that need rebuilding before reload.
        module.rebuild_tensor_metadata = {}
        module._packed_mxfp4_loaded_slots = set()
        self.setup_quant_scales(module)

    def setup_quant_scales(self, module: torch.nn.Module):
        module.quant_scales = tuple()

    def pre_reload_weights(self, module: torch.nn.Module):
        super().pre_reload_weights(module)
        with _PACKED_MXFP4_SLOT_CLAIM_LOCK:
            module._packed_mxfp4_loaded_slots.clear()

    def _iter_vanilla_expert_weights(self, weights: Dict, expert_id: int):
        return (
            weights[f"{expert_id}.w1.weight"],
            weights[f"{expert_id}.w3.weight"],
            weights[f"{expert_id}.w2.weight"],
            weights[f"{expert_id}.w1.weight_scale"],
            weights[f"{expert_id}.w3.weight_scale"],
            weights[f"{expert_id}.w2.weight_scale"],
        )

    def _iter_fused_gate_up_expert_weights(self, weights: Dict, expert_id: int):
        w1_w3 = weights["gate_up_proj"][expert_id].transpose(0, 1).contiguous()
        w1_weight, w3_weight = w1_w3.chunk(2, dim=0)
        w2_weight = weights["down_proj"][expert_id].transpose(0, 1).contiguous()

        w1_w3_scale = weights["gate_up_proj_weight_scale"][expert_id].transpose(
            0, 1).contiguous()
        w1_scale, w3_scale = w1_w3_scale.chunk(2, dim=0)
        w2_scale = weights["down_proj_weight_scale"][expert_id].transpose(
            0, 1).contiguous()
        return w1_weight, w3_weight, w2_weight, w1_scale, w3_scale, w2_scale

    def _to_weight_device_uint8(self, tensor: torch.Tensor,
                                dst: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=dst.device, non_blocking=True).view(torch.uint8)

    def _load_expert_weights_to_dst(
        self,
        module: torch.nn.Module,
        weight_dict: Dict,
        load_expert_ids: List[int],
        dst_w3_w1_weight: torch.Tensor,
        dst_w3_w1_weight_scale: torch.Tensor,
        dst_w2_weight: torch.Tensor,
        dst_w2_weight_scale: torch.Tensor,
    ) -> None:
        mode = module.weight_loading_mode
        if mode in (MoEWeightLoadingMode.VANILLA,
                    MoEWeightLoadingMode.W4A8_CUSTOM):
            get_expert = self._iter_vanilla_expert_weights
        elif mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ:
            get_expert = self._iter_fused_gate_up_expert_weights
        else:
            raise NotImplementedError(
                f"MegaMoEDeepGemm load_weights unsupported "
                f"weight_loading_mode={mode}")

        for slot_id, expert_id in enumerate(load_expert_ids):
            w1, w3, w2, w1_scale, w3_scale, w2_scale = get_expert(
                weight_dict, expert_id)

            # DeepGEMM expects L1 in [gate | up] order before
            # transform_weights_for_mega_moe interleaves gate/up rows.
            # TRT-LLM checkpoints map gate_proj -> w1 and up_proj -> w3.
            dst_w3_w1_weight[slot_id].copy_(
                torch.cat([
                    self._to_weight_device_uint8(w1, dst_w3_w1_weight),
                    self._to_weight_device_uint8(w3, dst_w3_w1_weight),
                ],
                          dim=0),
                non_blocking=True,
            )
            dst_w3_w1_weight_scale[slot_id].copy_(
                torch.cat([
                    self._to_weight_device_uint8(w1_scale,
                                                 dst_w3_w1_weight_scale),
                    self._to_weight_device_uint8(w3_scale,
                                                 dst_w3_w1_weight_scale),
                ],
                          dim=0),
                non_blocking=True,
            )
            dst_w2_weight[slot_id].copy_(self._to_weight_device_uint8(
                w2, dst_w2_weight),
                                         non_blocking=True)
            dst_w2_weight_scale[slot_id].copy_(self._to_weight_device_uint8(
                w2_scale, dst_w2_weight_scale),
                                               non_blocking=True)

    def load_packed_mxfp4_expert(
        self,
        module: torch.nn.Module,
        *,
        global_expert_id: int,
        local_slot_id: int,
        w1_weight: torch.Tensor,
        w1_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w3_weight: torch.Tensor,
        w3_weight_scale: torch.Tensor,
    ) -> None:
        """Load one group-32 packed MXFP4 checkpoint expert into a local slot.

        Kimi K3 streams its packed checkpoint expert-by-expert so that each
        safetensors mapping stays short-lived, and therefore calls this adapter
        instead of ``load_weights``. The bytes written here are exactly what
        ``_load_expert_weights_to_dst`` writes; only the source differs
        (explicit tensors rather than a weight dict).

        ``transform_weights`` is not run here. The Kimi loader clears
        ``_weights_transformed`` once every slot is filled, so the DG-native
        layout is rebuilt lazily from the raw bytes staged below.
        """
        if not 0 <= local_slot_id < module.expert_size_per_partition:
            raise IndexError(f"local_slot_id={local_slot_id} is outside "
                             f"[0, {module.expert_size_per_partition}).")
        expected_expert_id = module.initial_local_expert_ids[local_slot_id]
        if global_expert_id != expected_expert_id:
            raise ValueError(
                f"local slot {local_slot_id} expects global expert "
                f"{expected_expert_id}, got {global_expert_id}.")

        for name, value in (
            ("w1_weight", w1_weight),
            ("w1_weight_scale", w1_weight_scale),
            ("w2_weight", w2_weight),
            ("w2_weight_scale", w2_weight_scale),
            ("w3_weight", w3_weight),
            ("w3_weight_scale", w3_weight_scale),
        ):
            if value.dtype != torch.uint8:
                raise TypeError(
                    f"{name} must contain packed MXFP4 uint8 data, got "
                    f"{value.dtype}.")

        loaded_slots = module._packed_mxfp4_loaded_slots
        with _PACKED_MXFP4_SLOT_CLAIM_LOCK:
            if local_slot_id in loaded_slots:
                raise ValueError(
                    f"Packed MXFP4 local slot {local_slot_id} was loaded twice."
                )
            if not loaded_slots:
                # Raw weights are about to change, so any DG-derived tensors left
                # from an earlier load must not survive into transform_weights.
                self._clear_transformed_weight_cache(module)
            loaded_slots.add(local_slot_id)

        dst_w3_w1_weight = module.w3_w1_weight.data
        dst_w3_w1_weight_scale = module.w3_w1_weight_scale.data
        dst_w2_weight = module.w2_weight.data
        dst_w2_weight_scale = module.w2_weight_scale.data

        # DeepGEMM expects L1 in [gate | up] order before
        # transform_weights_for_mega_moe interleaves gate/up rows, and TRT-LLM
        # checkpoints map gate_proj -> w1 and up_proj -> w3. So despite the
        # parameter being named w3_w1_*, the concatenation is [w1 | w3] --
        # the same order _load_expert_weights_to_dst uses. Reversing it stays
        # shape-compatible and fails silently in the numerics, not loudly.
        dst_w3_w1_weight[local_slot_id].copy_(
            torch.cat(
                [
                    self._to_weight_device_uint8(w1_weight, dst_w3_w1_weight),
                    self._to_weight_device_uint8(w3_weight, dst_w3_w1_weight),
                ],
                dim=0,
            ),
            non_blocking=True,
        )
        dst_w3_w1_weight_scale[local_slot_id].copy_(
            torch.cat(
                [
                    self._to_weight_device_uint8(w1_weight_scale,
                                                 dst_w3_w1_weight_scale),
                    self._to_weight_device_uint8(w3_weight_scale,
                                                 dst_w3_w1_weight_scale),
                ],
                dim=0,
            ),
            non_blocking=True,
        )
        dst_w2_weight[local_slot_id].copy_(
            self._to_weight_device_uint8(w2_weight, dst_w2_weight),
            non_blocking=True,
        )
        dst_w2_weight_scale[local_slot_id].copy_(
            self._to_weight_device_uint8(w2_weight_scale, dst_w2_weight_scale),
            non_blocking=True,
        )

        # transform_weights asserts this; the streaming path never reaches
        # load_weights, which is where it would otherwise be set.
        module._weights_loaded = True

    def load_weights(
        self,
        module: torch.nn.Module,
        weights: List[Dict],
        allow_partial_loading: bool = False,
    ) -> None:
        if allow_partial_loading:
            raise NotImplementedError("Partial loading is not supported for "
                                      f"{type(self).__name__}")
        assert len(weights) == 1, (
            f"MegaMoEDeepGemm expects one weight dict, got {len(weights)}")
        weight_dict = weights[0]

        self._load_expert_weights_to_dst(
            module,
            weight_dict,
            module.initial_local_expert_ids,
            module.w3_w1_weight.data,
            module.w3_w1_weight_scale.data,
            module.w2_weight.data,
            module.w2_weight_scale.data,
        )

        # ----- EPLB shared-weights migration buffers -----
        # When dynamic EPLB is on, the load balancer migrates experts across
        # ranks at runtime by pulling host-side copies into device-side slots.
        # ``layer_load_balancer.get_load_expert_ids()`` returns the EXTRA
        # experts this rank must hold a CPU copy of (beyond
        # ``initial_local_expert_ids`` which already populate the device
        # weight tensors above). We allocate matching CPU tensors with the
        # same per-expert shape/dtype as the device weights and load the
        # same MXFP4 byte layout into them. ``transform_weights`` will later
        # transform these into DG-required form and register them with the
        # host_tensor_sharer so peer ranks can read them during migration.
        # The CPU staging is required because EPLB's host_tensor_sharer
        # exchanges weights via host-pinned memory.
        if self.need_load_shared_weights(module):
            local_shared_load_expert_ids = module.layer_load_balancer.get_load_expert_ids(
            )
            module.local_shared_w3_w1_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w3_w1_weight.data.shape[1:],
                dtype=module.w3_w1_weight.data.dtype,
                device='cpu')
            module.local_shared_w3_w1_scale_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w3_w1_weight_scale.data.shape[1:],
                dtype=module.w3_w1_weight_scale.data.dtype,
                device='cpu')
            module.local_shared_w2_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w2_weight.data.shape[1:],
                dtype=module.w2_weight.data.dtype,
                device='cpu')
            module.local_shared_w2_scale_tensors = torch.empty(
                (len(local_shared_load_expert_ids), ) +
                module.w2_weight_scale.data.shape[1:],
                dtype=module.w2_weight_scale.data.dtype,
                device='cpu')
            self._load_expert_weights_to_dst(
                module,
                weight_dict,
                local_shared_load_expert_ids,
                module.local_shared_w3_w1_tensors,
                module.local_shared_w3_w1_scale_tensors,
                module.local_shared_w2_tensors,
                module.local_shared_w2_scale_tensors,
            )

        self._clear_transformed_weight_cache(module)
        module._weights_transformed = False
        module._weights_loaded = True

    @staticmethod
    def _clear_transformed_weight_cache(module: torch.nn.Module) -> None:
        """Drop DG-derived tensors so fresh raw weights rebuild the native layout."""
        for attr in (
                "_t_l1",
                "_t_l2",
                "_t_l1_weight",
                "_t_l1_scale",
                "_t_l1_scale_slot",
                "_t_l2_weight",
                "_t_l2_scale",
                "_t_l2_scale_slot",
        ):
            if hasattr(module, attr):
                setattr(module, attr, None)

    def _transform_weights_for_mega_moe(
        self,
        module: torch.nn.Module,
        w3_w1_weight: torch.Tensor,
        w3_w1_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        *,
        device: torch.device,
    ):
        # ``module._dg`` is the DeepGEMM module cached by ``MegaMoEDeepGemm.__init__``.
        # Calling ``_import_deep_gemm()`` here would re-run the ``hasattr`` /
        # ``inspect.signature`` API checks for every layer.
        dg = module._dg
        expert_count = w3_w1_weight.shape[0]
        hidden_size = module.hidden_size
        intermediate_size = module.intermediate_size

        w3_w1_weight = w3_w1_weight.to(device=device,
                                       non_blocking=True).contiguous()
        w3_w1_weight_scale = w3_w1_weight_scale.to(
            device=device, non_blocking=True).contiguous()
        w2_weight = w2_weight.to(device=device, non_blocking=True).contiguous()
        w2_weight_scale = w2_weight_scale.to(device=device,
                                             non_blocking=True).contiguous()

        l1_sf_fp32 = _ue8m0_uint8_to_fp32(w3_w1_weight_scale)
        l1_sf = dg.transform_sf_into_required_layout(
            l1_sf_fp32,
            mn=intermediate_size * 2,
            k=hidden_size,
            recipe=(1, 1, 32),
            num_groups=expert_count,
            is_sfa=False,
        )

        l2_sf_fp32 = _ue8m0_uint8_to_fp32(w2_weight_scale)
        l2_sf = dg.transform_sf_into_required_layout(
            l2_sf_fp32,
            mn=hidden_size,
            k=intermediate_size,
            recipe=(1, 1, 32),
            num_groups=expert_count,
            is_sfa=False,
        )

        l1_weight = w3_w1_weight.view(torch.int8)
        l2_weight = w2_weight.view(torch.int8)
        return dg.transform_weights_for_mega_moe((l1_weight, l1_sf),
                                                 (l2_weight, l2_sf))

    def transform_weights(self, module: torch.nn.Module) -> None:
        """Transform loaded MXFP4 weights into DG-native form.

        Pipeline (each step is independent and idempotent on its own guard):
          1. ``_transform_main_weights`` - DG-form L1/L2 + EPLB-friendly slot views
          2. ``_setup_shared_weights_for_eplb`` - host-side shared copies for dynamic EPLB

        The NVLink SymmBuffer (forward-time activation workspace, not
        weight storage) is allocated by ``MegaMoEDeepGemm.cache_derived_state``
        so the rendezvous runs after MetaInitMode and for GMS RO readers; see
        ``MegaMoEDeepGemm._alloc_symm_buffer``.
        """
        assert module._weights_loaded, "transform_weights before load_weights"
        if module.num_slots % module.ep_size != 0:
            raise ValueError(
                f"MegaMoEDeepGemm requires num_slots ({module.num_slots}) "
                f"divisible by ep_size ({module.ep_size}). Adjust the EPLB "
                f"replication factor or ep_size.")
        self._transform_main_weights(module)
        self._setup_shared_weights_for_eplb(module)

    def _transform_main_weights(self, module: torch.nn.Module) -> None:
        """Build DG-form ``_t_l1`` / ``_t_l2`` and EPLB-friendly slot views.

        Invariant: the scale tensors returned by ``_transform_weights_for_mega_moe``
        are produced by DeepGEMM's ``get_mn_major_tma_aligned_packed_ue8m0_tensor``
        helper, which allocates a non-contiguous storage with shape
        ``(num_groups, mn, packed_sf_k)`` and strides
        ``(packed_sf_k * tma_aligned_mn, 1, tma_aligned_mn)``. The MN dimension
        is the fast-changing axis (stride 1) so that DeepGEMM kernels can issue
        MN-major TMA loads on packed UE8M0 SF rows.

        ``MegaMoEDeepGemm.can_implement`` enforces ``hidden_size % 512 == 0``
        and ``intermediate_size % 512 == 0``, which guarantees ``mn``
        (= ``hidden_size`` for L2 / ``2 * intermediate_size`` for L1) is
        already aligned to the int32 TMA boundary, so ``tma_aligned_mn == mn``.
        Substituting that back, the actual storage stride is
        ``(packed_sf_k * mn, 1, mn)``.

        Swapping the last two axes via ``transpose(-2, -1)`` produces:
          shape  = (num_groups, packed_sf_k, mn)
          stride = (packed_sf_k * mn, mn, 1)
        which is exactly the row-major contiguous stride for that shape. The
        transposed view therefore satisfies ``is_contiguous() == True`` without
        any data copy, and EPLB slot registration (which requires contiguous
        storage for migration buffers) can reuse the same memory while the
        DeepGEMM-facing tuple ``module._t_l*`` keeps the original MN-major view.

        The asserts below are contract guards: if a future change relaxes the
        512-alignment constraint or alters DeepGEMM's TMA-aligned SF layout,
        ``tma_aligned_mn != mn`` will break the contiguity property and these
        asserts will fire instead of silently corrupting EPLB weight migration.
        """
        if module._t_l1 is not None:
            return
        device = module.w3_w1_weight.device
        module._t_l1, module._t_l2 = self._transform_weights_for_mega_moe(
            module,
            module.w3_w1_weight,
            module.w3_w1_weight_scale,
            module.w2_weight,
            module.w2_weight_scale,
            device=device,
        )
        module._t_l1_weight, module._t_l1_scale = module._t_l1
        module._t_l2_weight, module._t_l2_scale = module._t_l2
        module._t_l1_scale_slot = module._t_l1_scale.transpose(-2, -1)
        module._t_l2_scale_slot = module._t_l2_scale.transpose(-2, -1)
        assert module._t_l1_scale_slot.is_contiguous()
        assert module._t_l2_scale_slot.is_contiguous()
        log_fn = logger.info if module.layer_idx == 0 else logger.debug
        log_fn(f"[MegaMoE] layer={module.layer_idx} weight transform done "
               f"t_l1=(w {tuple(module._t_l1[0].shape)}/"
               f"{module._t_l1[0].dtype}, "
               f"sf {tuple(module._t_l1[1].shape)}/"
               f"{module._t_l1[1].dtype})")

        # DG's transform copies w3_w1_weight and both SF tensors into
        # fresh storage but lets w2_weight pass through as _t_l2[0], so
        # the other three Parameters are dead duplicates (~24 GiB/rank
        # on V4-Flash @ EP=4). Reseat their .data to an empty tensor to
        # release the storage while keeping the Parameter objects (and
        # therefore state_dict keys) registered. The asserts below
        # guard against a future DG version that view-passes any of
        # them — that would dangle the forward-time weight.
        assert module._t_l1[0].data_ptr() != module.w3_w1_weight.data_ptr(), (
            "MegaMoE dedup invariant broken: DG returned a view of "
            "w3_w1_weight as _t_l1[0]; releasing the raw param would "
            "dangle the forward-time L1 weight.")
        assert module._t_l1[1].data_ptr() != module.w3_w1_weight_scale.data_ptr(
        ), ("MegaMoE dedup invariant broken: _t_l1[1] aliases w3_w1_weight_scale."
            )
        assert module._t_l2[1].data_ptr() != module.w2_weight_scale.data_ptr(
        ), ("MegaMoE dedup invariant broken: _t_l2[1] aliases w2_weight_scale.")
        # Reseat the redundant raw params to empty storage to release HBM, but
        # route through replace_parameter_and_save_metadata so the original
        # full-shape meta is recorded in module.rebuild_tensor_metadata. Without
        # this, pre_reload_weights() (dynamic EPLB reload) cannot rebuild these
        # parameters to full size before load_weights() copies into them.
        for _name in ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight_scale"):
            _redundant = getattr(module, _name)
            replace_parameter_and_save_metadata(
                module, _name,
                torch.empty(0, dtype=_redundant.dtype,
                            device=_redundant.device),
                module.rebuild_tensor_metadata)

    def _setup_shared_weights_for_eplb(self, module: torch.nn.Module) -> None:
        """Transform & register host-side shared weights for dynamic EPLB.

        Background: ``load_weights`` already populated CPU staging tensors
        (``module.local_shared_w*_tensors`` and matching ``*_scale_tensors``)
        with the raw MXFP4 layout for the extra experts this rank has been
        asked to keep host copies of (see the EPLB shared-weights migration
        block in ``load_weights``). Here we DG-transform those into the same
        layout as ``_t_l1`` / ``_t_l2``, hand them to
        ``register_all_parameter_slot_and_to_fix_weight_fns`` so the load
        balancer can copy them into device slots during runtime migration,
        and register a fix-up callback that re-derives the MN-major DG views
        from the slot-major storage after each migration.

        Finally we drop the staging tensors so they don't keep CPU memory
        pinned for the rest of the run.
        """
        if not self.need_load_shared_weights(module):
            return
        device = module.w3_w1_weight.device
        shared_t_l1, shared_t_l2 = self._transform_weights_for_mega_moe(
            module,
            module.local_shared_w3_w1_tensors,
            module.local_shared_w3_w1_scale_tensors,
            module.local_shared_w2_tensors,
            module.local_shared_w2_scale_tensors,
            device=device,
        )
        module.register_all_parameter_slot_and_to_fix_weight_fns({
            '_t_l1_weight':
            shared_t_l1[0].cpu().contiguous(),
            '_t_l1_scale_slot':
            shared_t_l1[1].transpose(-2, -1).cpu().contiguous(),
            '_t_l2_weight':
            shared_t_l2[0].cpu().contiguous(),
            '_t_l2_scale_slot':
            shared_t_l2[1].transpose(-2, -1).cpu().contiguous(),
        })

        def refresh_deepgemm_scale_views():
            module._t_l1_scale = module._t_l1_scale_slot.transpose(-2, -1)
            module._t_l2_scale = module._t_l2_scale_slot.transpose(-2, -1)
            module._t_l1 = (module._t_l1_weight, module._t_l1_scale)
            module._t_l2 = (module._t_l2_weight, module._t_l2_scale)

        module.layer_load_balancer.add_to_migrate_weight_fn(
            refresh_deepgemm_scale_views, ())
        for attr in (
                'local_shared_w3_w1_tensors',
                'local_shared_w3_w1_scale_tensors',
                'local_shared_w2_tensors',
                'local_shared_w2_scale_tensors',
        ):
            delattr(module, attr)
        module.layer_load_balancer.host_tensor_sharer.finalize_layer_weights()
