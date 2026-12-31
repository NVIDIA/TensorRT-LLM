# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from typing import Dict, List, Optional

import torch
from torch.nn import functional as F

from tensorrt_llm._utils import (TensorWrapper, convert_to_torch_tensor,
                                 get_sm_version, torch_dtype_to_str)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div, pad_up
from tensorrt_llm.quantization.utils import fp4_utils

is_torch_compiling_flag = False
is_piecewise_running_flag = False


class AuxStreamType(Enum):
    Attention = auto()
    MoeShared = auto()
    MoeChunkingOverlap = auto()
    MoeBalancer = auto()
    MoeOutputMemset = auto()
    MoeFc2Alpha = auto()
    EngramPrecompute = auto()
    MlaIndexer = auto()
    MlaIndexerAux = auto()
    MlaCompressor = auto()
    MoeSharedGate = auto()
    MoeExpertPrefetch = auto()
    MhcCoefficients = auto()


aux_stream_name_list = list(AuxStreamType.__members__)


class EventType(Enum):
    Main = 0
    Attention = AuxStreamType.Attention.value
    MoeShared = AuxStreamType.MoeShared.value
    MoeChunkingOverlap = AuxStreamType.MoeChunkingOverlap.value
    MoeBalancer = AuxStreamType.MoeBalancer.value
    MoeOutputMemset = AuxStreamType.MoeOutputMemset.value
    MoeFc2Alpha = AuxStreamType.MoeFc2Alpha.value
    EngramPrecompute = AuxStreamType.EngramPrecompute.value
    MlaIndexer = AuxStreamType.MlaIndexer.value
    MlaIndexerAux = AuxStreamType.MlaIndexerAux.value
    MlaCompressor = AuxStreamType.MlaCompressor.value
    MoeSharedGate = AuxStreamType.MoeSharedGate.value
    MoeExpertPrefetch = AuxStreamType.MoeExpertPrefetch.value
    MhcCoefficients = AuxStreamType.MhcCoefficients.value


def is_gdn_replay_enabled() -> bool:
    """Return whether GDN replay is enabled (default: enabled)."""
    return os.environ.get("TRTLLM_USE_GDN_REPLAY", "1") == "1"


def is_kda_mtp_replay_enabled() -> bool:
    """Return whether KDA may verify drafts with the KDA MTP replay (default: enabled).

    ``TRTLLM_USE_KDA_MTP_REPLAY=0`` keeps the fused KDA verify.
    """
    return os.environ.get("TRTLLM_USE_KDA_MTP_REPLAY", "1") == "1"


def is_gdn_flashinfer_replay_enabled() -> bool:
    """Return whether GDN replay may use the FlashInfer ring kernel (default: disabled)."""
    return os.environ.get("TRTLLM_USE_GDN_FLASHINFER_REPLAY",
                          "0") in ("1", "force")


def is_gdn_flashinfer_replay_required() -> bool:
    """Return whether ineligible FlashInfer GDN replay must raise instead of falling back."""
    return os.environ.get("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "0") == "force"


# Engines of at most this many tokens per step and rank capture decode CUDA graphs at the highest of
# PyTorch's stream priorities; captured kernels keep it, so the model stream goes ahead of the auxiliary
# streams. Larger steps fill the GPU, and there the high priority starves the auxiliary streams.
_DECODE_STREAM_PRIORITY_MAX_TOKENS = 256


def decode_stream_priority(max_num_tokens: int) -> int:
    """The stream priority of decode CUDA graphs (and DeepSeek-V4's shared expert) for an engine of
    ``max_num_tokens`` per rank: PyTorch's highest, -3, or its default, 0."""
    return -3 if max_num_tokens <= _DECODE_STREAM_PRIORITY_MAX_TOKENS else 0


# IMPORTANT: Keep the same order of activation functions in this enum and the enum in
# cpp/tensorrt_llm/kernels/cutlass_kernels/include/common.h
class ActivationType(IntEnum):
    InvalidType = 0
    Identity = 1
    Gelu = 2
    Relu = 3
    Silu = 4
    Swiglu = 5
    Geglu = 6
    SwigluBias = 7
    Relu2 = 8
    SiTu = 9


# TRTLLM-Gen-local activation encoding, kept separate from the shared
# ActivationType above: ActivationType mirrors the CUTLASS enum in common.h,
# while ActType_TrtllmGen mirrors the independent batched-GEMM encoding below.
# SiTu is supported by both backends, but its numeric value is backend-local.
# Keep this in sync with the ActType enum in
# cpp/tensorrt_llm/kernels/trtllmGenKernels/batchedGemm/KernelRunner.h
class ActType_TrtllmGen(IntEnum):
    # act = x0 * x1 * sigmoid(x1)
    SwiGlu = 0
    # act = relu(x0) ^ 2
    Relu2 = 1
    # act = x0 * sigmoid(x0)
    Silu = 2
    # SiTu gated activation (Kimi K3), gate on x1:
    #   act = (beta * tanh(x0 / beta)) * (alpha * tanh(x1 / alpha) * sigmoid(x1))
    # alpha/beta come from the per-expert gemm1_alpha/gemm1_beta runtime buffers.
    SiTu = 3


# IMPORTANT: when adding a new activation type, please update this function.
# And make sure it aligned with cpp/tensorrt_llm/kernels/moe/cutlass/include/moe_gemm_kernels.h::isGatedActivation function.
def is_gated_activation(activation_type: ActivationType) -> bool:
    return activation_type in [
        ActivationType.Swiglu, ActivationType.SwigluBias, ActivationType.Geglu,
        ActivationType.SiTu
    ]


def set_torch_compiling(enable: bool):
    global is_torch_compiling_flag
    is_torch_compiling_flag = enable


def is_torch_compiling() -> bool:
    """Return the runtime compile-dispatch policy, not Dynamo tracing state.

    Prefill-only models scope this process-global flag to each full forward:
    eligible prefill/mixed batches use True, original eager fallbacks False.
    Other compiled models retain the engine-wide value.
    """
    global is_torch_compiling_flag
    return is_torch_compiling_flag


@contextlib.contextmanager
def torch_compiling(enable: bool):
    """Scope `is_torch_compiling()` to a region, restoring the prior value.

    The flag is a plain module global, not thread- or context-local, so it
    outlives the engine that set it. Code running a model region outside an
    engine forward must establish the value rather than inherit it.
    """
    prev_enable = is_torch_compiling()
    set_torch_compiling(enable)
    try:
        yield
    finally:
        set_torch_compiling(prev_enable)


def set_piecewise_running(enable: bool):
    global is_piecewise_running_flag
    is_piecewise_running_flag = enable


def is_piecewise_running() -> bool:
    global is_piecewise_running_flag
    return is_piecewise_running_flag


_global_attrs = threading.local()


def get_global_attrs():
    return _global_attrs


_model_extra_attrs = threading.local()


def get_model_extra_attrs():
    return getattr(_model_extra_attrs, 'attrs', None)


MOE_TRIM_GRAPH_PADDING = os.environ.get("TLLM_MOE_TRIM_GRAPH_PADDING",
                                        "1") == "1"


def get_moe_graph_padding() -> Optional[torch.Tensor]:
    """Return the live device padding mask shared by BCG MoE layers."""
    attrs = get_model_extra_attrs()
    return attrs.get("moe_graph_padding") if attrs is not None else None


def is_nvfp4_marlin_supported_sm(sm_version: int | None = None) -> bool:
    """Return True on Ada Lovelace (SM89, e.g. L40S) and Hopper (SM90-99)."""
    if sm_version is None:
        sm_version = get_sm_version()
    return 89 <= sm_version < 100


def is_nvfp4_marlin_enabled() -> bool:
    is_supported_sm = is_nvfp4_marlin_supported_sm()
    has_marlin_kernel = hasattr(torch.ops.trtllm, "marlin_nvfp4_gemm")
    attrs = get_model_extra_attrs()
    is_marlin_specified = attrs is not None and "marlin" in attrs.get(
        'nvfp4_gemm_allowed_backends', [])
    return is_supported_sm and has_marlin_kernel and is_marlin_specified


@contextlib.contextmanager
def model_extra_attrs(attrs: Dict):
    old_attrs = getattr(_model_extra_attrs, 'attrs', None)
    _model_extra_attrs.attrs = attrs
    try:
        yield
    finally:
        _model_extra_attrs.attrs = old_attrs


def with_model_extra_attrs(get_attrs):

    def decorator(func):

        def wrapper(self, *args, **kwargs):
            with model_extra_attrs(get_attrs(self)):
                return func(self, *args, **kwargs)

        return wrapper

    return decorator


def make_weak_ref(x):

    if isinstance(x, torch.Tensor):
        return convert_to_torch_tensor(
            TensorWrapper(x.data_ptr(), x.dtype, x.shape,
                          x.stride())) if x.is_cuda else x
    elif isinstance(x, tuple):
        return tuple(make_weak_ref(i) for i in x)
    elif isinstance(x, list):
        return [make_weak_ref(i) for i in x]
    elif isinstance(x, dict):
        return {make_weak_ref(k): make_weak_ref(v) for k, v in x.items()}
    elif x is None or isinstance(x, (int, float, str, bool)):
        return x
    else:
        raise TypeError(f"Invalid type {type(x)} to make weak ref")


@dataclass
class Fp4QuantizedTensor:
    fp4_tensor: torch.Tensor
    scaling_factor: torch.Tensor
    is_sf_swizzled: bool = True
    # Optional un-quantized (BF16/FP16) hidden-state view of the same logical
    # activation. When the FP4 tensor is produced by a fused
    # (add+)RMSNorm+NVFP4-quant that also returns the un-quantized
    # (post-RMSNorm) value, this carries that tensor so downstream consumers
    # needing the un-quantized form (e.g. DSv3.2's DSA indexer at
    # sparse/dsa.py:pre_indexer_proj) can use it without dequantizing FP4.
    unquantized_hidden_states: Optional[torch.Tensor] = None
    # Reciprocal activation scale (max_raw / 448.0) carried from deferred
    # dynamic NVFP4 producers for consumer GEMM alpha derivation:
    # alpha = reciprocal_scale * weight_scale_2.
    reciprocal_scale: Optional[torch.Tensor] = None
    # The same activation as fp8_quantize_1x128_packed_ue8m0(x, False) returns it, when its
    # producer wrote that too (E4M3 values, packed UE8M0 scales).
    fp8_1x128: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    @property
    def shape(self):
        return self.fp4_tensor.shape


@dataclass
class Fp8PerTokenQuantizedTensor:
    """FP8 E4M3 activation with an FP32 scale per token.

    ``unquantized_hidden_states`` optionally keeps the BF16/FP16 source for
    non-FP8 consumers of the same input.
    """
    fp8_tensor: torch.Tensor
    per_token_scale: torch.Tensor  # [num_tokens, 1], fp32
    unquantized_hidden_states: Optional[torch.Tensor] = None

    @property
    def shape(self):
        return self.fp8_tensor.shape


@dataclass
class MxFp8QuantizedTensor:
    """MXFP8 activation and its per-1x32 UE8M0 scaling factors.

    Attributes:
        fp8_tensor: Row-major E4M3 activation with shape
            ``[num_tokens, hidden_size]``.
        scaling_factor: Row-major UE8M0 scales stored as ``torch.uint8`` with
            shape ``[num_tokens, ceil(hidden_size / 32)]``. Each value scales
            one contiguous group of 32 activation elements.
        is_sf_swizzled: Whether ``scaling_factor`` uses a backend-specific
            swizzled layout. The carrier's ``split`` method requires the
            default row-major layout and only supports the token dimension.
    """

    fp8_tensor: torch.Tensor
    scaling_factor: torch.Tensor
    is_sf_swizzled: bool = False

    @property
    def shape(self) -> torch.Size:
        return self.fp8_tensor.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.fp8_tensor.dtype

    def numel(self) -> int:
        return self.fp8_tensor.numel()

    def split(
        self,
        split_size_or_sections: int | list[int],
        dim: int = 0,
    ) -> tuple["MxFp8QuantizedTensor", ...]:
        """Split activation rows and their scales along the token dimension."""
        if dim != 0:
            raise ValueError(
                "MxFp8QuantizedTensor can only be split along the token dimension"
            )
        fp8_chunks = self.fp8_tensor.split(split_size_or_sections, dim=dim)
        sf_chunks = self.scaling_factor.split(split_size_or_sections, dim=dim)
        return tuple(
            MxFp8QuantizedTensor(fp8_chunk, sf_chunk, self.is_sf_swizzled)
            for fp8_chunk, sf_chunk in zip(fp8_chunks, sf_chunks))


def compute_swizzled_sf_shape(row: int, col: int):
    padded_row = pad_up(row, 128)
    padded_col = pad_up(col, 4)
    return padded_row, padded_col


def swizzle_sf(sf: torch.Tensor,
               rows: int,
               cols: int,
               scaling_vector_size: int = 16):
    """Swizzle FP4 scaling factors using C++ torch op implementation
    Args:
        sf: [b, rows, cols_sf] or [rows, cols_sf]. The original unswizzled scaling factors.
        rows: rows of the original unquantized tensor
        cols_sf: ceil_div(cols, scaling_vector_size) where cols is the number of columns of the original unquantized tensor
        scaling_vector_size: the size of the scaling vector
    Returns:
        [b * pad_up(rows, 128) * pad_up(cols_sf, 4), ] 1D swizzled scaling factors, possibly with rows and cols padded.
    """
    sf_cols = ceil_div(cols, scaling_vector_size)
    sf = sf.view(-1, rows, sf_cols)
    return torch.ops.trtllm.block_scale_interleave(sf)


def unswizzle_sf(sf: torch.Tensor,
                 rows: int,
                 cols: int,
                 scaling_vector_size: int = 16):
    """Swizzle FP4 scaling factors using C++ torch op implementation
    Args:
        sf: The (padded and) swizzled scaling factors.
        rows: rows of the original unquantized tensor
        cols: cols of the original unquantized tensor
        scaling_vector_size: the size of the scaling vector
    Returns:
        2D unswizzled scaling factors
    """
    sf_cols = ceil_div(cols, scaling_vector_size)
    sf = sf.view(-1, rows, sf_cols)
    return torch.ops.trtllm.block_scale_interleave_reverse(sf).view(-1, sf_cols)


@torch.library.custom_op("trtllm::reswizzle_sf", mutates_args=())
def reswizzle_sf(sf: torch.Tensor,
                 rows: int,
                 cols: int,
                 scaling_vector_size: int = 16) -> torch.Tensor:
    """Reswizzle FP4 scaling factors using C++ torch op implementation.
       It unswizzles the scaling factors in each partition first, then concatenates them together, and finally swizzles them back.
    Args:
        sf: The (padded and) swizzled scaling factors.
        rows: rows of the original unquantized tensor
        cols: cols of the original unquantized tensor
        scaling_vector_size: the size of the scaling vector
    Returns:
        1D reswizzled scaling factors
    """
    sf_cols = ceil_div(cols, scaling_vector_size)
    padded_rows, padded_sf_cols = compute_swizzled_sf_shape(rows, sf_cols)
    padded_cols = padded_sf_cols * scaling_vector_size

    assert sf.numel() % (padded_rows * padded_sf_cols) == 0
    num_partitions = sf.numel() // (padded_rows * padded_sf_cols)

    sf_reshaped = sf.view(num_partitions, padded_rows, padded_sf_cols)

    # Unswizzle each partition
    sf_unswizzled = unswizzle_sf(sf_reshaped, padded_rows, padded_cols,
                                 scaling_vector_size)

    # Brings the unswizzled scaling factors in each partition together
    total_rows = num_partitions * rows
    sf_unswizzled = sf_unswizzled.view(num_partitions, padded_rows,
                                       padded_sf_cols)
    sf_concatenated = sf_unswizzled[:, :rows, :sf_cols].contiguous(
    )  # TODO: This will incur a elementwise kernel
    sf_concatenated = sf_concatenated.view(total_rows, sf_cols)

    # Finally swizzle the concatenated scaling factors
    return swizzle_sf(sf_concatenated, total_rows, cols, scaling_vector_size)


@torch.library.register_fake("trtllm::reswizzle_sf")
def _(sf, rows, cols, scaling_vector_size=16):
    sf_cols = ceil_div(cols, scaling_vector_size)
    padded_rows, padded_sf_cols = compute_swizzled_sf_shape(rows, sf_cols)
    num_partitions = sf.numel() // (padded_rows * padded_sf_cols)
    total_rows = num_partitions * rows
    sz = pad_up(total_rows, 128) * pad_up(cols, 4)
    return sf.new_empty(sz)


def next_positive_power_of_2(x: int) -> int:
    if x < 1:
        return 1

    # Following code is equivalent to 1 << (x - 1).bit_length()
    # But this impl does not contain bit_length() so can be used by torch compile.
    # It can correctly handle 64bit number which should be enough for now.
    n = x - 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


def last_positive_power_of_2(x: int) -> int:
    next = next_positive_power_of_2(x)
    if next == x:
        return next

    return next // 2


def nearest_in_buckets(x: int, buckets: List[int]) -> int:
    return min(max(next_positive_power_of_2(x), buckets[0]), buckets[-1])


def get_power_of_2_num_tokens_buckets(max_num_tokens) -> List[int]:
    max_num_tokens = next_positive_power_of_2(max_num_tokens)
    num_token_buckets = []
    m = max_num_tokens
    while m >= 1:
        num_token_buckets.append(m)
        m //= 2

    return tuple(num_token_buckets[::-1])


def get_last_power_of_2_num_tokens_buckets(max_num_tokens) -> List[int]:
    max_num_tokens = last_positive_power_of_2(max_num_tokens)
    num_token_buckets = []
    m = max_num_tokens
    while m >= 1:
        num_token_buckets.append(m)
        m //= 2
    return tuple(num_token_buckets[::-1])


def deep_gemm_gen_tuning_buckets(x: int):
    buckets = tuple(range(8, 128, 8))
    # Clamp x to be between 4096 and 8192.
    if x >= 128:
        x = min(x, 8192)
        x = max(x, 4096)
        buckets += tuple(range(128, x, 128))
    return buckets


def deep_gemm_jit_warmup_buckets(max_m: int):
    """M grid for the DeepGemm runners that exist only to drive JIT warmup.

    DeepGemm picks its tile layout from a heuristic over M and compiles one
    kernel per selected layout. A layout no bucket selects gets compiled
    mid-inference instead, inside that rank's forward, so that compile stalls
    every rank of the attention-DP group.

    Step 16 is exactly the right spacing, and it is needed over the whole
    range. In ``deepgemm/csrc/jit_kernels/heuristics/sm100.hpp`` the selection
    depends on M only through ``ceil_div(m, block_m)``, and every candidate
    ``block_m`` is a multiple of 16, so the choice is constant on each window
    ``[16j + 1, 16j + 16]``: one sample per window misses nothing, and anything
    coarser skips whole windows.

    A coarse high-M band is *not* safe -- ``compare`` tie-breaks on
    ``last_wave_util = num_blocks % num_sms``, which keeps oscillating. At
    148 SMs and ``n=128, k=512``, ``M in [2305, 2368]`` selects a layout of its
    own (``block_m=16``: one wave, best last-wave utilization) that a step-128
    grid steps over, sampling 2304 and 2432.
    """
    # A worker whose M never leaves the low band -- a disagg GEN worker runs at
    # batch x MTP tokens -- must not be pulled up to the 4096 floor. Measured
    # cost of doing so: +283 s of GEN autotune, +1096 tuning-cache entries.
    if max_m < 128:
        return tuple(range(8, 128, 8))
    max_m = max(min(max_m, 8192), 4096)
    low = range(8, 128, 8)
    dense = range(128, max_m, 16)
    return tuple(low) + tuple(dense) + (max_m, )


def fp4_scale_infer_shape(input_shapes: List[List[int]],
                          sf_vec_size: int = 16) -> int:
    """Calculate the swizzled scale size for a packed FP4 input tensor."""
    unpacked_shape = list(input_shapes[0])
    unpacked_shape[-1] *= 2
    _, scale_shape = fp4_utils.get_fp4_shape(unpacked_shape,
                                             sf_vec_size=sf_vec_size)
    return scale_shape


def mxfp8_scale_infer_shape(input_shapes: List[List[int]]) -> int:
    """Calculate the number of bytes in an R128c4 MXFP8 scale tensor."""
    input_shape = input_shapes[0]
    m = math.prod(input_shape[:-1])
    k = input_shape[-1]
    return pad_up(m, 128) * pad_up(ceil_div(k, 32), 4)


def fp4_unswizzled_scale_infer_shape(input_shapes: List[List[int]]) -> int:
    """Calculate the linear scale size for a packed FP4 input tensor."""
    unpacked_shape = list(input_shapes[0])
    unpacked_shape[-1] *= 2
    _, scale_shape = fp4_utils.get_fp4_shape(
        unpacked_shape,
        sf_vec_size=16,
        is_swizzled_layout=False,
    )
    return scale_shape


def infer_output_m_shape(input_shapes: List[List[int]]) -> int:
    """Infer the M dimension of the output tensor from the first input tensor."""
    return input_shapes[0][0]


def fp8_scale_infer_shape(input_shapes: List[List[int]]):
    """Calculate the dimensions of the fp8 scale tensor.
    """
    input_shape = input_shapes[0]
    assert len(input_shape) == 2 or len(input_shape) == 3
    has_batch = len(input_shape) == 3
    m = input_shape[-2]
    return pad_up(m, 4) if has_batch else m


_enable_piecewise_cuda_graph = True


def set_piecewise_cuda_graph_flag(enable: bool):
    global _enable_piecewise_cuda_graph
    _enable_piecewise_cuda_graph = enable


def get_piecewise_cuda_graph_flag() -> bool:
    global _enable_piecewise_cuda_graph
    return _enable_piecewise_cuda_graph


@contextlib.contextmanager
def piecewise_cuda_graph(enable: bool):
    prev_enable = get_piecewise_cuda_graph_flag()
    set_piecewise_cuda_graph_flag(enable)
    try:
        yield
    finally:
        set_piecewise_cuda_graph_flag(prev_enable)


def set_per_request_prefill_cuda_graph_flag(enable: bool):
    """Set whether the current batch can use its prefill CUDA graph backend."""
    _global_attrs.per_request_prefill_cuda_graph_flag = enable


def get_per_request_prefill_cuda_graph_flag() -> bool:
    """Return whether the current batch can use its prefill CUDA graph backend."""
    return getattr(_global_attrs, 'per_request_prefill_cuda_graph_flag', True)


def create_lm_head_tp_mapping(mapping: Mapping, token_count: int) -> Mapping:
    # We use heuristic to determine the lm_head_tp_size
    # Since token_count=256 will hit the boundary of math-bound problem
    # We use 256 // token_count to determine the lm_head_tp_size
    # For more details, refer to the blog: https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog14_Scaling_Expert_Parallelism_in_TensorRT-LLM_part3.md#mtp-lm-head-tensor-parallelism
    lm_head_tp_size_raw = 256 // token_count
    # TODO: On platforms like GB200, setting lm_head_tp_size_upper_bound to world_size could be more efficient when world_size > gpus_per_node, we need to do further investigation.
    lm_head_tp_size_upper_bound = min(mapping.world_size, mapping.gpus_per_node)
    lm_head_tp_size = int(
        os.getenv(
            'LM_HEAD_TP_SIZE',
            nearest_in_buckets(lm_head_tp_size_raw,
                               [1, lm_head_tp_size_upper_bound])))
    assert mapping.tp_size % lm_head_tp_size == 0, f"mapping.tp_size: {mapping.tp_size}, lm_head_tp_size: {lm_head_tp_size}"
    lm_head_pp_size = mapping.pp_size * mapping.tp_size // lm_head_tp_size

    return Mapping(
        world_size=lm_head_tp_size * lm_head_pp_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        tp_size=lm_head_tp_size,
        pp_size=lm_head_pp_size,
        enable_attention_dp=mapping.enable_attention_dp,
        enable_lm_head_tp_in_adp=mapping.enable_lm_head_tp_in_adp,
    )


def get_device_uuid(device_idx: int) -> str:
    """Get the UUID of a CUDA device using torch cuda api"""

    property = torch.cuda.get_device_properties(device_idx)
    uuid = str(property.uuid)
    return uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid


def maybe_compile(func=None, **compile_kwargs):
    """
    Conditionally compile a function with torch.compile.
    If is_piecewise_running() is True, the function will not be compiled to avoid host overhead in attention op.
    Args:
        func: The function to decorate (optional, for direct decoration).
        **compile_kwargs: Keyword arguments for torch.compile.
    Returns:
        The conditionally compiled function..
    """

    def decorator(f):
        compiled_func = torch.compile(f, **compile_kwargs)

        def wrapper(*args, **kwargs):
            if is_piecewise_running():
                return f(*args, **kwargs)
            return compiled_func(*args, **kwargs)

        return wrapper

    return decorator(func) if func else decorator


# This decorator selectively disables inference_mode() to avoid conflicts with torch.dynamo tracing.
def inference_mode_unless_compiling(func):

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if torch.compiler.is_compiling():
            return func(*args, **kwargs)
        with torch.inference_mode():
            return func(*args, **kwargs)

    return wrapper


def split(x: torch.Tensor,
          tp_size: int,
          idx: int,
          dim: int = 0) -> torch.Tensor:
    assert x.shape[dim] % tp_size == 0
    split_size = x.shape[dim] // tp_size
    if tp_size == 1:
        return x
    return torch.split(x, split_size, dim=dim)[idx]


@functools.lru_cache(maxsize=1)
def _fused_relu2_impl() -> (tuple[Callable[[torch.Tensor], torch.Tensor],
                                  Callable[[torch.Tensor], bool]] | None):
    """Resolve the fused relu2 kernel once, or None if it is unavailable.

    Kept lazy so importing this module does not pull in Triton, and so a build
    without a working Triton falls back instead of failing at import time.
    """
    if os.environ.get("TRTLLM_FUSED_RELU2", "1") != "1":
        return None
    try:
        from .fused_relu2_triton import fused_relu2, is_eligible
        return fused_relu2, is_eligible
    except ImportError:
        return None


def relu2(x: torch.Tensor) -> torch.Tensor:
    # Fusing the two elementwise passes halves the activation's memory traffic.
    # Bit-identical to the eager form: both round once from the same fp32
    # product -- the kernel squares in fp32 before the store, and PyTorch's
    # eager mul on half types computes in fp32 opmath before rounding.
    # Set TRTLLM_FUSED_RELU2=0 to disable.
    impl = _fused_relu2_impl()
    if impl is not None and impl[1](x):
        return impl[0](x)
    return torch.square(F.relu(x))


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def tensor_to_str(x: torch.Tensor, num_elements: int = 10) -> str:
    # Pass num_elements=-1 will print the whole tensor
    if num_elements < 0:
        num_elements = torch.numel(x)
    if x.dtype in (torch.int32, torch.int64):
        float_x = x.to(dtype=float)
    else:
        float_x = x
    return ("Tensor("
            f"shape={tuple(x.shape)}, "
            f"dtype={torch_dtype_to_str(x.dtype)}, "
            f"device={x.device}, "
            f"stats=("
            f"abs_mean={float_x.abs().mean().item():.3f}, "
            f"mean={float_x.mean().item():.3f}, "
            f"std={float_x.std().item():.3f}, "
            f"max={x.max().item():.3f}, "
            f"min={x.min().item():.3f}"
            "), "
            f"values={x.flatten()[:num_elements].tolist()}"
            ")")


@maybe_compile
def maybe_compiled_copy_(dst, src):
    dst.copy_(src)


@maybe_compile
def maybe_compiled_cat(tensors, dim):
    return torch.cat(tensors, dim)


def replace_parameter_and_save_metadata(
        module: torch.nn.Module, param_name: str,
        new_param: torch.nn.Parameter | torch.Tensor, metadata_dict: Dict):
    """
    Replace a parameter in a module and save the metadata of the original parameter.
    On first call: saves original param's meta tensor and new param's tensor, then replaces.
    On subsequent calls: copies new_param data into the saved tensor, then registers it.
    """
    saved_param = None
    if param_name not in metadata_dict:
        # First time: save original meta tensor and the new param tensor reference
        original_meta = getattr(module, param_name).to("meta")
        # Convert new_param to Parameter if it's a Tensor, otherwise use directly
        if isinstance(new_param, torch.nn.Parameter):
            saved_param = new_param
        elif isinstance(new_param, torch.Tensor):
            saved_param = torch.nn.Parameter(new_param, requires_grad=False)
        else:
            raise ValueError(f"Invalid type {type(new_param)} for new_param")
        metadata_dict[param_name] = {
            'meta': original_meta,
            'param': saved_param
        }
    else:
        # Subsequent calls: copy new_param into the saved tensor
        saved_param = metadata_dict[param_name]['param']
        if isinstance(new_param, torch.nn.Parameter):
            saved_param.data.copy_(new_param.data)
        elif isinstance(new_param, torch.Tensor):
            saved_param.data.copy_(new_param)
        else:
            raise ValueError(f"Invalid type {type(new_param)} for new_param")

    module.register_parameter(param_name, saved_param)


class _AcceptSyncCompute:
    pass


ACCEPT_SYNC_COMPUTE = _AcceptSyncCompute()


# Inspired by https://github.com/pytorch/pytorch/issues/80577; note also the
# suggestion to consider torch.nested.
def torch_multi_arange(
    ends: torch.Tensor,
    *,
    output_length: int | _AcceptSyncCompute,
    starts: torch.Tensor | None = None,
    steps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Efficiently compute torch.cat([torch.arange(b, e, d) for b, e, d in zip(starts, ends, steps)]).

    Starts, ends, steps need to share dtype and shape. Invalid ranges like range(1, 2, -1) are
    silently discarded. 'steps' defaults to 1 and 'starts' defaults to 0.

    Provide 'output_length' to avoid synchronization when using device tensors or pass
    `ACCEPT_SYNC_COMPUTE` to explicitly accept the possibility of a device sync (for device tensors)
    or when tensors are known to reside on the host.
    """
    if not ((steps is None or
             (ends.dtype == steps.dtype and ends.shape == steps.shape
              and ends.device == steps.device)) and
            (starts is None or
             (ends.dtype == starts.dtype and ends.shape == starts.shape
              and ends.device == starts.device))):
        raise ValueError("Incompatible input tensors")
    output_length_arg = None if isinstance(
        output_length, _AcceptSyncCompute) else output_length

    if ends.numel() == 0:
        return ends.clone()

    # This algorithm combines torch.repeat_interleaved() and torch.cumsum() to
    # construct the result.
    #
    # 1. Given N ranges (characterized by starts, ends, steps), construct a sequence
    #    of 2N numbers, in which the non-overlapping pairs of consecutive numbers
    #    correspond to the ranges. For a given range, the pair (a, b) is chosen such
    #    that upon torch.cumsum() application 'a' turns the last element of the
    #    preceding range into the start element for the current range and 'b' is
    #    simply the step size for the current range.
    #
    repeats = ends - starts if starts is not None else ends
    if steps is not None:
        if repeats is not ends:
            repeats *= steps.sign()
        else:
            repeats = repeats * steps.sign()
        steps_abs = steps.abs()
        repeats = (repeats + steps_abs - 1).div(steps_abs,
                                                rounding_mode="floor")
    repeats = repeats.clip(min=0)  # ignore invalid ranges
    ones = torch.ones((), dtype=ends.dtype, device=ends.device)
    zeros = torch.zeros((), dtype=ends.dtype, device=ends.device)
    if steps is None:
        steps = ones.broadcast_to(ends.shape)

    range_ends = repeats - 1  # last element in each range
    if steps is not None:
        range_ends *= steps
    if starts is not None:
        range_ends += starts
    #
    # Handling of zero-repeats requires extra care. Need to track index of last non-zero
    # repeat for each non-zero repeat.
    #   pad values: repeats.size(0) for scatter, 0 for gather
    nz_repeats_idx = torch.nonzero_static(
        repeats, size=repeats.size(0), fill_value=repeats.size(0)).squeeze(-1)
    next_nz_repeats_idx = nz_repeats_idx.roll(-1)
    next_nz_repeats_idx[-1].fill_(repeats.size(0))
    nz_repeats_idx.masked_fill_(nz_repeats_idx == repeats.size(0), 0)
    #
    # contains end of last non-empty range for each index with non-zero repeat (other
    # entries zero)
    last_nonempty_range_ends = torch.zeros(
        device=range_ends.device,
        dtype=range_ends.dtype,
        size=(repeats.size(0) + 1, ),
    ).scatter(
        dim=0,
        index=next_nz_repeats_idx,
        src=range_ends.gather(dim=0, index=nz_repeats_idx),
    )[:-1]

    jumps = -last_nonempty_range_ends  # delta from one non-empty range to the next
    if starts is not None:
        jumps += starts
    seq = torch.cat((jumps.unsqueeze(-1), steps.unsqueeze(-1)), dim=1).view(-1)
    #
    # 2. Construct output via torch.repeat_interleave() and torch.cumsum()
    #     NB: For a resulting empty range, repeats - 1 == -1. In this case, we
    #         should set repeats for delta and increment both to 0 instead.
    zero_repeats_mask = (repeats == 0)
    jump_repeats = torch.where(zero_repeats_mask, zeros, ones)
    step_repeats = torch.where(zero_repeats_mask, zeros, repeats - 1)
    seq_repeats = torch.cat(
        (jump_repeats.unsqueeze(-1), step_repeats.unsqueeze(-1)),
        dim=1).view(-1)
    seq = seq.repeat_interleave(seq_repeats, output_size=output_length_arg)
    seq = seq.cumsum(0, dtype=ends.dtype)
    return seq


def helix_agg_schedule_check_requested() -> bool:
    """Whether TLLM_HELIX_AGG_CHECK_SCHEDULE=1 asks for the aggregated Helix cross-rank checks."""
    return os.environ.get("TLLM_HELIX_AGG_CHECK_SCHEDULE", "0") == "1"


def helix_agg_dsa_whole_prompts(mapping: Mapping, model: torch.nn.Module,
                                disaggregated: bool) -> bool:
    """Whether aggregated Helix (Helix CP without a cache transceiver) runs DSA under TLLM_HELIX_AGG_ENABLE_DSA. Its
    prefill cannot continue a prompt that has cached tokens, so each prompt must run in one context chunk. Reads
    nothing from mapping or model without the opt-in."""
    if os.environ.get("TLLM_HELIX_AGG_ENABLE_DSA", "0") != "1" or disaggregated:
        return False
    return (mapping.has_cp_helix() and getattr(
        model.model_config.sparse_attention_config, "algorithm", None) == "dsa")


# ---------------------------------------------------------------------------
# Helix CP round-robin ledger
# ---------------------------------------------------------------------------
# THE rule, stated once. Under helix context parallelism the KV ledger is a
# round-robin over CP ranks at page granularity: ledger page b lives on rank
# b % cp_size, so one "ledger block" spans tokens_per_block * cp_size global
# token positions and contributes exactly tokens_per_block of them to each
# rank. For a global prefix of length ``global_len`` this rank therefore owns
#
#     full, rem = divmod(global_len, tokens_per_block * cp_size)
#     full * tokens_per_block + clamp(rem - cp_rank * tokens_per_block,
#                                     0, tokens_per_block)
#
# tokens: every complete ledger block gives it a whole page, and the trailing
# partial block gives it however much of its own page the remainder reaches.
# Summed over all ranks this is exactly ``global_len``.
#
# Both forms below are that expression and nothing else. Keep them that way:
# a drift between the scalar host-side packing and the tensor form used to
# derive the device write slots puts KV on the wrong rank, and only shows up
# on groups that straddle a page boundary.


def helix_local_len(global_len: int, tokens_per_block: int, cp_size: int,
                    cp_rank: int) -> int:
    """Scalar form: tokens of the first ``global_len`` owned by ``cp_rank``."""
    ledger = tokens_per_block * cp_size
    full, rem = divmod(global_len, ledger)
    return full * tokens_per_block + min(
        max(rem - cp_rank * tokens_per_block, 0), tokens_per_block)


def helix_local_len_tensor(global_lens: torch.Tensor, tokens_per_block: int,
                           cp_size: int, cp_rank: int) -> torch.Tensor:
    """Tensor form of :func:`helix_local_len`, applied elementwise.

    Kept allocation-minimal: this runs on the CUDA-graph capture path, and the
    ``clamp_`` is in place on the temporary the subtraction just produced.
    """
    ledger = tokens_per_block * cp_size
    full = torch.div(global_lens, ledger, rounding_mode='floor')
    rem = global_lens - full * ledger
    return full * tokens_per_block + (rem - cp_rank * tokens_per_block).clamp_(
        0, tokens_per_block)
