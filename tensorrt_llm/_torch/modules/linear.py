# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import enum
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._torch.custom_ops.mxfp8_gemm import (MXFP8_DEFAULT_BACKENDS,
                                                       validate_mxfp8_backends)
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    _FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP, IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    BufferKind, FlashInferMXFP8GemmRunner, Fp4GemmAllreduceRunner,
    Fp8BlockScaleGemmAllreduceRunner, FP8BlockScaleGemmRunner,
    Fp8RowwiseGemmAllreduceRunner, GemmAllreduceRunner, MXFP8QuantizeRunner,
    fp8_block_scale_gemm_autotuned, fp8_block_scale_swiglu_prefers_bf16,
    mxfp8_quantize_gemm_autotuned, small_m_applies_on_tuning_group)
from tensorrt_llm._torch.mmap_utils import populate_tensor_pages
from tensorrt_llm._torch.modules.low_m_gemm import LOWM_FP8_MMA_MAX_M
from tensorrt_llm._torch.peft.lora.layer import LoraLayer
from tensorrt_llm._utils import (is_device_integrated, mpi_disabled,
                                 pageable_copies_fault_in_driver)
from tensorrt_llm.bindings import ipc_nvls_supported
from tensorrt_llm.bindings.BuildInfo import ENABLE_TORCH_DIST_NVLS
from tensorrt_llm.functional import (AllReduceFusionOp, AllReduceParams,
                                     AllReduceStrategy)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.functional import \
    preprocess_weights_for_mixed_gemm
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp8_utils import (
    Fp8BlockScaleWeightSliceCache, per_token_quant_and_transform,
    resmooth_to_fp8_e8m0, transform_k128_scales_to_cutedsl_mxfp8_layout,
    transform_sf_into_required_layout)

from ..._utils import get_sm_version, is_sm_100f, is_sm_120f
from ...models.modeling_utils import QuantConfig
from ..autotuner import AutoTuner
from ..cute_dsl_utils import (IS_CUTLASS_DSL_AVAILABLE,
                              IS_CUTLASS_DSL_RUBIN_AVAILABLE)
from ..kernels.fused_ops.fp8_static_quant import fp8_static_quant
from ..locality_domain.layout import (make_bf16_linear_output_layout,
                                      make_nvfp4_linear_output_layout)
from ..locality_domain.policy import (DISABLED_PLAN, LinearPartitionPlan,
                                      LocalityDomainExecutionPlanner,
                                      LocalityDomainPolicy)
from ..locality_domain.runtime import LocalityDomainRuntime
from ..locality_domain_utils import _copy_to_new_cuda_allocation
from ..utils import (Fp4QuantizedTensor, Fp8PerTokenQuantizedTensor,
                     get_model_extra_attrs, is_torch_compiling,
                     replace_parameter_and_save_metadata, unswizzle_sf)
from .low_m_gemm import (_should_apply_low_m_gemm, apply_low_m_gemm,
                         low_m_gemm_dispatcher, low_m_gemm_takes_rows,
                         lowm_fp8_supported)
from .multi_stream_utils import no_eager_forks


class WeightMode(str, enum.Enum):
    # weight of a vanilla layer
    VANILLA = 'vanilla'
    # weight of a fused QKV linear layer
    FUSED_QKV_LINEAR = 'fused_qkv_linear'
    # weight of a fused gate and up linear layer
    FUSED_GATE_UP_LINEAR = 'fused_gate_up_linear'

    @property
    def int_value(self) -> int:
        _INT_MAP = {
            WeightMode.VANILLA: 1,
            WeightMode.FUSED_GATE_UP_LINEAR: 2,
            WeightMode.FUSED_QKV_LINEAR: 3,
        }
        return _INT_MAP[self]

    @property
    def shard_keys(self) -> list[str] | None:
        _SHARD_KEYS_MAP = {
            WeightMode.VANILLA: None,
            WeightMode.FUSED_GATE_UP_LINEAR: ['gate', 'up'],
            WeightMode.FUSED_QKV_LINEAR: ['q', 'k', 'v'],
        }
        return _SHARD_KEYS_MAP[self]

    @property
    def shard_key_to_index(self) -> dict[str, int] | None:
        _SHARD_KEY_TO_INDEX_MAP = {
            WeightMode.VANILLA: None,
            WeightMode.FUSED_GATE_UP_LINEAR: {
                'gate': 0,
                'up': 1
            },
            WeightMode.FUSED_QKV_LINEAR: {
                'q': 0,
                'k': 1,
                'v': 2
            },
        }
        return _SHARD_KEY_TO_INDEX_MAP[self]


@dataclass(kw_only=True)
class WeightsLoadingConfig:
    weight_mode: WeightMode = WeightMode.VANILLA
    ignore_tensor_parallel: bool = False


class ScaledMmEpilogue(enum.IntEnum):
    """``epilogue`` of ``trtllm::cublas_scaled_mm`` (values match the C++ ScaledMmEpilogue)."""

    DEFAULT = 0  # bias added when given
    GELU = 1  # tanh GELU after the optional bias


class TensorParallelMode(str, enum.Enum):
    COLUMN = 'column'
    ROW = 'row'

    @classmethod
    def split_dim(cls, mode):
        return 1 if mode == cls.ROW else 0

    # Helper to shard the corresponding per-channel activation scales
    # which are sharded along the dimension orthogonal to the weights
    @classmethod
    def flip(cls, mode):
        return cls.ROW if mode == cls.COLUMN else cls.COLUMN


def quant_config_has_nvfp4_activation_quantization(
        quant_config: Optional[QuantConfig]) -> bool:
    """Whether the quantization algorithm converts activations to NVFP4."""
    return (quant_config is not None
            and quant_config.layer_quant_mode.has_nvfp4()
            and quant_config.quant_algo != QuantAlgo.W4A16_NVFP4)


def _fp8_per_tensor_uses_cute_dsl_sm107() -> bool:
    # Opt-in until an LLM API option exists; SM107 only.
    return (get_sm_version() == 107 and IS_CUTLASS_DSL_RUBIN_AVAILABLE
            and os.environ.get("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "0") == "1")


# Below this size the C++ quantize kernel is as fast on the GPU and cheaper to
# launch; above it the Triton kernel sustains more HBM bandwidth.
_TRITON_STATIC_FP8_QUANT_MIN_NUMEL = 1 << 23


def _static_quantize_e4m3_per_tensor(input: torch.Tensor,
                                     scale: torch.Tensor) -> torch.Tensor:
    """FP8 per-tensor quantization of ``input`` with the static ``scale``."""
    if (not is_torch_compiling() and input.dtype == torch.bfloat16
            and input.is_contiguous()
            and input.numel() >= _TRITON_STATIC_FP8_QUANT_MIN_NUMEL):
        return fp8_static_quant(input, scale)
    qinput, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
        input, scale)
    return qinput


def _fp8_block_scales_uses_cute_dsl_sm107(module) -> bool:
    """SM107 runs the FP8 block-scale Linear through the CuTe DSL MXFP8 kernel
    (UE8M0 K32 scales); apply() and transform_weights() must agree on it."""
    return (get_sm_version() == 107 and IS_CUTLASS_DSL_RUBIN_AVAILABLE and
            (module.use_cute_dsl_blockscaling_mm or module.disable_deep_gemm))


@dataclass(frozen=True)
class Fp8BlockScaleLowMGemmRange:
    """Row counts for which an FP8 block-scale linear runs the low-M GEMM
    (``trtllm::fp8_block_scale_low_m_gemm``) instead of its default GEMM.

    The low-M GEMM reads the operands of ``fp8_swap_ab_gemm(...,
    disable_ue8m0_cast=True)``: the UE8M0-resmoothed FP8 weight and its
    DeepGEMM-packed scale. The range comes from the GEMM's selection for the
    weight shape on the current device (``max_m_for`` / ``kernel_max_m_for`` in
    ``kernels/blackwell/fp8_block_scale_low_m_gemm.py``) and is resolved once
    per weight; the default never selects it.
    """

    #: Forward runs the GEMM on ``1 <= M <= max_m`` BF16 rows.
    max_m: int = 0
    #: Its low-M kernel (and the variants that match it bitwise: gated,
    #: sigmoid, prequantized input) serves ``1 <= M <= kernel_max_m``.
    kernel_max_m: int = 0

    @classmethod
    def for_weight(cls, out_features: int,
                   in_features: int) -> "Fp8BlockScaleLowMGemmRange":
        if not IS_CUTLASS_DSL_AVAILABLE:
            return cls()
        from ..kernels.blackwell import fp8_block_scale_low_m_gemm
        return cls(
            fp8_block_scale_low_m_gemm.max_m_for(out_features, in_features),
            fp8_block_scale_low_m_gemm.kernel_max_m_for(out_features,
                                                        in_features))

    def serves(self, input: torch.Tensor, *, kernel: bool = False) -> bool:
        """Whether the GEMM (``kernel``: its low-M kernel) runs on the 2-D
        ``input`` rows."""
        limit = self.kernel_max_m if kernel else self.max_m
        return (1 <= input.shape[0] <= limit and input.dtype == torch.bfloat16
                and input.is_contiguous())


def fp8_block_scale_ue8m0_gemm(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        low_m: Fp8BlockScaleLowMGemmRange,
        output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """FP8 block-scale GEMM of 2-D BF16 ``input`` on SM100f DeepGEMM operands
    (UE8M0-resmoothed weight, packed UE8M0 scale): the low-M GEMM where
    ``low_m`` serves the rows and the output is BF16, ``fp8_swap_ab_gemm``
    otherwise."""
    if output_dtype is torch.bfloat16 and low_m.serves(input):
        return torch.ops.trtllm.fp8_block_scale_low_m_gemm(
            input, weight, weight_scale)
    return torch.ops.trtllm.fp8_swap_ab_gemm(input,
                                             weight,
                                             weight_scale,
                                             output_dtype=output_dtype,
                                             disable_ue8m0_cast=True)


def _fp8_block_scale_small_m_tuned(input: torch.Tensor, weight: torch.Tensor,
                                   weight_scale: torch.Tensor,
                                   block_scale: Optional[torch.Tensor]) -> bool:
    """Whether ``fp8_block_scale_gemm_autotuned`` runs these rows: while tuning, to race its
    small-M kernel against the quantized GEMM, and afterwards wherever that race ran."""
    tuner = AutoTuner.get()
    if not tuner.is_tuning_mode and (
            block_scale is None
            or not (0 < input.shape[0] <= LOWM_FP8_MMA_MAX_M)):
        return False
    runner = FP8BlockScaleGemmRunner(torch.bfloat16)
    inputs = [input, weight, weight_scale, block_scale]
    if not small_m_applies_on_tuning_group(runner, inputs):
        return False
    if tuner.is_tuning_mode:
        return True
    hit, _, _, _ = tuner.profiling_cache.search_cache(
        _FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP, [runner],
        tuple(tensor.size() for tensor in inputs), runner.tuning_config)
    return hit


def _uses_fp8_small_m_gemm(module: Linear) -> bool:
    """Whether the model opted ``module`` into the small-M kernel race (``use_fp8_small_m_gemm``
    set before the weight transforms)."""
    return getattr(module, "use_fp8_small_m_gemm",
                   False) and lowm_fp8_supported()


def _set_weight_scale_block128(module: Linear,
                               weight_scale: torch.Tensor) -> None:
    """Hold the small-M kernel's FP32 128x128 scales, refreshed in place on reload: captured
    CUDA graphs keep reading the first buffer."""
    current = getattr(module, "weight_scale_block128", None)
    if (current is not None and current.shape == weight_scale.shape
            and current.dtype == weight_scale.dtype
            and current.device == weight_scale.device):
        current.copy_(weight_scale)
    else:
        module.register_buffer("weight_scale_block128",
                               weight_scale,
                               persistent=False)


def _fp8_low_m_gemm_rows(module: Linear, max_rows: Optional[int],
                         small_m_race: bool) -> List[int]:
    """Row counts up to ``max_rows`` (None: all) at which an eager forward of ``module`` runs
    ``trtllm::fp8_block_scale_low_m_gemm``; with ``small_m_race``, less those its tuned small-M
    race takes."""
    last = module.fp8_low_m_gemm.max_m
    if max_rows is not None:
        last = min(last, max_rows)
    rows = range(1, last + 1)
    block_scale = getattr(module, "weight_scale_block128", None)
    if not small_m_race or block_scale is None or last < 1:
        return list(rows)
    # The race decides on the shape of the contiguous BF16 rows, the only rows this GEMM takes.
    probe = torch.empty((last, module.weight.shape[1]),
                        dtype=torch.bfloat16,
                        device=module.weight.device)
    return [
        m for m in rows if not _fp8_block_scale_small_m_tuned(
            probe[:m], module.weight, module.weight_scale, block_scale)
    ]


def prewarm_fp8_low_m_gemms(model: nn.Module, max_rows: Optional[int],
                            small_m_race: bool) -> Tuple[int, int]:
    """Compile the ``trtllm::fp8_block_scale_low_m_gemm`` kernels that eager forwards of the FP8
    block-scale linears in ``model`` run at up to ``max_rows`` rows (None: their whole range);
    returns how many were not compiled yet and for how many weight shapes.

    ``small_m_race``: the forwards are tuned and not traced, so the rows a small-M race takes never
    reach this GEMM.
    """
    rows: Dict[Tuple[int, int], set] = {}
    for module in model.modules():
        low_m = getattr(module, "fp8_low_m_gemm", None)
        if (isinstance(low_m, Fp8BlockScaleLowMGemmRange) and low_m.max_m > 0
                and getattr(module, "weight", None) is not None):
            module_rows = _fp8_low_m_gemm_rows(module, max_rows, small_m_race)
            if module_rows:
                rows.setdefault(tuple(module.weight.shape),
                                set()).update(module_rows)
    if not rows:
        return 0, 0
    from ..kernels.blackwell import fp8_block_scale_low_m_gemm
    compiled = sum(
        fp8_block_scale_low_m_gemm.precompile(n, k, shape_rows)
        for (n, k), shape_rows in sorted(rows.items()))
    return compiled, len(rows)


# Prefill-sized MXFP8 GEMMs of opted-in modules run on the SM107 CuTe DSL GEMM, which is faster
# there than the CUTLASS MXFP8 kernels.
_MXFP8_PREFILL_MIN_ROWS_SM107 = 1024


def _mxfp8_prefill_gemm_sm107(
        module: Linear, act: torch.Tensor, act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor) -> Optional[torch.Tensor]:
    """``act @ weight.T`` of a prefill-sized MXFP8 GEMM on SM107's CuTe DSL GEMM when the model
    opted ``module`` in (``use_sm107_mxfp8_prefill_gemm``), else None."""
    if (not getattr(module, "use_sm107_mxfp8_prefill_gemm", False)
            or not IS_CUTLASS_DSL_RUBIN_AVAILABLE or get_sm_version() != 107
            or is_torch_compiling()
            or act.shape[0] < _MXFP8_PREFILL_MIN_ROWS_SM107
            or module.dtype != torch.bfloat16):
        return None
    from ..custom_ops.cute_dsl_custom_ops import \
        cute_dsl_mxfp8_prefill_gemm_rubin
    return cute_dsl_mxfp8_prefill_gemm_rubin(act, weight, act_scale,
                                             weight_scale, module._mxfp8_alpha)


def _uses_marlin_nvfp4_backend(module) -> bool:
    """Whether a regular NVFP4 linear explicitly selects Marlin."""
    allowed_backends = getattr(module, "nvfp4_allowed_backends", ())
    return ("marlin" in allowed_backends and 89 <= get_sm_version() < 100
            and getattr(module, "dtype", None) == torch.bfloat16
            and not getattr(module, "use_fused_gemm_allreduce", False)
            and hasattr(torch.ops.trtllm, "marlin_nvfp4_gemm")
            and hasattr(torch.ops.trtllm, "gptq_marlin_repack"))


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``tensor.to(device)``, faulting a host source in on the CPU first where
    the copy would otherwise take its page faults inside the driver."""
    target = torch.device(device)
    if (tensor.device.type == "cpu" and target.type == "cuda"
            and tensor.is_contiguous()
            and pageable_copies_fault_in_driver(target.index)):
        populate_tensor_pages(tensor)
    return tensor.to(device)


def load_weight_shard(
    weight,
    tensor_parallel_size: int = 1,
    tensor_parallel_rank: int = 0,
    tensor_parallel_mode: Optional[TensorParallelMode] = None,
    device: torch.device = torch.device('cpu'),
    return_slice_indices: bool = False,
) -> torch.Tensor:
    """Legacy weight shard helper using ceil-divide sharding.

    `Linear.load_shard` is preferred — it respects uneven-TP overrides, fused
    QKV/gate-up sharding dicts, and quant-specific scale/packing semantics that
    this function does not.
    """
    # Skip device transfers on integrated GPUs to conserve shared memory
    if weight.device.type != device.type and is_device_integrated():
        # For integrated GPU systems (e.g., DGX Spark), CPU and GPU share limited physical memory.
        # Avoiding device transfers reduces memory consumption and unnecessary data copies,
        # enabling support for larger models on memory-constrained systems.
        logger.warning_once(
            f"[load_weight_shard] Skipping device transfer from {weight.device} to {device} on integrated GPU to conserve shared memory.",
            key="load_weight_shard_skip_device_transfer_with_integrated_gpu")
        device = weight.device
    if isinstance(weight, torch.Tensor):
        tensor_shape = weight.shape

        def maybe_convert_to_torch_tensor(tensor: torch.Tensor,
                                          indices: list[slice] | None = None):
            if indices is None:
                # Avoid unnecessary copy
                result = (_to_device(tensor,
                                     device), [slice(d) for d in tensor.shape])
            else:
                result = (_to_device(tensor[indices], device), indices)
            return result if return_slice_indices else result[0]

    # WAR to check whether it is a safetensor slice since safetensor didn't register the type to the module
    # safetensors slice, supports lazy loading, type(weight) is `builtin.PySafeSlice`
    elif hasattr(weight, "get_shape"):
        tensor_shape = weight.get_shape()

        def maybe_convert_to_torch_tensor(
            tensor, indices: Union[slice, tuple[slice]] = slice(None)):
            return tensor[indices].to(device)
    else:
        raise ValueError(f'unsupported weight type: {type(weight)}')
    if tensor_parallel_mode is None or tensor_parallel_size <= 1:
        return maybe_convert_to_torch_tensor(weight)

    split_dim = TensorParallelMode.split_dim(tensor_parallel_mode)

    if len(tensor_shape) == 1 and split_dim == 1:
        return maybe_convert_to_torch_tensor(weight)

    width = tensor_shape[split_dim]
    if width == 1:
        return maybe_convert_to_torch_tensor(weight)

    slice_width = math.ceil(width / tensor_parallel_size)
    slice_start = tensor_parallel_rank * slice_width
    slice_end = min((tensor_parallel_rank + 1) * slice_width, width)
    slice_obj = [slice(d) for d in tensor_shape]
    slice_obj[split_dim] = slice(slice_start, slice_end)
    return maybe_convert_to_torch_tensor(weight, tuple(slice_obj))


def copy_weight(dst: Parameter, src: torch.Tensor):
    # TODO check that is it a reasonable change or not
    if dst.dtype != src.dtype:
        src = src.to(dst.dtype)
    assert dst.dtype == src.dtype, f"Incompatible dtype. dst: {dst.dtype}, src: {src.dtype}"
    dst.data.copy_(src)


def _load_kv_cache_scales(module: Linear, k_scales: List[torch.Tensor],
                          v_scales: List[torch.Tensor]) -> None:
    """Merge calibration scales without replacing graph-visible storage."""
    if not hasattr(module, "kv_scales") or os.environ.get(
            "TRTLLM_LOAD_KV_SCALES", "1") != "1":
        return
    if not k_scales and not v_scales:
        return
    assert k_scales and v_scales, "k_scale and v_scale must be loaded together"
    copy_weight(
        module.kv_scales,
        torch.tensor([1.0, max(k_scales).item(),
                      max(v_scales).item()],
                     dtype=torch.float32),
    )
    copy_weight(module.inv_kv_scales, module.kv_scales.reciprocal())


def copy_weight_shard(dst: Parameter, src: torch.Tensor, shard_offset: int,
                      shard_size: int):
    if dst.dtype != src.dtype:
        src = src.to(dst.dtype)
    assert dst.dtype == src.dtype, f"Incompatible dtype. dst: {dst.dtype}, src: {src.dtype}"
    dst[shard_offset:shard_offset + shard_size].data.copy_(src)


def load_weights_vanilla_helper(module: Linear,
                                weights: List[Dict],
                                weight_transform=lambda x: x,
                                bias_transform=lambda x: x,
                                allow_partial_loading: bool = False,
                                elm_packing: int = 1):
    assert len(weights) == 1
    if not allow_partial_loading:
        assert "weight" in weights[0]
        if module.bias is not None:
            assert "bias" in weights[0]
    device = torch.device('cuda')

    weight = module.load_shard(weights[0],
                               'weight',
                               device=device,
                               elm_packing=elm_packing)

    if weight is not None:
        if module.has_weight_only_quant:
            # NOTE: without the preprocess during the runtime, the gemm outputs NaNs. In order to use the preprocess_weights_for_mixed_gemm
            # we need to cast the weight to int8 first.
            activation_dtype = torch.float8_e4m3fn if module.has_w4a8_awq else torch.float16
            weight_dtype, _ = get_weight_dtype_and_id(module)
            weight = preprocess_weights_for_mixed_gemm(
                weight.T.to(torch.int8).contiguous().cpu(), weight_dtype,
                activation_dtype).cuda().contiguous()

        copy_weight(module.weight, weight_transform(weight))

    if module.bias is not None:
        bias = module.load_shard(weights[0], 'bias', device=device)
        if bias is not None:
            copy_weight(module.bias, bias_transform(bias))


def load_weights_fused_qkv_helper(
    module: Linear,
    weights: List[Dict],
    weight_transform=lambda x: x,
    bias_transform=lambda x: x,
    allow_partial_loading: bool = False,
    elm_packing: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not allow_partial_loading:
        assert all('weight' in weights[i] for i in range(3))
        if module.bias is not None:
            assert all('bias' in weights[i] for i in range(3))
    else:
        assert getattr(
            module, "fused_weight_shard_indices_mapping", None
        ) is not None, "Fused weight shard indices mapping is required in partial loading"
    device = torch.device('cuda')

    q_weight = module.load_shard(weights[0],
                                 'weight',
                                 device=device,
                                 name='q',
                                 elm_packing=elm_packing)
    k_weight = module.load_shard(weights[1],
                                 'weight',
                                 device=device,
                                 name='k',
                                 elm_packing=elm_packing)
    v_weight = module.load_shard(weights[2],
                                 'weight',
                                 device=device,
                                 name='v',
                                 elm_packing=elm_packing)

    if module.bias is not None:
        q_bias = module.load_shard(weights[0], 'bias', device=device, name='q')
        k_bias = module.load_shard(weights[1], 'bias', device=device, name='k')
        v_bias = module.load_shard(weights[2], 'bias', device=device, name='v')

        if not allow_partial_loading:
            copy_weight(module.bias,
                        bias_transform(torch.cat((q_bias, k_bias, v_bias))))
        else:
            for shard_key, bias in zip(('q', 'k', 'v'),
                                       (q_bias, k_bias, v_bias)):
                if bias is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, f"Shard key {shard_key} not found in fused weight shard indices mapping"
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.bias, bias_transform(bias),
                                      shard_offset, shard_size)

    return tuple(map(weight_transform, (q_weight, k_weight, v_weight)))


def load_weights_fused_gate_up_helper(
    module: Linear,
    weights: List[Dict],
    weight_transform=lambda x: x,
    bias_transform=lambda x: x,
    allow_partial_loading: bool = False,
    elm_packing: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not allow_partial_loading:
        assert all('weight' in weights[i] for i in range(2))
        if module.bias is not None:
            assert all('bias' in weights[i] for i in range(2))
    else:
        assert getattr(
            module, "fused_weight_shard_indices_mapping", None
        ) is not None, "Fused weight shard indices mapping is required in partial loading"
    device = torch.device('cuda')

    gate_weight = module.load_shard(weights[0],
                                    'weight',
                                    device=device,
                                    name='gate',
                                    elm_packing=elm_packing)
    up_weight = module.load_shard(weights[1],
                                  'weight',
                                  device=device,
                                  name='up',
                                  elm_packing=elm_packing)

    if module.bias is not None:
        gate_bias = module.load_shard(weights[0],
                                      'bias',
                                      device=device,
                                      name='gate')
        up_bias = module.load_shard(weights[1],
                                    'bias',
                                    device=device,
                                    name='up')
        if not allow_partial_loading:
            copy_weight(module.bias,
                        bias_transform(torch.cat((gate_bias, up_bias))))
        else:
            for shard_key, bias in zip(('gate', 'up'), (gate_bias, up_bias)):
                if bias is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, f"Shard key {shard_key} not found in fused weight shard indices mapping"
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.bias, bias_transform(bias),
                                      shard_offset, shard_size)

    return tuple(map(weight_transform, (gate_weight, up_weight)))


def get_weight_dtype_and_id(module: Linear) -> tuple[torch.dtype, int]:
    """
    Get weight dtype and weight_id for weight only quantization mode.

    Returns:
        tuple[torch.dtype, int]: (weight_dtype, weight_id) where:
            - weight_dtype: torch.int8 for INT8 weights, torch.quint4x2 for INT4 weights
            - weight_id: 1 for INT8, 2 for INT4 (used for weight packing)
    """
    assert module.quant_config is not None and module.quant_config.layer_quant_mode.is_weight_only(
    ), "This function should only be called when the module has weight-only quantization enabled."

    if module.quant_config.layer_quant_mode.is_int8_weight_only():
        return torch.int8, 1
    elif module.quant_config.layer_quant_mode.is_int4_weight_only():
        return torch.quint4x2, 2
    else:
        raise ValueError(
            f"Unsupported quant_mode: {module.quant_config.layer_quant_mode}")


class LinearMethodBase(ABC):
    """
    Base class for all linear methods.
    """

    # Set to True in subclasses whose apply() can write directly into an NCCL
    # window buffer. apply() reads this ClassVar to derive output_buffer_kind
    # internally; callers do not pass output_buffer_kind as a parameter.
    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = False
    quantizes_nvfp4_activations: ClassVar[bool] = False
    # True only for methods that need the activation left unquantized. Callers
    # that would otherwise quantize one activation once above several Linears
    # (fused gate/up, shared q/k/v) must stand down for those.
    requires_unquantized_activation: ClassVar[bool] = False

    @abstractmethod
    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype, *args,
                       **kwargs):
        raise NotImplementedError

    @abstractmethod
    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor], *args, **kwargs):
        raise NotImplementedError

    def supports_cublas_epilogues(self, module: Linear) -> bool:
        """Whether cuBLASLt epilogues (bias, GELU, FP8 output) can serve this layer."""
        return False

    def apply_slice(self, module: Linear, input: torch.Tensor, start: int,
                    end: int) -> torch.Tensor:
        raise NotImplementedError(
            "This quantization method does not support output slicing")

    def prepare_output_slice(self, module: Linear, start: int,
                             end: int) -> None:
        """Validate slicing support and prepare quantization-specific state."""
        raise NotImplementedError(
            "This quantization method does not support output slicing")

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int], *args, **kwargs):
        raise NotImplementedError

    def apply_linear_allreduce_norm(
        self, module: Linear, input: torch.Tensor,
        all_reduce_params: AllReduceParams
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """The row-parallel projection, its all-reduce and the residual RMSNorm fusion of
        ``all_reduce_params`` as one kernel (outputs of ``AllReduce``), or None."""
        return None

    def load_weights(self,
                     module: Linear,
                     weights: List[Dict],
                     weight_mode: WeightMode,
                     allow_partial_loading: bool = False):
        """
        Load weights from the checkpoint.
        """
        if weight_mode == WeightMode.VANILLA:
            load_fn = self.load_weights_vanilla
        elif weight_mode == WeightMode.FUSED_QKV_LINEAR:
            load_fn = self.load_weights_fused_qkv_linear
        elif weight_mode == WeightMode.FUSED_GATE_UP_LINEAR:
            load_fn = self.load_weights_fused_gate_up_linear
        else:
            raise ValueError(f'unsupported weight mode: {weight_mode}')

        kargs = {}
        if isinstance(self,
                      (UnquantizedLinearMethod, FP8BlockScalesLinearMethod,
                       NVFP4LinearMethod, MXFP8LinearMethod)):
            kargs['allow_partial_loading'] = allow_partial_loading
        load_fn(module, weights, **kargs)

        if not allow_partial_loading:
            self.process_weights_after_loading(module)

    def transform_weights(self, module: Linear) -> None:
        return None

    def prefers_bf16_swiglu_input(self, module: Linear, gate_up: torch.Tensor,
                                  swiglu_limit: Optional[float]) -> bool:
        return False

    def cache_derived_state(self, module: Linear) -> None:
        return None

    def post_load_weights(self, module: Linear) -> None:
        self.transform_weights(module)

    def load_weight_scales(self, weights: List[Dict], *args, **kwargs) -> None:
        """
        Load quantized weight scales from the checkpoint.
        """
        return None

    @abstractmethod
    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        """
        Load weights for the VANILLA weight mode.
        """
        raise NotImplementedError

    @abstractmethod
    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        """
        Load weights for the FUSED_QKV_LINEAR weight mode.
        """
        raise NotImplementedError

    @abstractmethod
    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        """
        Load weights for the FUSED_GATE_UP_LINEAR weight mode.
        """
        raise NotImplementedError

    def process_weights_after_loading(self, module: Linear) -> None:
        """
        Process quantization weights and scales after loading weights.
        """
        weight_mode = module.weights_loading_config.weight_mode
        if weight_mode == WeightMode.VANILLA:
            self.process_weights_after_loading_vanilla(module)
        elif weight_mode == WeightMode.FUSED_QKV_LINEAR:
            self.process_weights_after_loading_fused_qkv_linear(module)
        elif weight_mode == WeightMode.FUSED_GATE_UP_LINEAR:
            self.process_weights_after_loading_fused_gate_up_linear(module)
        else:
            raise ValueError(f'unsupported weight mode: {weight_mode}')

    def process_weights_after_loading_vanilla(self, module: Linear) -> None:
        """
        Process quantization weights and scales after loading weights for vanilla linear layer.
        """
        return None

    def process_weights_after_loading_fused_qkv_linear(self,
                                                       module: Linear) -> None:
        """
        Process quantization weights and scales after loading weights for fused QKV linear layer.
        """
        return None

    def process_weights_after_loading_fused_gate_up_linear(
            self, module: Linear) -> None:
        """
        Process quantization weights and scales after loading weights for fused gate up linear layer.
        """
        return None

    def pre_reload_weights(self, module: Linear) -> None:
        """
        Pre-reload weights for the linear layer.
        """
        for param_name, metadata in module.rebuild_tensor_metadata.items():
            # Extract meta tensor from metadata dict
            meta_tensor = metadata['meta']
            param = Parameter(torch.empty_like(meta_tensor, device="cuda"),
                              requires_grad=False)
            module.register_parameter(param_name, param)

    def get_tp_alignment(self,
                         tp_mode: Optional[TensorParallelMode],
                         quant_config: Optional[QuantConfig] = None) -> int:
        """ Alignment required for TP shard boundaries. """
        return 1


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method for unquantized (BF16 / FP16 / FP32) weights.

    BF16 GEMM dispatch (priority order, Blackwell SM100/SM103 and SM107)
    -------------------------------------------------------------------
    1. **low-m GEMM** (``TRTLLM_LOW_M_GEMM_BACKEND=auto``, M ≤ 32)
       CuTe-DSL low-m GEMM kernel for small-M decode batches on Blackwell.
       Orthogonal to ``use_cute_dsl_bf16_gemm`` — must be enabled
       independently via the env var.

    2. **persistent GEMM** (``Linear(use_cute_dsl_bf16_gemm=True)``)
       ``trtllm::cute_dsl_bf16_gemm_blackwell`` persistent CuTe-DSL kernel;
       ``trtllm::cute_dsl_bf16_gemm_rubin`` on SM107.

    3. **cublas_mm** (``Linear(use_custom_cublas_mm=True)``)
       ``trtllm::cublas_mm``; use when TP AllReduce fuse via NCCL
       symmetric-memory window is needed (``output_buffer_kind=NCCL_WINDOW``).

    4. **F.linear** (default)
       PyTorch cuBLASLt; general-purpose fallback for all other cases.
    """

    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = True

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        weight_shape = (out_features, in_features)
        module.weight = Parameter(torch.empty(weight_shape, dtype=dtype),
                                  requires_grad=False)
        if (module.quant_config is not None
                and module.quant_config.layer_quant_mode.has_fp4_kv_cache()
                and module.weights_loading_config.weight_mode
                == WeightMode.FUSED_QKV_LINEAR):
            # KV-only FP4 cache override can run with unquantized fused QKV weights.
            # Attention still expects KV cache scales in this mode.
            module.kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                         requires_grad=False)
            module.inv_kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                             requires_grad=False)

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self,
              module: Linear,
              input: torch.Tensor,
              bias: Optional[torch.Tensor],
              weight: Optional[torch.Tensor] = None):
        weight = module.weight if weight is None else weight
        # The opt-in low-M dispatcher routes to the built-in CuTe-DSL low-m GEMM
        # kernel and returns None to fall through to the normal GEMM path.
        # Skip when use_custom_cublas_mm is set: that path may allocate output
        # in an NCCL symmetric-memory window for TP all-reduce fusion, which
        # the low-M dispatcher does not support.
        if _should_apply_low_m_gemm(input, module) and not getattr(
                module, "use_custom_cublas_mm", False):
            output = apply_low_m_gemm(module, input, weight, bias)
            if output is not None:
                return output
        # CuTe DSL BF16 GEMM path for Blackwell / SM107
        if (module.use_cute_dsl_bf16_gemm and is_sm_100f()
                and weight.dtype == torch.bfloat16):
            # input: [*, K], weight: [N, K], output: [*, N]
            input_2d = input.view(-1, input.shape[-1])  # [M, K]
            m, k = input_2d.shape
            n = weight.shape[0]
            output = torch.empty(m,
                                 n,
                                 dtype=torch.bfloat16,
                                 device=input.device)
            bf16_gemm_op = (torch.ops.trtllm.cute_dsl_bf16_gemm_rubin
                            if get_sm_version() == 107 else
                            torch.ops.trtllm.cute_dsl_bf16_gemm_blackwell)
            bf16_gemm_op(
                input_2d.contiguous(),
                weight,
                output,
            )
            # Reshape output back to match input batch dims
            output = output.view(*input.shape[:-1], n)
            if bias is not None:
                output = output + bias
        elif module.use_custom_cublas_mm:
            output_buffer_kind = (
                int(BufferKind.NCCL_WINDOW)
                if self.supports_nccl_symmetric_memory_window_output
                and module.all_reduce is not None
                and module.all_reduce.uses_nccl_symmetric_memory_window() else
                int(BufferKind.DEFAULT))
            group = (module.mapping.tp_group
                     if output_buffer_kind == int(BufferKind.NCCL_WINDOW)
                     and module.mapping is not None else None)
            output = torch.ops.trtllm.cublas_mm(
                input,
                weight.t(),
                bias,
                out_dtype=None,
                output_buffer_kind=output_buffer_kind,
                group=group)
        else:
            output = F.linear(input, weight, bias)
        return output

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int], *args,
                               **kwargs) -> torch.Tensor:
        process_group = module._gemm_allreduce_process_group
        if process_group is None:
            raise RuntimeError(
                'TorchDist GEMM+allreduce requires mapping.tp_group_pg')

        input_2d = input.reshape(-1, input.shape[-1]).contiguous()
        runner = getattr(module, '_torch_dist_gemm_allreduce_runner', None)
        if runner is None:
            runner = GemmAllreduceRunner(module.dtype, process_group,
                                         input.device)
            module._torch_dist_gemm_allreduce_runner = runner

        output = runner(input_2d, module.weight, -1)
        output = output.reshape(*input.shape[:-1], module.weight.shape[0])
        if bias is not None:
            output = output + bias
        return output

    def apply_slice(self, module: Linear, input: torch.Tensor, start: int,
                    end: int) -> torch.Tensor:
        bias = module.bias[start:end] if module.bias is not None else None
        return self.apply(module, input, bias, weight=module.weight[start:end])

    def prepare_output_slice(self, module: Linear, start: int,
                             end: int) -> None:
        # Quantized subclasses must explicitly opt in to their slice preparation.
        if type(self) is not UnquantizedLinearMethod:
            super().prepare_output_slice(module, start, end)

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        load_weights_vanilla_helper(module,
                                    weights,
                                    allow_partial_loading=allow_partial_loading)

    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, allow_partial_loading=allow_partial_loading)
        if not allow_partial_loading:
            copy_weight(module.weight, torch.cat(
                (q_weight, k_weight, v_weight)))
        else:
            for shard_key, weight in zip(('q', 'k', 'v'),
                                         (q_weight, k_weight, v_weight)):
                if weight is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, f"Shard key {shard_key} not found in fused weight shard indices mapping"
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.weight, weight, shard_offset,
                                      shard_size)

        if hasattr(module, "kv_scales") and os.environ.get(
                "TRTLLM_LOAD_KV_SCALES", "1") == "1":
            k_scales = [
                w["k_scale"][...].reshape([]) for w in weights if "k_scale" in w
            ]
            v_scales = [
                w["v_scale"][...].reshape([]) for w in weights if "v_scale" in w
            ]
            if k_scales:
                assert v_scales, "k_scale and v_scale must be loaded together"
                copy_weight(
                    module.kv_scales,
                    torch.tensor(
                        [1.0, max(k_scales).item(),
                         max(v_scales).item()],
                        dtype=torch.float32))
                copy_weight(module.inv_kv_scales, module.kv_scales.reciprocal())

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, allow_partial_loading=allow_partial_loading)
        if not allow_partial_loading:
            copy_weight(module.weight, torch.cat((gate_weight, up_weight)))
        else:
            for shard_key, weight in zip(('gate', 'up'),
                                         (gate_weight, up_weight)):
                if weight is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, f"Shard key {shard_key} not found in fused weight shard indices mapping"
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.weight, weight, shard_offset,
                                      shard_size)


class FP8QDQLinearMethod(UnquantizedLinearMethod):

    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = True

    def get_static_input_scale(self, module: Linear) -> Optional[torch.Tensor]:
        if module.input_scale is not None and not module.force_dynamic_quantization:
            return module.input_scale
        return None

    def supports_cublas_epilogues(self, module: Linear) -> bool:
        """Whether cuBLASLt epilogues can serve this layer: a static input scale, BF16 output,
        the cuBLAS GEMM path and no tensor-parallel partial output."""
        bias = getattr(module, "bias", None)
        return (self.get_static_input_scale(module) is not None
                and module.dtype == torch.bfloat16
                and (bias is None or bias.dtype == torch.bfloat16)
                and not module.produces_partial_output()
                and not _fp8_per_tensor_uses_cute_dsl_sm107())

    def apply_gelu_fp8_out(self, module: Linear, input: torch.Tensor,
                           inv_out_scale: torch.Tensor) -> torch.Tensor:
        """GELU(tanh)(input @ W^T + bias) quantized to e4m3 by inv_out_scale in the GEMM epilogue.

        Needs supports_cublas_epilogues(module).
        """
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])
        if input.dtype != torch.float8_e4m3fn:
            input, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                input, module.input_scale)
        output = torch.ops.trtllm.cublas_scaled_mm(
            input,
            module.weight.t(),
            scale_a=module.input_scale,
            scale_b=module.weight_scale,
            bias=module.bias,
            out_dtype=torch.float8_e4m3fn,
            epilogue=ScaledMmEpilogue.GELU,
            d_scale=inv_out_scale.reshape(1),
        )
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        return output

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        weight_shape = (out_features, in_features)
        module.weight = Parameter(torch.empty(weight_shape,
                                              dtype=torch.float8_e4m3fn),
                                  requires_grad=False)
        module.weight_scale = Parameter(torch.tensor(1., dtype=torch.float32),
                                        requires_grad=False)
        module.input_scale = Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.tensor(1.,
                                                        dtype=torch.float32),
                                           requires_grad=False)
        # K, V scales for NVFP4 KV cache
        module.kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                     requires_grad=False)
        # Inverse K, V scales for NVFP4 KV cache
        module.inv_kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                         requires_grad=False)
        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        static_input_scale = self.get_static_input_scale(module)
        # The opt-in low-M dispatcher races cuBLAS against the low-M FP8 GEMM
        # for static-scale projections; None falls through to the stock path.
        if (static_input_scale is not None and bias is None
                and _should_apply_low_m_gemm(input, module)):
            dispatcher = low_m_gemm_dispatcher(module)
            output = dispatcher.apply_fp8(
                input, module.weight, module.weight_scale, static_input_scale,
                module.dtype or torch.bfloat16) if dispatcher else None
            if output is not None:
                return output
        if (module.resident_fp8_min_rows > 0 and bias is None
                and not torch.compiler.is_compiling()
                and input.dtype == torch.float8_e4m3fn and input.dim() == 2
                and input.shape[0] >= module.resident_fp8_min_rows
                and (module.dtype or torch.bfloat16) == torch.bfloat16):
            # Weights loaded before the PDL wait; bitwise equal to cublas_scaled_mm.
            from ..kernels.blackwell import resident_fp8_gemm
            if resident_fp8_gemm.supports(input, module.weight):
                return resident_fp8_gemm.resident_fp8_gemm(
                    input, module.weight, module.input_scale,
                    module.weight_scale)
        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden)
        # GEMM ops require 2D matrices
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])

        cur_input_scale = module.input_scale
        if input.dtype != torch.float8_e4m3fn:
            if static_input_scale is not None:
                # Static quantization
                qinput = _static_quantize_e4m3_per_tensor(
                    input, static_input_scale)
            else:
                # Dynamic quantization
                qinput, cur_input_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
                    input)
                cur_input_scale = cur_input_scale.to(torch.float32)

        else:
            qinput = input

        output_buffer_kind = (
            int(BufferKind.NCCL_WINDOW)
            if self.supports_nccl_symmetric_memory_window_output
            and module.all_reduce is not None
            and module.all_reduce.uses_nccl_symmetric_memory_window() else int(
                BufferKind.DEFAULT))
        group = (module.mapping.tp_group
                 if output_buffer_kind == int(BufferKind.NCCL_WINDOW)
                 and module.mapping is not None else None)

        # The CuTe DSL and CUDA-core GEMMs take no bias (it is added below); the cuBLAS GEMM takes
        # it in its epilogue for layers with enable_fp8_bias_epilogue().
        if _fp8_per_tensor_uses_cute_dsl_sm107():
            output = torch.ops.trtllm.cute_dsl_fp8_per_tensor_gemm_rubin(
                qinput,
                module.weight,
                input_scale=cur_input_scale,
                weight_scale=module.weight_scale,
                output_dtype=module.dtype or input.dtype,
            )
        elif module.enable_cuda_core and qinput.shape[0] <= 8:
            # use cuda core for small m dimension
            output = torch.ops.trtllm.cuda_scaled_mm(
                qinput,
                module.weight.t(),
                scale_a=cur_input_scale,
                scale_b=module.weight_scale,
                bias=None,
                out_dtype=module.dtype or input.dtype,
                output_buffer_kind=output_buffer_kind,
                group=group,
            )
        else:
            # Layers with enable_fp8_bias_epilogue() add the bias in the GEMM epilogue.
            fused_bias = None
            if module._fp8_fuse_bias:
                fused_bias, bias = bias, None
            output = torch.ops.trtllm.cublas_scaled_mm(
                qinput,
                module.weight.t(),
                scale_a=cur_input_scale,
                scale_b=module.weight_scale,
                bias=fused_bias,
                out_dtype=module.dtype or input.dtype,
                output_buffer_kind=output_buffer_kind,
                group=group,
            )

        # Reshape output back to original shape (with out_features as last dim)
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])

        if bias is not None:
            output = output + bias
        return output

    def apply_linear_allreduce_norm(
        self, module: Linear, input: torch.Tensor,
        all_reduce_params: AllReduceParams
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """The MNNVL GEMM + all-reduce + residual RMSNorm kernel, where the low-M race picked the warp-MMA
        GEMM for this projection (same summation order as the plain projection), or, for an E4M3 or BF16 input of
        the rows the two-shot kernel takes, the tcgen05 GEMM + two-shot all-reduce kernel (a BF16 input is quantized
        as apply() would)."""
        # Both kernels are CuTe DSL host launches that torch.compile cannot trace.
        if torch.compiler.is_compiling():
            return None
        static_input_scale = self.get_static_input_scale(module)
        if (static_input_scale is not None and module.bias is None
                and input.dim() == 2
                and input.dtype in (torch.float8_e4m3fn, torch.bfloat16)
                and module.all_reduce is not None):
            fused = module.all_reduce.gemm_twoshot_allreduce_norm(
                input, module.weight, module.weight_scale, static_input_scale,
                all_reduce_params)
            if fused is not None:
                return fused
        dispatcher = low_m_gemm_dispatcher(module)
        if (static_input_scale is None or module.bias is not None
                or dispatcher is None or input.dim() != 2
                or not _should_apply_low_m_gemm(input, module)):
            return None
        tactic = dispatcher.warp_mma_tactic(input.shape[0],
                                            module.weight,
                                            module.weight_scale,
                                            static_input_scale,
                                            quantize=input.dtype
                                            != torch.float8_e4m3fn)
        if tactic is None:
            return None
        return module.all_reduce.gemm_allreduce_norm(input, module.weight,
                                                     module.weight_scale,
                                                     static_input_scale,
                                                     all_reduce_params,
                                                     tactic[:3])

    def load_kv_scales(self, weights: List[Dict]):
        k_scale, v_scale = [], []
        for w in weights:
            if "k_scale" in w:
                k_scale.append(w["k_scale"][...].reshape([]))
            if "v_scale" in w:
                v_scale.append(w["v_scale"][...].reshape([]))
        return k_scale, v_scale

    def load_weight_scales(self,
                           weights: List[Dict],
                           shard_keys: list[str] = None):
        input_scales, weight_scales = {}, {}
        if shard_keys is None:
            shard_keys = [None]
        for shard_key, w in zip(shard_keys, weights):
            if "input_scale" in w:
                input_scales[shard_key] = w["input_scale"][...].reshape([])
            if "weight_scale" in w:
                weight_scales[shard_key] = w["weight_scale"][...].reshape([])
        return input_scales, weight_scales

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        super().load_weights_vanilla(
            module, weights, allow_partial_loading=allow_partial_loading)
        input_scale, weight_scale = self.load_weight_scales(weights)
        if input_scale:
            copy_weight(module.input_scale, input_scale[None])
            module.inv_input_scale.data = 1.0 / module.input_scale
            setattr(module, "has_static_input_scale", True)
        if weight_scale:
            copy_weight(module.weight_scale, weight_scale[None])

    def process_weights_after_loading_vanilla(self, module: Linear):
        if not hasattr(module, "has_static_input_scale"):
            module.input_scale = None
            module.inv_input_scale = None
        else:
            delattr(module, "has_static_input_scale")

    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        """
        Load weights for fused QKV linear layer.

        In partial loading mode, only loads weights and scales to their designated positions.
        The actual rescaling is deferred to process_weights_after_loading_fused_qkv_linear.
        """
        # Parent class handles weight loading
        super().load_weights_fused_qkv_linear(
            module, weights, allow_partial_loading=allow_partial_loading)
        weight_mode = module.weights_loading_config.weight_mode
        if not hasattr(module, "tmp_input_scales"):
            module.tmp_input_scales = torch.empty(
                weight_mode.int_value,
                dtype=torch.float32,
                device=module.input_scale.device)
        if not hasattr(module, "tmp_weight_scales"):
            module.tmp_weight_scales = torch.empty(
                weight_mode.int_value,
                dtype=torch.float32,
                device=module.weight_scale.device)
        # Load input_scale and weight_scale to tmp_qkv_input_scales and tmp_qkv_weight_scales
        # q -> index 0, k -> index 1, v -> index 2
        input_scales, weight_scales = self.load_weight_scales(
            weights, shard_keys=weight_mode.shard_keys)
        shard_key_to_index = weight_mode.shard_key_to_index

        for shard_key, scale in input_scales.items():
            idx = shard_key_to_index[shard_key]
            module.tmp_input_scales[idx] = scale
            setattr(module, "has_static_input_scale", True)

        for shard_key, scale in weight_scales.items():
            idx = shard_key_to_index[shard_key]
            module.tmp_weight_scales[idx] = scale

        # Load k and v scales, used for NVFP4 KV cache
        # Store them temporarily for post-processing
        k_scale, v_scale = self.load_kv_scales(weights)
        if k_scale:
            if getattr(module, "tmp_k_scales", None) is None:
                module.tmp_k_scales = []
            module.tmp_k_scales.extend(k_scale)
        if v_scale:
            if getattr(module, "tmp_v_scales", None) is None:
                module.tmp_v_scales = []
            module.tmp_v_scales.extend(v_scale)

    def rescale_fused_weights(self, module: Linear):
        """
        Helper function to rescale fused weights.

        This method:
        1. Computes the max input_scale of all shards(qkv or gate/up) and update input_scale parameter to the max value
        2. Computes the max weight_scale across all shards(qkv or gate/up)
        3. Rescales each weight shard: weight * original_scale, then divide by max_scale
        4. Updates weight_scale parameter to the unified max value
        """
        weight_mode = module.weights_loading_config.weight_mode
        shard_key_to_index = weight_mode.shard_key_to_index
        compute_device = module.weight.device
        if compute_device.type == "cpu" and torch.cuda.is_available():
            compute_device = torch.device("cuda")

        # Handle input_scale
        if hasattr(module, "has_static_input_scale"):
            # Compute max and replace input_scale with a new parameter
            max_input_scale = module.tmp_input_scales.to(compute_device).max()
            module.input_scale.data.copy_(max_input_scale)
            # Also update inv_input_scale for static quantization
            if hasattr(
                    module,
                    "inv_input_scale") and module.inv_input_scale is not None:
                module.inv_input_scale.data.copy_(1.0 / max_input_scale)
            delattr(module, "has_static_input_scale")
        else:
            module.input_scale = None
            if hasattr(module, "inv_input_scale"):
                module.inv_input_scale = None

        # Compute max weight_scale
        max_weight_scale = module.tmp_weight_scales.to(compute_device).max()
        module.weight_scale.data.copy_(max_weight_scale)

        # Rescale each weight shard: (weight * original_scale) / max_scale
        for shard_key in weight_mode.shard_keys:
            idx = shard_key_to_index[shard_key]
            original_scale = module.tmp_weight_scales[idx].to(compute_device)

            # Get shard position from mapping
            shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                shard_key]

            # Rescale: FP8 -> BF16 -> multiply by original_scale -> divide by max_scale -> FP8
            weight_shard = module.weight.data[shard_offset:shard_offset +
                                              shard_size]
            rescaled_weight = weight_shard.to(compute_device).to(
                module.dtype).mul_(original_scale)
            rescaled_weight = rescaled_weight.div_(
                max_weight_scale.to(rescaled_weight.device)).to(
                    torch.float8_e4m3fn)
            module.weight.data[shard_offset:shard_offset +
                               shard_size] = rescaled_weight.to(
                                   module.weight.device)

        delattr(module, "tmp_input_scales")
        delattr(module, "tmp_weight_scales")

    def process_weights_after_loading_fused_qkv_linear(self, module: Linear):
        """
        Post-process weights after all partial loads are complete.
        """
        self.rescale_fused_weights(module)

        # Handle kv_scales for NVFP4 KV cache
        if os.environ.get("TRTLLM_LOAD_KV_SCALES", "1") == "1":
            k_scales = getattr(module, "tmp_k_scales", [])
            v_scales = getattr(module, "tmp_v_scales", [])
            if k_scales:
                assert v_scales, "k_scale and v_scale must be loaded together"
                # The calibrated KV scales are amax / (6 * 448), but the requested KV scales are amax / 448,
                # to avoid overflow when dequantizing NVFP4 in attention kernels.
                copy_weight(
                    module.kv_scales,
                    torch.tensor(
                        [1.0, max(k_scales).item(),
                         max(v_scales).item()],
                        dtype=torch.float32))
                copy_weight(module.inv_kv_scales, module.kv_scales.reciprocal())

        # Clean up temporary attributes
        if hasattr(module, "tmp_k_scales"):
            delattr(module, "tmp_k_scales")
        if hasattr(module, "tmp_v_scales"):
            delattr(module, "tmp_v_scales")

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        """
        Load weights for fused gate/up linear layer.

        In partial loading mode, only loads weights and scales to their designated positions.
        The actual rescaling is deferred to process_weights_after_loading_fused_gate_up_linear.
        """
        # Parent class handles weight loading
        super().load_weights_fused_gate_up_linear(
            module, weights, allow_partial_loading=allow_partial_loading)
        weight_mode = module.weights_loading_config.weight_mode
        if not hasattr(module, "tmp_input_scales"):
            module.tmp_input_scales = torch.empty(
                weight_mode.int_value,
                dtype=torch.float32,
                device=module.input_scale.device)
        if not hasattr(module, "tmp_weight_scales"):
            module.tmp_weight_scales = torch.empty(
                weight_mode.int_value,
                dtype=torch.float32,
                device=module.weight_scale.device)
        # Load input_scale and weight_scale to their designated positions
        # gate -> index 0, up -> index 1
        input_scales, weight_scales = self.load_weight_scales(
            weights, shard_keys=weight_mode.shard_keys)
        shard_key_to_index = weight_mode.shard_key_to_index

        for shard_key, scale in input_scales.items():
            idx = shard_key_to_index[shard_key]
            module.tmp_input_scales[idx] = scale
            setattr(module, "has_static_input_scale", True)

        for shard_key, scale in weight_scales.items():
            idx = shard_key_to_index[shard_key]
            module.tmp_weight_scales[idx] = scale

    def process_weights_after_loading_fused_gate_up_linear(
            self, module: Linear):
        """
        Post-process weights after all partial loads are complete.
        """
        self.rescale_fused_weights(module)


class W8A16FP8LinearMethod(FP8QDQLinearMethod):
    """W8A16 FP8 linear using on-the-fly weight dequantization.

    Same weights, scales and loading as ``FP8QDQLinearMethod`` -- only the way
    they are consumed differs, so everything but ``apply`` is inherited. The
    activation is left in its 16-bit dtype and the weight is brought up to
    meet it, which makes ``input_scale`` unused here.

    Holds no state; one instance can serve every Linear in a model.
    """

    SUPPORTED_ACTIVATION_DTYPES: ClassVar[Tuple[torch.dtype,
                                                ...]] = (torch.bfloat16,
                                                         torch.float16)

    requires_unquantized_activation: ClassVar[bool] = True

    def supports_cublas_epilogues(self, module: Linear) -> bool:
        """The activation stays 16-bit, so the FP8 GEMM epilogues never apply."""
        return False

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        if module.weight.dtype != torch.float8_e4m3fn:
            raise RuntimeError(
                f"W8A16FP8LinearMethod requires float8_e4m3fn weights, got "
                f"{module.weight.dtype}. This method only reinterprets how an "
                f"FP8 checkpoint's weights are consumed; it cannot quantize.")
        if input.dtype not in self.SUPPORTED_ACTIVATION_DTYPES:
            raise RuntimeError(
                f"W8A16FP8LinearMethod requires a 16-bit activation, got "
                f"{input.dtype}.")

        # In place: .to() always copies here (the checks above guarantee the
        # dtypes differ), so only one 16-bit copy of the weight is alive.
        weight = module.weight.to(input.dtype).mul_(
            module.weight_scale.to(input.dtype))
        return F.linear(input, weight, bias)


class FP8RowwiseLinearMethod(UnquantizedLinearMethod):

    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = True

    # When True, use tunable_fp8_per_token_quant (AutoTuner selects TRT-LLM vs
    # vectorized kernel). Visual gen pipelines set this to True before model
    # construction; LLM paths leave it False.
    use_tunable_quantize: bool = False

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        weight_shape = (out_features, in_features)

        module.weight = Parameter(torch.empty(weight_shape,
                                              dtype=torch.float8_e4m3fn),
                                  requires_grad=False)
        module.weight_scale = Parameter(torch.empty(out_features),
                                        requires_grad=False)
        # Not really used for Gemm now.
        # Only used to quantize output of FP8 attention.
        module.input_scale = Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.tensor(1.,
                                                        dtype=torch.float32),
                                           requires_grad=False)
        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden).
        # fp8_rowwise_gemm requires a 2D mat1; flatten here and unflatten the output below.
        orig_shape = input.shape
        if len(orig_shape) > 2:
            assert not isinstance(input, Fp8PerTokenQuantizedTensor), (
                "Fp8PerTokenQuantizedTensor must be [num_tokens, hidden]")
            input = input.reshape(-1, input.shape[-1])

        qinput, cur_input_scale = self._quantize_input(input)

        # This op does not support bias now.
        output_buffer_kind = (
            int(BufferKind.NCCL_WINDOW)
            if self.supports_nccl_symmetric_memory_window_output
            and module.all_reduce is not None
            and module.all_reduce.uses_nccl_symmetric_memory_window() else int(
                BufferKind.DEFAULT))
        group = (module.mapping.tp_group
                 if output_buffer_kind == int(BufferKind.NCCL_WINDOW)
                 and module.mapping is not None else None)

        output = torch.ops.trtllm.fp8_rowwise_gemm(
            qinput,
            module.weight,
            cur_input_scale.float(),
            module.weight_scale,
            module.dtype or input.dtype,
            output_buffer_kind=output_buffer_kind,
            group=group,
        )
        if bias is not None:
            output = output + bias
        if len(orig_shape) > 2:
            output = output.reshape(*orig_shape[:-1], output.shape[-1])
        return output

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int], *args,
                               **kwargs) -> torch.Tensor:
        orig_shape = input.shape
        if len(orig_shape) > 2:
            assert not isinstance(input, Fp8PerTokenQuantizedTensor), (
                "Fp8PerTokenQuantizedTensor must be [num_tokens, hidden]")
            input = input.reshape(-1, input.shape[-1])
        qinput, cur_input_scale = self._quantize_input(input)
        # Read only the token bound at setup: a compiled forward then traces
        # the op alone and never calls the torchbind runner.
        runner = getattr(module,
                         '_torch_dist_fp8_rowwise_gemm_allreduce_runner', None)
        prepared_token = (runner._prepared_token if runner is not None
                          and runner._prepared_token is not None else -1)
        # The kernel adds the bias once, to rank 0's partial sum.
        output = torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
            qinput, module.weight, cur_input_scale.float(), module.weight_scale,
            module.dtype, module._gemm_allreduce_group_name, bias, -1,
            prepared_token)
        if len(orig_shape) > 2:
            output = output.reshape(*orig_shape[:-1], output.shape[-1])
        return output

    def _quantize_input(
            self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(input, Fp8PerTokenQuantizedTensor):
            return input.fp8_tensor, input.per_token_scale
        # FP8 tensor inputs are from attention. Directly use ones as scale.
        if input.dtype == torch.float8_e4m3fn:
            return input, torch.ones(input.shape[0],
                                     device=input.device,
                                     dtype=torch.float32)
        # Use dynamic per-token quantization for activation
        if FP8RowwiseLinearMethod.use_tunable_quantize:
            return torch.ops.trtllm.tunable_fp8_per_token_quant(input)
        return torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(input)

    def _get_scale_name(self, weights: List[Dict]):
        # `weight_scale_inv` for DS recipe and `weight_scale` for ModelOpt recipe.
        # Actually they hold identical values of data_amax / 448.
        scale_name = "weight_scale_inv"
        if scale_name not in weights[0]:
            scale_name = "weight_scale"
        return scale_name

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False):
        super().load_weights_vanilla(
            module, weights, allow_partial_loading=allow_partial_loading)
        scale_name = self._get_scale_name(weights)
        if scale_name in weights[0]:
            weight_scale = module.load_shard(weights[0], scale_name)
            # compressed-tensors stores per-channel weight scales as [out, 1];
            # the weight_scale buffer is 1-D [out] (ModelOpt/DS recipes store
            # it 1-D). Flatten so copy_ does not broadcast to [out, out].
            assert weight_scale.dim() != 2 or weight_scale.shape[1] == 1, \
                f"expected per-channel weight_scale [out] or [out, 1], got {tuple(weight_scale.shape)}"
            copy_weight(module.weight_scale, weight_scale.reshape(-1))
        if "input_scale" in weights[0]:
            copy_weight(module.input_scale, weights[0]["input_scale"])
            module.inv_input_scale.data = 1.0 / module.input_scale

    def load_weights_fused_qkv_linear(self,
                                      module: Linear,
                                      weights: List[Dict],
                                      allow_partial_loading: bool = False):
        super().load_weights_fused_qkv_linear(
            module, weights, allow_partial_loading=allow_partial_loading)

        scale_name = self._get_scale_name(weights)
        q_scale = module.load_shard(weights[0], scale_name, name='q')
        k_scale = module.load_shard(weights[1], scale_name, name='k')
        v_scale = module.load_shard(weights[2], scale_name, name='v')

        for shard_key, scale in zip(
                module.fused_weight_shard_indices_mapping.keys(),
            [q_scale, k_scale, v_scale]):
            if scale is not None:
                shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                    shard_key]
                # per-channel scale is [out, 1] in compressed-tensors; flatten to 1-D
                assert scale.dim() != 2 or scale.shape[1] == 1, \
                    f"expected per-channel weight_scale [out] or [out, 1], got {tuple(scale.shape)}"
                copy_weight_shard(module.weight_scale, scale.reshape(-1),
                                  shard_offset, shard_size)

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        super().load_weights_fused_gate_up_linear(
            module, weights, allow_partial_loading=allow_partial_loading)

        scale_name = self._get_scale_name(weights)
        gate_scale = module.load_shard(weights[0], scale_name, name='gate')
        up_scale = module.load_shard(weights[1], scale_name, name='up')

        for shard_key, scale in zip(
                module.fused_weight_shard_indices_mapping.keys(),
            [gate_scale, up_scale]):
            if scale is not None:
                shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                    shard_key]
                # per-channel scale is [out, 1] in compressed-tensors; flatten to 1-D
                assert scale.dim() != 2 or scale.shape[1] == 1, \
                    f"expected per-channel weight_scale [out] or [out, 1], got {tuple(scale.shape)}"
                copy_weight_shard(module.weight_scale, scale.reshape(-1),
                                  shard_offset, shard_size)


class FP8BlockScalesLinearMethod(UnquantizedLinearMethod):

    # fp8_block_scaling_gemm does not support writing into an NCCL window buffer.
    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = False

    def get_tp_alignment(self, tp_mode, quant_config=None):
        return 128

    def prefers_bf16_swiglu_input(self, module: Linear, gate_up: torch.Tensor,
                                  swiglu_limit: Optional[float]) -> bool:
        """Whether SwiGLU of ``gate_up`` should feed ``apply`` BF16 rows (the small-M kernel)
        rather than its fused FP8 quantization (DeepGEMM)."""
        block_scale = getattr(module, "weight_scale_block128", None)
        if block_scale is None:
            return False
        use_cute_dsl_rubin = _fp8_block_scales_uses_cute_dsl_sm107(module)
        return (is_sm_100f() and not is_torch_compiling() and
                (use_cute_dsl_rubin or not (module.use_cute_dsl_blockscaling_mm
                                            or module.disable_deep_gemm))
                and fp8_block_scale_swiglu_prefers_bf16(
                    gate_up,
                    module.weight,
                    module.weight_scale,
                    block_scale,
                    swiglu_limit,
                    use_cute_dsl_rubin=use_cute_dsl_rubin))

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        weight_shape = (out_features, in_features)

        module.weight = Parameter(torch.empty(weight_shape,
                                              dtype=torch.float8_e4m3fn),
                                  requires_grad=False)
        scale_shape = (math.ceil(out_features / 128),
                       math.ceil(in_features / 128))
        module.weight_scale = Parameter(torch.empty(scale_shape,
                                                    dtype=torch.float32),
                                        requires_grad=False)
        # Not really used for Gemm now.
        # Only used to quantize output of FP8 attention.
        module.input_scale = Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.tensor(1.,
                                                        dtype=torch.float32),
                                           requires_grad=False)
        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)
        # Set once the weight is in the DeepGEMM layout (transform_weights).
        module.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        return self._apply_with_weights(module, input, bias, module.weight,
                                        module.weight_scale)

    def _apply_with_weights(self, module: Linear, input: torch.Tensor,
                            bias: Optional[torch.Tensor], weight: torch.Tensor,
                            weight_scale: torch.Tensor):
        # fp8_block_scaling_gemm does not support writing into an NCCL window
        # buffer; supports_nccl_symmetric_memory_window_output is False so the window path is bypassed.
        if isinstance(input, tuple):
            if len(input) != 2:
                raise ValueError(
                    "Pre-quantized FP8 input must contain activation and scale")
            activation, activation_scale = input
            sm_version = get_sm_version()
            uses_cute_dsl_rubin = (activation_scale.dtype == torch.uint8
                                   and sm_version == 107
                                   and IS_CUTLASS_DSL_RUBIN_AVAILABLE
                                   and (module.use_cute_dsl_blockscaling_mm
                                        or module.disable_deep_gemm))
            if uses_cute_dsl_rubin:
                output = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                    activation, weight, activation_scale, weight_scale)
            elif (activation_scale.dtype == torch.int32 and is_sm_100f()
                  and not module.disable_deep_gemm):
                output = torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
                    activation,
                    activation_scale,
                    weight,
                    weight_scale,
                    disable_ue8m0_cast=True,
                )
            else:
                raise RuntimeError(
                    "Pre-quantized FP8 scale layout is incompatible with the "
                    "selected block-scale GEMM backend")
            if bias is not None:
                output = output + bias
            return output

        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden)
        # GEMM ops require 2D matrices
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])

        if input.dtype == torch.float8_e4m3fn:
            input = input.to(torch.bfloat16) * module.input_scale
        assert input.dtype == torch.bfloat16

        sm_version = get_sm_version()
        if is_sm_100f():
            # FP32 128x128 block scales of the module's own weight (small-M kernel).
            block_scale = (getattr(module, "weight_scale_block128", None)
                           if weight is module.weight else None)
            if module.use_cute_dsl_blockscaling_mm or module.disable_deep_gemm:
                if _fp8_block_scales_uses_cute_dsl_sm107(module):
                    # transform_weights() re-laid weight_scale out as UE8M0
                    # K32 R128c4; quantize the activation to match.
                    if block_scale is None or is_torch_compiling():
                        act_input_fp8, act_input_sf = (
                            torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
                                input))
                        output = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                            act_input_fp8, weight, act_input_sf, weight_scale)
                    else:
                        output = fp8_block_scale_gemm_autotuned(
                            input,
                            weight,
                            weight_scale,
                            block_scale,
                            use_cute_dsl_rubin=True)
                else:
                    act_input_fp8, act_input_sf = torch.ops.trtllm.fp8_quantize_1x128(
                        input)
                    if sm_version in (100, 103):
                        output = torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
                            act_input_fp8, weight, act_input_sf, weight_scale)
                    else:
                        # cute_dsl_fp8_gemm_blackwell runs only on sm100/103. On
                        # other sm_100f GPUs (e.g. sm107 without the CuTe DSL
                        # MXFP8 path) keep honoring the DeepGEMM opt-out with
                        # the trtllm-gen kernel, which consumes the same raw
                        # fp32 scales.
                        if module.use_cute_dsl_blockscaling_mm:
                            logger.warning_once(
                                "use_cute_dsl_blockscaling_mm: no CuTe DSL FP8 "
                                f"block-scale GEMM on SM{sm_version}; using the "
                                "trtllm-gen kernel instead.",
                                key="cute_dsl_fp8_blockscale_unsupported_sm")
                        output = torch.ops.trtllm.fp8_block_scaling_gemm(
                            act_input_fp8, weight, act_input_sf, weight_scale)
            elif (block_scale is not None and not is_torch_compiling()
                  and _fp8_block_scale_small_m_tuned(
                      input, weight, weight_scale, block_scale)):
                output = fp8_block_scale_gemm_autotuned(input, weight,
                                                        weight_scale,
                                                        block_scale)
            else:
                low_m = (module.fp8_low_m_gemm if weight is module.weight else
                         Fp8BlockScaleLowMGemmRange())
                output = fp8_block_scale_ue8m0_gemm(input, weight, weight_scale,
                                                    low_m)
        elif is_sm_120f(sm_version):
            act_input_fp8, act_input_sf = per_token_quant_and_transform(input)
            output = torch.ops.trtllm.fp8_block_scaling_gemm(
                act_input_fp8, weight, act_input_sf, weight_scale)
        else:
            act_input_fp8, act_input_sf = torch.ops.trtllm.fp8_quantize_1x128(
                input)
            output = torch.ops.trtllm.fp8_block_scaling_gemm(
                act_input_fp8, weight, act_input_sf, weight_scale)

        # Reshape output back to original shape (with out_features as last dim)
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])

        if bias is not None:
            output = output + bias
        return output

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int], *args,
                               **kwargs) -> torch.Tensor:
        process_group = module._gemm_allreduce_process_group
        if process_group is None:
            raise RuntimeError(
                'FP8 block-scale GEMM+allreduce requires mapping.tp_group_pg')

        original_shape = input.shape
        input_2d = input.reshape(-1, input.shape[-1])
        if input_2d.dtype == torch.float8_e4m3fn:
            input_2d = input_2d.to(torch.bfloat16) * module.input_scale
        assert input_2d.dtype == torch.bfloat16

        act_fp8, act_scale = torch.ops.trtllm.fp8_quantize_1x128(input_2d)
        runner = getattr(module,
                         '_torch_dist_fp8_blockscale_gemm_allreduce_runner',
                         None)
        if runner is None:
            runner = Fp8BlockScaleGemmAllreduceRunner(module.dtype,
                                                      process_group,
                                                      input.device)
            module._torch_dist_fp8_blockscale_gemm_allreduce_runner = runner

        output = runner(act_fp8, module.weight, act_scale, module.weight_scale)
        output = output.reshape(*original_shape[:-1], module.weight.shape[0])
        if bias is not None:
            output = output + bias
        return output

    def apply_slice(self, module: Linear, input: torch.Tensor, start: int,
                    end: int) -> torch.Tensor:
        # Keep the original N-block quantization grid when a head boundary
        # falls inside a 128-row scale block. The extra rows are cropped
        # after GEMM; their cost is bounded by two scale blocks.
        assert module._output_slice_cache is not None
        weight, scale, crop = module._output_slice_cache.get(
            module.weight, start, end)
        output = self._apply_with_weights(module, input, None, weight, scale)
        output = output[..., crop:crop + end - start].contiguous()
        if module.bias is not None:
            output = output + module.bias[start:end]
        return output

    def prepare_output_slice(self, module: Linear, start: int,
                             end: int) -> None:
        module.transform_weights()
        if module._output_slice_cache is None:
            module._output_slice_cache = Fp8BlockScaleWeightSliceCache()
        module._output_slice_cache.prepare(module.weight, module.weight_scale,
                                           start, end)

    def _get_scale_name(self, weights: List[Dict]):
        # `weight_scale_inv` for DS recipe and `weight_scale` for ModelOpt recipe.
        # Actually they hold identical values of data_amax / 448.
        for w in weights:
            if "weight_scale_inv" in w:
                return "weight_scale_inv"
        return "weight_scale"

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        super().load_weights_vanilla(
            module, weights, allow_partial_loading=allow_partial_loading)

        scale_name = self._get_scale_name(weights)
        if scale_name in weights[0]:
            full_weight_scale = weights[0][scale_name]
            # modelopt fp8_pb_wo can have 2 extra singleton dimensions
            if full_weight_scale.dim() == 4:
                full_weight_scale = full_weight_scale.squeeze(1).squeeze(-1)

            weight_scale = module.load_shard(full_weight_scale, scale_span=128)
            copy_weight(module.weight_scale, weight_scale)
        if "input_scale" in weights[0]:
            copy_weight(module.input_scale, weights[0]["input_scale"])
            module.inv_input_scale.data = 1.0 / module.input_scale

    def remap_fused_shard_indices_by_divisible_factor(self, mapping: Dict,
                                                      divisible_factor: int):
        """
        Remap fused weight shard indices to scale coordinates by dividing by divisible_factor.

        Args:
            mapping: Dict of {shard_key: (offset, size)} in weight coordinates
            divisible_factor: Block size (e.g., 128 for block-scale quantization)

        Returns:
            Dict of {shard_key: (scale_offset, scale_size)} in scale coordinates
        """
        result = {}
        for key, (offset, size) in mapping.items():
            scale_offset = math.ceil(offset / divisible_factor)
            scale_size = math.ceil(size / divisible_factor)
            result[key] = (scale_offset, scale_size)
        return result

    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        super().load_weights_fused_qkv_linear(
            module, weights, allow_partial_loading=allow_partial_loading)

        scale_name = self._get_scale_name(weights)
        # modelopt fp8_pb_wo can have 2 extra singleton dimensions
        full_scales = [
            w[scale_name] if scale_name in w else None for w in weights[:3]
        ]
        full_scales_squeezed = [
            s.squeeze(1).squeeze(-1) if s is not None and s.dim() == 4 else s
            for s in full_scales
        ]

        scales = [
            module.load_shard(s, scale_span=128, name=name)
            if s is not None else None
            for s, name in zip(full_scales_squeezed, ('q', 'k', 'v'))
        ]
        processed_mapping = self.remap_fused_shard_indices_by_divisible_factor(
            module.fused_weight_shard_indices_mapping, 128)
        for shard_key, scale in zip(processed_mapping.keys(), scales):
            if scale is not None:
                shard_offset, shard_size = processed_mapping[shard_key]
                copy_weight_shard(module.weight_scale, scale, shard_offset,
                                  shard_size)

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        super().load_weights_fused_gate_up_linear(
            module, weights, allow_partial_loading=allow_partial_loading)

        scale_name = self._get_scale_name(weights)
        full_scales = [
            w[scale_name] if scale_name in w else None for w in weights[:2]
        ]
        full_scales_squeezed = [
            s.squeeze(1).squeeze(-1) if s is not None and s.dim() == 4 else s
            for s in full_scales
        ]
        scales = [
            module.load_shard(s, scale_span=128, name=name)
            if s is not None else None
            for s, name in zip(full_scales_squeezed, ('gate', 'up'))
        ]

        processed_mapping = self.remap_fused_shard_indices_by_divisible_factor(
            module.fused_weight_shard_indices_mapping, 128)
        for shard_key, scale in zip(processed_mapping.keys(), scales):
            if scale is not None:
                shard_offset, shard_size = processed_mapping[shard_key]
                copy_weight_shard(module.weight_scale, scale, shard_offset,
                                  shard_size)

    def transform_weights(self, module: Linear) -> None:
        super().transform_weights(module)
        if _fp8_block_scales_uses_cute_dsl_sm107(module):
            weight, weight_scale = resmooth_to_fp8_e8m0(module.weight,
                                                        module.weight_scale)
            if _uses_fp8_small_m_gemm(module):
                _set_weight_scale_block128(module, weight_scale)
            transformed_scale = transform_k128_scales_to_cutedsl_mxfp8_layout(
                weight_scale, mn=weight.shape[0], k=weight.shape[1])
            replace_parameter_and_save_metadata(
                module, "weight", nn.Parameter(weight, requires_grad=False),
                module.rebuild_tensor_metadata)
            replace_parameter_and_save_metadata(
                module, "weight_scale",
                nn.Parameter(transformed_scale, requires_grad=False),
                module.rebuild_tensor_metadata)
            return
        use_deep_gemm_layout = (
            is_sm_100f() and not (module.use_cute_dsl_blockscaling_mm
                                  or module.disable_deep_gemm)) or is_sm_120f()
        use_indexer_q_cutedsl_layout = (use_deep_gemm_layout and getattr(
            module, "use_indexer_q_cutedsl_fusion", False))
        # Consumers that read UE8M0 scales from the FP32 K128 layout (e.g. the
        # fused shared FC12 kernel) ask for the rounding alone.
        round_to_ue8m0 = getattr(module, "round_block_scales_to_ue8m0", False)
        if not (use_deep_gemm_layout or use_indexer_q_cutedsl_layout
                or round_to_ue8m0):
            return
        weight, weight_scale = resmooth_to_fp8_e8m0(module.weight,
                                                    module.weight_scale)
        if use_deep_gemm_layout and _uses_fp8_small_m_gemm(module):
            # The small-M kernel reads the power-of-two 128x128 scales as FP32.
            _set_weight_scale_block128(module, weight_scale)

        if use_indexer_q_cutedsl_layout:
            # Native SM100 MXF8 MMA consumes one scale per 32 K values.
            # The checkpoint/production quantization contract remains
            # 128x128: expand each row block and repeat each K scale four
            # times, then materialize CUTLASS/CuTe's 128x4 swizzle once at
            # weight-load time.
            n = weight.shape[0]
            scale_cutedsl = weight_scale.repeat_interleave(128, dim=0)[:n]
            scale_cutedsl = scale_cutedsl.repeat_interleave(4, dim=1)
            scale_cutedsl = torch.ops.trtllm.block_scale_interleave(
                scale_cutedsl.to(torch.float8_e8m0fnu).view(torch.uint8))
            module.register_buffer(
                "indexer_q_weight_scale_cutedsl",
                scale_cutedsl,
                persistent=False,
            )
            module.register_buffer(
                "indexer_q_alpha_cutedsl",
                torch.ones((1, ), dtype=torch.float32, device=weight.device),
                persistent=False,
            )

        if use_deep_gemm_layout:
            transformed_scale = transform_sf_into_required_layout(
                weight_scale,
                mn=weight.shape[0],
                k=weight.shape[1],
                recipe=(1, 128, 128),
                is_sfa=False)
            replace_parameter_and_save_metadata(
                module, "weight", nn.Parameter(weight, requires_grad=False),
                module.rebuild_tensor_metadata)
            replace_parameter_and_save_metadata(
                module, "weight_scale",
                nn.Parameter(transformed_scale, requires_grad=False),
                module.rebuild_tensor_metadata)
            # On SM107 the low-M GEMM's limits are cross-overs with the CuTe
            # MXFP8 GEMM, not with fp8_swap_ab_gemm, which this layout runs.
            if get_sm_version() != 107:
                module.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange.for_weight(
                    *weight.shape)
        elif round_to_ue8m0:
            # Same FP32 K128 layout; the rounded tensors may live on another device.
            replace_parameter_and_save_metadata(
                module, "weight", nn.Parameter(weight, requires_grad=False),
                module.rebuild_tensor_metadata)
            replace_parameter_and_save_metadata(
                module, "weight_scale",
                nn.Parameter(weight_scale, requires_grad=False),
                module.rebuild_tensor_metadata)


class NVFP4LinearMethod(LinearMethodBase):

    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = True
    quantizes_nvfp4_activations: ClassVar[bool] = True
    supports_dynamic_activation_quantization: ClassVar[bool] = True
    # Scale block widths this method can consume: the W4A4 GEMMs are
    # hardware-bound to 16; the weight-only subclass widens this.
    supported_scaling_vector_sizes: ClassVar[tuple[int, ...]] = (
        fp4_utils.NVFP4_SF_VEC_SIZE, )

    # Temporary workaround which will be resolved by TRTLLM-11958
    # When True, use tunable_fp4_quantize (AutoTuner selects TRTLLM vs
    # FlashInfer). Visual gen pipelines set this to True before model
    # construction; LLM paths leave it False to avoid host overhead.
    use_tunable_quantize: bool = False

    def get_tp_alignment(self, tp_mode, quant_config=None):
        # 32-element alignment for both modes. ROW shards in_features which
        # is packed 2:1, so 32 → 16 packed, meeting GEMM col_alignment=16.
        # COLUMN must also be 32 because column output feeds row input, and
        # row's packed weight K dimension needs 16-alignment.
        return 32

    def resolve_scaling_vector_size(self, module: Linear) -> int:
        """Scale block width for ``module``, validated against this method."""
        size = fp4_utils.nvfp4_scaling_vector_size(module.quant_config)
        if size not in self.supported_scaling_vector_sizes:
            raise ValueError(
                f"{type(self).__name__} supports NVFP4 scale blocks of "
                f"{self.supported_scaling_vector_sizes} elements, but the "
                f"checkpoint declares group_size={size}")
        return size

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        module.scaling_vector_size = self.resolve_scaling_vector_size(module)
        assert in_features % module.scaling_vector_size == 0, f"in_features {in_features} must be divisible by scaling_vector_size {module.scaling_vector_size}"

        # Quantized weights
        module.weight = Parameter(torch.empty([out_features, in_features // 2],
                                              dtype=fp4_utils.float4_e2m1x2),
                                  requires_grad=False)

        # FP8 per-block scaling factors. dtype must be aligned with SF_DTYPE
        # Padding is required. See computeSFSize in quantization.h
        nrows = fp4_utils.pad_up(out_features, 128)
        ncols = fp4_utils.pad_up(in_features // module.scaling_vector_size, 4)
        module.weight_scale = Parameter(torch.empty(
            [nrows * ncols], dtype=fp4_utils.float4_sf_dtype),
                                        requires_grad=False)

        # FP32 per-tensor global scaling factor = 448*6/amax_input
        module.input_scale = Parameter(torch.empty([1], dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.empty([1],
                                                       dtype=torch.float32),
                                           requires_grad=False)

        # (amax_input * amax_weight) / (448*6 * 448*6)
        module.alpha = Parameter(torch.empty([1], dtype=torch.float32),
                                 requires_grad=False)

        # Global weight scale: amax_weight / (448*6)
        # Used for dynamic activation quantization to compute alpha at runtime
        module.weight_scale_2 = Parameter(torch.empty([1], dtype=torch.float32),
                                          requires_grad=False)

        # K, V scales for NVFP4 KV cache
        module.kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                     requires_grad=False)
        # Inverse K, V scales for NVFP4 KV cache
        module.inv_kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                         requires_grad=False)

        # NOTE: Not in all linear we have this tensor - pre_quant_scale is computed as an average and merged with the
        # LayerNorm for QKV and Gate/Up projection layers when possible. we can see the tensor only for o_proj and down_proj
        module.pre_quant_scale = None
        module._nvfp4_weight_scale_calibrated = False
        module._nvfp4_weight_scale_2_calibrated = False
        module._nvfp4_input_scale_calibrated = False

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def _input_prepare(self, module: Linear, input: torch.Tensor):
        """Quantize input tensor to FP4 format.

        Args:
            module: Linear module with quantization parameters
            input: Input tensor (may be pre-quantized Fp4QuantizedTensor, tuple, or regular tensor)

        Returns:
            Tuple of (act_fp4, act_sf, alpha) - quantized activation, per-block scales, and alpha
        """
        if isinstance(input, Fp4QuantizedTensor):
            if input.reciprocal_scale is not None:
                if module.pre_quant_scale is not None:
                    raise RuntimeError(
                        "Received pre-quantized FP4 input with reciprocal_scale for a layer with pre_quant_scale."
                    )
                alpha = input.reciprocal_scale * module.weight_scale_2
                return input.fp4_tensor, input.scaling_factor, alpha
            # Input is already quantized - this should not happen if pre_quant_scale exists
            if module.pre_quant_scale is not None or module.force_dynamic_quantization:
                raise RuntimeError(
                    "Received pre-quantized FP4 input for a layer that must quantize activations locally "
                    "(pre_quant_scale is set or dynamic quantization is forced). "
                    "This indicates FP4 output was not disabled in the previous layer."
                )
            return input.fp4_tensor, input.scaling_factor, module.alpha
        elif isinstance(input, tuple):
            # Input is a tuple of (fp4_tensor, scaling_factor)
            if module.pre_quant_scale is not None or module.force_dynamic_quantization:
                raise RuntimeError(
                    "Received pre-quantized FP4 tuple input for a layer that must quantize activations locally "
                    "(pre_quant_scale is set or dynamic quantization is forced). "
                    "This indicates FP4 output was not disabled in the previous layer."
                )
            return input[0], input[1], module.alpha
        else:
            # Input is a regular tensor - apply pre_quant_scale if it exists (for NVFP4_AWQ)
            if module.pre_quant_scale is not None:
                assert input.dtype == module.pre_quant_scale.dtype, "Input dtype and pre_quant_scale dtype must match"
                input = input * module.pre_quant_scale

            # Dynamic vs static quantization
            if module.input_scale is None or module.force_dynamic_quantization:
                # Dynamic mode: compute input_scale and alpha from current input
                FP8_MAX, E2M1_MAX = 448.0, 6.0
                amax_input = torch.amax(torch.abs(input)).float()
                input_scale = FP8_MAX * E2M1_MAX / amax_input
                alpha = (amax_input /
                         (FP8_MAX * E2M1_MAX)) * module.weight_scale_2
            else:
                # Static mode: use pre-computed values
                input_scale = module.input_scale
                alpha = module.alpha

            if NVFP4LinearMethod.use_tunable_quantize:
                act_fp4, act_sf = torch.ops.trtllm.tunable_fp4_quantize(
                    input, input_scale, module.scaling_vector_size, False)
            else:
                act_fp4, act_sf = torch.ops.trtllm.fp4_quantize(
                    input, input_scale, module.scaling_vector_size, False)
            return act_fp4, act_sf, alpha

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden).
        # GEMM requires 2D. Fp4QuantizedTensor from fused LayerNorm paths may
        # arrive as 3D [B, S, D/8] — flatten fp4_tensor and restore after.
        original_shape = None
        if isinstance(input, Fp4QuantizedTensor) and input.fp4_tensor.dim() > 2:
            original_shape = input.fp4_tensor.shape
            input = Fp4QuantizedTensor(
                input.fp4_tensor.reshape(-1, input.fp4_tensor.shape[-1]),
                input.scaling_factor,
                input.is_sf_swizzled,
                unquantized_hidden_states=input.unquantized_hidden_states,
                reciprocal_scale=input.reciprocal_scale,
            )
        elif not isinstance(input,
                            (tuple, Fp4QuantizedTensor)) and input.dim() > 2:
            original_shape = input.shape
            input = input.reshape(-1, input.shape[-1])

        act_fp4, act_sf, alpha = self._input_prepare(module, input)

        # Use unified interface - supports CUTLASS, cuBLASLt, CuteDSL
        # Convert list to comma-separated string for torch.compile compatibility
        use_marlin = _uses_marlin_nvfp4_backend(module)
        allowed_backends_str = ('marlin' if use_marlin else ','.join(
            module.nvfp4_allowed_backends))
        output_buffer_kind = (
            int(BufferKind.NCCL_WINDOW)
            if self.supports_nccl_symmetric_memory_window_output
            and module.all_reduce is not None
            and module.all_reduce.uses_nccl_symmetric_memory_window() else int(
                BufferKind.DEFAULT))
        group = (module.mapping.tp_group
                 if output_buffer_kind == int(BufferKind.NCCL_WINDOW)
                 and module.mapping is not None else None)
        # Fuse bias inside the GEMM op when N is unpadded and the output is a
        # plain buffer; otherwise fall back to post-op `out + bias` below.
        fuse_bias_in_gemm = (bias is not None and not use_marlin
                             and output_buffer_kind == int(BufferKind.DEFAULT)
                             and module.weight.shape[0] == module.out_features)
        output = torch.ops.trtllm.nvfp4_gemm(
            act_fp4,
            module.weight,
            act_sf,
            module.weight_scale,
            alpha,
            module.dtype,
            output_buffer_kind=output_buffer_kind,
            allowed_backends=allowed_backends_str,
            group=group,
            bias=bias if fuse_bias_in_gemm else None)
        # Take the dim of out_features if padded. Make sure the output is contiguous
        if output.shape[-1] > module.out_features:
            output = output[..., :module.out_features].contiguous()

        if original_shape is not None:
            output = output.reshape(*original_shape[:-1], output.shape[-1])

        if bias is not None and not fuse_bias_in_gemm:
            output = output + bias
        return output

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int]):
        act_fp4, act_sf, alpha = self._input_prepare(module, input)
        runner = getattr(module, '_fp4_gemm_allreduce_runner', None)
        prepared_token = (runner._prepared_token if runner is not None
                          and runner._prepared_token is not None else -1)
        output = torch.ops.trtllm.nvfp4_gemm_allreduce(
            act_fp4, module.weight, act_sf, module.weight_scale, alpha,
            module.dtype, tp_rank, tp_group, prepared_token)
        # Take the dim of out_features if padded. Make sure the output is contiguous
        if output.shape[-1] > module.out_features:
            output = output[..., :module.out_features].contiguous()

        if bias is not None:
            output = output + bias
        return output

    def load_kv_scales(self, weights: List[Dict]):
        k_scale, v_scale = [], []
        for w in weights:
            if "k_scale" in w:
                k_scale.append(w["k_scale"][...].reshape([]))
            if "v_scale" in w:
                v_scale.append(w["v_scale"][...].reshape([]))
        return k_scale, v_scale

    def _requires_static_input_scale(self, module: Linear) -> bool:
        """Return whether this layer requires a static calibrated input_scale."""
        if getattr(module, "input_scale", None) is None:
            return False
        return not (self.supports_dynamic_activation_quantization
                    and getattr(module, "force_dynamic_quantization", False))

    def _missing_input_scale_error(self) -> ValueError:
        if self.supports_dynamic_activation_quantization:
            return ValueError(
                "Missing NVFP4 'input_scale' for static activation "
                "quantization. Provide 'input_scale' in the checkpoint or "
                "set force_dynamic_quantization=True. If "
                "force_dynamic_quantization=True is already set, this "
                "layer's constructor does not pass it to Linear.")
        return ValueError(
            f"Missing NVFP4 'input_scale' for {type(self).__name__}, which "
            "requires static activation quantization and does not support "
            "force_dynamic_quantization=True.")

    @staticmethod
    def _check_scale_consistency(scales: list[torch.Tensor],
                                 name: str) -> torch.Tensor:
        if len(scales) == 1:
            return scales[0]
        ref = scales[0].float()
        for scale in scales[1:]:
            if not torch.allclose(
                    ref, scale.to(device=ref.device, dtype=torch.float32)):
                raise ValueError(f"{name} mismatch across shards: {scales}")
        return scales[0]

    @staticmethod
    def _read_scalar_scales(
            weights: list[dict]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        input_scales = [
            w["input_scale"][...].reshape([]) for w in weights
            if "input_scale" in w
        ]
        weight_scale_2s = [
            w["weight_scale_2"][...].reshape([]) for w in weights
            if "weight_scale_2" in w
        ]
        return input_scales, weight_scale_2s

    def _validate_full_load_weights(
        self,
        module: Linear,
        weights: list[dict],
        shard_keys: list[str] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Validate a full load and keep one shared scalar per scale."""
        if shard_keys is not None:
            if len(weights) < len(shard_keys):
                raise ValueError(
                    f"Expected at least {len(shard_keys)} weight dicts for "
                    f"shards {list(shard_keys)}, got {len(weights)}.")
            shard_weights = weights[:len(shard_keys)]
            missing_ws = [
                key for key, w in zip(shard_keys, shard_weights)
                if "weight_scale" not in w
            ]
            if missing_ws:
                raise ValueError(
                    f"Missing NVFP4 'weight_scale' for shards {missing_ws}.")
        else:
            if not weights or "weight_scale" not in weights[0]:
                raise ValueError("Missing NVFP4 'weight_scale'.")
            shard_weights = weights[:1]

        input_scales, weight_scale_2s = self._read_scalar_scales(shard_weights)
        if not weight_scale_2s:
            raise ValueError("Missing NVFP4 'weight_scale_2'.")
        if not input_scales and self._requires_static_input_scale(module):
            raise self._missing_input_scale_error()
        if input_scales:
            self._check_scale_consistency(input_scales, "input_scale")
        self._check_scale_consistency(weight_scale_2s, "weight_scale_2")
        return input_scales[:1], weight_scale_2s[:1]

    def _validate_fused_weight_scales(
            self, module: Linear) -> list[torch.Tensor] | None:
        weight_mode = module.weights_loading_config.weight_mode
        staged = getattr(module, "tmp_nvfp4_weight_scales", {})
        block_calibrated = getattr(
            module,
            "_nvfp4_weight_scale_calibrated",
            not hasattr(module, "weight_scale"),
        )
        if not staged:
            if not block_calibrated:
                raise ValueError(f"Missing NVFP4 'weight_scale' for shards "
                                 f"{list(weight_mode.shard_keys)}.")
            return None
        missing = [key for key in weight_mode.shard_keys if key not in staged]
        if missing:
            raise ValueError(
                f"Incomplete NVFP4 'weight_scale' shards; missing {missing}.")
        return [staged[key] for key in weight_mode.shard_keys]

    def load_weight_scales(
        self,
        module: Linear,
        weights: list[dict],
        shard_keys: list[str] | None = None,
        validated_scales: tuple[list[torch.Tensor], list[torch.Tensor]]
        | None = None,
        allow_partial_loading: bool = False,
    ) -> None:
        """Load vanilla block scales live or stage fused block scales, and accumulate scalar scales."""
        if validated_scales is None:
            new_input_scales, new_weight_scale_2s = self._read_scalar_scales(
                weights)
        else:
            self._cleanup_nvfp4_tmp_attrs(module)
            new_input_scales, new_weight_scale_2s = validated_scales

        device = torch.device("cuda")

        scale_span = (module.scaling_vector_size
                      if module.tp_mode == TensorParallelMode.ROW else 1)
        loaded_scales: dict[str, torch.Tensor] = {}
        # Per-shard weight_scale: load, TP-shard, store in tmp dict keyed by shard
        if shard_keys is not None:
            for shard_key, w in zip(shard_keys, weights):
                if "weight_scale" in w:
                    ws = module.load_shard(w["weight_scale"],
                                           device=device,
                                           scale_span=scale_span,
                                           name=shard_key).contiguous()
                    assert ws.dtype == torch.float8_e4m3fn
                    if allow_partial_loading:
                        ws = ws.clone()
                    loaded_scales[shard_key] = ws.view(
                        fp4_utils.float4_sf_dtype)
        else:
            # Vanilla: single weight_scale, load + interleave directly
            w = weights[0]
            if "weight_scale" in w:
                ws = module.load_shard(w["weight_scale"],
                                       device=device,
                                       scale_span=scale_span).contiguous()
                ws = ws.view(fp4_utils.float4_sf_dtype)
                ws = torch.ops.trtllm.block_scale_interleave(ws)
                copy_weight(module.weight_scale, ws)
                module._nvfp4_weight_scale_calibrated = True

        if loaded_scales:
            if not hasattr(module, "tmp_nvfp4_weight_scales"):
                module.tmp_nvfp4_weight_scales = {}
            module.tmp_nvfp4_weight_scales.update(loaded_scales)
        if new_input_scales:
            if not hasattr(module, "tmp_nvfp4_input_scales_list"):
                module.tmp_nvfp4_input_scales_list = []
            module.tmp_nvfp4_input_scales_list.extend(
                scale.clone() if allow_partial_loading else scale
                for scale in new_input_scales)
        if new_weight_scale_2s:
            if not hasattr(module, "tmp_nvfp4_weight_scale_2_list"):
                module.tmp_nvfp4_weight_scale_2_list = []
            module.tmp_nvfp4_weight_scale_2_list.extend(
                scale.clone() if allow_partial_loading else scale
                for scale in new_weight_scale_2s)

    def _finalize_nvfp4_scales(
        self, module: Linear
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Finalize accumulated NVFP4 scalar scales after all partial loads.

        Verifies required scales are present and consistent across shards, then
        computes ``(input_scale, weight_scale_2, alpha)``.

        Returns:
            ``(input_scale, weight_scale_2, alpha)`` to apply via
            ``_apply_nvfp4_scales``, or ``(None, None, None)`` for a calibrated
            no-op finalize when no new scalar scales were loaded.

        Raises:
            ValueError: If required scales are missing, unpaired, or mismatched
                across shards.
        """
        input_scale_list = getattr(module, "tmp_nvfp4_input_scales_list", [])
        weight_scale_2_list = getattr(module, "tmp_nvfp4_weight_scale_2_list",
                                      [])
        requires_static = self._requires_static_input_scale(module)
        has_ws2 = getattr(module, "_nvfp4_weight_scale_2_calibrated", False)
        has_static = getattr(module, "_nvfp4_input_scale_calibrated", False)

        if not input_scale_list and not weight_scale_2_list:
            if not has_ws2:
                raise ValueError(
                    "Missing NVFP4 'weight_scale_2' before finalizing layer.")
            if requires_static and not has_static:
                raise self._missing_input_scale_error()
            return None, None, None

        if input_scale_list and not weight_scale_2_list:
            raise ValueError(
                "Received NVFP4 'input_scale' without 'weight_scale_2'; "
                "provide both scales together.")

        if weight_scale_2_list and not input_scale_list and requires_static:
            raise self._missing_input_scale_error()

        input_scale = (self._check_scale_consistency(
            input_scale_list, "input_scale") if input_scale_list else None)
        weight_scale_2 = self._check_scale_consistency(weight_scale_2_list,
                                                       "weight_scale_2")

        # Compute scaling factor and alpha required by GEMM kernels
        # For dynamic activation quantization, input_scale may be None (computed at runtime)
        if input_scale is not None:
            alpha = input_scale.float() * weight_scale_2.float()
            # modelopt ckpt stores amax/(448*6), convert to (448*6)/amax
            input_scale = 1.0 / input_scale
        else:
            # Dynamic mode: input_scale and alpha computed at runtime
            alpha = None

        return input_scale, weight_scale_2.float(), alpha

    def _apply_nvfp4_scales(
        self,
        module: Linear,
        input_scale: torch.Tensor | None,
        weight_scale_2: torch.Tensor | None,
        alpha: torch.Tensor | None,
    ) -> None:
        # For dynamic activation quantization, input_scale and alpha are computed at runtime.
        # The destination checks cover weight-only subclasses (W4A16 / Marlin), which leave
        # input_scale / inv_input_scale / alpha as None in create_weights: a checkpoint may
        # still carry activation scales, but they are meaningless for a high-precision
        # activation path, so drop them instead of copying into a missing Parameter.
        if input_scale is not None and module.input_scale is not None:
            copy_weight(module.input_scale, input_scale)
            if getattr(module, "inv_input_scale", None) is not None:
                E2M1_MAX = 6.0
                copy_weight(module.inv_input_scale,
                            module.input_scale / E2M1_MAX)
        if alpha is not None and module.alpha is not None:
            copy_weight(module.alpha, alpha)
            module.scalar_alpha = alpha.item()
        if (input_scale is not None and alpha is not None
                and module.input_scale is not None
                and module.alpha is not None):
            module._nvfp4_input_scale_calibrated = True
        if weight_scale_2 is not None:
            copy_weight(module.weight_scale_2, weight_scale_2)
            module._nvfp4_weight_scale_2_calibrated = True

    @staticmethod
    def _cleanup_nvfp4_tmp_attrs(module: Linear) -> None:
        """Discard staged tensors after finalization or before a new load."""
        attrs = (
            "tmp_nvfp4_weight_scales",
            "tmp_nvfp4_input_scales_list",
            "tmp_nvfp4_weight_scale_2_list",
            "tmp_k_scales",
            "tmp_v_scales",
            "_nvfp4_pending_weight_shards",
        )
        for attr in attrs:
            if hasattr(module, attr):
                delattr(module, attr)

    def pre_reload_weights(self, module: Linear) -> None:
        rebuilt = set(module.rebuild_tensor_metadata.keys())
        super().pre_reload_weights(module)
        self._cleanup_nvfp4_tmp_attrs(module)
        if "weight_scale" in rebuilt:
            module._nvfp4_weight_scale_calibrated = False
        if "weight_scale_2" in rebuilt:
            module._nvfp4_weight_scale_2_calibrated = False
        if rebuilt & {"input_scale", "inv_input_scale", "alpha"}:
            module._nvfp4_input_scale_calibrated = False

    def process_weights_after_loading_vanilla(self, module: Linear) -> None:
        if not getattr(module, "_nvfp4_weight_scale_calibrated",
                       not hasattr(module, "weight_scale")):
            raise ValueError(
                "Missing NVFP4 'weight_scale' before finalizing layer.")
        input_scale, weight_scale_2, alpha = self._finalize_nvfp4_scales(module)
        self._apply_nvfp4_scales(module, input_scale, weight_scale_2, alpha)
        self._cleanup_nvfp4_tmp_attrs(module)

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        validated_scales = None
        if not allow_partial_loading:
            validated_scales = self._validate_full_load_weights(module, weights)

        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        load_weights_vanilla_helper(module,
                                    weights,
                                    allow_partial_loading=allow_partial_loading,
                                    elm_packing=elm_packing)

        self.load_weight_scales(module,
                                weights,
                                validated_scales=validated_scales,
                                allow_partial_loading=allow_partial_loading)

        # Load pre_quant_scale if it exists (for NVFP4_AWQ)
        if "pre_quant_scale" in weights[0]:
            device = module.weight.device
            # scale_span is flipped because flip_tp=True
            act_scale_span = 1 if module.tp_mode == TensorParallelMode.ROW else 16
            pre_quant_scale = module.load_shard(
                weights[0]["pre_quant_scale"],
                # pre_quant_scale applies to activation as opposed to weight, so flip tp_mode the other way around
                flip_tp=True,
                device=device,
                scale_span=act_scale_span,
            )

            module.pre_quant_scale = Parameter(
                torch.ones((module.in_features, ), dtype=pre_quant_scale.dtype),
                requires_grad=False).to(device=device)

            copy_weight(module.pre_quant_scale, pre_quant_scale)

    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        weight_mode = module.weights_loading_config.weight_mode
        k_scale, v_scale = self.load_kv_scales(weights)
        validated_scales = None
        if not allow_partial_loading:
            validated_scales = self._validate_full_load_weights(
                module, weights, shard_keys=weight_mode.shard_keys)
            if (hasattr(module, "kv_scales")
                    and os.environ.get("TRTLLM_LOAD_KV_SCALES", "1") == "1"
                    and bool(k_scale) != bool(v_scale)):
                raise ValueError("k_scale and v_scale must be loaded together.")

        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module,
            weights,
            allow_partial_loading=allow_partial_loading,
            elm_packing=elm_packing)

        for shard_key, weight in zip(('q', 'k', 'v'),
                                     (q_weight, k_weight, v_weight)):
            if weight is not None:
                shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                    shard_key]
                copy_weight_shard(module.weight, weight, shard_offset,
                                  shard_size)

        self.load_weight_scales(module,
                                weights[:3],
                                shard_keys=weight_mode.shard_keys,
                                validated_scales=validated_scales,
                                allow_partial_loading=allow_partial_loading)

        if k_scale:
            if not hasattr(module, "tmp_k_scales"):
                module.tmp_k_scales = []
            module.tmp_k_scales.extend(
                scale.clone() if allow_partial_loading else scale
                for scale in k_scale)
        if v_scale:
            if not hasattr(module, "tmp_v_scales"):
                module.tmp_v_scales = []
            module.tmp_v_scales.extend(
                scale.clone() if allow_partial_loading else scale
                for scale in v_scale)

    def process_weights_after_loading_fused_qkv_linear(self, module: Linear):
        ordered_scales = self._validate_fused_weight_scales(module)
        input_scale, weight_scale_2, alpha = self._finalize_nvfp4_scales(module)
        k_scales = getattr(module, "tmp_k_scales", [])
        v_scales = getattr(module, "tmp_v_scales", [])
        if (hasattr(module, "kv_scales")
                and os.environ.get("TRTLLM_LOAD_KV_SCALES", "1") == "1"
                and bool(k_scales) != bool(v_scales)):
            raise ValueError("k_scale and v_scale must be loaded together.")

        if ordered_scales is not None:
            weight_scale = torch.cat(ordered_scales, 0)
            weight_scale = torch.ops.trtllm.block_scale_interleave(weight_scale)
            copy_weight(module.weight_scale, weight_scale)
            module._nvfp4_weight_scale_calibrated = True

        self._apply_nvfp4_scales(module, input_scale, weight_scale_2, alpha)
        _load_kv_cache_scales(module, k_scales, v_scales)

        self._cleanup_nvfp4_tmp_attrs(module)

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        weight_mode = module.weights_loading_config.weight_mode
        validated_scales = None
        if not allow_partial_loading:
            validated_scales = self._validate_full_load_weights(
                module, weights, shard_keys=weight_mode.shard_keys)

        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module,
            weights,
            allow_partial_loading=allow_partial_loading,
            elm_packing=elm_packing)

        self.load_weight_scales(module,
                                weights[:2],
                                shard_keys=weight_mode.shard_keys,
                                validated_scales=validated_scales,
                                allow_partial_loading=allow_partial_loading)

        interleave = self._uses_swiglu_layout(module)
        for key, weight in zip(("gate", "up"), (gate_weight, up_weight)):
            if weight is None:
                continue
            if interleave:
                # The live tensor contains alternating up and gate blocks.
                # Own partial shards because the sender can reuse the IPC buffer.
                if not hasattr(module, "_nvfp4_pending_weight_shards"):
                    module._nvfp4_pending_weight_shards = {}
                module._nvfp4_pending_weight_shards[key] = (
                    weight.clone() if allow_partial_loading else weight)
            else:
                offset, size = module.fused_weight_shard_indices_mapping[key]
                copy_weight_shard(module.weight, weight, offset, size)

        # Load pre_quant_scale if it exists (for NVFP4_AWQ)
        # NOTE: pre_quant_scale is the same for gate and up since modelopt checks which layer shared the same input
        if "pre_quant_scale" in weights[0]:
            device = torch.device("cuda")
            act_scale_span = 1 if module.tp_mode == TensorParallelMode.ROW else 16
            pre_quant_scale = module.load_shard(
                weights[0]["pre_quant_scale"],
                # pre_quant_scale applies to activation as opposed to weight, so flip tp_mode the other way around
                flip_tp=True,
                device=module.weight.device,
                scale_span=act_scale_span,
            )

            module.pre_quant_scale = Parameter(
                torch.ones((module.in_features, ), dtype=pre_quant_scale.dtype),
                requires_grad=False).to(device=device)

            copy_weight(module.pre_quant_scale, pre_quant_scale)

    # The CuteDSL SwiGLU kernel expects weights arranged as interleaved
    # (up, gate) blocks of 64 rows: [up_0 | gate_0 | up_1 | gate_1 | ...].
    _SWIGLU_GROUP_SIZE = 64

    @classmethod
    def _uses_swiglu_layout(cls, module: Linear) -> bool:
        return (module.can_use_cute_dsl_nvfp4_swiglu_blackwell()
                and module.out_features % (2 * cls._SWIGLU_GROUP_SIZE) == 0)

    @classmethod
    def _interleave_swiglu(cls, gate: torch.Tensor,
                           up: torch.Tensor) -> torch.Tensor:
        """Alternate groups of 64 rows in the order up, gate."""
        shape = (-1, cls._SWIGLU_GROUP_SIZE, gate.shape[1])
        return torch.stack((up.reshape(shape), gate.reshape(shape)),
                           dim=1).flatten(0, 2)

    def process_weights_after_loading_fused_gate_up_linear(
            self, module: Linear) -> None:
        ordered_scales = self._validate_fused_weight_scales(module)
        input_scale, weight_scale_2, alpha = self._finalize_nvfp4_scales(module)
        pending = getattr(module, "_nvfp4_pending_weight_shards", {})
        if pending:
            missing = [key for key in ("gate", "up") if key not in pending]
            if missing:
                raise ValueError(
                    "Incomplete gate/up weights for Blackwell NVFP4 SwiGLU "
                    f"interleaving; missing {missing}.")

        if ordered_scales is not None:
            # Reorder the logical rows before the kernel pads and swizzles them.
            if self._uses_swiglu_layout(module):
                weight_scale = self._interleave_swiglu(*ordered_scales)
            else:
                weight_scale = torch.cat(ordered_scales, 0)
            weight_scale = torch.ops.trtllm.block_scale_interleave(weight_scale)
            copy_weight(module.weight_scale, weight_scale)
            module._nvfp4_weight_scale_calibrated = True

        if pending:
            weight = self._interleave_swiglu(pending["gate"], pending["up"])
            copy_weight(module.weight, weight)
        self._apply_nvfp4_scales(module, input_scale, weight_scale_2, alpha)
        self._cleanup_nvfp4_tmp_attrs(module)

    def transform_weights(self, module: Linear) -> None:
        """Pad weight and weight_scale tensors to meet torch trtllm NVFP4 GEMM alignment requirements."""
        super().transform_weights(module)
        row_alignment, col_alignment = 32, 16
        row_pad_size = (row_alignment - module.weight.size(0)) % row_alignment
        col_pad_size = (col_alignment - module.weight.size(1)) % col_alignment
        if row_pad_size != 0 or col_pad_size != 0:
            padded_weight = Parameter(F.pad(module.weight,
                                            (0, col_pad_size, 0, row_pad_size),
                                            mode='constant',
                                            value=0),
                                      requires_grad=False)
            replace_parameter_and_save_metadata(module, "weight", padded_weight,
                                                module.rebuild_tensor_metadata)
            weight_col_size = module.weight.size(1)
            assert (
                weight_col_size * 2
            ) % module.scaling_vector_size == 0, f"weight column size after padding {weight_col_size} must be divisible by scaling_vector_size {module.scaling_vector_size}"
            scale_rows = fp4_utils.pad_up(module.out_features, 128)
            scale_cols = fp4_utils.pad_up(
                module.in_features // module.scaling_vector_size, 4)
            scale_pad_row = fp4_utils.pad_up(module.out_features + row_pad_size,
                                             128) - scale_rows
            # here one col_size of weight equals two linear in_features
            scale_pad_col = fp4_utils.pad_up(
                (module.in_features + (col_pad_size * 2)) //
                module.scaling_vector_size, 4) - scale_cols
            if scale_pad_row != 0 or scale_pad_col != 0:
                weight_scale_unswizzle = unswizzle_sf(
                    module.weight_scale.data, scale_rows,
                    scale_cols * module.scaling_vector_size,
                    module.scaling_vector_size)
                weight_scale_unswizzle_pad = F.pad(
                    weight_scale_unswizzle,
                    (0, scale_pad_col, 0, scale_pad_row),
                    mode='constant',
                    value=0)
                padded_weight_scale = Parameter(
                    torch.ops.trtllm.block_scale_interleave(
                        weight_scale_unswizzle_pad),
                    requires_grad=False)
                replace_parameter_and_save_metadata(
                    module, "weight_scale", padded_weight_scale,
                    module.rebuild_tensor_metadata)


class W4A16NVFP4LinearMethod(NVFP4LinearMethod):
    """W4A16 NVFP4 linear using on-the-fly weight dequantization.

    Dequantizing in software also admits the 32-element scale blocks that
    ModelOpt's ``nvfp4_*_weight_only`` recipes may export (``group_size=32``
    in hf_quant_config.json); the W4A4 GEMMs remain 16-only.
    """

    quantizes_nvfp4_activations: ClassVar[bool] = False
    supported_scaling_vector_sizes: ClassVar[tuple[int, ...]] = (
        fp4_utils.W4A16_NVFP4_LINEAR_SF_VEC_SIZES)

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        super().create_weights(module, in_features, out_features, bias, dtype)

        # W4A16 consumes high-precision activations, so there is no calibrated
        # activation scale. These must be None from create_weights onwards (not
        # merely left uninitialized): eligibility checks such as
        # ``is_static_nvfp4_input_eligible`` run right after create_weights,
        # before any weights are loaded, and read ``input_scale is not None``.
        # The parent's process_weights_after_loading_* skip scales whose
        # destination is None, so checkpoint-provided values are dropped here.
        module.input_scale = None
        module.inv_input_scale = None
        module.alpha = None

    def transform_weights(self, module: Linear) -> None:
        # Materialize the smaller linear scale view once for Triton dequantization.
        LinearMethodBase.transform_weights(self, module)
        self.cache_derived_state(module)

    def cache_derived_state(self, module: Linear) -> None:
        pad_rows = fp4_utils.pad_up(module.out_features, 128)
        pad_cols = fp4_utils.pad_up(
            module.in_features // module.scaling_vector_size, 4)
        scale_swizzled = module.weight_scale.data.view(
            fp4_utils.float4_sf_dtype).reshape(pad_rows, pad_cols)
        scale_linear = torch.ops.trtllm.block_scale_interleave_reverse(
            scale_swizzled).reshape(-1)
        buffer_name = "_w4a16_weight_scale_linear"
        if buffer_name in module._buffers:
            module._buffers[buffer_name] = scale_linear
        else:
            module.register_buffer(buffer_name, scale_linear, persistent=False)

    @staticmethod
    def _prepare_input(module: Linear, input: torch.Tensor):
        if isinstance(input, (Fp4QuantizedTensor, tuple)):
            raise RuntimeError(
                "W4A16NVFP4LinearMethod requires a high-precision input; "
                "disable upstream FP4 fusion")

        # create_weights leaves inv_input_scale None on this path, so an FP8
        # activation has no scale to dequantize it with. Reject it up front the
        # same way as a pre-quantized FP4 input.
        if input.dtype == torch.float8_e4m3fn:
            raise RuntimeError(
                "W4A16NVFP4LinearMethod requires a high-precision input; "
                "disable upstream FP8 attention output")

        original_shape = None
        if input.dim() > 2:
            original_shape = input.shape
            input = input.reshape(-1, input.shape[-1])

        if module.pre_quant_scale is not None:
            assert input.dtype == module.pre_quant_scale.dtype, \
                "Input dtype and pre_quant_scale dtype must match"
            input = input * module.pre_quant_scale
        return input, original_shape

    @staticmethod
    def _restore_output(output: torch.Tensor, original_shape,
                        bias: Optional[torch.Tensor]):
        if original_shape is not None:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        if bias is not None:
            output = output + bias
        return output

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        input, original_shape = self._prepare_input(module, input)
        from tensorrt_llm._torch.moe.fused_moe.triton_dequant_nvfp4 import \
            dequant_nvfp4_2d_triton
        weight_deq = dequant_nvfp4_2d_triton(
            module.weight.view(torch.uint8),
            module._w4a16_weight_scale_linear,
            module.weight_scale_2,
            target_dtype=module.dtype,
            sf_vec_size=module.scaling_vector_size,
        )

        if getattr(module, "use_custom_cublas_mm", False):
            output_buffer_kind = (
                int(BufferKind.NCCL_WINDOW)
                if self.supports_nccl_symmetric_memory_window_output
                and getattr(module, "all_reduce", None) is not None
                and module.all_reduce.uses_nccl_symmetric_memory_window() else
                int(BufferKind.DEFAULT))
            mapping = getattr(module, "mapping", None)
            group = (mapping.tp_group
                     if output_buffer_kind == int(BufferKind.NCCL_WINDOW)
                     and mapping is not None else None)
            output = torch.ops.trtllm.cublas_mm(
                input,
                weight_deq.t(),
                bias,
                out_dtype=None,
                output_buffer_kind=output_buffer_kind,
                group=group,
            )
        else:
            output = F.linear(input, weight_deq, bias)
        return self._restore_output(output, original_shape, bias=None)


class MarlinNVFP4LinearMethod(W4A16NVFP4LinearMethod):
    """W4A16 NVFP4 linear backed by Marlin."""

    # The Marlin NVFP4 kernel is written for 16-element scale blocks.
    supported_scaling_vector_sizes: ClassVar[tuple[int, ...]] = (
        fp4_utils.NVFP4_SF_VEC_SIZE, )

    # ``apply`` always allocates a plain output buffer (the Marlin GEMM has no
    # NCCL-window output path) and ``apply_linear_allreduce`` is unsupported, so
    # this must not inherit the True from NVFP4LinearMethod: Linear.forward reads
    # this ClassVar to take a zero-copy branch that assumes the GEMM wrote into
    # the symmetric-memory window.
    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = False

    def get_tp_alignment(self,
                         tp_mode: Optional[TensorParallelMode],
                         quant_config: Optional[QuantConfig] = None) -> int:
        # Same 32-element alignment as the parent NVFP4 path. The Marlin kernel
        # itself wants K%64 and N%128, but ``transform_weights`` pads the weight
        # and scales up to those bounds (and ``apply`` slices the N padding back
        # off), so the sharding constraint stays unchanged.
        return 32

    @staticmethod
    def is_supported(module: Linear) -> bool:
        sm_version = get_sm_version()
        block_width = fp4_utils.nvfp4_scaling_vector_size(module.quant_config)
        return ((89 <= sm_version < 100 or is_sm_120f(sm_version))
                and getattr(module, "dtype", None) == torch.bfloat16
                and not getattr(module, "use_fused_gemm_allreduce", False)
                and block_width
                in MarlinNVFP4LinearMethod.supported_scaling_vector_sizes
                and hasattr(torch.ops.trtllm, "marlin_nvfp4_gemm")
                and hasattr(torch.ops.trtllm, "gptq_marlin_repack"))

    @classmethod
    def is_enabled(cls, module: Linear) -> bool:
        """Apply the architecture policy on top of kernel capability."""
        if not cls.is_supported(module):
            return False
        sm_version = get_sm_version()
        return (is_sm_120f(sm_version)
                or "marlin" in getattr(module, "nvfp4_allowed_backends", ()))

    def transform_weights(self, module: Linear) -> None:
        from tensorrt_llm.quantization.utils import marlin_utils

        weight = module.weight.data
        weight_scale = module.weight_scale.data
        size_n = module.out_features
        size_k = module.in_features
        group_size = module.scaling_vector_size

        assert size_k % group_size == 0, (
            f"size_k {size_k} must be divisible by group_size {group_size}")

        size_k_pad = fp4_utils.pad_up(size_k, 64)
        size_n_pad = fp4_utils.pad_up(size_n, 128)
        num_groups = size_k // group_size
        scale_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
            weight_scale.view(size_n_pad, -1))
        scale_2d = scale_unswizzled[:size_n, :num_groups]

        if size_k_pad != size_k or size_n_pad != size_n:
            num_groups_pad = size_k_pad // group_size
            weight = F.pad(weight,
                           (0,
                            (size_k_pad - size_k) // 2, 0, size_n_pad - size_n))
            # Marlin's S0E5M3 fast dequantization requires a non-zero scale for
            # zero-weight K padding. 0x08 is the smallest normal E4M3 value.
            scale_2d = F.pad(scale_2d, (0, num_groups_pad - num_groups),
                             value=0x08)
            scale_2d = F.pad(scale_2d, (0, 0, 0, size_n_pad - size_n), value=0)

        qweight_int32 = weight.view(torch.int32).T.contiguous()
        perm = torch.empty(0, dtype=torch.int32, device=weight.device)
        marlin_weight = torch.ops.trtllm.gptq_marlin_repack(
            b_q_weight=qweight_int32,
            perm=perm,
            size_k=size_k_pad,
            size_n=size_n_pad,
            num_bits=4,
            is_a_8bit=False,
        )

        scale_2d = scale_2d.view(torch.float8_e4m3fn).T.contiguous()
        marlin_scale = marlin_utils.marlin_permute_scales(scale_2d.to(
            torch.half),
                                                          size_k_pad,
                                                          size_n_pad,
                                                          group_size=group_size)
        marlin_scale = marlin_utils.nvfp4_marlin_process_scales(marlin_scale)

        weight_scale_2 = module.weight_scale_2.data
        if (weight_scale_2.numel() == 0
                or not torch.isfinite(weight_scale_2).all()
                or weight_scale_2.item() == 0):
            weight_scale_2 = torch.tensor([1.0],
                                          dtype=torch.float32,
                                          device=weight.device)
        weight_global_scale = marlin_utils.nvfp4_marlin_process_global_scale(
            weight_scale_2.to(torch.bfloat16))

        module.weight = Parameter(marlin_weight, requires_grad=False)
        module.weight_scale = Parameter(marlin_scale, requires_grad=False)
        module.weight_global_scale = Parameter(weight_global_scale,
                                               requires_grad=False)
        self.cache_derived_state(module)

    def cache_derived_state(self, module: Linear) -> None:
        module._marlin_size_k = fp4_utils.pad_up(module.in_features, 64)
        module._marlin_size_n = fp4_utils.pad_up(module.out_features, 128)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        input, original_shape = self._prepare_input(module, input)
        size_k = module.in_features
        size_n = module.out_features
        size_k_pad = getattr(module, "_marlin_size_k", size_k)
        size_n_pad = getattr(module, "_marlin_size_n", size_n)

        input_bf16 = input.bfloat16()
        if size_k_pad != size_k:
            input_bf16 = F.pad(input_bf16, (0, size_k_pad - size_k))
        output = torch.ops.trtllm.marlin_nvfp4_gemm(
            input_bf16,
            module.weight,
            scale_a=None,
            scale_b=module.weight_scale,
            alpha=None,
            weight_global_scale=module.weight_global_scale,
            bias=None,
            out_dtype=module.dtype,
            size_n=size_n_pad,
            size_k=size_k_pad,
            output_buffer_kind=int(BufferKind.DEFAULT),
        )
        if size_n_pad != size_n:
            output = output[..., :size_n].contiguous()
        return self._restore_output(output, original_shape, bias)

    def apply_linear_allreduce(self, module: Linear, input: torch.Tensor,
                               bias: Optional[torch.Tensor], tp_rank: int,
                               tp_group: List[int]):
        raise RuntimeError(
            "MarlinNVFP4LinearMethod does not support apply_linear_allreduce")


class W4A8NVFP4FP8LinearMethod(LinearMethodBase):

    def get_tp_alignment(self, tp_mode, quant_config=None):
        # Same as NVFP4: 32-element alignment for both modes.
        return 32

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        module.epilogue_tile_m = 128
        module.scaling_vector_size = 32
        assert in_features % module.scaling_vector_size == 0, (
            f"in_features {in_features} must be divisible by scaling_vector_size {module.scaling_vector_size}"
        )

        # Quantized weights
        module.weight = Parameter(
            torch.empty([out_features, in_features // 2],
                        dtype=fp4_utils.float4_e2m1x2),
            requires_grad=False,
        )

        # FP8 per-block scaling factors. dtype must be aligned with SF_DTYPE
        # Padding is required. See computeSFSize in quantization.h
        nrows = fp4_utils.pad_up(out_features, 128)
        ncols = fp4_utils.pad_up(in_features // module.scaling_vector_size, 4)
        module.weight_scale = Parameter(torch.empty(
            [nrows * ncols], dtype=fp4_utils.float4_sf_dtype),
                                        requires_grad=False)

        # amax_input / 448
        module.input_scale = Parameter(torch.empty([1], dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.tensor(1.,
                                                        dtype=torch.float32),
                                           requires_grad=False)
        # amax_weight / 448
        module.weight_scale_2 = Parameter(torch.empty([1], dtype=torch.float32),
                                          requires_grad=False)
        # (amax_input * amax_weight) / (448 * 448)
        module.alpha = Parameter(torch.empty([1], dtype=torch.float32),
                                 requires_grad=False)

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        alpha = module.alpha
        if input.dtype != torch.float8_e4m3fn:
            if module.input_scale is not None and not module.force_dynamic_quantization:
                # Static quantization
                fp8_input, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                    input, module.input_scale)
            else:
                # Dynamic quantization
                fp8_input, input_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
                    input)
                alpha = module.weight_scale_2 * input_scale.to(torch.float32)

        else:
            fp8_input = input
        output = torch.ops.trtllm.fp4_fp8_gemm_trtllmgen(
            fp8_input, module.weight,
            module.weight_scale.view(dtype=torch.float8_e4m3fn), alpha,
            module.dtype)
        if bias is not None:
            output = output + bias
        return output

    def load_weight_scales(
        self,
        module: Linear,
        weights: List[Dict],
        shard_keys: Optional[List[str]] = None,
    ):
        # For concatenated weights (qkv_proj / up_gate_proj), the global scaling factors and input scaling factors should be shared.
        input_scale = None
        weight_scale_2 = None
        weight_scale = []

        device = torch.device("cuda")
        scale_span = 32 if module.tp_mode == TensorParallelMode.ROW else 1

        if shard_keys is not None:
            for shard_key, w in zip(shard_keys, weights):
                if "weight_scale" in w:
                    ws = module.load_shard(w["weight_scale"],
                                           device=device,
                                           scale_span=scale_span,
                                           name=shard_key).contiguous()
                    assert ws.dtype == torch.float8_e4m3fn
                    weight_scale.append(
                        ws.view(dtype=fp4_utils.float4_sf_dtype))
        else:
            for w in weights:
                if "weight_scale" in w:
                    ws = module.load_shard(w["weight_scale"],
                                           device=device,
                                           scale_span=scale_span).contiguous()
                    assert ws.dtype == torch.float8_e4m3fn
                    weight_scale.append(
                        ws.view(dtype=fp4_utils.float4_sf_dtype))

        for w in weights:
            if "input_scale" in w:
                if input_scale is None:
                    input_scale = w["input_scale"][...]
                else:
                    assert input_scale == w["input_scale"][
                        ...], "The input_scale should be same for all the weights"
            if "weight_scale_2" in w:
                if weight_scale_2 is None:
                    weight_scale_2 = w["weight_scale_2"][...]
                else:
                    assert weight_scale_2 == w["weight_scale_2"][...], (
                        f"The weight_scale_2 should be same for all the weights: {weight_scale_2} vs. {w['weight_scale_2']}"
                    )

        # TODO: ModelOpt's o_proj.weight_scale_2 is bfloat16, which should be float32
        input_scale = input_scale.to(torch.float32)
        weight_scale_2 = weight_scale_2.to(torch.float32)
        alpha = input_scale * weight_scale_2
        return input_scale, weight_scale, weight_scale_2, alpha

    def load_weights_vanilla(self, module: Linear, weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        # FIXME: this depends on the kernel internals
        load_weights_vanilla_helper(
            module,
            weights,
            lambda w: fp4_utils.shuffle_matrix_a(w, module.epilogue_tile_m),
            elm_packing=elm_packing)

        input_scale, weight_scale, weight_scale_2, alpha = self.load_weight_scales(
            module, weights)

        assert len(weights) == 1
        weight_scale = weight_scale[0]
        # Shuffle and Swizzle weight scale
        weight_scale = fp4_utils.shuffle_matrix_sf_a(weight_scale,
                                                     module.epilogue_tile_m,
                                                     module.scaling_vector_size)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.inv_input_scale, 1.0 / input_scale)
        copy_weight(module.weight_scale, weight_scale)
        copy_weight(module.weight_scale_2, weight_scale_2)
        copy_weight(module.alpha, alpha)

    def load_weights_fused_qkv_linear(self, module: Linear,
                                      weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, elm_packing=elm_packing)

        weight_mode = module.weights_loading_config.weight_mode
        input_scale, weight_scales, weight_scale_2, alpha = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        # Swizzle weight scales after concatenation
        weight_scale = torch.cat(weight_scales, 0)
        # Shuffle and Swizzle weight scale
        weight_scale = fp4_utils.shuffle_matrix_sf_a(weight_scale,
                                                     module.epilogue_tile_m,
                                                     module.scaling_vector_size)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.inv_input_scale, 1.0 / input_scale)
        copy_weight(module.weight_scale, weight_scale)
        copy_weight(module.weight_scale_2, weight_scale_2)
        copy_weight(module.alpha, alpha)

        fused_weight = torch.cat((q_weight, k_weight, v_weight))
        fused_weight = fp4_utils.shuffle_matrix_a(fused_weight,
                                                  module.epilogue_tile_m)
        copy_weight(module.weight, fused_weight)

    def load_weights_fused_gate_up_linear(self, module: Linear,
                                          weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, elm_packing=elm_packing)
        fused_weight = torch.cat((gate_weight, up_weight))
        fused_weight = fp4_utils.shuffle_matrix_a(fused_weight,
                                                  module.epilogue_tile_m)
        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        input_scale, weight_scales, weight_scale_2, alpha = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        # Swizzle weight scales after concatenation
        weight_scale = torch.cat(weight_scales, 0)
        # Shuffle and Swizzle weight scale
        weight_scale = fp4_utils.shuffle_matrix_sf_a(weight_scale,
                                                     module.epilogue_tile_m,
                                                     module.scaling_vector_size)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.inv_input_scale, 1.0 / input_scale)
        copy_weight(module.weight_scale, weight_scale)
        copy_weight(module.weight_scale_2, weight_scale_2)
        copy_weight(module.alpha, alpha)


class W4A8MXFP4FP8LinearMethod(LinearMethodBase):

    def get_tp_alignment(self, tp_mode, quant_config=None):
        # Same as NVFP4: 32-element alignment for both modes.
        return 32

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        module.scaling_vector_size = 32
        assert module.in_features % module.scaling_vector_size == 0, f"in_features {module.in_features} must be divisible by scaling_vector_size {module.scaling_vector_size}"
        # Quantized weights
        module.weight = Parameter(torch.empty(
            [module.out_features, module.in_features // 2],
            dtype=fp4_utils.float4_e2m1x2),
                                  requires_grad=False)

        # FP8 per-block scaling factors. dtype must be aligned with SF_DTYPE
        # Padding is required. See computeSFSize in quantization.h
        nrows = fp4_utils.pad_up(module.out_features, 128)
        ncols = fp4_utils.pad_up(
            module.in_features // module.scaling_vector_size, 4)
        module.weight_scale = Parameter(torch.empty(
            [nrows * ncols], dtype=fp4_utils.float4_sf_dtype),
                                        requires_grad=False)

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        fp8_input, input_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
            input)
        input_scale = input_scale.to(torch.float32)
        nrows = fp4_utils.pad_up(input.shape[0], 128)
        ncols = fp4_utils.pad_up(input.shape[1] // module.scaling_vector_size,
                                 4)
        # 01111111 is 2^(127 - 127) = 1 in E8M0
        module.fake_act_scale = torch.empty(
            [nrows * ncols], dtype=torch.uint8,
            device=fp8_input.device).fill_(127).view(fp4_utils.float4_sf_dtype)
        output = torch.ops.trtllm.w4a8_mxfp4_fp8_gemm(fp8_input, module.weight,
                                                      module.fake_act_scale,
                                                      module.weight_scale,
                                                      input_scale, module.dtype)
        if bias is not None:
            output = output + bias
        return output

    def load_weight_scales(self,
                           module: Linear,
                           weights: List[Dict],
                           shard_keys: Optional[List[str]] = None):
        weight_scale = []
        device = torch.device("cuda")
        scale_span = 32 if module.tp_mode == TensorParallelMode.ROW else 1

        if shard_keys is None:
            shard_keys = [None]
        for shard_key, w in zip(shard_keys, weights):
            if "weight_scale" in w:
                ws = module.load_shard(w["weight_scale"],
                                       device=device,
                                       scale_span=scale_span,
                                       name=shard_key).contiguous()
                assert ws.dtype == torch.uint8
                weight_scale.append(ws.view(fp4_utils.float4_sf_dtype))
        return weight_scale

    def load_weights_vanilla(self, module: Linear, weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        load_weights_vanilla_helper(module, weights, elm_packing=elm_packing)

        weight_scale = self.load_weight_scales(module, weights)
        assert len(weights) == 1
        weight_scale = weight_scale[0]
        # Swizzle weight scale
        weight_scale = torch.ops.trtllm.block_scale_interleave(weight_scale)
        copy_weight(module.weight_scale, weight_scale)

    def load_weights_fused_qkv_linear(self, module: Linear,
                                      weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, elm_packing=elm_packing)
        fused_weight = torch.cat((q_weight, k_weight, v_weight))
        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scale = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        weight_scale = torch.cat(weight_scale, 0)
        weight_scale = torch.ops.trtllm.block_scale_interleave(weight_scale)
        copy_weight(module.weight_scale, weight_scale)

    def load_weights_fused_gate_up_linear(self, module: Linear,
                                          weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.ROW else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, elm_packing=elm_packing)
        fused_weight = torch.cat((gate_weight, up_weight))
        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scale = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        weight_scale = torch.cat(weight_scale, 0)
        weight_scale = torch.ops.trtllm.block_scale_interleave(weight_scale)
        copy_weight(module.weight_scale, weight_scale)


class WeightOnlyQuantLinearMethod(LinearMethodBase):

    def get_tp_alignment(self, tp_mode, quant_config=None):
        # preprocess_weights_for_mixed_gemm requires:
        # - ROW (in_features): % B_ROWS_PER_MMA (32 for INT4, 16 for INT8)
        # - COLUMN (out_features): % MMA_SHAPE_N (8)
        # COLUMN must also satisfy ROW of next layer in a column->row pipeline.
        if quant_config is not None and quant_config.layer_quant_mode.is_int4_weight_only(
        ):
            return 32
        else:
            return 16

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool,
                       dtype: torch.dtype) -> None:

        _, weight_id = get_weight_dtype_and_id(module)

        # Quantized weights (int4 weights are packed into int8)
        module.weight = Parameter(torch.empty(
            (in_features, out_features // weight_id), dtype=torch.int8),
                                  requires_grad=False)

        module.weight_scale = Parameter(torch.empty((out_features),
                                                    dtype=dtype),
                                        requires_grad=False)

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]) -> torch.Tensor:

        weight_dtype, _ = get_weight_dtype_and_id(module)
        bias = bias.contiguous() if bias is not None else None

        output = torch.ops.trtllm.weight_only_quant_gemm(
            input, module.weight, weight_dtype, module.weight_scale,
            module.dtype)

        if bias is not None:
            output = output + bias

        return output

    def load_weight_scales(
            self,
            module: Linear,
            weights: List[Dict],
            shard_keys: Optional[List[Optional[str]]] = None
    ) -> List[torch.Tensor]:
        device = torch.device("cuda")
        if shard_keys is None:
            shard_keys = [None]
        weight_scales = []
        for shard_key, w in zip(shard_keys, weights):
            ws = module.load_shard(w,
                                   'weight_scale',
                                   device=device,
                                   name=shard_key)
            weight_scales.append(ws)
        return weight_scales

    def load_weights_vanilla(self, module: Linear, weights: List[Dict]) -> None:
        weight_dtype, weight_id = get_weight_dtype_and_id(module)
        # INT4 checkpoint tensors are packed 2:1 along the output dimension
        # before preprocessing, so COLUMN logical shard boundaries must be
        # converted to packed coordinates. ROW shards the unpacked K dimension.
        elm_packing = weight_id if module.tp_mode == TensorParallelMode.COLUMN else 1
        load_weights_vanilla_helper(module, weights, elm_packing=elm_packing)

        weight_scales = self.load_weight_scales(module, weights)
        assert len(weight_scales) == 1
        copy_weight(module.weight_scale, weight_scales[0])

    def load_weights_fused_qkv_linear(self, module: Linear,
                                      weights: List[Dict]) -> None:
        weight_dtype, weight_id = get_weight_dtype_and_id(module)
        elm_packing = weight_id if module.tp_mode == TensorParallelMode.COLUMN else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((q_weight, k_weight, v_weight))

        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), weight_dtype,
            torch.float16).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scales = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        cat_weight_scale = torch.cat(weight_scales, dim=0)
        copy_weight(module.weight_scale, cat_weight_scale)

    def load_weights_fused_gate_up_linear(self, module: Linear,
                                          weights: List[Dict]) -> None:
        weight_dtype, weight_id = get_weight_dtype_and_id(module)
        elm_packing = weight_id if module.tp_mode == TensorParallelMode.COLUMN else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((gate_weight, up_weight))

        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), weight_dtype,
            torch.float16).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scales = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        fused_scale = torch.cat(weight_scales, dim=0)
        copy_weight(module.weight_scale, fused_scale)


class W4A16_AWQ_LinearMethod(LinearMethodBase):

    def get_tp_alignment(self, tp_mode, quant_config=None):
        if quant_config is None:
            return 1
        # ROW shards input groups directly. COLUMN shards output features, which
        # feed the next row-parallel layer's grouped input dimension in MLPs.
        return quant_config.group_size

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool,
                       dtype: torch.dtype) -> None:
        # Quantized weights
        module.weight = Parameter(torch.empty(
            (in_features, out_features // 2),
            dtype=torch.int8,
        ),
                                  requires_grad=False)

        group_size = module.quant_config.group_size
        if in_features % group_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by group_size ({group_size}) "
                f"for INT4 per-group quantization scale dimensions.")

        module.weight_scale = Parameter(torch.empty(
            (in_features // group_size, out_features), dtype=dtype),
                                        requires_grad=False)
        # NOTE: Not in all linear we have this tensor - pre_quant_scale is computed as an average and merged with the
        # LayerNorm for QKV and Gate/Up projection layers when possible. we can see the tensor only for o_proj and down_proj
        module.pre_quant_scale = None

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]) -> torch.Tensor:

        if module.pre_quant_scale is not None:
            input = input * module.pre_quant_scale

        bias = bias.contiguous() if bias is not None else None

        output = torch.ops.trtllm.finegrained_mixed_dtype_gemm(
            input=input.to(module.dtype).contiguous(),
            weight=module.weight,
            scales=module.weight_scale,
            group_size=module.quant_config.group_size,
            has_zero_point=module.quant_config.has_zero_point,
            output_dtype=module.dtype or input.dtype,
            bias=bias,
            zeros=None)
        return output

    def load_weight_scales(
            self,
            module: Linear,
            weights: List[Dict],
            shard_keys: Optional[List[str]] = None) -> List[torch.Tensor]:
        device = torch.device("cuda")
        scale_span = module.quant_config.group_size if module.tp_mode == TensorParallelMode.ROW else 1
        weight_scales = []
        if shard_keys is None:
            shard_keys = [None]
        for shard_key, w in zip(shard_keys, weights):
            weight_scales.append(
                module.load_shard(w,
                                  'weight_scale',
                                  device=device,
                                  name=shard_key,
                                  scale_span=scale_span))
        return weight_scales

    def load_weights_vanilla(self, module: Linear, weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        load_weights_vanilla_helper(module, weights, elm_packing=elm_packing)

        pre_quant_scale = weights[0].get("pre_quant_scale")
        if pre_quant_scale is not None:
            # Use the device of the loaded weight for the activation scale.
            device = module.weight.device
            pre_quant_scale = module.load_shard(
                pre_quant_scale,
                # Activation scales shard along the input dimension.
                flip_tp=True,
                device=device,
            )

            module.pre_quant_scale = Parameter(
                torch.ones((module.in_features, ), dtype=pre_quant_scale.dtype),
                requires_grad=False).to(device=device)

            copy_weight(module.pre_quant_scale, pre_quant_scale)
        else:
            module.pre_quant_scale = None

        weight_scale = self.load_weight_scales(module, weights)[0]

        copy_weight(module.weight_scale, weight_scale.T.contiguous())

    def load_weights_fused_qkv_linear(self, module: Linear,
                                      weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((q_weight, k_weight, v_weight))
        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), torch.quint4x2,
            torch.float16).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scales = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)

        # Create concatenated weight scale tensor
        cat_weight_scale = torch.cat(weight_scales, dim=0).T.contiguous()
        copy_weight(module.weight_scale, cat_weight_scale)

    def load_weights_fused_gate_up_linear(self, module: Linear,
                                          weights: List[Dict]) -> None:
        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((gate_weight, up_weight))
        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), torch.quint4x2,
            torch.float16).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        weight_scales = self.load_weight_scales(
            module, weights, shard_keys=weight_mode.shard_keys)
        fused_scale = torch.cat(weight_scales, dim=0).T.contiguous()
        copy_weight(module.weight_scale, fused_scale)


class W4A8_AWQ_LinearMethod(LinearMethodBase):

    def get_tp_alignment(self, tp_mode, quant_config=None):
        if quant_config is None:
            return 1
        # Same grouped INT4 weight layout as W4A16_AWQ. ROW must keep input
        # groups intact, and COLUMN output shards feed row-parallel grouped K.
        return quant_config.group_size

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        # Quantized weights
        module.weight = Parameter(torch.empty(
            (in_features, out_features // 2),
            dtype=torch.int8,
        ),
                                  requires_grad=False)

        group_size = module.quant_config.group_size
        if in_features % group_size != 0:
            raise ValueError(
                f"in_features ({module.in_features}) must be divisible by group_size ({group_size}) "
                f"for INT4 per-group quantization scale dimensions.")

        # NOTE: for FP8 activation, scales needs to be float16
        module.weight_scale = Parameter(torch.empty(
            (in_features // group_size, out_features), dtype=torch.float16),
                                        requires_grad=False)

        # Similar to W4A16 AWQ, not all linears will have this tensor
        module.pre_quant_scale = None

        module.input_scale = Parameter(torch.tensor(1., dtype=torch.float32),
                                       requires_grad=False)
        module.inv_input_scale = Parameter(torch.tensor(1.,
                                                        dtype=torch.float32),
                                           requires_grad=False)

        module.alpha = Parameter(torch.empty([1], dtype=torch.float32),
                                 requires_grad=False)

        # WAR for CUDA graph. Mixed w4a8 gemm does not accept alpha in device buffer.
        # Hence we prepare a separate plain float to be updated during the weight load.
        module.alpha_value = 1.0

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        """
        modelopt flow for w4a8_awq:
         1. multiply pre_quant_scale to input
         2. quantize input to fp8 using input_scale
         3. unpack_weights and multiply by weight_scales (int4 -> fp16)
         4. divided by weight_scale_2 (fp16 -> fp8 to allow gemm in fp8).
         5. apply gemm in fp8.
         6. rescale using alpha which is input_scale * weight_scale_2
        """
        if module.pre_quant_scale is not None:
            input = input * module.pre_quant_scale

        if input.dtype == torch.float8_e4m3fn:
            quantized_input = input
        else:
            quantized_input, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                input, (module.input_scale))

        bias = bias.contiguous() if bias is not None else None

        output = torch.ops.trtllm.finegrained_mixed_dtype_gemm(
            input=quantized_input.contiguous(),
            weight=module.weight,
            scales=module.weight_scale,
            group_size=module.quant_config.group_size,
            has_zero_point=module.quant_config.has_zero_point,
            output_dtype=module.dtype
            or input.dtype,  # NOTE: output_dtype can only be bf16/fp16 for W4A8
            alpha=module.alpha_value,
            bias=bias,
            zeros=None)

        return output

    def load_weight_scales_w4a8(self,
                                module: Linear,
                                weights: List[Dict],
                                shard_keys: Optional[List[str]] = None):
        # For concatenated weights (qkv_proj / up_gate_proj), the global scaling factors and input scaling factors should be shared.
        input_scale = None
        weight_scale_2 = None
        weight_scale = []

        device = torch.device("cuda")
        scale_span = module.quant_config.group_size if module.tp_mode == TensorParallelMode.ROW else 1
        if shard_keys is None:
            shard_keys = [None]

        for shard_key, w in zip(shard_keys, weights):
            if "input_scale" in w:
                if input_scale is None:
                    input_scale = w["input_scale"][...]
                else:
                    assert input_scale == w["input_scale"][
                        ...], "The input_scale should be same for all the weights"
            if "weight_scale" in w:
                ws = module.load_shard(w,
                                       'weight_scale',
                                       device=device,
                                       name=shard_key,
                                       scale_span=scale_span)

                weight_scale.append(ws.to(torch.float16))
            if "weight_scale_2" in w:
                if weight_scale_2 is None:
                    weight_scale_2 = w["weight_scale_2"][...]
                else:
                    assert weight_scale_2 == w["weight_scale_2"][
                        ...], "The weight_scale_2 should be same for all the weights"

        # Compute scaling factor and alpha required by GEMM kernels (rescale the gemm output in fp8)
        alpha = (input_scale.float() * weight_scale_2.float())

        return input_scale, weight_scale, alpha, weight_scale_2

    def load_weights_vanilla(self, module: Linear, weights: List[Dict]):
        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        load_weights_vanilla_helper(module, weights, elm_packing=elm_packing)

        # Use the same device as the weight tensor
        # as we register pre_quant_scale after sharded model weights are moved to respective gpus
        device = module.weight.device
        pre_quant_scale = module.load_shard(
            weights[0]["pre_quant_scale"],
            # pre_quant_scale applies to activation as opposed to weight, so flip tp_mode the other way around
            flip_tp=True,
            device=device,
        )

        assert pre_quant_scale.dtype == module.dtype

        module.pre_quant_scale = Parameter(
            torch.empty((module.in_features, ), dtype=pre_quant_scale.dtype),
            requires_grad=False).to(device=device)

        copy_weight(module.pre_quant_scale, pre_quant_scale)

        input_scale, weight_scale, alpha, weight_scale_2 = self.load_weight_scales_w4a8(
            module, weights)

        assert len(weight_scale) == 1, "there should be only one weight scale"

        weight_scale = (weight_scale[0].T / weight_scale_2).contiguous()

        copy_weight(module.weight_scale, weight_scale)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.alpha, alpha)

        module.alpha_value = alpha.item()

        module.inv_input_scale.data = 1.0 / module.input_scale

    def load_weights_fused_qkv_linear(self, module: Linear,
                                      weights: List[Dict]):

        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((q_weight, k_weight, v_weight))
        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), torch.quint4x2,
            torch.float8_e4m3fn).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        input_scale, weight_scales, alpha, weight_scale_2 = self.load_weight_scales_w4a8(
            module, weights, shard_keys=weight_mode.shard_keys)

        # Create concatenated weight scale tensor
        cat_weight_scale = (torch.cat(weight_scales, dim=0).T /
                            weight_scale_2).contiguous()
        copy_weight(module.weight_scale, cat_weight_scale)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.alpha, alpha)

        module.alpha_value = alpha.item()
        # NOTE: pre_quant_scale is the same for q,k,v since modelopt checks which layer shared the same input and create an avg pre_quant_scale
        # Usually when modelopt exports the quantized model, pre_quant_Scale is fused in the layer norm (this case relevant if fused is disabled - modelopt internal)
        if "pre_quant_scale" in weights[0].keys():
            # Use the same device as the weight tensor
            # as we register pre_quant_scale after sharded model weights are moved to respective gpus
            device = module.weight.device
            pre_quant_scale = module.load_shard(
                weights[0]["pre_quant_scale"],
                # pre_quant_scale applies to activation as opposed to weight, so flip tp_mode the other way around
                flip_tp=True,
                device=device,
            )

            module.pre_quant_scale = Parameter(
                torch.ones((module.in_features, ), dtype=pre_quant_scale.dtype),
                requires_grad=False).to(device=torch.device('cuda'))

            copy_weight(module.pre_quant_scale, pre_quant_scale)

    def load_weights_fused_gate_up_linear(self, module: Linear,
                                          weights: List[Dict]):

        elm_packing = 2 if module.tp_mode == TensorParallelMode.COLUMN else 1
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, elm_packing=elm_packing)

        fused_weight = torch.cat((gate_weight, up_weight))
        fused_weight = preprocess_weights_for_mixed_gemm(
            fused_weight.to(torch.int8).T.contiguous().cpu(), torch.quint4x2,
            torch.float8_e4m3fn).cuda().contiguous()

        copy_weight(module.weight, fused_weight)

        weight_mode = module.weights_loading_config.weight_mode
        input_scale, weight_scale, alpha, weight_scale_2 = self.load_weight_scales_w4a8(
            module, weights, shard_keys=weight_mode.shard_keys)

        fused_scale = (torch.cat(weight_scale, dim=0).T /
                       weight_scale_2).contiguous()
        copy_weight(module.weight_scale, fused_scale)
        copy_weight(module.input_scale, input_scale)
        copy_weight(module.alpha, alpha)

        module.alpha_value = alpha.item()

        if "pre_quant_scale" in weights[0].keys():
            # Use the same device as the weight tensor
            # as we register pre_quant_scale after sharded model weights are moved to respective gpus
            device = module.weight.device
            pre_quant_scale = module.load_shard(
                weights[0]["pre_quant_scale"],
                # pre_quant_scale applies to activation as opposed to weight, so flip tp_mode the other way around
                flip_tp=True,
                device=device,
            )

            # NOTE:Create this tensor in load_weights, since not all layer have this tensor and memory is not allocated for it (same as W4A16)
            module.pre_quant_scale = Parameter(
                torch.ones((module.in_features, ), dtype=pre_quant_scale.dtype),
                requires_grad=False).to(device=torch.device('cuda'))

            copy_weight(module.pre_quant_scale, pre_quant_scale)


class W4A8MXFP4MXFP8LinearMethod(W4A8MXFP4FP8LinearMethod):

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        super().create_weights(module, in_features, out_features, bias, dtype)
        module.scale_one = torch.tensor([1.0], dtype=torch.float32).cuda()

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        # requires the swizzled block scales.
        fp8_input, input_scales = torch.ops.trtllm.mxfp8_quantize(input, True)
        output = torch.ops.trtllm.w4a8_mxfp4_fp8_gemm(fp8_input, module.weight,
                                                      input_scales,
                                                      module.weight_scale,
                                                      module.scale_one,
                                                      module.dtype)
        if bias is not None:
            output = output + bias
        return output


def _mxfp8_cutlass_op_available() -> bool:
    """Check whether the CUTLASS MXFP8xMXFP8 GEMM op is compiled in and runs on this GPU.

    Pre-M2-build the op is absent and we fall back to the dequant reference
    path; post-build the op is registered under torch.ops.trtllm and we route
    Linear.apply through it.
    """
    return hasattr(
        torch.ops.trtllm,
        "mxfp8_mxfp8_gemm") and torch.cuda.is_available() and is_sm_100f()


def _mxfp8_flashinfer_only() -> bool:
    """Blackwell GPUs outside the SM100 family run MXFP8 GEMMs through FlashInfer only."""
    return (not _mxfp8_cutlass_op_available()
            and hasattr(torch.ops.trtllm, "mxfp8_quantize")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 10
            and not is_sm_100f())


def mxfp8_gemm_backend_override() -> Optional[str]:
    """Return the fixed MXFP8 GEMM backend, or None to let the engine choose.

    ``TRTLLM_MXFP8_GEMM_BACKEND`` takes precedence on SM100-family GPUs.
    Elsewhere the native GEMM is not compiled, so FlashInfer is the only
    backend and other explicit choices are rejected.
    """
    backend = os.environ.get("TRTLLM_MXFP8_GEMM_BACKEND")
    if _mxfp8_flashinfer_only():
        if backend not in (None, "flashinfer"):
            raise ValueError(
                f"TRTLLM_MXFP8_GEMM_BACKEND={backend!r} is not supported on "
                "this GPU: the native MXFP8 GEMM runs on SM100-family GPUs "
                "only, so use 'flashinfer' or leave it unset")
        backend = "flashinfer"
    return backend


# Above this threshold, the GPU savings cover about 9 us of extra host time.
_CUTE_DSL_MXFP8_QUANTIZE_MIN_ROWS = 8192


def uses_cute_dsl_mxfp8_quantization(rows: int) -> bool:
    """Select the eager activation quantizer. Native scaling can flush subnormal values."""
    return (IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE and not is_torch_compiling()
            and rows >= _CUTE_DSL_MXFP8_QUANTIZE_MIN_ROWS)


def mxfp8_quantize_activation(
        input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8-quantize an eager 2-D activation with swizzled scales."""
    if uses_cute_dsl_mxfp8_quantization(input.shape[0]):
        return MXFP8QuantizeRunner(
            input.dtype)([input], tactic=MXFP8QuantizeRunner.CUTE_DSL)
    return torch.ops.trtllm.mxfp8_quantize(input, True)


_FLASHINFER_MXFP8_AUTOTUNE_ACTIVE = ContextVar(
    "flashinfer_mxfp8_autotune_active", default=False)
_FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE = ContextVar(
    "flashinfer_mxfp8_decode_graph_capture_active", default=False)
_MXFP8_NATIVE_DISPATCH_ACTIVE = ContextVar("mxfp8_native_dispatch_active",
                                           default=False)
_MXFP8_CUTE_DSL_DISPATCH_ACTIVE = ContextVar("mxfp8_cute_dsl_dispatch_active",
                                             default=False)


def flashinfer_mxfp8_autotune_active() -> bool:
    """Whether the current forward runs inside ``flashinfer_mxfp8_autotune``."""
    return _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()


def flashinfer_mxfp8_decode_graph_capture_active() -> bool:
    """Whether the current forward is a decode CUDA-graph warmup or capture."""
    return _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()


@contextmanager
def flashinfer_mxfp8_autotune() -> Iterator[None]:
    """Tune FlashInfer MXFP8 tactics while enabling auto-dispatched calls."""
    from flashinfer import autotune

    token = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.set(True)
    try:
        with autotune(), no_eager_forks():
            yield
    finally:
        _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.reset(token)


CUDA_GRAPH_GEMM_TUNING_ENV = "TLLM_CUDA_GRAPH_GEMM_TUNING"
"""Set to 1 to tune the dense GEMMs that run through PyTorch (``F.linear``/``matmul``: unquantized
linear layers, the LM head) at the shapes of the generation CUDA graphs, with PyTorch TunableOp.
cuBLASLt's heuristic picks one algorithm per shape; at some token counts it is far from the best
one (H100, Qwen2.5-7B MLP down projection at 576 tokens: 174 us heuristic, 113 us tuned)."""

CUDA_GRAPH_GEMM_TUNING_FILE_ENV = "TLLM_CUDA_GRAPH_GEMM_TUNING_FILE"
"""Optional TunableOp results file (one per device, the ordinal is appended): read before tuning,
so known shapes are not tuned again, and written at exit."""


def cuda_graph_gemm_tuning_enabled() -> bool:
    if os.environ.get(CUDA_GRAPH_GEMM_TUNING_ENV, "0") != "1":
        return False
    # A process that configures TunableOp itself keeps its own settings.
    return "PYTORCH_TUNABLEOP_ENABLED" not in os.environ


@contextmanager
def cuda_graph_gemm_tuning(tune: bool, world_size: int = 1) -> Iterator[None]:
    """PyTorch TunableOp around the generation CUDA-graph passes (``TLLM_CUDA_GRAPH_GEMM_TUNING``).

    With ``tune`` (the warmup pass), every new GEMM shape is benchmarked over cuBLAS/cuBLASLt
    candidates and the fastest is kept in memory; without it (the capture pass), known shapes
    use their tuned algorithm, which the captured graph records, and other shapes cuBLASLt's
    heuristic. TunableOp's enabled and tuning flags and its results filename are restored
    afterwards, so eager steps keep the heuristic and pay no lookup.

    Single-rank runs only: each rank tunes from its own timings, and unlike the AutoTuner
    tactics the results cannot be merged across ranks, so ranks could pick different
    algorithms, with different rounding, for a GEMM they all compute on the same input.
    With ``world_size > 1`` the knob is ignored.
    """
    if not cuda_graph_gemm_tuning_enabled():
        yield
        return
    if world_size > 1:
        logger.warning_once(
            f"{CUDA_GRAPH_GEMM_TUNING_ENV}=1 is ignored with world size {world_size}: "
            "TunableOp results are tuned per rank and cannot be kept the same across ranks.",
            key="cuda_graph_gemm_tuning_multi_rank")
        yield
        return
    from torch.cuda import tunable

    was_enabled, was_tuning = tunable.is_enabled(), tunable.tuning_is_enabled()
    # get_filename() holds any device ordinal already, so it is restored without one.
    was_filename = tunable.get_filename()
    # TunableOp reads its results file when first used and writes it at exit, also after the
    # filename below is restored. Without TLLM_CUDA_GRAPH_GEMM_TUNING_FILE the results stay
    # in memory only.
    results_file = os.environ.get(CUDA_GRAPH_GEMM_TUNING_FILE_ENV)
    if results_file:
        tunable.set_filename(results_file, True)
    elif "PYTORCH_TUNABLEOP_FILENAME" not in os.environ:
        tunable.set_filename(os.devnull, False)
    tunable.enable(True)
    tunable.tuning_enable(tune)
    try:
        yield
    finally:
        tunable.tuning_enable(was_tuning)
        tunable.enable(was_enabled)
        tunable.set_filename(was_filename, False)


@contextmanager
def flashinfer_mxfp8_decode_graph_capture() -> Iterator[None]:
    """Enable auto-dispatched FlashInfer calls only for decode graph capture."""
    token = _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.set(True)
    try:
        yield
    finally:
        _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.reset(token)


@contextmanager
def mxfp8_native_dispatch() -> Iterator[None]:
    """Run automatically dispatched MXFP8 linears on the native TensorRT-LLM GEMM.

    Inside, an MXFP8 linear skips the decode-graph tuned quantize and GEMM and
    the automatic FlashInfer dispatch, and runs the native op with its tuned
    tactic. An explicit ``TRTLLM_MXFP8_GEMM_BACKEND=flashinfer`` still runs
    FlashInfer.
    """
    token = _MXFP8_NATIVE_DISPATCH_ACTIVE.set(True)
    try:
        yield
    finally:
        _MXFP8_NATIVE_DISPATCH_ACTIVE.reset(token)


@contextmanager
def mxfp8_cute_dsl_dispatch() -> Iterator[None]:
    """Run automatically dispatched MXFP8 linears on FlashInfer's CuTe DSL GEMM.

    Inside, an MXFP8 linear skips the decode-graph tuned quantize and GEMM and
    the automatic FlashInfer dispatch: it quantizes its activation with the
    native op, then runs FlashInfer's CuTe DSL MXFP8 GEMM, whose persistent
    grid leaves SMs to a kernel running beside it. Without that GEMM it runs
    the native op. An explicit ``TRTLLM_MXFP8_GEMM_BACKEND`` still applies.
    """
    token = _MXFP8_CUTE_DSL_DISPATCH_ACTIVE.set(True)
    try:
        yield
    finally:
        _MXFP8_CUTE_DSL_DISPATCH_ACTIVE.reset(token)


class MXFP8LinearMethod(LinearMethodBase):
    """MXFP8 weights (e4m3 + UE8M0 1x32) x dynamic MXFP8 activations (W8A8).

    Three execution paths share a common loader:
      - Reference (no CUTLASS op compiled): dequantize the weight to compute
        dtype and run F.linear. Slow but correct -- used to seed M1 tests and
        as a portable fallback.
      - CUTLASS (Blackwell sm100/103 + mxfp8_mxfp8_gemm op present): dynamic
        MXFP8 activation quantize + block-scaled e4m3xe4m3 GEMM. On SM107, a
        module the model opts in (``use_sm107_mxfp8_prefill_gemm``) runs GEMMs
        from _MXFP8_PREFILL_MIN_ROWS_SM107 rows on the CuTe DSL GEMM instead,
        whichever native backend is selected.
      - Automatic: reuse the CUTLASS-layout activations, weights, and scales
        with FlashInfer or Swap-AB. MiniMax-M3 enables this path automatically
        during MXFP8 warmup and decode CUDA graph capture; eager execution
        remains on the native TensorRT-LLM op. With ``tune_mxfp8_backends``,
        one autotuner selects concrete GEMM tactics for each observed shape.

    ``TRTLLM_MXFP8_GEMM_BACKEND`` can explicitly select ``trtllm``,
    ``flashinfer``, or ``auto``. The reference layout is 2D [O,K/32]; both
    compiled backends consume the same 1D padded swizzled scale layout.
    When the TensorRT-LLM autotuner is enabled, the native backend profiles
    its compiled tactics during startup. Learned tactics are registered in
    the native op so serving avoids the Python autotuner lookup; the generic
    CUTLASS configuration remains the cache-miss fallback.
    """
    BLOCK_SIZE = 32
    # Swizzled-SF layout padding (matches W4A8MXFP4FP8: rows->128, cols/SFblock->4).
    _SF_ROW_PAD = 128
    _SF_COL_PAD = 4

    def __init__(self) -> None:
        super().__init__()
        self.use_cutlass = _mxfp8_cutlass_op_available(
        ) or _mxfp8_flashinfer_only()
        self.backend = mxfp8_gemm_backend_override() or "trtllm"
        # Only ModelEngine owns the startup tuning lifecycle. Keep
        # standalone modules and engine paths that skip warmup (for example,
        # Helix CP) on the direct native op instead of leaving Python
        # AutoTuner dispatch armed indefinitely.
        self.use_native_autotuner = False
        self._native_autotuned = False
        if self.backend not in ("trtllm", "flashinfer", "auto"):
            raise ValueError("TRTLLM_MXFP8_GEMM_BACKEND must be 'trtllm', "
                             f"'flashinfer', or 'auto', got {self.backend!r}")
        self._flashinfer_mxfp8 = None
        self._flashinfer_autotuned = False
        self.tune_mxfp8_backends = False
        if self.backend == "flashinfer":
            self._load_flashinfer(required=True)
        elif self.backend == "auto" and not self._load_flashinfer(
                required=False):
            self.backend = "trtllm"

    @property
    def uses_flashinfer(self) -> bool:
        return self.backend in ("flashinfer", "auto")

    @property
    def needs_flashinfer_autotune(self) -> bool:
        return self.uses_flashinfer and self._flashinfer_mxfp8 is not None

    @property
    def needs_native_autotune(self) -> bool:
        return (self.use_native_autotuner and not self._native_autotuned
                and self.use_cutlass)

    @property
    def uses_mxfp8_backend_autotune(self) -> bool:
        """Use the unified cache during MXFP8 warmup and decode graph capture."""
        return (self.tune_mxfp8_backends and self.backend == "auto"
                and not is_torch_compiling()
                and (_FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
                     or _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()))

    def _load_flashinfer(self, *, required: bool) -> bool:
        """Load the optional GEMM backend, raising only when explicitly required."""
        if not self.use_cutlass:
            if required:
                raise RuntimeError(
                    "FlashInfer MXFP8 GEMM requires the TensorRT-LLM MXFP8 "
                    "quantization ops on Blackwell")
            return False
        try:
            from flashinfer import autotune
            if not callable(autotune):
                raise ImportError("flashinfer.autotune is unavailable")
            flashinfer_mxfp8 = getattr(torch.ops.trtllm, "flashinfer_mm_mxfp8",
                                       None)
            if flashinfer_mxfp8 is None:
                raise ImportError("trtllm::flashinfer_mm_mxfp8 is unavailable")
        except ImportError as error:
            if required:
                raise RuntimeError(
                    "TRTLLM_MXFP8_GEMM_BACKEND=flashinfer requires the "
                    "pinned flashinfer-python package") from error
            logger.warning_once(
                "FlashInfer MXFP8 is unavailable; using the native "
                "TensorRT-LLM GEMM backend.",
                key="flashinfer_mxfp8_unavailable")
            return False
        self._flashinfer_mxfp8 = flashinfer_mxfp8
        return True

    def enable_flashinfer_auto(self) -> bool:
        """Enable graph-only FlashInfer dispatch unless the user overrode it."""
        if mxfp8_gemm_backend_override() is not None:
            return self.backend == "auto"
        if not self._load_flashinfer(required=False):
            return False
        self.backend = "auto"
        return True

    def mark_flashinfer_autotuned(self) -> None:
        self._flashinfer_autotuned = True

    def mark_native_autotuned(self) -> None:
        self._native_autotuned = True

    def enable_native_autotune(self) -> None:
        self.use_native_autotuner = True

    def disable_native_autotune(self) -> None:
        self.use_native_autotuner = False
        self._native_autotuned = False

    def disable_flashinfer_auto(self) -> None:
        if self.backend == "auto":
            self.backend = "trtllm"
            self._flashinfer_autotuned = False
            self.tune_mxfp8_backends = False

    @classmethod
    def _swizzled_scale_size(cls, out_features: int, in_features: int) -> int:
        nrows = fp4_utils.pad_up(out_features, cls._SF_ROW_PAD)
        ncols = fp4_utils.pad_up(in_features // cls.BLOCK_SIZE, cls._SF_COL_PAD)
        return nrows * ncols

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        assert in_features % self.BLOCK_SIZE == 0, (
            f"in_features {in_features} must be divisible by "
            f"BLOCK_SIZE {self.BLOCK_SIZE}")
        module.weight = Parameter(torch.empty((out_features, in_features),
                                              dtype=torch.float8_e4m3fn),
                                  requires_grad=False)
        if self.use_cutlass:
            # Reuse an initialized, immutable alpha across PDL GEMM launches.
            module.register_buffer("_mxfp8_alpha",
                                   torch.ones(1, dtype=torch.float32),
                                   persistent=False)
            # Swizzled 1D UE8M0 block-scale buffer matching CUTLASS layout.
            module.weight_scale = Parameter(torch.empty(
                [self._swizzled_scale_size(out_features, in_features)],
                dtype=torch.uint8),
                                            requires_grad=False)
        else:
            # Reference (dequant) path keeps the natural [O, K/32] layout.
            module.weight_scale = Parameter(torch.empty(
                (out_features, in_features // self.BLOCK_SIZE),
                dtype=torch.uint8),
                                            requires_grad=False)

        if (module.quant_config is not None
                and module.quant_config.layer_quant_mode.has_fp4_kv_cache()
                and module.weights_loading_config.weight_mode
                == WeightMode.FUSED_QKV_LINEAR):
            # MXFP8 quantizes the projection weights only. NVFP4 KV-cache
            # quantization still needs the same per-tensor K/V scales exposed
            # by the other fused-QKV methods. Unit defaults support checkpoints
            # without KV calibration; calibrated checkpoints overwrite them
            # in load_weights_fused_qkv_linear().
            module.kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                         requires_grad=False)
            module.inv_kv_scales = Parameter(torch.ones(3, dtype=torch.float32),
                                             requires_grad=False)

        if bias:
            module.bias = Parameter(torch.empty((out_features), dtype=dtype),
                                    requires_grad=False)
        else:
            module.register_parameter("bias", None)

    def _autotune_dispatch(self) -> bool:
        """Whether the GEMM goes through the MXFP8 backend AutoTuner (outside
        the native and CuTe DSL dispatch scopes)."""
        return (self.uses_mxfp8_backend_autotune
                and not _MXFP8_NATIVE_DISPATCH_ACTIVE.get()
                and not _MXFP8_CUTE_DSL_DISPATCH_ACTIVE.get())

    def _gemm_quantized(self, module: Linear, act_e4m3: torch.Tensor,
                        act_sf: torch.Tensor) -> torch.Tensor:
        """``act @ weight.T`` (no bias) of already-quantized MXFP8 activations
        on the GEMM this call's dispatch scopes and backend select."""
        # The dispatch scopes are ContextVars, read only outside compilation.
        cute_dsl_dispatch = (self.backend == "auto"
                             and not is_torch_compiling()
                             and _MXFP8_CUTE_DSL_DISPATCH_ACTIVE.get())
        if cute_dsl_dispatch and not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
            logger.warning_once(
                "FlashInfer's CuTe DSL MXFP8 GEMM is unavailable; "
                "mxfp8_cute_dsl_dispatch runs the native GEMM.",
                key="mxfp8_cute_dsl_dispatch_unavailable")
        use_flashinfer = self.backend == "flashinfer" or (
            self.backend == "auto" and not is_torch_compiling()
            and not _MXFP8_NATIVE_DISPATCH_ACTIVE.get()
            and not _MXFP8_CUTE_DSL_DISPATCH_ACTIVE.get() and
            (_FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get() or
             (self._flashinfer_autotuned
              and _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get())))
        if cute_dsl_dispatch and IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
            return FlashInferMXFP8GemmRunner(module.dtype).forward(
                [act_e4m3, act_sf, module.weight, module.weight_scale],
                tactic=FlashInferMXFP8GemmRunner.CUTE_DSL,
            )
        if use_flashinfer:
            flashinfer_mxfp8 = self._flashinfer_mxfp8
            assert flashinfer_mxfp8 is not None
            return flashinfer_mxfp8(
                act_e4m3,
                act_sf,
                module.weight,
                module.weight_scale,
                module.dtype,
            )
        output = _mxfp8_prefill_gemm_sm107(module, act_e4m3, act_sf,
                                           module.weight, module.weight_scale)
        if output is not None:
            return output
        gemm = (torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
                if self.needs_native_autotune else
                torch.ops.trtllm.mxfp8_mxfp8_gemm)
        return gemm(
            act_e4m3,
            act_sf,
            module.weight,
            module.weight_scale,
            module._mxfp8_alpha,
            module.dtype,
        )

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        """Apply MXFP8 linear projection with eager or capture-safe dispatch."""
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])

        if self.use_cutlass:
            input = input.contiguous()
            if self._autotune_dispatch():
                # Profiling is controlled by flashinfer_mxfp8_autotune.
                output = mxfp8_quantize_gemm_autotuned(
                    input,
                    module.weight,
                    module.weight_scale,
                    module.dtype,
                    module.mxfp8_allowed_backends,
                )
            else:
                # Dynamic MXFP8 activation quantization (swizzled SF layout),
                # then the CUTLASS block-scaled e4m3xe4m3 GEMM.
                act_e4m3, act_sf = mxfp8_quantize_activation(input)
                output = self._gemm_quantized(module, act_e4m3, act_sf)
            if bias is not None:
                output = output + bias
        else:
            # Dequant reference: w_deq = w_e4m3 * 2^(scale - 127) per K-block.
            from tensorrt_llm._torch.modules.mxfp8_utils import \
                dequant_mxfp8_weight
            w_deq = dequant_mxfp8_weight(module.weight, module.weight_scale,
                                         self.BLOCK_SIZE).to(input.dtype)
            output = F.linear(input, w_deq, bias)

        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        return output

    @staticmethod
    def _get_scale_name(weights: List[Dict]):
        # MiniMax M3 / DeepSeek-style ckpts use `weight_scale_inv`; some
        # producers emit `weight_scale`. Both name the same MXFP8 block scale.
        for w in weights:
            if "weight_scale_inv" in w:
                return "weight_scale_inv"
        return "weight_scale"

    def load_weight_scales(
        self,
        weights: List[Dict],
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_mode: Optional[TensorParallelMode] = None,
        pad_missing: bool = False,
        module: Optional[Linear] = None,
        shard_names: Optional[Sequence[Optional[str]]] = None,
    ) -> List[torch.Tensor]:
        """Load per-shard UE8M0 block scales.

        ``module`` routes the slice through ``Linear.load_shard`` instead of the
        bare ``load_weight_shard`` helper, so a shard whose TP split differs
        from the plain tp_size/tp_rank rule is honoured. Qwen3.5 is exactly that
        case: with an attention output gate the fused 'q' shard holds
        ``2 * q_size`` rows, and slicing the scale without the matching
        ``name=`` gave it half as many rows as the weight
        ("size of tensor a (256) must match tensor b (128)").

        With ``pad_missing`` the result stays positionally aligned with
        ``weights`` (a ``None`` per entry that carries no scale), which the
        partial-loading paths need to map each scale back onto its fused shard.
        The default keeps the compacted list the full-load callers expect.
        """
        device = torch.device("cuda")
        scale_name = self._get_scale_name(weights)
        scales = []
        for index, w in enumerate(weights):
            if scale_name in w:
                if module is not None:
                    key = shard_names[index] if shard_names is not None else None
                    # Explicit tp_sharding bounds count weight columns. A row-parallel
                    # layer splits K, where one scale covers BLOCK_SIZE columns, so the
                    # bounds have to be divided by that span (as the other quant methods
                    # do). Column-parallel layers split rows, which scales share.
                    scale_span = (self.BLOCK_SIZE if module.tp_mode
                                  == TensorParallelMode.ROW else 1)
                    s = module.load_shard(w,
                                          scale_name,
                                          device=device,
                                          name=key,
                                          scale_span=scale_span)
                else:
                    s = load_weight_shard(w[scale_name],
                                          tp_size,
                                          tp_rank,
                                          tp_mode,
                                          device=device)
                s = s.contiguous()
                assert s.dtype == torch.uint8, (
                    f"MXFP8 weight_scale must be uint8 (UE8M0), got {s.dtype}")
                scales.append(s)
            elif pad_missing:
                scales.append(None)
        return scales

    def _store_scale(self, module: Linear, scale_2d: torch.Tensor) -> None:
        """Materialize the weight_scale buffer from a logical [O, K/32] scale.

        CUTLASS path: swizzle (rows->128 padded, sf_cols->4 padded), interleave,
        and flatten to the 1D layout the kernel expects. Reference path: copy
        verbatim into the 2D parameter.
        """
        if self.use_cutlass:
            copy_weight(self._raw_scale_buffer(module), scale_2d)
        else:
            copy_weight(module.weight_scale, scale_2d)

    def _raw_scale_buffer(self, module: Linear) -> torch.Tensor:
        """Lazily allocated row-major ``[O, K/32]`` staging copy of the scales.

        The swizzle tiles rows in groups of 128, so an individual fused shard
        maps to a contiguous run of the 1D swizzled buffer only when its row
        bounds are 128-aligned -- which q/k/v sizes are not in general (e.g.
        head_dim=64 GQA). Shards are written into this row-major copy instead,
        which slices at any alignment, and the swizzle runs once over the whole
        thing in ``process_weights_after_loading``.

        Allocated on first use and released by that same hook, mirroring the
        ``tmp_*`` buffers the NVFP4/FP8 MoE methods use: it is only live
        between the first bucket and the finalize that consumes it. There is no
        cross-refit state to preserve -- ``pre_reload_weights`` re-creates every
        parameter empty at the start of a reload, so a refit must deliver all
        shards anyway.
        """
        if not hasattr(module, "tmp_weight_scale_raw"):
            module.tmp_weight_scale_raw = torch.empty(
                (module.out_features, module.in_features // self.BLOCK_SIZE),
                dtype=torch.uint8,
                device=module.weight_scale.device)
        return module.tmp_weight_scale_raw

    def _store_scale_shard(self, module: Linear, scale_2d: torch.Tensor,
                           row_offset: int, row_size: int) -> None:
        """Write one fused shard's ``[rows, K/32]`` scale.

        MXFP8 blocks span K only, so the out_features axis is 1:1 between
        weight rows and scale rows and the shard's weight-coordinate
        offset/size are reused verbatim -- unlike the 128x128 block-scale
        methods, which remap them through
        ``remap_fused_shard_indices_by_divisible_factor``.

        Both paths here are plain row-major slices, so any shard bounds work;
        the swizzle's 128-row tiling is confined to the deferred whole-buffer
        transform and never constrains an individual shard.
        """
        if self.use_cutlass:
            assert scale_2d.shape[0] == row_size, (
                f"MXFP8 fused shard scale has {scale_2d.shape[0]} rows but the "
                f"shard spans {row_size}; the scale was sliced with a different "
                f"TP rule than the weight")
            copy_weight_shard(self._raw_scale_buffer(module), scale_2d,
                              row_offset, row_size)
        else:
            copy_weight_shard(module.weight_scale, scale_2d, row_offset,
                              row_size)

    def process_weights_after_loading(self, module: Linear) -> None:
        """Apply the deferred scale swizzle exactly once per load sequence.

        Invoked by ``LinearMethodBase.load_weights`` for a full load, and by
        the RLHF finalize walk (``Linear.process_weights_after_loading``) after
        a bucketed refit.

        The staging buffer's existence *is* the pending state, so no separate
        flag is needed: it is absent on the reference path and on modules whose
        scales were never staged, and releasing it here makes a repeated
        finalize a no-op (the swizzle is not an involution).
        """
        if hasattr(module, "tmp_weight_scale_raw"):
            swizzled = torch.ops.trtllm.block_scale_interleave(
                module.tmp_weight_scale_raw).flatten()
            assert swizzled.numel() == module.weight_scale.numel(), (
                f"Swizzled scale size {swizzled.numel()} does not match the "
                f"allocated buffer {module.weight_scale.numel()}")
            copy_weight(module.weight_scale, swizzled)
            # Release the staging copy; the next load reallocates it.
            delattr(module, "tmp_weight_scale_raw")
        super().process_weights_after_loading(module)

    def _store_fused_scales(self, module: Linear, shard_keys: tuple,
                            scales: List[Optional[torch.Tensor]]) -> None:
        """Write the scales of the fused shards a partial bucket carries, each at its own offset."""
        for shard_key, scale in zip(shard_keys, scales):
            if scale is None:
                continue
            assert shard_key in module.fused_weight_shard_indices_mapping, (
                f"Shard key {shard_key} not found in fused weight shard "
                f"indices mapping")
            shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                shard_key]
            self._store_scale_shard(module, scale, shard_offset, shard_size)

    def load_weights_vanilla(self,
                             module: Linear,
                             weights: List[Dict],
                             allow_partial_loading: bool = False) -> None:
        load_weights_vanilla_helper(module,
                                    weights,
                                    allow_partial_loading=allow_partial_loading)
        scales = self.load_weight_scales(weights, module=module)
        if not allow_partial_loading:
            assert len(scales) == 1, (
                f"MXFP8 vanilla load expects exactly one weight scale, got "
                f"{len(scales)}")
        # The vanilla buffer is rewritten wholesale from the incoming scale, so
        # a bucket carrying only the weight (or only the scale) is fine and a
        # repeated bucket is idempotent.
        if scales:
            self._store_scale(module, scales[0])
        self.load_kv_cache_scales(module, weights)

    def _load_fused_weight_scales(self, module: Linear, weights: List[Dict],
                                  shard_names: tuple[str, ...]) -> torch.Tensor:
        """Load the scales of fused shards with the rows of their weights.

        Scale rows share the out_features dim with weight rows, so each
        shard's scale is sliced by ``Linear.load_shard`` exactly like its
        weight, including uneven or replicated ``override_tp_sharding``
        ranges.
        """
        scale_name = self._get_scale_name(weights)
        scales = []
        for shard_weights, shard_name in zip(weights, shard_names):
            scale = module.load_shard(shard_weights,
                                      scale_name,
                                      device=torch.device("cuda"),
                                      name=shard_name)
            if scale is None:
                raise ValueError(
                    f"MXFP8 fused load is missing {scale_name} for shard "
                    f"'{shard_name}'")
            assert scale.dtype == torch.uint8, (
                f"MXFP8 weight_scale must be uint8 (UE8M0), got {scale.dtype}")
            scales.append(scale.contiguous())
        # Concatenate along dim 0 (out_features), the axis of the weights.
        return torch.cat(scales, dim=0)

    def load_weights_fused_qkv_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        q_weight, k_weight, v_weight = load_weights_fused_qkv_helper(
            module, weights, allow_partial_loading=allow_partial_loading)
        if not allow_partial_loading:
            copy_weight(module.weight, torch.cat(
                (q_weight, k_weight, v_weight)))
        else:
            for shard_key, weight in zip(('q', 'k', 'v'),
                                         (q_weight, k_weight, v_weight)):
                if weight is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, (
                        f"Shard key {shard_key} not found in fused weight "
                        f"shard indices mapping")
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.weight, weight, shard_offset,
                                      shard_size)

        if not allow_partial_loading:
            self._store_scale(
                module,
                self._load_fused_weight_scales(module, weights,
                                               ("q", "k", "v")))
        else:
            scales = self.load_weight_scales(weights,
                                             module=module,
                                             shard_names=('q', 'k', 'v'),
                                             pad_missing=True)
            self._store_fused_scales(module, ('q', 'k', 'v'), scales)

        self.load_kv_cache_scales(module, weights)

    def load_kv_cache_scales(self, module: Linear, weights: List[Dict]) -> None:
        """Load per-tensor KV calibration for ordinary and prepacked QKV."""
        # Do not materialize checkpoint slices when calibration is disabled.
        if not hasattr(module, "kv_scales") or os.environ.get(
                "TRTLLM_LOAD_KV_SCALES", "1") != "1":
            return
        _load_kv_cache_scales(
            module,
            [w["k_scale"][...].reshape([]) for w in weights if "k_scale" in w],
            [w["v_scale"][...].reshape([]) for w in weights if "v_scale" in w],
        )

    def load_weights_fused_gate_up_linear(
            self,
            module: Linear,
            weights: List[Dict],
            allow_partial_loading: bool = False) -> None:
        gate_weight, up_weight = load_weights_fused_gate_up_helper(
            module, weights, allow_partial_loading=allow_partial_loading)
        if not allow_partial_loading:
            copy_weight(module.weight, torch.cat((gate_weight, up_weight)))
        else:
            for shard_key, weight in zip(('gate', 'up'),
                                         (gate_weight, up_weight)):
                if weight is not None:
                    assert shard_key in module.fused_weight_shard_indices_mapping, (
                        f"Shard key {shard_key} not found in fused weight "
                        f"shard indices mapping")
                    shard_offset, shard_size = module.fused_weight_shard_indices_mapping[
                        shard_key]
                    copy_weight_shard(module.weight, weight, shard_offset,
                                      shard_size)

        if not allow_partial_loading:
            self._store_scale(
                module,
                self._load_fused_weight_scales(module, weights, ("gate", "up")))
        else:
            scales = self.load_weight_scales(weights,
                                             module=module,
                                             shard_names=('gate', 'up'),
                                             pad_missing=True)
            self._store_fused_scales(module, ('gate', 'up'), scales)


def get_quant_method(quant_config: Optional[QuantConfig] = None):
    if quant_config is None or not quant_config.layer_quant_mode.has_any_quant(
            exclude_kv_cache=True):
        return UnquantizedLinearMethod()
    if quant_config.layer_quant_mode.has_fp8_qdq():
        return FP8QDQLinearMethod()
    if quant_config.layer_quant_mode.has_fp8_rowwise():
        return FP8RowwiseLinearMethod()
    if quant_config.layer_quant_mode.has_fp8_block_scales():
        return FP8BlockScalesLinearMethod()
    if quant_config.quant_algo == QuantAlgo.W4A16_NVFP4:
        return W4A16NVFP4LinearMethod()
    if quant_config.layer_quant_mode.has_nvfp4():
        if quant_config.quant_algo == QuantAlgo.NVFP4_ARC:
            return NVFP4ARCLinearMethod()
        if quant_config.activation_4over6 is not None:
            return NVFP4FourOverSixLinearMethod()
        return NVFP4LinearMethod()
    if quant_config.layer_quant_mode.has_w4a8_nvfp4_fp8():
        return W4A8NVFP4FP8LinearMethod()
    if quant_config.layer_quant_mode.has_w4a8_mxfp4_fp8():
        return W4A8MXFP4FP8LinearMethod()
    if quant_config.layer_quant_mode.has_mxfp8():
        return MXFP8LinearMethod()
    if quant_config.layer_quant_mode.is_weight_only(
    ) and not quant_config.layer_quant_mode.has_per_group_scaling():
        return WeightOnlyQuantLinearMethod()
    if quant_config.layer_quant_mode.is_int4_weight_only_per_group(
    ) and quant_config.quant_algo == QuantAlgo.W4A16_AWQ:
        return W4A16_AWQ_LinearMethod()
    if quant_config.layer_quant_mode.is_int4_weight_only_per_group(
    ) and quant_config.quant_algo == QuantAlgo.W4A8_AWQ:
        return W4A8_AWQ_LinearMethod()
    if quant_config.layer_quant_mode.has_w4a8_mxfp4_mxfp8():
        return W4A8MXFP4MXFP8LinearMethod()
    raise ValueError(f'unsupported quant mode: {quant_config.quant_mode}')


# The token extent of the default tile, which every fused FP8 rowwise
# GEMM+allreduce call uses. Calls with fewer rows run the unfused path. The
# value follows the tile; it is not tuned.
_FP8_ROWWISE_GEMM_ALLREDUCE_MIN_ROWS = 128


class Linear(nn.Module):

    # Rows from which an E4M3 input runs the resident-weight FP8 GEMM (0: never); the model sets it on projections
    # fed by an all-reduce that releases its dependents early.
    resident_fp8_min_rows: int = 0
    # Set by modeling_utils.remove_weights (layer-wise benchmark): the parameters are gone.
    _weights_removed: bool = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: torch.dtype = None,
        mapping: Optional[Mapping] = None,
        tensor_parallel_mode: Optional[TensorParallelMode] = None,
        gather_output: bool = False,  # COLUMN parallel only
        quant_config: Optional[QuantConfig] = None,
        weights_loading_config: Optional[WeightsLoadingConfig] = None,
        reduce_output: bool = True,  # ROW parallel only
        skip_create_weights_in_init: bool = False,
        use_custom_cublas_mm: bool = False,
        use_cute_dsl_bf16_gemm: bool = False,
        lora: Optional[LoraLayer] = None,
        allreduce_strategy: AllReduceStrategy = AllReduceStrategy.AUTO,
        force_dynamic_quantization: bool = False,
        use_cute_dsl_blockscaling_mm: bool = False,
        use_cute_dsl_nvfp4_swiglu_blackwell: bool = False,
        disable_deep_gemm: bool = False,
        fused_weight_shard_indices_mapping: Optional[dict] = None,
        nvfp4_allowed_backends: Optional[List[str]] = None,
        enable_gemm_allreduce_fusion: bool = True,
        override_tp_sharding: Optional[Union[tuple[int, int],
                                             Dict[str, tuple[int,
                                                             int]]]] = None,
        locality_domain_policy: Optional[LocalityDomainPolicy] = None,
        enable_locality_domain_bf16_linear: bool = False,
        mxfp8_allowed_backends: Optional[List[str]] = None,
    ):
        """
        Args:
            use_cute_dsl_nvfp4_swiglu_blackwell: Allow this fused gate/up
                projection to use the Blackwell-only NVFP4 GEMM + SwiGLU
                kernel and its required interleaved weight layout.
            nvfp4_allowed_backends: List of backends to consider for NVFP4 GEMM auto-selection.
                Default (via config): ['cutlass', 'cublaslt', 'cutedsl', 'cuda_core'].
                CuTeDSL candidates may increase first-launch compilation time.
                Valid backends: 'cutlass', 'cublaslt', 'cutedsl', 'cuda_core', 'marlin'.
                Marlin is opt-in on SM89-99. W4A16 BF16 linear layers use
                Marlin by default on SM120/121.
                Configure via nvfp4_gemm_config.allowed_backends in extra_llm_api_options.yaml.
            mxfp8_allowed_backends: Candidates for automatic MXFP8 GEMM selection.
                Defaults to FlashInfer CUTLASS, FlashInfer CuTeDSL, CuTeDSL Swap-AB,
                CuTeDSL Dense and TRT-LLM CUTLASS.
                Explicit TRTLLM_MXFP8_GEMM_BACKEND overrides retain their routing policy.
        """
        from ..distributed import AllReduce

        super().__init__()
        self.has_bias = bias
        self.dtype = dtype
        self.mapping = mapping or Mapping()
        # could be modified later
        self.quant_config = quant_config
        self.weights_loading_config = weights_loading_config or WeightsLoadingConfig(
        )
        self.tp_size = self.mapping.tp_size
        self.tp_rank = self.mapping.tp_rank
        self.tp_mode = tensor_parallel_mode
        self.gather_output = gather_output
        self.force_dynamic_quantization = force_dynamic_quantization
        self.use_cute_dsl_blockscaling_mm = use_cute_dsl_blockscaling_mm
        self.use_cute_dsl_nvfp4_swiglu_blackwell = \
            use_cute_dsl_nvfp4_swiglu_blackwell
        self.disable_deep_gemm = disable_deep_gemm
        self.enable_locality_domain_bf16_linear = enable_locality_domain_bf16_linear
        self._enable_gemm_allreduce_fusion = enable_gemm_allreduce_fusion
        self._fused_gemm_allreduce_workspace_size = 0
        self.fused_weight_shard_indices_mapping = fused_weight_shard_indices_mapping
        # Store NVFP4 GEMM allowed backends configuration
        # Read from model_extra_attrs if not explicitly provided (allows config via llm_api_options)
        if nvfp4_allowed_backends is None:
            model_attrs = get_model_extra_attrs()
            if model_attrs:
                nvfp4_allowed_backends = model_attrs.get(
                    'nvfp4_gemm_allowed_backends')
        if nvfp4_allowed_backends is None:
            nvfp4_allowed_backends = [
                'cutlass', 'cublaslt', 'cutedsl', 'cuda_core'
            ]
        self.nvfp4_allowed_backends = list(nvfp4_allowed_backends)
        self.mxfp8_allowed_backends = validate_mxfp8_backends(
            MXFP8_DEFAULT_BACKENDS if mxfp8_allowed_backends is
            None else tuple(mxfp8_allowed_backends))

        if self.tp_mode not in (TensorParallelMode.ROW,
                                TensorParallelMode.COLUMN, None):
            raise ValueError(
                f"Invalid tp_mode {self.tp_mode!r}; expected ROW, COLUMN, or None."
            )

        # Init TP sharding either from override or auto generated
        _uneven_tp_unsupported = {QuantAlgo.NVFP4_ARC}
        _quant_algo = quant_config.quant_algo if quant_config else None
        if override_tp_sharding is not None:
            if _quant_algo in _uneven_tp_unsupported:
                raise ValueError(
                    f"Uneven TP is not supported with QuantAlgo {_quant_algo}")
            self.tp_sharding = override_tp_sharding
            self._tp_sharding_is_auto = False
        elif self.tp_size > 1 and self.tp_mode is not None \
                and self.weights_loading_config.weight_mode == WeightMode.VANILLA \
                and _quant_algo not in _uneven_tp_unsupported \
                and not skip_create_weights_in_init:
            features = in_features if self.tp_mode == TensorParallelMode.ROW else out_features
            self.tp_sharding = self._auto_tp_sharding(features, quant_config)
            self._tp_sharding_is_auto = True
        else:
            self.tp_sharding = None
            self._tp_sharding_is_auto = False
            if self.tp_size > 1 and self.tp_mode is not None:
                features = in_features if self.tp_mode == TensorParallelMode.ROW else out_features
                assert features % self.tp_size == 0, (
                    f"Uneven TP not supported for this configuration "
                    f"(weight_mode={self.weights_loading_config.weight_mode}, "
                    f"quant_algo={_quant_algo}). "
                    f"features={features} must be divisible by tp_size={self.tp_size}."
                )

        self._gemm_allreduce_global_in_features = in_features
        self.in_features = self.calculate_local_in_features(in_features)
        self.out_features = self.calculate_local_out_features(out_features)

        # allgather with sizes=None requires every rank to hold the same shape, so an
        # unevenly sharded COLUMN output has to declare the per-rank widths explicitly.
        self.gather_output_sizes = None
        if self.gather_output and self.tp_size > 1 \
                and self.tp_mode == TensorParallelMode.COLUMN:
            if self._tp_sharding_is_auto:
                sizes = [
                    end - start for start, end in (
                        self._auto_tp_sharding(out_features, quant_config, rank)
                        for rank in range(self.tp_size))
                ]
                if len(set(sizes)) > 1:
                    self.gather_output_sizes = sizes
            elif self.tp_sharding is not None:
                # allgather concatenates in rank order, so gather_output assumes rank i
                # holds the i-th ascending, contiguous slice. _auto_tp_sharding
                # guarantees that; an arbitrary override guarantees neither the widths
                # nor the ordering, and `sizes` carries widths only — it cannot express
                # a permuted or non-contiguous layout even when the widths are equal.
                raise ValueError(
                    f"gather_output=True is not supported together with "
                    f"override_tp_sharding ({self.tp_sharding}); gather_output "
                    f"requires the rank-ordered contiguous layout that only "
                    f"automatic TP sharding provides.")

        if self.tp_mode == TensorParallelMode.COLUMN:
            reduce_output = False if self.mapping.enable_attention_dp else reduce_output

        self.all_reduce = AllReduce(mapping=self.mapping,
                                    strategy=allreduce_strategy,
                                    dtype=self.dtype) if reduce_output else None

        self._weights_created = False
        self._weights_transformed = False
        self.reduce_output = reduce_output
        # Set by enable_fp8_bias_epilogue(): the static FP8 GEMM adds the bias in its epilogue.
        self._fp8_fuse_bias = False
        self._output_slice_cache: Optional[Fp8BlockScaleWeightSliceCache] = None
        self.use_custom_cublas_mm = use_custom_cublas_mm
        self.use_cute_dsl_bf16_gemm = use_cute_dsl_bf16_gemm
        self.lora = lora

        if locality_domain_policy is None:
            locality_domain_policy = (get_model_extra_attrs()
                                      or {}).get("locality_domain_policy")
        self._locality_domain_policy = locality_domain_policy or LocalityDomainPolicy(
        )
        self.partition_plan = DISABLED_PLAN
        self._locality_domain_runtime = None
        self._locality_domain_weight_shards = None
        self._locality_domain_added_cutedsl_backend = False
        self._locality_domain_planned_quant_config = None
        self._refresh_fused_gemm_allreduce()

        self.enable_cuda_core = False
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability(
                torch.device('cuda:0'))
            # enable cuda core for sm89, sm120, and sm121
            self.enable_cuda_core = capability in ((8, 9), (12, 0), (12, 1))

        if not skip_create_weights_in_init:
            self.create_weights()

    def get_quant_method(self, quant_config: Optional[QuantConfig] = None):
        quant_method = get_quant_method(quant_config)
        method_type = type(quant_method)
        if method_type is W4A16NVFP4LinearMethod:
            # Marlin by default on SM120/121, explicit opt-in elsewhere.
            if MarlinNVFP4LinearMethod.is_enabled(self):
                return MarlinNVFP4LinearMethod()
        elif method_type is NVFP4LinearMethod:
            # The Marlin kernel is W4A16, so an explicit opt-in on a W4A4
            # checkpoint runs the weight-only method, which pads N/K to the
            # tile sizes the kernel requires. Reuse the same predicate the
            # ``uses_marlin_nvfp4`` property reads, so the method chosen here
            # and that property can never disagree on the SM.
            if _uses_marlin_nvfp4_backend(self):
                return MarlinNVFP4LinearMethod()
        return quant_method

    @staticmethod
    def _calc_shard(total, tp_size, rank):
        return (total // tp_size) * rank + min(total % tp_size, rank)

    def _auto_tp_sharding(self, features, quant_config, rank=None):
        """Auto-generate tp_sharding tuple based on quant alignment requirements.

        VANILLA mode only. Fused modes (FUSED_QKV, FUSED_GATE_UP) require explicit
        override_tp_sharding because individual sub-weight sizes (Q vs K vs V; gate
        vs up) are not knowable here — they aren't always equal (e.g. GQA), and
        cross-rank consistency must be decided by the caller.

        `rank` defaults to this module's own TP rank; pass an explicit rank to query
        another rank's range (e.g. to build the per-rank sizes an allgather needs).
        """
        assert self.weights_loading_config.weight_mode == WeightMode.VANILLA, (
            f"_auto_tp_sharding only supports VANILLA mode, got "
            f"{self.weights_loading_config.weight_mode}. Fused modes require "
            f"explicit override_tp_sharding.")
        rank = self.tp_rank if rank is None else rank
        alignment = get_quant_method(quant_config).get_tp_alignment(
            self.tp_mode, quant_config)
        if alignment <= 1:
            # No alignment constraint — use standard element-level distribution
            start = self._calc_shard(features, self.tp_size, rank)
            end = self._calc_shard(features, self.tp_size, rank + 1)
        else:
            # Distribute whole alignment-sized blocks across ranks
            assert features % alignment == 0, (
                f"Feature dim ({features}) must be divisible by quant alignment "
                f"({alignment}) for TP sharding")
            num_blocks = features // alignment
            block_start = self._calc_shard(num_blocks, self.tp_size, rank)
            block_end = self._calc_shard(num_blocks, self.tp_size, rank + 1)
            start = block_start * alignment
            end = block_end * alignment
        return (start, end)

    def _calculate_local_features_helper(self, features):
        if isinstance(self.tp_sharding, tuple):
            assert self.weights_loading_config.weight_mode == WeightMode.VANILLA
            start, end = self.tp_sharding
            return end - start
        elif isinstance(self.tp_sharding, dict):
            assert self.weights_loading_config.weight_mode in (
                WeightMode.FUSED_GATE_UP_LINEAR, WeightMode.FUSED_QKV_LINEAR)
            return sum(end - start for start, end in self.tp_sharding.values())
        else:
            assert features % self.tp_size == 0
            return features // self.tp_size

    def calculate_local_in_features(self, in_features):
        """Local input feature count after TP sharding (full size if not row-parallel)."""
        if self.tp_mode != TensorParallelMode.ROW:
            return in_features

        return self._calculate_local_features_helper(in_features)

    def calculate_local_out_features(self, out_features):
        """Local output feature count after TP sharding (full size if not column-parallel)."""
        if self.tp_mode != TensorParallelMode.COLUMN:
            return out_features

        return self._calculate_local_features_helper(out_features)

    def load_shard(
        self,
        weights: Union[Dict, torch.Tensor],
        label: Optional[str] = None,
        device: torch.device = torch.device('cpu'),
        name: Optional[str] = None,
        flip_tp: bool = False,  # for input activation scales
        scale_span: Optional[int] = None,
        # number of elms in a given "slot", used for fp4 since
        # 2 are packed in each 8 bit element of the tensor
        elm_packing: int = 1,
    ) -> torch.Tensor:
        """Slice a weight tensor for this rank's TP shard.

        Unified entry point for module-aware weight loading: respects
        `self.tp_sharding` (uneven TP overrides, fused QKV/gate-up dicts) and
        quant-specific knobs (`scale_span`, `elm_packing`). Pass `weights` as a
        dict with `label` to pick the entry, or as a bare tensor when there's
        only one. Supersedes the free function `load_weight_shard`.
        """
        if label:
            if label not in weights:
                return None
            weight = weights[label]
        else:
            weight = weights

        # Skip device transfers on integrated GPUs to conserve shared memory
        if weight.device.type != device.type and is_device_integrated():
            # For integrated GPU systems (e.g., DGX Spark), CPU and GPU share limited physical memory.
            # Avoiding device transfers reduces memory consumption and unnecessary data copies,
            # enabling support for larger models on memory-constrained systems.
            logger.warning_once(
                f"[Linear.load_shard] Skipping device transfer from {weight.device} to {device} on integrated GPU to conserve shared memory.",
                key="load_weight_shard_skip_device_transfer_with_integrated_gpu"
            )
            device = weight.device
        if isinstance(weight, torch.Tensor):
            tensor_shape = weight.shape

            def maybe_convert_to_torch_tensor(tensor: torch.Tensor,
                                              indices: list[slice]
                                              | None = None):
                if indices is None:
                    # Avoid unnecessary copy
                    return _to_device(tensor, device)
                else:
                    return _to_device(tensor[indices], device)

        # WAR to check whether it is a safetensor slice since safetensor didn't register the type to the module
        # safetensors slice, supports lazy loading, type(weight) is `builtin.PySafeSlice`
        elif hasattr(weight, "get_shape"):
            tensor_shape = weight.get_shape()

            def maybe_convert_to_torch_tensor(
                tensor, indices: Union[slice, tuple[slice]] = slice(None)):
                return tensor[indices].to(device)
        else:
            raise ValueError(f'unsupported weight type: {type(weight)}')
        if self.tp_mode is None or self.tp_size <= 1:
            return maybe_convert_to_torch_tensor(weight)

        tp_mode = TensorParallelMode.flip(
            self.tp_mode) if flip_tp else self.tp_mode
        split_dim = TensorParallelMode.split_dim(tp_mode)

        if len(tensor_shape) == 1 and split_dim == 1:
            return maybe_convert_to_torch_tensor(weight)

        width = tensor_shape[split_dim]
        if width == 1:
            return maybe_convert_to_torch_tensor(weight)

        if self.tp_sharding is None:
            slice_start = self._calc_shard(width, self.tp_size, self.tp_rank)
            slice_end = self._calc_shard(width, self.tp_size, self.tp_rank + 1)
        else:
            if isinstance(self.tp_sharding, tuple):
                slice_start, slice_end = self.tp_sharding
            elif isinstance(self.tp_sharding, dict):
                slice_start, slice_end = self.tp_sharding[name]
            else:
                raise TypeError(
                    f"Unsupported tensor-parallel sharding: {type(self.tp_sharding)}"
                )

            if scale_span:
                assert slice_end % scale_span == 0 and slice_start % scale_span == 0
                slice_start //= scale_span
                slice_end //= scale_span

            assert slice_start % elm_packing == 0 and slice_end % elm_packing == 0
            slice_start //= elm_packing
            slice_end //= elm_packing

        slice_obj = [slice(d) for d in tensor_shape]
        slice_obj[split_dim] = slice(slice_start, slice_end)
        return maybe_convert_to_torch_tensor(weight, tuple(slice_obj))

    def create_weights(self):
        if self._weights_created:
            if (self._locality_domain_policy.enabled and self.quant_config
                    is not self._locality_domain_planned_quant_config):
                raise RuntimeError(
                    "Linear quant_config changed after weights were created; "
                    "reset _weights_created and recreate the weight schema.")
            return
        self._replan_locality_domain()
        self.create_weights_impl()

    def create_weights_impl(self):
        if self._weights_created:
            return

        self.rebuild_tensor_metadata = {}

        self.quant_method = self.get_quant_method(self.quant_config)
        self.quant_method.create_weights(self, self.in_features,
                                         self.out_features, self.has_bias,
                                         self.dtype)

        self._weights_created = True
        self._weights_transformed = False

    @property
    def has_any_quant(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_any_quant(
            exclude_kv_cache=True)

    @property
    def has_fp8_qdq(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_fp8_qdq(
        )

    @property
    def has_fp8_rowwise(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_fp8_rowwise(
        )

    @property
    def has_fp8_block_scales(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_fp8_block_scales(
        )

    @property
    def has_nvfp4(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_nvfp4(
        )

    def prefers_bf16_swiglu_input(self, gate_up: torch.Tensor,
                                  swiglu_limit: Optional[float]) -> bool:
        """Whether SwiGLU of ``gate_up`` should feed this layer BF16 rows rather than its fused
        FP8 quantization."""
        return self.quant_method.prefers_bf16_swiglu_input(
            self, gate_up, swiglu_limit)

    def can_use_cute_dsl_nvfp4_swiglu_blackwell(self) -> bool:
        """Return whether this layer can use the Blackwell NVFP4 SwiGLU op.

        Keep this predicate shared by weight transformation and forward
        dispatch so a fallback backend never consumes the fused layout.
        """
        return (self.use_cute_dsl_nvfp4_swiglu_blackwell
                and self.use_cute_dsl_blockscaling_mm
                and IS_CUTLASS_DSL_AVAILABLE
                and self.has_nvfp4_activation_quantization
                and get_sm_version() in (100, 103) and not self.has_bias
                and not self.partition_plan.enabled)

    @property
    def requires_unquantized_activation(self):
        assert self._weights_created
        return self.quant_method.requires_unquantized_activation

    @property
    def has_nvfp4_activation_quantization(self):
        assert self._weights_created
        return self.quant_method.quantizes_nvfp4_activations

    @property
    def uses_marlin_nvfp4(self):
        assert self._weights_created
        return (isinstance(self.quant_method, MarlinNVFP4LinearMethod)
                or (type(self.quant_method) is NVFP4LinearMethod
                    and _uses_marlin_nvfp4_backend(self)))

    @property
    def has_weight_only_quant(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.is_weight_only(
        )

    @property
    def has_w4a16_awq(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.is_int4_weight_only_per_group(
        ) and self.quant_config.quant_algo == QuantAlgo.W4A16_AWQ

    @property
    def has_w4a8_awq(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.is_int4_weight_only_per_group(
        ) and self.quant_config.quant_algo == QuantAlgo.W4A8_AWQ

    @property
    def has_w4a8_nvfp4_fp8(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_w4a8_nvfp4_fp8(
        )

    @property
    def has_w4a8_mxfp4_fp8(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_w4a8_mxfp4_fp8(
        )

    @property
    def has_mxfp8(self):
        assert self._weights_created
        return self.quant_config is not None and self.quant_config.layer_quant_mode.has_mxfp8(
        )

    def static_fp8_input_scale(self, rows: int) -> Optional[torch.Tensor]:
        """The static per-tensor scale with which a producer may hand this FP8 QDQ layer its E4M3 input for ``rows``
        rows (the bytes apply() would quantize), or None: other quantization, LoRA, bias, or rows on the low-M
        path, whose BF16- and E4M3-input runners are tuned apart."""
        if (type(self.quant_method) is not FP8QDQLinearMethod
                or self.lora is not None or self.bias is not None
                or low_m_gemm_takes_rows(self, rows)):
            return None
        scale = self.quant_method.get_static_input_scale(self)
        if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
            return None
        return scale

    def apply_linear(self,
                     input,
                     bias,
                     lora_params: Optional[dict] | None = None,
                     layer_idx: Optional[int] | None = None):
        if self._locality_domain_weight_shards is not None:
            if self.lora is not None and bool(lora_params):
                return LoraLayer.forward_with_base(
                    lambda: self._run_linear_locality_domain(input, bias),
                    (self.lora, ), input, lora_params, layer_idx)
            return self._run_linear_locality_domain(input, bias)
        if self.lora is not None and bool(lora_params):
            output = LoraLayer.forward_with_base(
                lambda: self.quant_method.apply(self, input, bias),
                (self.lora, ),
                input,
                lora_params,
                layer_idx,
            )
        else:
            output = self.quant_method.apply(self, input, bias)
        return output

    def apply_linear_allreduce(self,
                               input,
                               bias,
                               layer_idx: Optional[int] | None = None):
        output = self.quant_method.apply_linear_allreduce(
            self, input, bias, self.tp_rank, self.mapping.tp_group)
        return output

    def _fused_gemm_allreduce_applies(self, rows: int) -> bool:
        """Whether an eligible call with ``rows`` rows runs the fused path.

        Every rank must take the same path, so the rule may read only values
        that all ranks share, such as the rows, the output width and the TP
        size, and never the local input width, which can differ across ranks.
        A call that falls back runs the unfused path and keeps the prepared
        binding.
        """
        # Ranks agree on the workspace size during setup.
        workspace_size = self._fused_gemm_allreduce_workspace_size
        if workspace_size > 0 and (rows * self.weight.shape[0] *
                                   self.dtype.itemsize > workspace_size):
            return False
        return not (isinstance(self.quant_method, FP8RowwiseLinearMethod)
                    and rows < _FP8_ROWWISE_GEMM_ALLREDUCE_MIN_ROWS)

    def _maybe_fuse_bias_into_allreduce(
        self,
        bias: Optional[torch.Tensor],
        all_reduce_params: Optional[AllReduceParams] = None,
    ) -> bool:
        if self.tp_size > 1:
            fuse_bias_into_all_reduce = (
                bias is not None and all_reduce_params is not None
                and (all_reduce_params.fusion_op
                     == AllReduceFusionOp.RESIDUAL_RMS_NORM))
            if fuse_bias_into_all_reduce:
                all_reduce_params.bias = bias
                return True
        else:
            assert all_reduce_params is None or all_reduce_params.enable_allreduce is False, "Cannot fuse norm/residual/bias ops into allreduce op since we do not call allreduce op when tp_size is 1."
            return False

    def forward_slice(self, input: torch.Tensor, start: int,
                      end: int) -> torch.Tensor:
        """Project a contiguous range of this rank's output features.

        The range is local to the existing COLUMN shard. This reuses its
        loaded weights and quantization without materializing all outputs.

        Args:
            input: Activations with shape [..., in_features].
            start: First output feature in the local weight shard.
            end: Exclusive end of the local output feature range.

        Returns:
            A contiguous tensor with shape [..., end - start].
        """
        self.prepare_output_slice(start, end)
        return self.quant_method.apply_slice(self, input, start, end)

    def prepare_output_slice(self, start: int, end: int) -> None:
        """Validate output slicing and prepare method-specific state."""
        if self.tp_mode == TensorParallelMode.ROW or self.gather_output:
            raise ValueError(
                "Output slicing requires a local COLUMN projection")
        if not 0 <= start < end <= self.weight.shape[0]:
            raise ValueError(f"Invalid output feature range [{start}, {end})")
        if self._locality_domain_weight_shards is not None or self.lora is not None:
            raise NotImplementedError(
                "Output slicing does not support locality-domain shards or LoRA"
            )
        self.quant_method.prepare_output_slice(self, start, end)

    def forward(
        self,
        input: Union[torch.Tensor, Fp4QuantizedTensor, Tuple[torch.Tensor,
                                                             torch.Tensor]],
        *,
        all_reduce_params: Optional[AllReduceParams] = None,
        lora_params: Optional[dict] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        if self.tp_mode == TensorParallelMode.ROW:
            use_locality_domain = self.partition_plan.enabled
            # The fused GEMM-allreduce and NCCL-window GEMM paths consume the
            # module's full weight tensors. locality domain releases those tensors after
            # creating localized shards, so ROW-TP must first run the
            # shard-aware GEMM and then all-reduce its partial output.
            use_fused_gemm_allreduce = (not use_locality_domain
                                        and self.use_fused_gemm_allreduce
                                        and lora_params is None)
            if use_fused_gemm_allreduce and all_reduce_params is not None:
                use_fused_gemm_allreduce = all_reduce_params.enable_allreduce and all_reduce_params.fusion_op == AllReduceFusionOp.NONE
            if use_fused_gemm_allreduce:
                if isinstance(input, Fp4QuantizedTensor):
                    input_tensor = input.fp4_tensor
                elif isinstance(input, tuple):
                    input_tensor = input[0]
                else:
                    input_tensor = input
                use_fused_gemm_allreduce = self._fused_gemm_allreduce_applies(
                    math.prod(input_tensor.shape[:-1]))

            bias = None if (self.tp_rank > 0) else self.bias
            fused_norm = None
            if (self.reduce_output and all_reduce_params is not None
                    and all_reduce_params.enable_allreduce
                    and all_reduce_params.fusion_op != AllReduceFusionOp.NONE
                    and not use_locality_domain and lora_params is None):
                fused_norm = self.quant_method.apply_linear_allreduce_norm(
                    self, input, all_reduce_params)
            if fused_norm is not None:
                output = fused_norm
            elif self.reduce_output:
                if use_fused_gemm_allreduce:
                    return self.apply_linear_allreduce(input, self.bias,
                                                       layer_idx)
                fuse_bias = self._maybe_fuse_bias_into_allreduce(
                    bias, all_reduce_params)
                bias = None if fuse_bias else bias
                # Write GEMM output directly into the NCCL window buffer when
                # available so allreduce reads it without a copy. apply()
                # derives output_buffer_kind from supports_nccl_symmetric_memory_window_output
                # (ClassVar); a failed window allocation falls back gracefully
                # inside the C++ allocate_output.
                use_nccl_symmetric_memory_window = (
                    not use_locality_domain and self.all_reduce is not None
                    and self.quant_method.
                    supports_nccl_symmetric_memory_window_output
                    and self.all_reduce.uses_nccl_symmetric_memory_window()
                    and not (self.lora is not None and lora_params))
                if use_nccl_symmetric_memory_window:
                    output = self.quant_method.apply(self, input, bias)
                else:
                    output = self.apply_linear(input, bias, lora_params,
                                               layer_idx)
                output = self.all_reduce(output,
                                         all_reduce_params=all_reduce_params)
            else:
                output = self.apply_linear(input, bias, lora_params, layer_idx)
        elif self.tp_mode == TensorParallelMode.COLUMN:
            output = self.apply_linear(input, self.bias, lora_params, layer_idx)
            if self.gather_output:
                from ..distributed import allgather
                output = allgather(output,
                                   self.mapping,
                                   sizes=self.gather_output_sizes)
        else:
            output = self.apply_linear(input, self.bias, lora_params, layer_idx)

        return output

    def enable_fp8_bias_epilogue(self) -> bool:
        """Add the bias in the static FP8 GEMM's epilogue. Call after weights are loaded;
        returns whether the quantization method supports it for this layer."""
        self._fp8_fuse_bias = self.quant_method.supports_cublas_epilogues(self)
        return self._fp8_fuse_bias

    def produces_partial_output(self) -> bool:
        """Whether each rank's GEMM output is a partial sum across tensor-parallel ranks.

        True for any row-parallel layer with tp_size > 1, whether forward() reduces it
        (reduce_output) or a wrapper reduces it later (e.g. token-sharded TP's
        reduce-scatter, which sets reduce_output=False). Fused epilogues on such an output
        (bias, FP8 quantization) would run before the reduction and count the bias once
        per rank.
        """
        return self.tp_mode == TensorParallelMode.ROW and self.tp_size > 1

    def forward_without_bias(
            self, input: Union[torch.Tensor,
                               Fp4QuantizedTensor]) -> torch.Tensor:
        """The output without the bias, for callers that add the bias in a later fused kernel.

        Only for layers whose output is not a tensor-parallel partial sum.
        """
        if self.produces_partial_output() or self.gather_output:
            raise ValueError(
                "forward_without_bias does not support tensor-parallel output reduction."
            )
        return self.apply_linear(input, None, None, None)

    def load_weights(self,
                     weights: List[Dict],
                     allow_partial_loading: bool = False):
        assert self._weights_created

        weight_mode = self.weights_loading_config.weight_mode
        if not isinstance(self.quant_method,
                          (UnquantizedLinearMethod, FP8BlockScalesLinearMethod,
                           NVFP4LinearMethod, MXFP8LinearMethod)):
            assert allow_partial_loading is False, (
                f"{type(self.quant_method).__name__} does not support "
                "allow_partial_loading")
        self._weights_transformed = False
        self._output_slice_cache = None
        self.quant_method.load_weights(
            self,
            weights,
            weight_mode,
            allow_partial_loading=allow_partial_loading)

    def process_weights_after_loading(self):
        self.quant_method.process_weights_after_loading(self)

    def transform_weights(self) -> None:
        if self._weights_transformed:
            return
        self._output_slice_cache = None
        self.quant_method.transform_weights(self)
        # Localized allocations and full-weight release belong to the mutating
        # stage so both staged ModelLoader walks and post_load_weights run them.
        if self._locality_domain_runtime is not None:
            shards = self._split_weights_for_locality_domain()
            self._locality_domain_runtime.prepare_for_capture(
                self.partition_plan)
            self._locality_domain_weight_shards = shards
            self._save_locality_domain_reload_metadata()
            # Free full weights — shards on localized memory are the source of
            # truth now. Keep bias because forward() uses it to preserve the
            # module's logical bias contract and to support fused allreduce bias.
            self.weight = Parameter(self.weight.new_empty(0),
                                    requires_grad=False)
            if self.partition_plan.op_kind == "nvfp4_linear":
                self.weight_scale = Parameter(self.weight_scale.new_empty(0),
                                              requires_grad=False)
        self._weights_transformed = True

    def cache_derived_state(self) -> None:
        self.quant_method.cache_derived_state(self)
        self._weights_transformed = True

    def post_load_weights(self) -> None:
        self.transform_weights()

    def prepare_fused_gemm_allreduce(self, device: torch.device) -> None:
        """Collectively bind eligible fusion before inference/capture."""
        if (not self.use_fused_gemm_allreduce or self.partition_plan.enabled):
            return

        if not mpi_disabled():
            runner = getattr(self, '_fp4_gemm_allreduce_runner', None)
            if runner is None:
                runner = Fp4GemmAllreduceRunner(self.dtype,
                                                self.tp_rank,
                                                self.mapping.tp_group,
                                                device=device)
                self._fp4_gemm_allreduce_runner = runner
        else:
            fp8_block_scaled = (self.quant_config is not None
                                and self.quant_config.quant_algo
                                == QuantAlgo.FP8_BLOCK_SCALES)
            fp8_rowwise = (self.quant_config is not None and
                           self.quant_config.layer_quant_mode.has_fp8_rowwise())
            if fp8_block_scaled:
                runner_attribute = (
                    '_torch_dist_fp8_blockscale_gemm_allreduce_runner')
                runner_type = Fp8BlockScaleGemmAllreduceRunner
            elif fp8_rowwise:
                runner_attribute = (
                    '_torch_dist_fp8_rowwise_gemm_allreduce_runner')
                runner_type = Fp8RowwiseGemmAllreduceRunner
            else:
                runner_attribute = '_torch_dist_gemm_allreduce_runner'
                runner_type = GemmAllreduceRunner
            runner = getattr(self, runner_attribute, None)
            if runner is None:
                runner = runner_type(self.dtype,
                                     self._gemm_allreduce_process_group, device)
                setattr(self, runner_attribute, runner)
        if not runner.prepare(self.weight.shape[0]):
            # Every rank agrees on slot exhaustion or TorchDist allocation OOM
            # during preparation and keeps this layer unfused.
            self.use_fused_gemm_allreduce = False
        else:
            self._fused_gemm_allreduce_workspace_size = (
                torch.ops.trtllm.gemm_allreduce_workspace_size())

    def pre_reload_weights(self):
        self._output_slice_cache = None
        assert hasattr(
            self.quant_method, "pre_reload_weights"
        ), "pre_reload_weights is not supported for this quant method"
        had_locality_domain_shards = self._locality_domain_weight_shards is not None
        if had_locality_domain_shards:
            # Drop localized sources before allocating the full reload schema.
            # post_load_weights() will rebuild the localized shards after the
            # new weights have been loaded and transformed.
            self._locality_domain_weight_shards = None
        self.quant_method.pre_reload_weights(self)
        if had_locality_domain_shards:
            # transform_weights() must treat the new full parameters as the
            # first generation. In particular, padding transforms populate
            # fresh reusable metadata instead of referencing released tensors.
            self.rebuild_tensor_metadata = {}
            self._weights_transformed = False

    def _refresh_fused_gemm_allreduce(self) -> None:
        """Recompute the fused GEMM/all-reduce gate from final quantization."""
        self._gemm_allreduce_process_group = None
        self._gemm_allreduce_group_name = None
        self._fused_gemm_allreduce_workspace_size = 0
        self.use_fused_gemm_allreduce = False
        if not all([
                self.reduce_output,
                self.dtype in (torch.float16, torch.bfloat16),
                self.out_features % 64 == 0,
                self.tp_mode == TensorParallelMode.ROW,
                self.tp_size > 1,
                self._enable_gemm_allreduce_fusion,
                os.environ.get("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "0")
                == "1",
        ]):
            return

        if not mpi_disabled():
            eligible = (quant_config_has_nvfp4_activation_quantization(
                self.quant_config) and get_sm_version() >= 100
                        and self.in_features % 128 == 0
                        and ipc_nvls_supported())
        else:
            if not ENABLE_TORCH_DIST_NVLS:
                return
            if not getattr(self.mapping, "_supports_torch_dist_gemm_allreduce",
                           False):
                return
            unquantized = self.quant_config is None or self.quant_config.quant_algo is None
            fp8_rowwise = (self.quant_config is not None and
                           self.quant_config.layer_quant_mode.has_fp8_rowwise())
            if (unquantized or fp8_rowwise) and self.tp_size > 8:
                return
            fp8_block_scaled = (self.quant_config is not None
                                and self.quant_config.quant_algo
                                == QuantAlgo.FP8_BLOCK_SCALES)
            if get_sm_version() != 90 or not (
                    unquantized or fp8_rowwise or
                (fp8_block_scaled and self.dtype == torch.bfloat16)):
                return
            # Every rank must select the same collective. Custom shard layouts
            # cannot be proven eligible from this rank's local width alone.
            if self.tp_sharding is not None and not self._tp_sharding_is_auto:
                return
            if self._tp_sharding_is_auto:
                widths = [
                    end - start
                    for start, end in (self._auto_tp_sharding(
                        self._gemm_allreduce_global_in_features,
                        self.quant_config, rank)
                                       for rank in range(self.tp_size))
                ]
            else:
                widths = [
                    self._gemm_allreduce_global_in_features // self.tp_size
                ]
            # The rowwise kernel needs only 16-byte aligned FP8 rows.
            width_alignment = 16 if fp8_rowwise else 128
            if any(width == 0 or width % width_alignment for width in widths):
                return
            if fp8_block_scaled:
                runner_name = 'Fp8BlockScaleGemmAllreduceRunner'
            elif fp8_rowwise:
                runner_name = 'Fp8RowwiseGemmAllreduceRunner'
            else:
                runner_name = 'GemmAllreduceRunner'
            try:
                getattr(torch.classes.trtllm, runner_name)
            except RuntimeError:
                # OSS_CUTLASS_ALLREDUCE_GEMM=OFF omits these custom classes.
                return
            try:
                self._gemm_allreduce_process_group = self.mapping.tp_group_pg
            except (AttributeError, NotImplementedError):
                return
            eligible = self._gemm_allreduce_process_group is not None
            if eligible and fp8_rowwise:
                # The rowwise op names its group, so a compiled forward reads
                # only this string.
                self._gemm_allreduce_group_name = (
                    self._gemm_allreduce_process_group.group_name)
            # TorchDist agrees on NVLS support during collective preparation.
        self.use_fused_gemm_allreduce = eligible

    def _replan_locality_domain(self) -> None:
        """Plan locality domain execution from the final effective Linear config."""
        if self._weights_created:
            raise RuntimeError(
                "Cannot replan locality domain Linear while its weight schema is live; "
                "reset and recreate the module weights after changing "
                "quantization.")
        if self._locality_domain_weight_shards is not None:
            raise RuntimeError(
                "Cannot replan locality domain Linear after localized weight shards were "
                "created; reload the module weights before changing its "
                "quantization or locality domain policy.")

        planner = LocalityDomainExecutionPlanner(self._locality_domain_policy)
        plan = planner.plan_linear(
            self.in_features,
            self.out_features,
            self.quant_config,
            self.weights_loading_config.weight_mode,
            dtype=self.dtype,
            use_cute_dsl_bf16_gemm=self.use_cute_dsl_bf16_gemm,
            enable_locality_domain_bf16_linear=self.
            enable_locality_domain_bf16_linear,
        )
        if (plan.enabled and self.weights_loading_config.weight_mode
                == WeightMode.FUSED_GATE_UP_LINEAR):
            half_n = self.out_features // 2
            expected_mapping = {
                "gate": (0, half_n),
                "up": (half_n, half_n),
            }
            if self.fused_weight_shard_indices_mapping != expected_mapping:
                plan = LinearPartitionPlan(
                    enabled=False,
                    reason_if_disabled=
                    ("locality domain fused gate/up Linear requires canonical "
                     "[gate | up] shard mapping"),
                )

        if self._locality_domain_added_cutedsl_backend:
            self.nvfp4_allowed_backends.remove("cutedsl")
            self._locality_domain_added_cutedsl_backend = False
        if (plan.enabled and plan.op_kind == "nvfp4_linear"
                and "cutedsl" not in self.nvfp4_allowed_backends):
            self.nvfp4_allowed_backends.append("cutedsl")
            self._locality_domain_added_cutedsl_backend = True

        self.partition_plan = plan
        self._locality_domain_runtime = (LocalityDomainRuntime(
            plan.num_partitions) if plan.enabled else None)
        self._locality_domain_planned_quant_config = self.quant_config
        self._refresh_fused_gemm_allreduce()

    def _run_linear_locality_domain(self, input, bias):
        if self.partition_plan.op_kind == "nvfp4_linear":
            return self._run_nvfp4_linear_locality_domain(input, bias)
        if self.partition_plan.op_kind == "bf16_linear":
            return self._run_bf16_linear_locality_domain(input, bias)
        raise RuntimeError(
            f"Unsupported locality domain Linear operation: {self.partition_plan.op_kind}"
        )

    def _run_nvfp4_linear_locality_domain(self, input, bias):
        """Execute a partitioned linear across both locality domain partitions.

        The composite CuTe DSL op tunes with both partitions active, then
        launches the same tactic on both partition streams. Each kernel writes
        directly into its slice of a shared, strided output buffer.

        Args:
            bias: Caller-controlled bias. None means skip bias (e.g. ROW
                  parallel tp_rank > 0, or fused into allreduce).
        """
        shards = self._locality_domain_weight_shards
        layout = self.partition_plan.layout
        assert layout is not None, "locality domain Linear requires partition layout metadata"
        num_p = layout.num_partitions
        assert num_p == 2, "locality domain Linear requires exactly two partitions"
        n = layout.logical_axis_extent

        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden)
        original_shape = None
        if isinstance(input, Fp4QuantizedTensor) and input.fp4_tensor.dim() > 2:
            original_shape = input.fp4_tensor.shape
            input = Fp4QuantizedTensor(
                fp4_tensor=input.fp4_tensor.reshape(-1,
                                                    input.fp4_tensor.shape[-1]),
                scaling_factor=input.scaling_factor,
                is_sf_swizzled=input.is_sf_swizzled,
                unquantized_hidden_states=input.unquantized_hidden_states,
            )
        elif isinstance(input, tuple) and input[0].dim() > 2:
            original_shape = input[0].shape
            input = (
                input[0].reshape(-1, input[0].shape[-1]),
                input[1],
            )
        elif not isinstance(input,
                            (tuple, Fp4QuantizedTensor)) and input.dim() > 2:
            original_shape = input.shape
            input = input.reshape(-1, input.shape[-1])

        # Quantize input once (shared across partitions)
        act_fp4, act_sf, alpha = self.quant_method._input_prepare(self, input)
        m = act_fp4.shape[0]

        # Each shard's N may be padded beyond out_features / num_partitions.
        shard_n = layout.per_partition_axis_extent(padded=True)
        assert shards[0]['weight'].size(0) == shard_n
        full_n = layout.padded_axis_extent

        # Output buffer: full_n to accommodate padding, truncated at the end
        output = torch.empty(m, full_n, dtype=self.dtype, device=act_fp4.device)

        torch.ops.trtllm.cute_dsl_nvfp4_gemm_locality_domain_inplace_rubin(
            act_fp4,
            shards[0]['weight'],
            shards[1]['weight'],
            act_sf,
            shards[0]['weight_scale'],
            shards[1]['weight_scale'],
            alpha,
            self.dtype,
            False,
            True,
            output,
        )

        # Truncate padded columns if needed
        if full_n > n:
            output = output[:, :n].contiguous()

        if bias is not None:
            output.add_(bias)

        if original_shape is not None:
            output = output.reshape(*original_shape[:-1], output.shape[-1])

        return output

    def _run_bf16_linear_locality_domain(
        self,
        input: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Execute a BF16 Linear with output-N split across two locality domains."""
        shards = self._locality_domain_weight_shards
        layout = self.partition_plan.layout
        assert shards is not None
        assert layout is not None, "locality domain BF16 Linear requires layout metadata"
        assert layout.num_partitions == 2
        assert input.dtype == torch.bfloat16

        original_shape = input.shape
        input_2d = input.reshape(-1, input.shape[-1]).contiguous()
        output = torch.empty(
            input_2d.shape[0],
            layout.logical_axis_extent,
            dtype=output_dtype,
            device=input.device,
        )
        if input_2d.shape[0] > 0:
            torch.ops.trtllm.cute_dsl_bf16_gemm_locality_domain_inplace_rubin(
                input_2d,
                shards[0]["weight"],
                shards[1]["weight"],
                output,
                True,
            )
        if bias is not None:
            output.add_(bias)
        return output.reshape(*original_shape[:-1], output.shape[-1])

    def _save_locality_domain_reload_metadata(self) -> None:
        """Keep only the original schemas needed to rebuild released weights."""
        parameter_names = ["weight"]
        if self.partition_plan.op_kind == "nvfp4_linear":
            parameter_names.append("weight_scale")

        for parameter_name in parameter_names:
            metadata = self.rebuild_tensor_metadata.get(parameter_name)
            if metadata is None:
                meta_tensor = getattr(self, parameter_name).to("meta")
            else:
                meta_tensor = metadata["meta"]
            # Do not retain metadata["param"]: it aliases the transformed full
            # weight and would defeat releasing it after localization.
            self.rebuild_tensor_metadata[parameter_name] = {"meta": meta_tensor}

    def _split_weights_for_locality_domain(self):
        if self.partition_plan.op_kind == "nvfp4_linear":
            return self._split_nvfp4_weights_for_locality_domain()
        if self.partition_plan.op_kind == "bf16_linear":
            return self._split_bf16_weights_for_locality_domain()
        raise RuntimeError(
            f"Unsupported locality domain Linear operation: {self.partition_plan.op_kind}"
        )

    def _split_nvfp4_weights_for_locality_domain(self):
        """Split full-N weights into per-partition shards on localized memory.

        Called after normal load + post_load so weight/weight_scale are final
        (including padding and interleaving).

        Weight (dim=0 is N, may be padded): split along dim=0.
        Weight_scale: unswizzle to 2D → split unpadded rows → re-swizzle each
            partition (swizzle_sf handles per-partition padding internally).
        """
        num_p = self.partition_plan.num_partitions
        layout = make_nvfp4_linear_output_layout(
            self.out_features,
            self.in_features,
            num_p,
            padded_out_features=self.weight.size(0),
        )

        # Validate padding split invariant: splitting the full weight evenly
        # must not introduce per-partition padding gaps in the output layout.
        layout_reason = layout.disabled_reason_for_padding_free_split()
        assert layout_reason is None, layout_reason
        assert self.partition_plan.layout == layout, (
            f"Runtime layout {layout} does not match planner layout "
            f"{self.partition_plan.layout}")
        if (self.weights_loading_config.weight_mode ==
                WeightMode.FUSED_GATE_UP_LINEAR):
            half_n = self.out_features // 2
            assert self.fused_weight_shard_indices_mapping == {
                "gate": (0, half_n),
                "up": (half_n, half_n),
            }, ("locality domain fused gate/up Linear requires canonical [gate | up] "
                "row layout")

        # Unswizzle weight_scale to 2D, split unpadded N rows, re-swizzle.
        # We split on unpadded rows because the swizzle pattern is not simply
        # splittable; re-swizzle handles per-partition padding internally.
        sv = self.scaling_vector_size
        scale_rows = fp4_utils.pad_up(self.out_features, 128)
        ws_unswizzled = unswizzle_sf(
            self.weight_scale.data,
            scale_rows,
            self.in_features,
            sv,
        )

        shards = []
        for pid in range(num_p):
            padded_slice = layout.partition_axis_slice(pid, padded=True)
            logical_slice = layout.partition_axis_slice(pid, padded=False)
            with self._locality_domain_runtime.partition_weight_context(pid):
                ws_part = ws_unswizzled[logical_slice].contiguous()
                # The interleave op creates its output while the partition's
                # localized memory pool is active.
                ws_part_swizzled = torch.ops.trtllm.block_scale_interleave(
                    ws_part.unsqueeze(0))
                shard = {
                    'weight':
                    _copy_to_new_cuda_allocation(self.weight[padded_slice]),
                    'weight_scale':
                    ws_part_swizzled,
                }
                shards.append(shard)
        return shards

    def _split_bf16_weights_for_locality_domain(self):
        """Split BF16 output rows into fresh allocations in localized pools."""
        assert self._locality_domain_runtime is not None
        assert self.weight.dtype == torch.bfloat16
        layout = make_bf16_linear_output_layout(
            self.out_features,
            self.in_features,
            self.partition_plan.num_partitions,
        )
        layout_reason = layout.disabled_reason_for_padding_free_split()
        assert layout_reason is None, layout_reason
        assert self.partition_plan.layout == layout, (
            f"Runtime layout {layout} does not match planner layout "
            f"{self.partition_plan.layout}")
        assert tuple(self.weight.shape) == layout.logical_shape
        if (self.weights_loading_config.weight_mode ==
                WeightMode.FUSED_GATE_UP_LINEAR):
            half_n = self.out_features // 2
            assert self.fused_weight_shard_indices_mapping == {
                "gate": (0, half_n),
                "up": (half_n, half_n),
            }, ("locality domain BF16 fused gate/up Linear requires canonical "
                "[gate | up] row layout")

        shards = []
        for partition_id in range(layout.num_partitions):
            weight_slice = layout.partition_axis_slice(partition_id,
                                                       padded=False)
            with self._locality_domain_runtime.partition_weight_context(
                    partition_id):
                shards.append({
                    "weight":
                    _copy_to_new_cuda_allocation(self.weight[weight_slice])
                })
        return shards


def is_static_nvfp4_input_eligible(linear) -> bool:
    """Whether `linear` consumes a static (calibrated) NVFP4 input, making it
    eligible to have its input-quantize folded into a producing RMSNorm.

    Eligible iff the Linear quantizes activations to NVFP4, has a calibrated
    (static) `input_scale`, has no AWQ `pre_quant_scale`, is not forced to
    dynamic quantization, and accepts a pre-quantized input. This is the single
    canonical definition shared by every NVFP4-fold site (the layer-boundary /
    dense folds in modeling_deepseekv3.py and the q_a_layernorm -> q_b_proj fold
    in attention.py's MLA) so the gate cannot drift between them.
    """
    if linear is None:
        return False
    return (getattr(linear, "has_nvfp4_activation_quantization", False)
            and not getattr(linear, "force_dynamic_quantization", False)
            and getattr(linear, "input_scale", None) is not None
            and getattr(linear, "pre_quant_scale", None) is None
            and not getattr(linear, "requires_unquantized_activation", False))


def is_dynamic_nvfp4_input_eligible(linear) -> bool:
    """Whether `linear` consumes a dynamic NVFP4 input carrying reciprocal_scale,
    making it eligible to receive pre-quantized input from a deferred scale producer."""
    if linear is None:
        return False
    return (getattr(linear, "has_nvfp4_activation_quantization", False)
            and getattr(linear, "force_dynamic_quantization", False)
            and getattr(linear, "pre_quant_scale", None) is None
            and not getattr(linear, "requires_unquantized_activation", False)
            and getattr(linear, "weight_scale_2", None) is not None)


class NVFP4ARCLinearMethod(NVFP4LinearMethod):

    supports_nccl_symmetric_memory_window_output: ClassVar[bool] = True
    requires_unquantized_activation: ClassVar[bool] = True
    supports_dynamic_activation_quantization: ClassVar[bool] = False

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        module.residual_dim = in_features
        module.in_features_with_residual = in_features + module.residual_dim
        module.reorder_index = Parameter(torch.arange(in_features,
                                                      dtype=torch.int16),
                                         requires_grad=False)
        super().create_weights(module, module.in_features_with_residual,
                               out_features, bias, dtype)

    def _input_prepare(self, module: Linear, input: torch.Tensor):
        if isinstance(input, Fp4QuantizedTensor) or isinstance(input, tuple):
            raise RuntimeError(
                "No quantization fusion for TwoFP4 now. Please run with TRTLLM_ENABLE_ATTENTION_NVFP4_OUTPUT=0"
            )
        else:
            act_fp4, act_sf = torch.ops.trtllm.fp4_quantize_with_reorder_residual(
                input,
                module.input_scale,
                module.reorder_index,
                module.residual_dim,
                is_act=True)
        return act_fp4, act_sf, module.alpha

    def load_weights(self,
                     module: Linear,
                     weights: List[Dict],
                     weight_mode: WeightMode,
                     allow_partial_loading: bool = False):
        """
        Load weights from the checkpoint.
        """
        super().load_weights(module, weights, weight_mode,
                             allow_partial_loading)
        module.reorder_index.data = weights[0]['reorder_index']


class NVFP4FourOverSixLinearMethod(NVFP4LinearMethod):
    """NVFP4 W4A4 Linear that quantizes activations with Four Over Six.

    Each activation block maps its maximum to 6 or to 4 and keeps the scale
    with the smaller error. Fused producers use the standard encoding, so this
    method accepts unquantized activations only.
    """

    requires_unquantized_activation: ClassVar[bool] = True

    @staticmethod
    def _config(module: Linear):
        config = module.quant_config.activation_4over6
        assert config is not None, (
            "NVFP4FourOverSixLinearMethod needs quant_config.activation_4over6")
        return config

    def create_weights(self, module: Linear, in_features: int,
                       out_features: int, bias: bool, dtype: torch.dtype):
        from flashinfer.quantization.nvfp4_quantization_utils import (
            NVFP44Over6Config, nvfp4_4over6_code)

        config = self._config(module)
        super().create_weights(module, in_features, out_features, bias, dtype)
        # Code 0 selects the standard encoding and ignores the
        # FLASHINFER_NVFP4_4OVER6* environment variables.
        module.nvfp4_4over6_code = nvfp4_4over6_code(
            NVFP44Over6Config(e4m3_max=config.e4m3_max,
                              err_mode=config.err_mode,
                              err_use_fast_math=False) if config.
            search else None)
        module.nvfp4_4over6_e4m3_max = float(config.e4m3_max)

    def apply(self, module: Linear, input: torch.Tensor,
              bias: Optional[torch.Tensor]):
        # The NVFP4 GEMM cannot run with no rows.
        if isinstance(input, torch.Tensor) and input.numel() == 0:
            return input.new_empty((*input.shape[:-1], module.out_features),
                                   dtype=module.dtype)
        return super().apply(module, input, bias)

    def _input_prepare(self, module: Linear, input: torch.Tensor):
        if isinstance(input, (Fp4QuantizedTensor, tuple)):
            raise RuntimeError(
                "Four Over Six requires an unquantized input; a fused producer "
                "quantized it before this layer")
        # Registers torch.ops.flashinfer.fp4_quantize and its fake.
        import flashinfer.quantization.fp4_quantization  # noqa: F401

        if module.pre_quant_scale is not None:
            assert input.dtype == module.pre_quant_scale.dtype, "Input dtype and pre_quant_scale dtype must match"
            input = input * module.pre_quant_scale

        act_shape, sf_shape = fp4_utils.get_fp4_shape(
            input.shape, module.scaling_vector_size, True)
        if input.numel() == 0:
            alpha = module.alpha if module.alpha is not None else module.weight_scale_2
            return (input.new_empty(act_shape, dtype=torch.uint8),
                    input.new_empty(sf_shape, dtype=torch.uint8), alpha)
        # FlashInfer reads stride(-2) == 1 as column-major. A one-row view
        # transposed from [K, 1] has that stride and still counts as
        # contiguous, so copy it into standard strides.
        if input.dim() >= 2 and (not input.is_contiguous()
                                 or input.stride(-2) != input.shape[-1]):
            standard = torch.empty(input.shape,
                                   dtype=input.dtype,
                                   device=input.device)
            standard.copy_(input)
            input = standard

        if module.input_scale is None or module.force_dynamic_quantization:
            E2M1_MAX = 6.0
            fp8_max = module.nvfp4_4over6_e4m3_max
            amax_input = torch.amax(torch.abs(input)).float()
            input_scale = fp8_max * E2M1_MAX / amax_input
            alpha = (amax_input / (fp8_max * E2M1_MAX)) * module.weight_scale_2
        else:
            input_scale = module.input_scale
            alpha = module.alpha

        act_fp4, act_sf = torch.ops.flashinfer.fp4_quantize(
            input,
            input_scale,
            sf_vec_size=module.scaling_vector_size,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=True,
            nvfp4_4over6_code=module.nvfp4_4over6_code)
        return (act_fp4.view(torch.uint8).reshape(act_shape),
                act_sf.view(torch.uint8).reshape(sf_shape), alpha)

    def _finalize_nvfp4_scales(self, module: Linear):
        """Convert the checkpoint input_scale to the Four Over Six scale."""
        input_scale, weight_scale_2, alpha = super()._finalize_nvfp4_scales(
            module)
        config = self._config(module)
        factor = float(config.e4m3_max) / float(config.input_scale_e4m3_max)
        if input_scale is not None and factor != 1.0:
            input_scale = input_scale * factor
            alpha = alpha / factor
        return input_scale, weight_scale_2, alpha
