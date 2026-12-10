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
"""MegaMoE CuteDSL NVFP4 backend.

ConfigurableMoE-compatible MoE backend wrapping the ported
architecture-specific MegaMoE kernels (fused dispatch + FC1 + activation + FC2 +
combine) from
``tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe``. The kernel is
invoked through the standard CuteDSL TunableRunner / torch op pattern;
the runner + op live in
``tensorrt_llm/_torch/moe/custom_ops/cute_dsl_megamoe_custom_op.py``. This
file only owns:

  * capability gating (``can_implement``)
  * lifecycle hooks (``__init__`` / ``create_weights`` /
    ``load_weights`` / ``post_load_weights`` /
    ``validate_configurable_moe``)
  * EP process group resolution
  * BF16 -> NVFP4 activation quantization (``quantize_input``)
  * ``run_moe`` boundary: stage activation + topk into the kernel ABI,
    build the ``MegaMoECuteDslWeightView`` from the quant method, call
    ``torch.ops.trtllm.cute_dsl_megamoe_nvfp4_blackwell``, return the
    ``(T, hidden)`` output (the kernel collapses the top-k axis).

``run_moe`` is a single unified path for both topologies. Only the
SOURCE of the kernel's input/output buffers branches on ``ep_size``:

  * ``ep_size == 1``: local CUDA tensors (cudaMalloc). No
    ``torch.distributed`` dependency, no rendezvous, no cuMem VMM
    overhead. ``peer_offsets = [0]`` collapses the kernel's
    ``peer_rank_ptr_mapper.map(local_addr, 0, off) == local_addr +
    off`` to a self-mapped pointer (NVSHMEM degenerate convention).
  * ``ep_size > 1``: regions carved out of the build-time-rendezvous'd
    :class:`~tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op.MegaMoeSymmMemProvider`
    symmetric buffer; ``peer_offsets[r] = peer_base[r] - local_base``
    enables in-kernel cross-GPU NVLink load/store via
    ``peer_rank_ptr_mapper.map``.

``_acquire_buffers`` is the only branch point; staging, kernel launch,
and output finalization are identical across topologies.

Remaining hard gate:

  * Multi-rank execution requires the cuMem symmetric-memory provider
    to have completed its rendezvous at ``create_weights`` time
    (``self._symm_provider`` non-None); ``run_moe`` raises
    ``MegaMoeCuteDslUnavailable`` otherwise with an actionable message
    pointing at Ray / DeviceMesh / mpirun.

The kernel ABI threads per-expert ``fc31_alpha`` / ``fc2_alpha`` /
``fc1_norm_const`` through the fused FC1/FC2 path. ``fc1_norm_const``
preserves each expert's raw ``w2.input_scale`` as a reciprocal global
scale for the FC1-output NVFP4 quant, so real NVFP4 checkpoints with
non-1 scales compute correctly.
"""

from __future__ import annotations

import functools
import math
import os
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.distributed as dist

# ``megamoe_activation_sf_bytes_per_row`` lives at module top of the
# custom-op file (NOT inside its ``IS_MEGAMOE_OP_AVAILABLE`` gate), so
# it is always importable. The provider / shared-workspace helpers used
# in ``_alloc_symm_provider`` and ``_ensure_local_staging`` ARE inside
# that gate and therefore stay lazy at the call site.
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    _SM107_GENPHASE_MAX_TOKENS_PER_RANK,
    _megamoe_ugpu_die_smid_mask,
    megamoe_activation_sf_bytes_per_row,
    megamoe_ladder,
)
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div, pad_up
from tensorrt_llm.models.modeling_utils import QuantAlgo

from ....autotuner import AutoTuner
from ....cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from ....model_config import _DEEPSEEK_V4_ARCHITECTURES as _V4_ARCHITECTURES
from ....model_config import _DEEPSEEK_V41_ARCHITECTURES as _V41_ARCHITECTURES
from ....model_config import ModelConfig
from ....utils import ActivationType, AuxStreamType, Fp4QuantizedTensor
from ..activation import (
    DEFAULT_MOE_ACTIVATION,
    ActivationParamShape,
    MoEActivation,
    MoEActivationSupport,
)
from ..impl_base import MoEImplBase, apply_moe_impl_construction_state
from ..impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEFusedRouteQuant,
    MoEProblem,
    MoERejectReason,
    MoERunContext,
    MoEStaticCapability,
)
from ..impl_environment import MoEDep
from ..impl_identity import MoEImplDescriptor, MoEImplId, register_moe_impl
from ..interface import MoESchedulerKind, MoEWeightLoadingMode, _reject
from ..moe_warmup_placement import RouteCounters
from ..quantization import NVFP4MegaMoECuteDslMethod
from ..routing import BaseMoeRoutingMethod
from .shared_expert import (
    build_shared_expert_weights,
    mxfp8_quantize_megamoe,
    shared_activation_buffers,
    shared_output_buffer,
)
from .ugpu_weights import (
    LocalizedAllocationOutOfMemory,
    LocalizedMegaMoEWeights,
    localize_megamoe_weights,
)

if TYPE_CHECKING:
    from ....custom_ops.router_logit_partials import RouterLogitPartials

if IS_CUTLASS_DSL_AVAILABLE:
    from ....moe.kernels.blackwell.dsv4_route_quant import (
        dsv4_route_nvfp4_quant,
        warm_dsv4_route_nvfp4_quant,
    )

__all__ = [
    "MegaMoECuteDsl",
    "MegaMoeCuteDslUnavailable",
    "MegaMoECuteDslWeightView",
    "TrtllmCutedslMegaMoeNvfp4Impl",
    "is_megamoe_cute_dsl_runtime_available",
    "tune_megamoe_adaptive_buckets",
]


# ---------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------


_DEEPSEEK_V4_ARCHITECTURES = _V4_ARCHITECTURES | _V41_ARCHITECTURES
# SM107: add the fused shared expert's output in the standalone top-k reduce when the bucket
# runs one (PROTOTYPE: MEGAMOE_SHARED_REDUCE=0 adds it after the kernel instead, for A/B runs).
_MEGAMOE_SHARED_REDUCE = os.environ.get("MEGAMOE_SHARED_REDUCE", "1") != "0"
# Fused-kernel sizes already noted, by the bucket kernel inputs (``_note_fused_shared_sizes``).
_MEGAMOE_FUSED_SHARED_SIZED: set = set()


def _warn_shared_expert_fusion_ignored(reason: str) -> None:
    logger.warning_once(
        f"moe_config.megamoe_fuse_shared_expert is ignored: {reason}",
        key="megamoe_fuse_shared_expert_ignored",
    )


class MegaMoeCuteDslUnavailable(RuntimeError):
    """Raised when the active environment cannot import the symbols required by
    the active MegaMoE kernel (cu13 Cutlass DSL + cute_nvgpu MMA
    atoms / cutlass._mlir APIs used by sym_buffer)."""


_RUNTIME_PROBE_CACHE: Dict[int, Union[bool, str]] = {}

_MEGAMOE_PRIME_LADDER = os.environ.get("MEGAMOE_PRIME_LADDER", "1") == "1"
_MEGAMOE_PRIMED_LADDERS: set = set()
_MEGAMOE_TUNED_LADDERS: ContextVar[Optional[set]] = ContextVar(
    "megamoe_tuned_ladders", default=None
)


@contextmanager
def tune_megamoe_adaptive_buckets() -> Iterator[None]:
    """Prime each dynamic EPLB ladder once in the current native tuning pass."""
    token = _MEGAMOE_TUNED_LADDERS.set(set())
    try:
        yield
    finally:
        _MEGAMOE_TUNED_LADDERS.reset(token)


def is_megamoe_cute_dsl_runtime_available() -> Tuple[bool, Optional[str]]:
    """Return whether the CUDA 13 Cutlass DSL runtime exposes all symbols the
    ported MegaMoE CuteDSL kernel needs.

    Stricter than ``IS_CUTLASS_DSL_AVAILABLE``, which only confirms that
    ``cutlass`` / ``cutlass.cute`` import cleanly. The MegaMoE kernel
    ABI also requires ``cutlass.torch.from_dlpack``, ``cutlass._mlir``,
    ``cute_nvgpu`` MMA atoms, and async-copy helpers. SM107 additionally
    requires ``cutlass.utils.rubin_helpers``. Older builds return
    ``(False, reason)``.

    Returns ``(True, None)`` on success or ``(False, reason)`` with an
    actionable message. The result is cached for the process lifetime.
    """
    sm_version = get_sm_version() if torch.cuda.is_available() else -1
    cached = _RUNTIME_PROBE_CACHE.get(sm_version)
    if cached is True:
        return True, None
    if isinstance(cached, str):
        return False, cached

    if not IS_CUTLASS_DSL_AVAILABLE:
        reason = (
            "Cutlass DSL is not importable on this environment; install "
            "nvidia-cutlass-dsl[cu13] to enable MegaMoECuteDsl."
        )
        _RUNTIME_PROBE_CACHE[sm_version] = reason
        return False, reason

    try:
        import cutlass  # noqa: F401
        import cutlass.cute as cute  # noqa: F401
        import cutlass.pipeline  # noqa: F401
        import cutlass.torch  # noqa: F401
        from cutlass._mlir import ir  # noqa: F401
        from cutlass.base_dsl.native_struct import native_struct  # noqa: F401
        from cutlass.cutlass_dsl import (  # noqa: F401
            Int32,
            Int64,
            Uint8,
            dsl_user_op,
            extract_mlir_values,
            new_from_mlir_values,
        )
    except ImportError as e:
        reason = (
            f"MegaMoECuteDsl requires CUDA 13 Cutlass DSL symbols; got "
            f"ImportError={e!r}. Install nvidia-cutlass-dsl[cu13]>=4.5.0 "
            f"(see PR #14354)."
        )
        _RUNTIME_PROBE_CACHE[sm_version] = reason
        return False, reason

    try:
        from cutlass.cute.nvgpu import cpasync, tcgen05  # noqa: F401
    except ImportError as e:
        reason = (
            f"MegaMoECuteDsl requires cutlass.cute.nvgpu.tcgen05 + cpasync; "
            f"missing {e!r}. Install a Blackwell-capable cutlass-dsl wheel."
        )
        _RUNTIME_PROBE_CACHE[sm_version] = reason
        return False, reason

    if sm_version == 107:
        try:
            try:
                import cutlass.memory as cutlass_memory
            except ImportError:
                import cutlass.utils as cutlass_memory
            import cutlass.utils.rubin_helpers as rubin_helpers

            if not hasattr(rubin_helpers, "make_blockscaled_trivial_tiled_mma"):
                raise ImportError(
                    "cutlass.utils.rubin_helpers lacks make_blockscaled_trivial_tiled_mma"
                )
            if not hasattr(cutlass_memory, "get_smem_capacity_in_bytes"):
                raise ImportError("Cutlass DSL lacks get_smem_capacity_in_bytes")
            if cutlass_memory.get_smem_capacity_in_bytes("sm_107") <= 0:
                raise ValueError("invalid SM107 shared-memory capacity")
            if cute.arch.get_max_tmem_alloc_cols("sm_107") <= 0:
                raise ValueError("invalid SM107 tensor-memory capacity")
        except (
            AttributeError,
            ImportError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as e:
            reason = (
                f"MegaMoECuteDsl on SM107 requires Rubin support in the "
                f"Cutlass DSL wheel; missing {e!r}. Use a Rubin-capable "
                f"Cutlass DSL build."
            )
            _RUNTIME_PROBE_CACHE[sm_version] = reason
            return False, reason

    try:
        from ....moe.kernels.megamoe_kernels import (  # noqa: F401
            BlackwellInferenceMegaMoE,
            RubinInferenceGenphaseMegaMoE,
            RubinInferenceLocalMegaMoE,
            RubinInferenceMegaMoE,
        )
    except ImportError as e:
        reason = (
            f"Ported MegaMoE NVFP4 kernel package failed to import: "
            f"{e!r}. Verify tensorrt_llm/_torch/moe/kernels/"
            f"cutedsl_megamoe is in the install tree."
        )
        _RUNTIME_PROBE_CACHE[sm_version] = reason
        return False, reason

    _RUNTIME_PROBE_CACHE[sm_version] = True
    return True, None


# ---------------------------------------------------------------------------
# Tensor dtype helpers
# ---------------------------------------------------------------------------
#
# ``cutlass_torch.from_dlpack`` derives the cute tensor ``element_type``
# from the torch dtype. The backend stores activations / weights as raw
# uint8 for portability, but the kernel needs NVFP4 / FP8 dtypes:
#
#   * NVFP4 packed tensors -> ``torch.float4_e2m1fn_x2`` (raw uint8 trips
#     "unsupported a_dtype/b_dtype: Int8 / Float4E2M1FN").
#   * FP8 block-scale tensors -> ``torch.float8_e4m3fn`` (raw uint8 trips
#     "expects the 'sf_dtype' Op parameter to be one of Float8E8M0FNU"
#     because cute falls back to MXFP4 when sf_dtype is not FP8).
#
# Applying the views before the custom op call also keeps the
# autotuner's ``_create_tensor_like`` aligned with the runner's
# ``_to_cute``.


def _as_nvfp4(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.float4_e2m1fn_x2 else t.view(torch.float4_e2m1fn_x2)


def _as_fp8_sf(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.float8_e4m3fn else t.view(torch.float8_e4m3fn)


def _slot_table(global_assignments: List[int]) -> torch.Tensor:
    """The int32 expert -> slot table of a placement with one copy per expert (slot -> expert list)."""
    table = [0] * len(global_assignments)
    for slot, expert in enumerate(global_assignments):
        table[expert] = slot
    return torch.tensor(table, dtype=torch.int32)


def replica_slot_table(
    global_assignments: List[int], num_experts: int, ep_rank: int
) -> torch.Tensor:
    """The routing table of a placement with copies (slot -> expert list holding every expert):
    ``num_experts`` words ``(copies << 16) | start``, then each expert's slots rotated by
    ``ep_rank``. A pick in row r takes copy ``h(r) % copies``, h(r) = (r * 0x9E3779B1 mod 2^32) >> 16,
    so ranks spread a hot expert's rows over its copies. Copies hold the same bytes."""
    slots_of: List[List[int]] = [[] for _ in range(num_experts)]
    for slot, expert in enumerate(global_assignments):
        slots_of[int(expert)].append(slot)
    meta, flat = [], []
    for slots in slots_of:
        if not slots or len(global_assignments) >= 1 << 16:
            raise ValueError("MegaMoE replica placement must hold every expert in < 65536 slots")
        k = ep_rank % len(slots)
        meta.append((len(slots) << 16) | len(flat))
        flat.extend(slots[k:] + slots[:k])
    return torch.tensor(meta + flat, dtype=torch.int32)


def _replica_slots(table: torch.Tensor, expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``replica_slot_table``'s slots of ``expert_ids`` [rows, top_k], as the routing launch picks."""
    rows = torch.arange(expert_ids.shape[0], device=expert_ids.device, dtype=torch.int64)[:, None]
    meta = table[expert_ids.long()].long()
    copy = (((rows * 0x9E3779B1) & 0xFFFFFFFF) >> 16) % (meta >> 16)
    return table[num_experts + (meta & 0xFFFF) + copy].to(torch.int32)


class _QuantizedRows(NamedTuple):
    """The activation rows a quantization wrote into a bucket's staging for the next run_moe: the
    views it returned, the staging they view, and their row count. A run_moe given these very
    views needs no storage check."""

    x: torch.Tensor
    x_sf: torch.Tensor
    activation: torch.Tensor
    rows: int


def _is_staging_view(view: torch.Tensor, staging: torch.Tensor, rows: int) -> bool:
    """The bucket owns the complete row view, including an empty view with a zero data pointer."""
    return (
        view.shape == (rows, *staging.shape[1:])
        and view.stride() == staging.stride()
        and view.dtype == staging.dtype
        and view.device == staging.device
        and view.storage_offset() == staging.storage_offset()
        and view.untyped_storage().data_ptr() == staging.untyped_storage().data_ptr()
    )


@functools.cache
def _fp4_quantize_has_sm_budget() -> bool:
    if hasattr(torch.ops.trtllm.fp4_quantize, "sm_budget"):
        return True
    logger.warning(
        "fp4_quantize.sm_budget is unavailable; per-layer dynamic EPLB "
        "quantization will use the selected backend without SM control"
    )
    return False


# ---------------------------------------------------------------------------
# Weight view passed to ``run_moe``
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MegaMoECuteDslWeightView:
    """Bundles the MegaMoE-format weight tensors built by
    ``NVFP4MegaMoECuteDslMethod.process_weights_after_loading``.

    The kernel reads these as local-only (NOT through symmetric heap);
    placement is unconstrained CUDA memory. Shapes match the
    MegaMoE kernel ABI.

    ``fc31_alpha`` / ``fc2_alpha`` / ``fc1_norm_const`` are per-expert
    NVFP4 scale tensors consumed by the kernel ABI.
    ``fc31_alpha`` and ``fc2_alpha`` are passed through as the FC1 / FC2
    per-expert global scales, and ``fc1_norm_const`` is built from each
    expert's raw ``w2.input_scale`` as the FC1-output / FC2-input NVFP4 quant
    norm_const in ``NVFP4MegaMoECuteDslMethod.process_weights_after_loading``.
    """

    # NVFP4 packed bytes, stored natural ``(slots, N, K_bytes)`` with K
    # (hidden//2 for fc1, intermediate//2 for fc2) innermost / stride-1.
    # ``uint8`` and ``float4_e2m1fn_x2`` are both 1 byte/element, so the
    # ``torch.float4_e2m1fn_x2`` re-view is a same-shape dtype reinterpret
    # (each byte holds 2 packed fp4 along K). The kernel-input prep in the
    # runner transposes the last two dims to a K-major ``(slots, K_bytes, N)``
    # VIEW (K stays stride-1) before the kernel call.
    # Storage shapes registered in ``NVFP4MegaMoECuteDslMethod.create_weights``.
    fc1_weight: torch.Tensor  # uint8 storage (slots, expand_intermediate, hidden//2)
    # FP8 atom-swizzled per-slot blocked scale, flattened to 1-D per slot.
    fc1_weight_sf: torch.Tensor  # uint8 storage (slots, fc1_sf_flat_size)
    fc2_weight: torch.Tensor  # uint8 storage (slots, hidden, intermediate//2)
    fc2_weight_sf: torch.Tensor  # uint8 storage (slots, fc2_sf_flat_size)
    # NVFP4 per-expert scale tensors consumed by the kernel ABI.
    fc31_alpha: torch.Tensor  # (slots,) fp32; FC1 per-expert global scale
    fc2_alpha: torch.Tensor  # (slots,) fp32; FC2 per-expert global scale
    # (slots,) fp32; FC1-output (= FC2-input) NVFP4 quant norm_const, one
    # reciprocal raw w2.input_scale per local expert slot.
    fc1_norm_const: torch.Tensor


@dataclass(frozen=True)
class _StagingKey:
    """Key of one local staging set (``_ensure_local_staging``)."""

    max_T: int
    top_k: int
    hidden: int
    device: str
    output_dtype: torch.dtype


@dataclass(frozen=True)
class _MegaMoeBuffers:
    """Unified kernel-ABI view over MegaMoE CuteDSL's user-domain buffers.

    Single-rank and multi-rank execution differ ONLY in where these
    tensors physically live:

      * ``ep_size == 1``: local CUDA memory; ``peer_offsets == [0]``.
      * ``ep_size > 1``: peer-mapped symmetric heap regions from
        ``MegaMoeSymmMemProvider``; ``peer_offsets[r] = peer_base[r] -
        local_base``.

    ``topk_idx_local`` stays in plain CUDA memory in BOTH paths because
    the kernel reads it through ``input_topk_idx_buffer[token, slot]``
    only on the local rank -- peers never call
    ``peer_rank_ptr_mapper.map`` on it.

    All tensors are sized to ``max_num_tokens`` along the leading
    dimension so the kernel's compile-time constexpr matches the
    buffer-time ``max_tokens_per_rank``.
    """

    activation: torch.Tensor  # (max_T, hidden // 2) uint8 (NVFP4 packed)
    activation_sf: torch.Tensor  # (max_T, sf_bytes_per_row) uint8 (FP8 SF)
    topk_weights: torch.Tensor  # (max_T, top_k) float32
    combine_output: torch.Tensor  # (max_T, top_k, hidden) bf16
    shared_workspace: torch.Tensor  # (shared_ws_bytes,) uint8
    peer_offsets: Tuple[int, ...]  # length == world_size; (0,) for single-rank
    topk_idx_local: torch.Tensor  # (max_T, top_k), int32 on Rubin, otherwise int64


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@register_moe_impl
class TrtllmCutedslMegaMoeNvfp4Impl(MoEImplBase):
    """``trtllm.cutedsl.mega_moe.nvfp4``.

    MoE backend wrapping the exported MegaMoE CuteDSL NVFP4 fused kernels;
    ``MegaMoECuteDsl`` below is an alias onto this class.

    The per-architecture kernel variants dispatch inside this one identity,
    because architecture is not an id segment: all four segments hold whichever
    kernel runs. The class name carries its ``kernel_name`` segment because
    ``TrtllmCutedslGroupedGemmNvfp4Impl``'s ``trtllm.cutedsl.grouped_gemm.nvfp4``
    differs from this id in that field alone.

    Capability gate (``can_implement``): SM100/103/107 + NVFP4 +
    bfloat16 activation + CUDA 13 Cutlass DSL runtime present.

    Topology source-of-truth: :meth:`_acquire_buffers`.

      * ``ep_size == 1``: local CUDA tensors and ``peer_offsets = [0]``,
        which collapses the kernel's ``peer_rank_ptr_mapper.map(local,
        0, off)`` to a self-mapped pointer (NVSHMEM degenerate).
      * ``ep_size > 1``: regions carved out of
        :class:`~tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op.MegaMoeSymmMemProvider`'s
        rendezvous'd symmetric buffer. ``create_weights`` performs the
        (collective) ``torch_symm_mem.rendezvous`` at build time so
        forward time stays free of cross-rank IPC. ``run_moe`` raises
        :class:`MegaMoeCuteDslUnavailable` if the provider was not
        allocated (e.g. ``torch.distributed`` not initialised).
    """

    # MoEDecodeOptions.sm103_lowm_route_quant, set in __init__.
    _sm103_lowm_route_quant: bool = False

    descriptor = MoEImplDescriptor(
        identity=MoEImplId("trtllm", "cutedsl", "mega_moe", "nvfp4"),
        # Kernel owns dispatch + GEMM1 + SwiGLU + GEMM2 + combine via the
        # CuteDSL three-stage dispatch primitives + NVLink barrier; the
        # scheduler must skip host-side comm and lockstep every chunk.
        scheduler_kind=MoESchedulerKind.FUSED_COMM,
        # Static and dynamic EPLB both work: see ``_supports_load_balancer``
        # below for why the MegaMoE-format derived parameters migrate
        # atomically.
        capabilities=MoEStaticCapability(
            supports_eplb=True,
            supports_per_layer_dynamic_eplb=True,
        ),
        doc="MegaMoE CuteDSL fused NVFP4 kernels: NVFP4 weights and activations, SM100/103/107.",
    )

    # Read off the descriptor, not restated, so the published contract and the
    # one the scheduler reads cannot drift apart.
    scheduler_kind = descriptor.scheduler_kind

    capabilities = descriptor.capabilities

    input_requirement = descriptor.input_requirement

    # run_moe issues MoERunContext.before_launch itself: after staging and
    # before the kernel, bucket priming included.
    takes_before_launch = True

    _SUPPORTED_ACTIVATION_DTYPES = frozenset({torch.bfloat16})

    # The elementwise function and its constants are codegen-time literals, so
    # only a uniform per-layer value is representable.
    activation_support = MoEActivationSupport(
        kinds=frozenset({ActivationType.Swiglu, ActivationType.SwigluBias, ActivationType.SiTu}),
        alpha_beta=ActivationParamShape.UNIFORM_SCALAR,
        limit=ActivationParamShape.UNIFORM_SCALAR,
    )

    # Legal combine wire formats; must stay in sync with
    # ``CombineFormat.parse`` in the kernel package's token_comm.py.
    _SUPPORTED_COMBINE_FORMATS = frozenset({"bf16", "32e4m3xe8m0", "16e2m1xbf16"})
    # The format moe_config.use_low_precision_moe_combine selects on SM107: MXFP8 rows (E4M3
    # values, one E8M0 scale per 32), the more accurate of the two quantized combines.
    _LOW_PRECISION_COMBINE_FORMAT = "32e4m3xe8m0"
    # The smallest capacity rung (max_tokens_per_rank) that use_low_precision_moe_combine moves to
    # MXFP8 on SM107; smaller rungs keep BF16. DeepSeek-V4-Pro DEP4 on VR200, default tactics,
    # MXFP8 / BF16 MoE time: 1.17 at 128 and 1.13-1.14 at 1024 tokens per rank (the
    # generation-phase kernel takes only BF16, so a quantized rung runs the generic kernel),
    # 1.06 at 2048, 0.96 at 4096.
    _SM107_LOW_PRECISION_COMBINE_MIN_TOKENS = 4096
    # Subclasses whose kernels take only the BF16 combine set this to False: they keep
    # BF16 under use_low_precision_moe_combine.
    _honors_low_precision_combine: bool = True
    # Set per instance by _resolve_combine_format; these defaults apply ``combine_format`` to every
    # capacity rung, as MEGAMOE_COMBINE_FORMAT does.
    _combine_format_min_tokens: int = 0
    _combine_format_reason: str = "the default"
    # Opt-in uGPU localization (MEGAMOE_UGPU_LAYOUT): the packed bank that
    # moves into die-local VMM memory. The VMM owner lives until
    # release_ugpu_localized_weights(), which the engine calls once its CUDA graphs
    # are released, because a captured graph may still use the memory.
    _UGPU_PACKED_PARAMS = (
        "mega_fc1_weight",
        "mega_fc1_weight_sf",
        "mega_fc2_weight",
        "mega_fc2_weight_sf",
    )
    _ugpu_weight_layout: str = "none"
    _ugpu_weight_owner: Optional[LocalizedMegaMoEWeights] = None
    # Subclasses that launch the kernels or size the providers themselves set this to
    # False: they would read the localized bank with the standard layout.
    _supports_ugpu_localization: bool = True

    # ------------------------------------------------------------------
    # Capability gating
    # ------------------------------------------------------------------

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """Check static eligibility; runtime providers and tensor values are validated later."""
        is_minimax_swiglu_bias = (
            p.swiglu_gptoss_style
            and p.activation_type == ActivationType.SwigluBias
            and p.bias is False
            and p.activation_constants == frozenset({"alpha", "beta", "clamp"})
        )
        if not is_sm_100f(d.env.sm) and d.env.sm != 107:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"MegaMoECuteDsl requires SM100, SM103 or SM107; got SM{d.env.sm}.",
            )
        if p.dtype_act not in cls._SUPPORTED_ACTIVATION_DTYPES:
            return _reject(
                MoERejectReason.DTYPE_UNSUPPORTED,
                f"MegaMoECuteDsl supports activations in "
                f"{cls._SUPPORTED_ACTIVATION_DTYPES}, got {p.dtype_act}.",
            )
        if p.swiglu_gptoss_style and not is_minimax_swiglu_bias:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                "MegaMoECuteDsl supports MiniMax-style SwigluBias without "
                "expert bias, but not the GPT-OSS expert-bias package.",
            )
        if p.quant_algo != QuantAlgo.NVFP4:
            return _reject(
                MoERejectReason.QUANT_UNSUPPORTED,
                f"MegaMoECuteDsl supports NVFP4 only, got quant_algo={p.quant_algo}.",
            )
        # ``hidden_size % 32`` covers the kernel's NVFP4 SF leg
        # alignment; the SF row width is padded to
        # ``round_up(ceil(hidden/16), 4)`` at every allocation site (see
        # ``megamoe_activation_sf_bytes_per_row``).
        if p.hidden_size is not None and (p.hidden_size <= 0 or p.hidden_size % 32 != 0):
            return _reject(
                MoERejectReason.SHAPE_UNALIGNED,
                f"MegaMoECuteDsl requires positive hidden_size divisible "
                f"by 32 (NVFP4 SF leg alignment); got {p.hidden_size}.",
            )
        # The kernel's expand_intermediate = 2 * intermediate must be
        # divisible by 2 * Fc1GateUpInterleave (32) -> intermediate % 16.
        if p.intermediate_size is not None and (
            p.intermediate_size <= 0 or p.intermediate_size % 16 != 0
        ):
            return _reject(
                MoERejectReason.SHAPE_UNALIGNED,
                f"MegaMoECuteDsl requires positive intermediate_size "
                f"divisible by 16 (Fc1GateUpInterleave); got "
                f"{p.intermediate_size}.",
            )
        if not d.env.has_dep(MoEDep.MEGAMOE_CUTEDSL_RUNTIME):
            return _reject(
                MoERejectReason.DEP_MISSING,
                "MegaMoECuteDsl requires nvidia-cutlass-dsl[cu13] >= 4.5.0",
            )
        # The fused path also requires the ``trtllm::cute_dsl_megamoe_nvfp4_*``
        # custom ops to be registered (strict import of every kernel symbol in
        # cute_dsl_megamoe_custom_op).
        if p.activation_type not in cls.activation_support.kinds:
            supported = ", ".join(sorted(a.name for a in cls.activation_support.kinds))
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                f"MegaMoECuteDsl does not support activation {p.activation}; "
                f"supported: {supported}",
            )
        if d.tp_size != 1:
            return _reject(
                MoERejectReason.TOPOLOGY_UNSUPPORTED,
                f"MegaMoECuteDsl is EP-only (moe_tp_size=1); got tp_size={d.tp_size}.",
            )
        if d.cluster_size != 1:
            return _reject(
                MoERejectReason.TOPOLOGY_UNSUPPORTED,
                f"MegaMoECuteDsl assumes cluster_size=1; got cluster_size={d.cluster_size}.",
            )
        if d.num_slots % max(d.ep_size, 1) != 0:
            return _reject(
                MoERejectReason.SLOTS_NOT_DIVISIBLE_BY_EP,
                f"MegaMoECuteDsl requires num_slots ({d.num_slots}) "
                f"divisible by ep_size ({d.ep_size}).",
            )
        # TEP (attention TP + MoE EP) needs no gate here: the fused kernel
        # returns a globally combined routed output, and FusedCommMoEScheduler
        # hands it to callers that reduce externally as a rank partial. It is
        # correct but not cheap: every TP rank dispatches the same replicated
        # tokens, so expert compute runs parallel_size times (the reason
        # MegaMoEDeepGemm rejects TEP). validate_configurable_moe warns once.
        # ADP wider than EP would need an outer allgather + reducescatter
        # wrapper that this backend does not have.
        if d.use_dp and d.parallel_size > 1 and d.ep_size != d.parallel_size:
            return _reject(
                MoERejectReason.TOPOLOGY_UNSUPPORTED,
                f"MegaMoECuteDsl with enable_attention_dp=True requires "
                f"ep_size == parallel_size (got ep_size={d.ep_size}, "
                f"parallel_size={d.parallel_size}).",
            )
        if not d.env.has_dep(MoEDep.MEGAMOE_CUTEDSL_OP):
            return _reject(
                MoERejectReason.DEP_MISSING,
                "MegaMoECuteDsl requires the trtllm::cute_dsl_megamoe_nvfp4_* custom ops",
            )
        return MoEEligibility.ok()

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------
    @classmethod
    def _resolve_combine_format(cls, model_config: ModelConfig) -> Tuple[str, int, str]:
        """Return the combine wire format, the smallest capacity rung that uses it, and why.

        Rungs below that capacity combine in BF16. ``MEGAMOE_COMBINE_FORMAT`` wins
        when set and applies to every rung; otherwise ``use_low_precision_moe_combine``
        selects MXFP8 for the SM107 rungs from ``_SM107_LOW_PRECISION_COMBINE_MIN_TOKENS``
        up, and BF16 elsewhere. The inputs and the rung ladder are rank-identical, as
        the workspace sizes require.
        """
        flag = bool(model_config.use_low_precision_moe_combine)
        env_format = os.environ.get("MEGAMOE_COMBINE_FORMAT")
        if env_format is not None:
            if env_format not in cls._SUPPORTED_COMBINE_FORMATS:
                raise ValueError(
                    f"MEGAMOE_COMBINE_FORMAT must be one of "
                    f"{sorted(cls._SUPPORTED_COMBINE_FORMATS)}; got {env_format!r}."
                )
            reason = "set by MEGAMOE_COMBINE_FORMAT"
            if flag:
                reason += ", which overrides moe_config.use_low_precision_moe_combine"
            return env_format, 0, reason
        if not flag:
            return "bf16", 0, "the default"
        if not cls._honors_low_precision_combine:
            return (
                "bf16",
                0,
                (
                    f"{cls.__name__} combines in BF16 only and ignores "
                    "moe_config.use_low_precision_moe_combine"
                ),
            )
        sm_version = get_sm_version()
        if sm_version != 107:
            return (
                "bf16",
                0,
                (
                    "moe_config.use_low_precision_moe_combine selects a quantized MegaMoE "
                    f"combine on SM107 only, not on SM{sm_version}"
                ),
            )
        return (
            cls._LOW_PRECISION_COMBINE_FORMAT,
            cls._SM107_LOW_PRECISION_COMBINE_MIN_TOKENS,
            "set by moe_config.use_low_precision_moe_combine",
        )

    def _combine_format_for(self, max_tokens_per_rank: int) -> str:
        """Return the combine wire format of the capacity rung ``max_tokens_per_rank``."""
        if int(max_tokens_per_rank) >= self._combine_format_min_tokens:
            return self.combine_format
        return "bf16"

    def _quantized_combine_rungs(self) -> List[int]:
        """Return the capacity rungs of the ladder whose combine is not BF16."""
        return [b for b in self._maxt_buckets if self._combine_format_for(b) != "bf16"]

    def _log_combine_formats(self) -> None:
        """Log once which capacity rungs combine in which format, and why."""
        quantized = self._quantized_combine_rungs()
        if not quantized:
            policy = "bf16 for every capacity rung"
        elif len(quantized) == len(self._maxt_buckets):
            policy = f"{self.combine_format} for every capacity rung"
        else:
            bf16 = self._maxt_buckets[: len(self._maxt_buckets) - len(quantized)]
            policy = f"{self.combine_format} for capacity rungs {quantized}, bf16 for {bf16}"
        if self.combine_format != "bf16" and self._combine_format_min_tokens > 0:
            policy += (
                f"; {self.combine_format} starts at {self._combine_format_min_tokens} "
                "tokens per rank"
            )
        message = f"[MegaMoECuteDsl] combine format {policy} ({self._combine_format_reason})"
        logger.info_once(message, key=message)

    def __init__(
        self,
        *,
        routing_method: BaseMoeRoutingMethod,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        model_config: ModelConfig = ModelConfig(),
        aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.VANILLA,
        apply_router_weight_on_input: bool = False,
        layer_idx: Optional[int] = None,
        init_load_balancer: bool = False,
        activation: MoEActivation = DEFAULT_MOE_ACTIVATION,
        **kwargs,
    ) -> None:
        # ``aux_stream_dict`` is accepted for ``create_moe_backend`` signature
        # uniformity but ignored: FUSED_COMM kernels must not use the chunk
        # overlap stream because launch order must be lockstep across EP.
        del aux_stream_dict
        super().__init__(eplb=None)
        apply_moe_impl_construction_state(
            self,
            routing_method=routing_method,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=reduce_results,
            model_config=model_config,
            aux_stream_dict=None,
            weight_loading_mode=weight_loading_mode,
            layer_idx=layer_idx,
            activation=activation,
            init_load_balancer=init_load_balancer,
        )

        # Topology / activation eligibility is owned by ``can_implement``.
        # Keep construction-only invariants that are not part of (p, d).
        if apply_router_weight_on_input:
            raise ValueError(
                "MegaMoECuteDsl does not support apply_router_weight_on_input; "
                "the fused kernel applies routing weights on the MoE output."
            )
        self.apply_router_weight_on_input = apply_router_weight_on_input

        from ..impl_contract import MoEDecodeOptions

        self._sm103_lowm_route_quant = MoEDecodeOptions.of(
            model_config.extra_attrs
        ).sm103_lowm_route_quant

        # DeepSeek V4 and V4.1 apply routing weights before FC2 input quantization.
        architectures = getattr(model_config.pretrained_config, "architectures", None) or ()
        self.apply_topk_in_fc1 = any(
            architecture in _DEEPSEEK_V4_ARCHITECTURES for architecture in architectures
        )
        self._topk_idx_dtype = torch.int32 if get_sm_version() == 107 else torch.int64
        # The fused launch writes unpadded scale rows, so only shapes without SF padding fuse.
        self._fuses_route_quant = (
            self.routing_method.sqrt_softplus_bias_selection
            and megamoe_activation_sf_bytes_per_row(self.hidden_size) == self.hidden_size // 16
        )

        # The wire format must match on all EP ranks: it sizes the symmetric workspace.
        # ``combine_format`` is that of the capacity rungs from ``_combine_format_min_tokens``
        # up; smaller rungs combine in BF16 (``_combine_format_for``).
        (
            combine_format,
            self._combine_format_min_tokens,
            self._combine_format_reason,
        ) = self._resolve_combine_format(model_config)
        self.combine_format = combine_format

        # AutoTuner tactic-sweep opt-in via MEGAMOE_TACTIC_AUTOTUNE=1
        # (default OFF so warmup never pays the lockstep sweep). Must be set
        # identically on ALL ranks (it gates collective tuning behavior).
        # Layer-wise benchmark arms (load balancer off, per-layer dynamic EPLB, perfect router)
        # compare only with the knob on in every arm: without it MegaMoE keeps its untuned
        # default, and the warmup is what offers token-tile readiness to load-balanced layers.
        # Share TLLM_AUTOTUNER_CACHE_PATH between the arms and keep one MEGAMOE_COMBINE_FORMAT
        # on all of them: the tuned tactic depends on the combine format. Kimi K3 NVFP4 (896
        # experts, so three helper slots per rank at DEP16 are num_slots 944), in
        # examples/layer_wise_benchmarks:
        #   NP=16 ./mpi_launch.sh -x MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 \
        #     -x MEGAMOE_TACTIC_AUTOTUNE=1 ./run.sh config_ctx.yaml --model $K3_NVFP4 \
        #     --load-format AUTO --layer-indices 4,5,6,7 --tokens-per-block 64 --batch-size 1 \
        #     --seq-len-q 8192 --moe-backend MEGAMOE_CUTEDSL --balance-method NotModified \
        #     --moe-load-balancer eplb_per_layer_dynamic.yaml
        # The harness's random hidden states route K3 far less evenly than text does (about
        # 40% of the rows go to 8 experts), which the load balancer levels across ranks, not
        # within one.
        self.tactic_autotune = os.environ.get("MEGAMOE_TACTIC_AUTOTUNE", "0") == "1"

        # The FP8 shared expert runs inside the fused kernel once fuse_shared_expert succeeds.
        self.num_fused_shared_expert = type(self).fused_shared_expert_count(model_config)
        if self.num_fused_shared_expert and not (
            combine_format == "bf16"
            and self.activation_type is ActivationType.Swiglu
            and self.act_alpha is None
            and self.act_beta is None
        ):
            _warn_shared_expert_fusion_ignored("needs the bf16 combine and a plain SwiGLU")
            self.num_fused_shared_expert = 0
        self._shared_expert: Optional[dict] = None
        self._shared_outputs: dict[int, torch.Tensor] = {}
        # (launch bucket, live tokens) of the last MXFP8 quantization of the shared expert's input.
        self._shared_quantized: Optional[Tuple[int, int]] = None

        # Buffer sizing. MoE layers execute serially per forward; one pool
        # sized to the worst-case per-rank tokens covers every layer. The
        # kernel compile takes this as the static ``max_tokens_per_rank``.
        self.max_num_tokens = int(
            getattr(model_config, "moe_max_num_tokens", 0)
            or getattr(model_config, "max_num_tokens", 0)
            or 4096
        )

        # Adaptive ``max_tokens_per_rank`` bucketing: one symmetric provider +
        # kernel per ladder bucket; per launch pick the smallest bucket that
        # fits the lockstep chunk max (see ``_select_launch_max_tokens``). The
        # ladder cap is min(moe_max_num_tokens, engine max_num_tokens) -- both
        # rank-identical, keeping the ladder rank-identical (the
        # NVLink-barrier invariant).
        per_rank_cap = self.max_num_tokens
        _engine_max = int(getattr(model_config, "max_num_tokens", 0) or 0)
        if _engine_max > 0:
            per_rank_cap = min(per_rank_cap, _engine_max)
        self._maxt_buckets = self._resolve_maxt_buckets(per_rank_cap)
        self._log_combine_formats()
        # Per-bucket symmetric providers (bucket -> MegaMoeSymmMemProvider);
        # filled in ``create_weights`` on the multi-rank EP path.
        self._symm_providers = {}
        # Launch buffers per (bucket, top_k, hidden, device, dtype, inference mode).
        self._launch_buffers: Dict[Tuple, _MegaMoeBuffers] = {}
        self._genphase_direct_input_buckets: set[int] = set()
        # Buckets whose kernel masks routes with an invalid expert in its top-k reduce: their
        # staging drops the rows of the forward's padding requests (moe/live_rows.py).
        self._padding_drop_buckets: set[int] = set()
        # Whether a single rank has asked its kernels which buckets read direct inputs or drop
        # padding rows (``_resolve_bucket_properties``); a multi-rank backend learns it at build.
        self._bucket_properties_resolved = False
        # Lockstep per-chunk cross-rank max for the NEXT run_moe (set via
        # ``set_adaptive_launch_tokens``); ``None`` -> full bucket.
        self._active_launch_max_tokens: Optional[int] = None
        self._active_launch_output_dtype: Optional[torch.dtype] = None
        # (routes view, bucket route staging) the one-launch staging handed out to the next run_moe.
        self._handed_out_route_staging: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        # Active single-chunk deferred BF16 top-k reduce capture slot, set by
        # ``defer_bf16_topk_reduce()``.
        self._pending_unreduced_slot: Optional[List[Any]] = None
        # (bucket ids buffer, ids, weights, x, x_sf) written by the last fused route+quant launch.
        self._prestaged: Optional[Tuple[torch.Tensor, ...]] = None
        # Expert -> slot table of a static placement (built in create_weights), with copies a
        # ``replica_slot_table``, and its slot -> expert assignments.
        self._slot_of_expert: Optional[torch.Tensor] = None
        self._expert_of_slot: Optional[torch.Tensor] = None
        self._replicated = False
        # The rows that ``quantize_input`` (or a fused staging) quantized into for the NEXT run_moe.
        self._quantized_into: Optional[_QuantizedRows] = None

        # Resolve EP ProcessGroup at construction. Resolving at forward
        # time would be collective on a non-synchronous call stack and
        # deadlock under PP / layer-skip. Construction is globally
        # synchronous across ranks during model build.
        #
        # The bootstrap stays OUTSIDE the single-rank fallback below. Every
        # torch.distributed error is a RuntimeError, and swallowing a failed
        # ``init_process_group`` makes the next MegaMoE layer retry it on the
        # failing rank alone. ``init_process_group`` names the default group
        # from a counter it bumps before the rendezvous, so the retrying rank
        # exchanges gloo addresses under different store keys than its peers
        # and every rank hangs until the process-group timeout.
        self._maybe_init_torch_dist_under_mpi()
        try:
            self._ep_pg = self._resolve_ep_pg()
        except RuntimeError as e:
            # Single-rank tests do not always initialize torch.distributed.
            # The kernel's single-rank degenerate path does not need a PG.
            logger.debug(
                f"[MegaMoECuteDsl] EP PG not resolvable ({e!r}); falling back "
                f"to single-rank degenerate mode at run_moe time."
            )
            self._ep_pg = None
        # Pure-DEP invariant checked at (rank-synchronous) construction: the
        # op's barrier-reset fence runs on the WORLD group, so WORLD != EP
        # would build fine and then fail or hang mid-serving. ValueError on
        # purpose -- the ``except RuntimeError`` above is the single-rank
        # fallback and must not swallow this.
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() != self.ep_size:
            raise ValueError(
                f"MegaMoECuteDsl requires pure DEP (torch.distributed WORLD "
                f"== EP): the forward-time barrier-reset fence runs on the "
                f"WORLD process group. Got WORLD={dist.get_world_size()}, "
                f"EP={self.ep_size}."
            )

        # WEAK ref to the AutoTuner profiling scratch provider: the custom
        # op's process-global cache is the SOLE strong owner, so
        # ``release_megamoe_profiling_scratch()`` reclaims it and this ref
        # goes dead (no per-module teardown). Allocated by ``_alloc_symm_provider``.
        self._profiling_scratch_provider_ref = None
        # Profiling scratch request kwargs (opt-in only): one scratch serves every bucket.
        self._profiling_scratch_kwargs: Optional[dict] = None
        # Whether _prime_route_quant ran (the prewarm hook, or the ladder prime without it).
        self._route_quant_primed = False
        # Cute views of this module's weights, reused across launches.
        self._cute_weight_cache: Dict[tuple, Any] = {}
        self._weights_loaded = False
        self._weights_created = False
        self.quant_method = None
        # Per-instance staging cache (key -> {tensor name: tensor}), one
        # staging set per bucket max_T; ``_stage_inputs`` keeps the
        # always-pad-to-max_T launch contract on every launch.
        self._local_staging_cache: Dict[_StagingKey, Dict[str, torch.Tensor]] = {}
        self._parent_graph_bucket: Optional[int] = None
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    # ------------------------------------------------------------------
    # Compute axis
    # ------------------------------------------------------------------
    @property
    def compute_slot_count(self) -> int:
        """Return the kernel-only slot axis ``M = H + S``.

        ``expert_size_per_partition`` remains the resident/checkpoint axis H.
        The per-layer dynamic EPLB layer handle supplies the S helper slots;
        without one, M is H. Only the seven live kernel planes, symmetric
        workspace, and launch geometry use this wider axis.
        """
        resident_experts = int(self.expert_size_per_partition)
        layer_load_balancer = self.layer_load_balancer
        if layer_load_balancer is None or not layer_load_balancer.produces_replica_plan:
            return resident_experts
        return resident_experts + int(layer_load_balancer.helper_slots_per_rank)

    # ------------------------------------------------------------------
    # Backend facts the per-layer dynamic EPLB layer handle reads
    # ------------------------------------------------------------------
    @property
    def ep_process_group(self):
        """The EP ProcessGroup resolved at construction, or ``None`` on one rank."""
        return self._ep_pg

    @property
    def max_tokens_per_rank_capacity(self) -> int:
        """The largest per-rank token count of any launch bucket."""
        return int(self._maxt_buckets[-1])

    # ------------------------------------------------------------------
    # Topology
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_maxt_buckets(max_num_tokens: int) -> List[int]:
        """The adaptive ``max_tokens_per_rank`` bucket ladder (``megamoe_ladder``). Every EP rank
        derives the same one (divergence breaks the cross-rank NVLink barrier); at build,
        ``_alloc_symm_provider`` may drop a rung (``plan_megamoe_ladder``)."""
        return megamoe_ladder(get_sm_version(), max_num_tokens)

    def _select_launch_max_tokens(self, chunk_max_tokens: Optional[int]) -> int:
        """Pick the smallest ladder bucket that fits ``chunk_max_tokens``.

        ``chunk_max_tokens`` is the lockstep ``max(all_rank_num_tokens)`` for
        the chunk (rank-identical) or ``None`` (-> full bucket); input and
        ladder rank-identical => bucket rank-identical, so all ranks launch
        the same compiled kernel against same-sized symmetric buffers.
        """
        buckets = self._maxt_buckets
        if chunk_max_tokens is None or chunk_max_tokens <= 0:
            return buckets[-1]
        for b in buckets:
            if chunk_max_tokens <= b:
                return b
        # RAISE (rank-identical input -> lockstep failure). Clamping instead
        # would raise only on ranks whose local count exceeds the clamp,
        # desyncing the NVLink barrier and hanging the survivors.
        raise RuntimeError(
            f"MegaMoE-CuteDSL: chunk max_tokens_per_rank={chunk_max_tokens} exceeds "
            f"the top adaptive bucket {buckets[-1]} (per-rank cap = "
            f"min(moe_max_num_tokens, max_num_tokens)). Raise moe_max_num_tokens or "
            f"reduce the per-rank chunk."
        )

    def _autotune_profiling(self) -> bool:
        """Whether launches now run under the opt-in's tuning mode: they then stage every input,
        skipping the fused route+quant and direct-input paths."""
        return self.tactic_autotune and AutoTuner.get().is_tuning_mode

    def set_adaptive_launch_tokens(
        self, chunk_max_tokens: Optional[int], *, output_dtype: Optional[torch.dtype] = None
    ) -> None:
        """Scheduler hook: record the lockstep per-chunk cross-rank max token
        count for the next ``run_moe``.

        MUST be ``max(all_rank_num_tokens)`` for the chunk (rank-identical) so
        all ranks select the same bucket; ``None`` -> full bucket. Consumed
        and reset by the next ``_run_moe``. Set it before ``quantize_input``:
        with the hint set, ``quantize_input`` may quantize into that bucket's
        staging.
        Supply ``output_dtype`` for direct preparation; otherwise preparation uses ordinary
        tensors because the next launch's staging is not yet identified.
        """
        self._active_launch_max_tokens = chunk_max_tokens
        self._active_launch_output_dtype = output_dtype

    def _take_launch_preparation(self) -> Tuple[int, Optional[_QuantizedRows]]:
        """The bucket of this launch and the rows ``quantize_input`` staged for it.

        Every ``_run_moe`` path takes these first, which consumes the bucket hint, the output dtype
        that lets ``quantize_input`` stage into that bucket, and the staged-rows record, so none
        of them outlives its launch. Un-hinted callers get the full bucket.
        """
        launch_max_T = self._select_launch_max_tokens(self._active_launch_max_tokens)
        self._active_launch_max_tokens = None
        self._active_launch_output_dtype = None
        quantized_into, self._quantized_into = self._quantized_into, None
        return launch_max_T, quantized_into

    def _may_read_inputs_in_place(self, num_tokens: int, bucket: int) -> bool:
        """Whether a launch of ``num_tokens`` rows into ``bucket`` may read its inputs where they
        are (an exact-size generation-phase bucket across ranks) instead of staging them.

        This is the bucket half of the rule: ``_run_moe`` also requires the inputs' shapes and
        contiguity to match the bucket's buffers, so False means "staged", not True "not staged".
        """
        return (
            self.ep_size > 1
            and not self._autotune_profiling()
            and num_tokens == bucket
            and bucket in self._genphase_direct_input_buckets
        )

    def _routes_staged(
        self,
        bufs: "_MegaMoeBuffers",
        topk_idx: torch.Tensor,
        num_tokens: int,
        top_k: int,
        replica_plan: Optional[object],
    ) -> bool:
        """Whether the routes of this launch are the live rows of the bucket's index staging, written
        by the one-launch staging (:meth:`_stage_bf16_inputs`) together with the gate weights beside
        them.

        The launch then reads both from the staging, so routes found there without that hand-out
        (gate weights possibly stale) and routes a replica plan would rewrite are refused."""
        handed_out, self._handed_out_route_staging = self._handed_out_route_staging, None
        # The view the one-launch staging returned, handed on as is, needs no storage check.
        staged = (
            handed_out is not None
            and topk_idx is handed_out[0]
            and handed_out[1] is bufs.topk_idx_local
        ) or (
            _is_staging_view(topk_idx, bufs.topk_idx_local, num_tokens)
            and topk_idx.shape == (num_tokens, top_k)
        )
        if not staged:
            if handed_out is not None:
                raise ValueError(
                    "routes the staging wrote must retain the bucket's row-view identity"
                )
            return False
        if handed_out is None or (
            handed_out[1] is not bufs.topk_idx_local
            and handed_out[1].data_ptr() != bufs.topk_idx_local.data_ptr()
        ):
            raise ValueError(
                "routes in the MegaMoE route staging must come from the one-launch staging, which writes "
                "the gate weights beside them"
            )
        if replica_plan is not None:
            raise ValueError(
                "routes in the MegaMoE route staging cannot also follow a replica plan"
            )
        return True

    def _staging_of_next_run(self, num_tokens: int, device) -> Optional[_MegaMoeBuffers]:
        """The buffers the next ``run_moe`` stages ``num_tokens`` rows on ``device`` into.

        Without a bucket hint (EP1, attention TP) the next run launches the full bucket on every
        rank, so that bucket's staging is the one. None when ``quantize_input`` should not write
        into the staging: tactic autotuning, a bucket whose inputs may be read in place, or a
        staging set not built yet.
        """
        if self.tactic_autotune or not self._weights_created:
            return None
        bucket = self._select_launch_max_tokens(self._active_launch_max_tokens)
        if num_tokens > bucket or self._may_read_inputs_in_place(num_tokens, bucket):
            return None
        output_dtype = self._active_launch_output_dtype
        if output_dtype is None:
            return None  # The next launch's output buffer, and hence staging, is not known.
        key = _StagingKey(
            bucket,
            self.routing_method.experts_per_token,
            self.hidden_size,
            str(device),
            output_dtype,
        )
        if key not in self._local_staging_cache:
            return None
        return self._acquire_buffers(
            top_k=key.top_k,
            hidden=key.hidden,
            device=device,
            output_dtype=key.output_dtype,
            launch_max_T=bucket,
        )

    def supports_deferred_bf16_topk_reduce(self, num_tokens: int) -> bool:
        """Whether a single-chunk launch of ``num_tokens`` rows can expose its unreduced BF16
        combine plane for a downstream mHC split boundary to fold."""
        if (
            self.combine_format != "bf16"
            or num_tokens <= 0
            or num_tokens > self.max_num_tokens
            or torch.compiler.is_compiling()
            or AutoTuner.get().is_tuning_mode
        ):
            return False
        try:
            launch_max_T = self._select_launch_max_tokens(num_tokens)
        except RuntimeError:
            return False
        return not self._use_in_kernel_fc2_reduce(launch_max_T)

    @contextmanager
    def defer_bf16_topk_reduce(self) -> Iterator[List[Any]]:
        """Scope one single-chunk BF16 MegaMoE forward to skip standalone top-k reduce and return
        the borrowed :class:`MegaMoEUnreducedBF16` view in the yielded one-element list."""
        slot: List[Any] = [None]
        prev = self._pending_unreduced_slot
        self._pending_unreduced_slot = slot
        try:
            yield slot
        finally:
            self._pending_unreduced_slot = prev

    def _supports_load_balancer(self) -> bool:
        # Both static and dynamic EPLB are supported: the four MegaMoE-
        # format derived parameters (``mega_fc{1,2}_weight{,_sf}``) are
        # registered with the load balancer in
        # ``NVFP4MegaMoECuteDslMethod._register_mega_shared_staging``
        # and migrate atomically with the underlying NVFP4 raw weights
        # + scales already handled by the base/grandparent.
        return True

    def validate_configurable_moe(self, moe) -> None:
        """Wrapper-only checks that ``can_implement`` cannot see.

        Topology / slot / ADP eligibility is owned by ``can_implement``.
        This validates ConfigurableMoE attributes populated after the backend
        is constructed: host-side ``comm`` must stay None for FUSED_COMM, and
        top-k / max-token bounds used to size the fused kernel.
        """
        if moe.comm is not None:
            raise ValueError(
                f"MegaMoECuteDsl requires moe.comm is None (FUSED_COMM "
                f"backends must not layer host-side communication on top "
                f"of the fused kernel); got moe.comm={type(moe.comm).__name__}."
            )
        top_k = moe.routing_method.experts_per_token
        # EXPERIMENTAL, pending kernel-side confirmation: raised 13 -> 16 to
        # admit Kimi K3, whose routing is top-16. The original bound was
        # described as matching *external coverage*, i.e. what had been
        # validated, not a kernel capability -- and nothing in the CuTe DSL
        # kernel hardcodes it: num_topk is a sizing parameter there
        # (max_tokens_per_rank * num_topk, (max_tokens, num_topk, hidden)).
        # That makes the widening plausible, NOT proven: shared-memory and
        # register budgets grow with num_topk, and topk_reduce.py may carry
        # fixed unrolls. Accuracy at one shape is evidence, not coverage.
        _MEGAMOE_CUTEDSL_MAX_TOP_K = 16
        if top_k > _MEGAMOE_CUTEDSL_MAX_TOP_K:
            raise ValueError(
                f"MegaMoECuteDsl supports experts_per_token <= "
                f"{_MEGAMOE_CUTEDSL_MAX_TOP_K}; got {top_k}."
            )
        if moe.moe_max_num_tokens <= 0:
            raise ValueError(
                f"MegaMoECuteDsl requires moe_max_num_tokens > 0; got {moe.moe_max_num_tokens}."
            )
        if not moe.use_dp and moe.parallel_size > 1:
            logger.warning_once(
                f"MegaMoECuteDsl under attention TP (TEP, tp_size="
                f"{moe.parallel_size}) dispatches the same tokens from every TP "
                f"rank, so expert compute is repeated {moe.parallel_size} times. "
                "Prefer enable_attention_dp=True for throughput.",
                key="megamoe_cutedsl_tep_redundant_compute",
            )
        # Dynamic EPLB is intentionally allowed: the quant method
        # registers mega-format derived parameters alongside the raw
        # NVFP4 family so per-slot migration stays byte-consistent.

    @classmethod
    def fused_shared_expert_count(cls, model_config: ModelConfig) -> int:
        """Run the FP8 shared expert inside the fused kernel (moe_config.megamoe_fuse_shared_expert).

        Only on SM100/SM103/SM107 under attention DP with one shared expert, which is then
        rank-local. SM107 keeps it separate with localized (uGPU) weights.
        """
        if not model_config.megamoe_fuse_shared_expert:
            return 0
        # Only DeepseekV4MoE hands its shared expert over and keeps it when the fusion is refused.
        architectures = getattr(model_config.pretrained_config, "architectures", None) or ()
        mapping = model_config.mapping
        n_shared_experts = getattr(model_config.pretrained_config, "n_shared_experts", 0) or 0
        sm_version = get_sm_version()
        if not any(architecture in _DEEPSEEK_V4_ARCHITECTURES for architecture in architectures):
            reason = "not a DeepSeek-V4 model"
        elif sm_version not in (100, 103, 107):
            reason = "needs SM100/SM103/SM107"
        elif sm_version == 107 and os.environ.get("MEGAMOE_UGPU_LAYOUT", "none") != "none":
            reason = "SM107 localized (MEGAMOE_UGPU_LAYOUT) weights keep the shared expert separate"
        elif not mapping.enable_attention_dp or mapping.moe_tp_size != 1:
            reason = "needs attention DP with moe_tensor_parallel_size 1"
        elif n_shared_experts != 1:
            reason = "needs exactly one shared expert"
        else:
            return 1
        _warn_shared_expert_fusion_ignored(reason)
        return 0

    def can_fuse_shared_expert(self, shared_experts) -> bool:
        """Whether ``fuse_shared_expert`` would take over this MLP (builds and drops its weights)."""
        return (
            self.num_fused_shared_expert > 0
            and self._shared_expert is None
            and self._fusable_shared_weights(shared_experts) is not None
        )

    def _fusable_shared_weights(self, shared_experts) -> Optional[dict]:
        """The MegaMoE-format shared weights, or None if this kernel cannot run them."""
        weights = build_shared_expert_weights(shared_experts, self.hidden_size)
        if weights is None or get_sm_version() != 107:
            return weights
        # The SM107 kernels' shared SwiGLU reuses the routed clamp, and they run the shared expert
        # neither beside helper experts nor on localized weights.
        balancer = self.layer_load_balancer
        if weights["gate_up_clamp"] != (None if self.act_clamp is None else float(self.act_clamp)):
            reason = "a shared gate_up_clamp other than the routed one"
        elif self._ugpu_weight_layout != "none":
            reason = "localized (MEGAMOE_UGPU_LAYOUT) weights"
        elif balancer is not None and balancer.produces_replica_plan:
            reason = "the helper experts of per-layer dynamic EPLB"
        else:
            return weights
        _warn_shared_expert_fusion_ignored(f"the SM107 kernels cannot run it with {reason}")
        return None

    def decline_shared_expert(self) -> None:
        """Keep the shared expert separate: ``fuse_shared_expert`` refuses it from now on."""
        self.num_fused_shared_expert = 0

    def fuse_shared_expert(self, shared_experts) -> bool:
        """Take over a gated FP8 block-scale MLP; returns whether the fused kernel now runs it."""
        if self.num_fused_shared_expert == 0 or self._shared_expert is not None:
            return False
        weights = self._fusable_shared_weights(shared_experts)
        if weights is None:
            logger.warning_once(
                "[MegaMoECuteDsl] the shared expert is not a fusable FP8 block-scale MLP; "
                "it keeps running separately.",
                key="megamoe_shared_expert_not_fused",
            )
            return False
        for name in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf"):
            self.register_buffer(f"shared_{name}", weights.pop(name), persistent=False)
        self._shared_expert = weights
        device = self.shared_fc1_weight.device
        for max_T in self._maxt_buckets:
            shared_activation_buffers(max_T, self.hidden_size, device)
            if get_sm_version() == 107:
                # Allocated here, outside any CUDA graph capture, like the input buffers.
                self._shared_outputs[max_T] = shared_output_buffer(max_T, self.hidden_size, device)
        if get_sm_version() == 107:
            self._note_fused_shared_sizes()
        logger.info_once(
            "[MegaMoECuteDsl] the FP8 shared expert runs inside the fused kernel.",
            key="megamoe_shared_expert_fused",
        )
        return True

    def _shared_reduced_in_kernel(self, max_T: int) -> bool:
        """Whether an SM107 launch at bucket ``max_T`` adds the fused shared expert's output in the
        standalone top-k reduce (``reduce_shared_output``); else the caller adds it after."""
        return not self._use_in_kernel_fc2_reduce(max_T) and _MEGAMOE_SHARED_REDUCE

    def _note_fused_shared_sizes(self) -> None:
        """Size the shared tmp buffer for the fused kernels once the shared expert is fused (SM107).

        The ladder plan (``_alloc_symm_provider``) ran before the fusion, on the kernels without the
        shared expert. The shared expert's FC1 output lives in the generic kernel's tmp buffer, so
        the buffer is noted again before any launch allocates it, and the KV-cache estimation run
        counts it. The symmetric workspace does not change (every launch checks it).
        """
        if self.ep_size == 1:
            # A single rank sizes its staging and tmp buffers from its first launches.
            return
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            _megamoe_sm107_shared_impl,
            note_megamoe_tmp_arena_bytes,
        )

        device = self.shared_fc1_weight.device
        key = (
            str(device),
            _megamoe_sm107_shared_impl(),
            tuple(tuple(sorted(self._bucket_kernel_kwargs(b).items())) for b in self._maxt_buckets),
        )
        if key in _MEGAMOE_FUSED_SHARED_SIZED:
            return
        tmp_bytes = max(
            int(self._query_bucket_kernel_properties(max_T).tmp_buffer_bytes)
            for max_T in self._maxt_buckets
        )
        if tmp_bytes:
            note_megamoe_tmp_arena_bytes(tmp_bytes, device)
        _MEGAMOE_FUSED_SHARED_SIZED.add(key)
        if self.ep_rank == 0:
            logger.info(
                "[MegaMoECuteDsl] the fused shared expert's kernels take a shared tmp buffer of "
                "%.2f GiB",
                tmp_bytes / 2**30,
            )

    def _shared_activation_target(
        self, num_tokens: int
    ) -> Optional[Tuple[int, torch.Tensor, torch.Tensor]]:
        """The launch bucket and its MXFP8 buffers for the shared expert's input, if fused and they fit."""
        if self._shared_expert is None:
            return None
        launch_max_T = self._select_launch_max_tokens(self._active_launch_max_tokens)
        if num_tokens > launch_max_T:
            # run_moe rejects this launch; the bucket's buffers must not be overrun first.
            return None
        x8, x8_sf = shared_activation_buffers(
            launch_max_T, self.hidden_size, self.shared_fc1_weight.device
        )
        return launch_max_T, x8, x8_sf

    # ------------------------------------------------------------------
    # EP process-group resolution (no collective at forward time)
    # ------------------------------------------------------------------
    def _maybe_init_torch_dist_under_mpi(self):
        """Bootstrap a torch.distributed NCCL WORLD group under the MPI orchestrator.

        The symmetric-memory rendezvous needs a ProcessGroup; for pure DEP a
        node-local NCCL WORLD suffices. No-op under Ray or single-rank. Failures
        propagate: a rank that retried ``init_process_group`` alone would never
        rendezvous with its peers.
        """
        from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed

        ensure_cutedsl_torch_distributed(self.ep_size)

    def _resolve_ep_pg(self):
        """Return the torch.distributed ProcessGroup for the EP sub-world.

        Mirrors :meth:`MegaMoEDeepGemm._resolve_ep_pg` so the two MegaMoE
        backends share the same fallback chain. The caller runs
        :meth:`_maybe_init_torch_dist_under_mpi` first.
        """
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "MegaMoECuteDsl requires torch.distributed to be initialized "
                "before module construction (mpirun or Ray) for multi-rank "
                "execution."
            )
        try:
            pg = self.mapping.moe_ep_group_pg
            log_fn = logger.info if self.layer_idx == 0 else logger.debug
            log_fn(
                f"[MegaMoECuteDsl] layer={self.layer_idx} using "
                f"mapping.moe_ep_group_pg (DeviceMesh path)."
            )
            return pg
        except (NotImplementedError, AttributeError):
            pass
        world_size = dist.get_world_size()
        if self.ep_size == world_size:
            log_fn = logger.info if self.layer_idx == 0 else logger.debug
            log_fn(
                f"[MegaMoECuteDsl] layer={self.layer_idx} using dist.group.WORLD "
                f"(EP == world_size == {world_size})."
            )
            return dist.group.WORLD
        raise RuntimeError(
            f"MegaMoECuteDsl: cannot resolve EP ProcessGroup. The current "
            f"mapping does not expose ``moe_ep_group_pg`` and EP "
            f"({self.ep_size}) is a strict subset of world ({world_size})."
        )

    # ------------------------------------------------------------------
    # Weight lifecycle
    # ------------------------------------------------------------------
    def _configure_ugpu_localization(self, layout: str) -> None:
        """Select a die-aware weight layout before any weights or providers exist."""
        if self._weights_created or self._ugpu_weight_layout != "none":
            raise RuntimeError("Configure uGPU localization once, before create_weights")
        if layout not in ("expert_half", "n_split"):
            raise ValueError(f"MEGAMOE_UGPU_LAYOUT must be expert_half or n_split, got {layout!r}")
        if not self._supports_ugpu_localization:
            raise ValueError(
                f"MEGAMOE_UGPU_LAYOUT={layout} is not supported by {type(self).__name__}; unset it"
            )
        if get_sm_version() != 107 or (self.dtype or torch.bfloat16) != torch.bfloat16:
            raise ValueError(f"MEGAMOE_UGPU_LAYOUT={layout} requires SM107 and BF16 output")
        quantized = self._quantized_combine_rungs()
        if quantized:
            raise ValueError(
                f"MEGAMOE_UGPU_LAYOUT={layout} requires the BF16 combine, but the capacity rungs "
                f"{quantized} combine in {self.combine_format} ({self._combine_format_reason})"
            )
        if self.tactic_autotune:
            raise ValueError(f"MEGAMOE_UGPU_LAYOUT={layout} requires fixed tactics")
        if self.layer_load_balancer is not None or self.ep_size == 1:
            raise ValueError(
                f"MEGAMOE_UGPU_LAYOUT={layout} requires static experts and ep_size > 1"
            )
        if (
            layout == "expert_half"
            and max(self._maxt_buckets) > _SM107_GENPHASE_MAX_TOKENS_PER_RANK
        ):
            # Above the generation-phase buckets the generic kernel claims experts in index
            # order, so with each half of the experts on one die it streams one die's HBM
            # at a time (up to ~28% slower MoE at 2K tokens/rank on VR200).
            logger.warning_once(
                "MEGAMOE_UGPU_LAYOUT=expert_half speeds up MoE steps of at most "
                f"{_SM107_GENPHASE_MAX_TOKENS_PER_RANK} tokens per rank, but slows larger ones "
                "(prefill, chunked context) by up to ~28%. Prefer it for decode-only workers; "
                "use n_split where the model's shapes allow it.",
                key="megamoe_ugpu_expert_half_prefill",
            )
        self._ugpu_weight_layout = layout

    def _install_ugpu_localized_weights(self) -> None:
        """Move this layer's packed bank into die-local VMM memory, once."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Install localized MegaMoE weights before CUDA graph capture")
        # Map the SM dies now (when the CuTe DSL cannot read them), before any graph capture
        # builds the die-aware kernel; the result is cached per device.
        _megamoe_ugpu_die_smid_mask()
        originals = {name: self._parameters[name] for name in self._UGPU_PACKED_PARAMS}
        # The die-local bank comes from the driver, while the banks it replaced on earlier
        # layers sit freed in PyTorch's caching allocator. When cuMemCreate runs out, return them
        # to the driver and retry once. The device-wide free count cannot predict this (a
        # 3.3 GiB bank failed with 5.5 GiB free), and loads that fit keep the single
        # empty_cache() the model loader runs after the post-load walk.
        try:
            owner = localize_megamoe_weights(*originals.values(), mode=self._ugpu_weight_layout)
        except LocalizedAllocationOutOfMemory:
            torch.cuda.empty_cache()
            owner = localize_megamoe_weights(*originals.values(), mode=self._ugpu_weight_layout)
        committed = False
        try:
            aliases = (owner.fc1_weight, owner.fc1_weight_sf, owner.fc2_weight, owner.fc2_weight_sf)
            replacements = [torch.nn.Parameter(alias, requires_grad=False) for alias in aliases]
            # The placement copies are asynchronous; finish them before setattr
            # releases the original bank.
            torch.cuda.synchronize()
            for name, parameter in zip(self._UGPU_PACKED_PARAMS, replacements):
                setattr(self, name, parameter)
            committed = True
        finally:
            if not committed:
                self._parameters.update(originals)
                owner.close()
        self._ugpu_weight_owner = owner

    def release_ugpu_localized_weights(self) -> int:
        """Unmap this layer's localized bank and return its bytes (0 if none).

        Call only when no CUDA graph or pending work can still read the bank.
        """
        owner = self._ugpu_weight_owner
        if owner is None:
            return 0
        released = 0
        for name in self._UGPU_PACKED_PARAMS:
            parameter = self._parameters[name]
            released += parameter.numel() * parameter.element_size()
            empty = torch.empty(0, dtype=parameter.dtype, device=parameter.device)
            setattr(self, name, torch.nn.Parameter(empty, requires_grad=False))
        self._ugpu_weight_owner = None
        owner.close()
        return released

    def _get_quant_method(self):
        if self.quant_config is None or not self.quant_config.layer_quant_mode.has_nvfp4():
            raise NotImplementedError("MegaMoECuteDsl supports NVFP4 quantization only.")
        return NVFP4MegaMoECuteDslMethod()

    def create_weights(self):
        """Build-time weight + symmetric-buffer allocation.

        Order:
          1. Allocate symmetric-memory provider for multi-rank EP
             (collective rendezvous; MUST run at build time -- not from
             ``run_moe`` -- because forward time may be inside CUDA
             graph capture or non-lockstep PP/layer-skip).
          2. Resolve quantization method.
          3. Delegate parameter registration to the quant method.
          4. Flip ``_weights_created``.

        The symm provider is shared across MoE layers with the same
        (group, layout) via the module-scope cache in
        ``cute_dsl_megamoe_custom_op.py``; only the first layer that
        reaches this point pays the rendezvous cost, and every EP rank
        hits this code in lockstep because ``ConfigurableMoE`` calls
        ``create_weights`` on every rank after backend construction.
        """
        if self._weights_created:
            return
        # Opt-in uGPU localization. Like MEGAMOE_COMBINE_FORMAT it must be
        # identical on every rank; only AUTO-loaded weights (no sleep/GMS) are
        # supported because the bank moves into VMM memory after loading.
        layout = os.environ.get("MEGAMOE_UGPU_LAYOUT", "none")
        if layout != "none" and self._ugpu_weight_layout == "none":
            self._configure_ugpu_localization(layout)
        # Step 1: build-time symmetric memory allocation (multi-rank only).
        # Single-rank degenerate uses local CUDA tensors and skips here.
        if self.ep_size > 1:
            self._alloc_symm_provider()
        # Step 2-3: quant method registers all NVFP4 + MegaMoE-format params.
        self.quant_method = self._get_quant_method()
        self.quant_method.create_weights(self)
        # A static placement (one copy per expert or a replicated cover) is applied by the routing
        # launch, which writes slots.
        self._slot_of_expert = self._make_slot_table()
        if self._slot_of_expert is not None:
            with torch.inference_mode(False):
                self._expert_of_slot = torch.tensor(
                    list(self.initial_global_assignments),
                    dtype=torch.int32,
                    device=self._slot_of_expert.device,
                )
        # Step 4.
        self._weights_created = True

    @property
    def _symm_provider(self):
        """Full-bucket symmetric provider, or ``None`` (pre-``create_weights``
        or single-rank) -- callers use this as the provider-available guard.
        """
        return self._symm_providers.get(self._maxt_buckets[-1])

    def _use_in_kernel_fc2_reduce(self, max_tokens_per_rank: int) -> bool:
        if get_sm_version() != 107 or self._combine_format_for(max_tokens_per_rank) != "bf16":
            return False
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            _sm107_use_in_kernel_fc2_reduce,
        )

        return _sm107_use_in_kernel_fc2_reduce(max_tokens_per_rank, self.apply_topk_in_fc1)

    def _bucket_kernel_kwargs(self, max_T: int) -> dict:
        """The kernel inputs of a launch at bucket ``max_T``, as
        ``query_megamoe_kernel_properties`` takes them."""
        kwargs = dict(
            world_size=self.ep_size,
            num_topk=self.routing_method.experts_per_token,
            num_experts_per_rank=self.compute_slot_count,
            hidden_size=self.hidden_size,
            intermediate_size_per_partition=int(self.intermediate_size_per_partition),
            expand_intermediate_size_per_partition=int(self.expand_intermediate_size_per_partition),
            max_tokens_per_rank=max_T,
            apply_topk_in_fc1=bool(self.apply_topk_in_fc1),
            gate_up_clamp=self.act_clamp,
            swiglu_alpha=(
                self.act_alpha if self.activation_type is ActivationType.SwigluBias else None
            ),
            swiglu_beta=(
                self.act_beta if self.activation_type is ActivationType.SwigluBias else None
            ),
            situ_beta=(self.act_alpha if self.activation_type is ActivationType.SiTu else None),
            situ_linear_beta=(
                self.act_beta if self.activation_type is ActivationType.SiTu else None
            ),
            in_kernel_fc2_reduce=self._use_in_kernel_fc2_reduce(max_T),
            combine_format=self._combine_format_for(max_T),
            ugpu_weight_layout=self._ugpu_weight_layout,
            tactic_autotune=self.tactic_autotune,
        )
        if self._shared_expert is not None and get_sm_version() == 107:
            # An SM107 bucket is sized for its fused kernel (``_note_fused_shared_sizes``); the
            # SM100 / SM103 join keeps its sizes out of the ladder plan.
            kwargs.update(
                shared_intermediate_size=self._shared_expert["intermediate_size"],
                shared_gate_up_clamp=self._shared_expert["gate_up_clamp"],
                reduce_shared_output=self._shared_reduced_in_kernel(max_T),
            )
        return kwargs

    def _query_bucket_kernel_properties(self, max_T: int):
        """The kernel properties (``query_megamoe_kernel_properties``) of the kernels a launch at
        bucket ``max_T`` may run; a runner that launches kernels of its own overrides it."""
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            query_megamoe_kernel_properties,
        )

        return query_megamoe_kernel_properties(**self._bucket_kernel_kwargs(max_T))

    def _alloc_symm_provider(self):
        """Build-time symmetric provider allocation. See ``create_weights``.

        One provider per adaptive bucket. Each ``get_megamoe_symm_provider``
        call is a COLLECTIVE rendezvous, so the loop must iterate identical
        buckets in identical order on every EP rank (guaranteed: the ladder is
        a pure function of rank-identical inputs); the module-scope cache
        makes only the first layer pay. Raises MegaMoeCuteDslUnavailable when
        no ProcessGroup is available (hard error for multi-rank).
        """
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            get_megamoe_symm_provider,
            plan_megamoe_ladder,
        )

        if self._ep_pg is None:
            raise MegaMoeCuteDslUnavailable(
                "MegaMoECuteDsl multi-rank requires a torch.distributed EP "
                "ProcessGroup. Use Ray / DeviceMesh (mapping.moe_ep_group_pg) "
                "or initialize torch.distributed before model build."
            )
        top_k = self.routing_method.experts_per_token
        self._profiling_scratch_provider_ref = None
        self._profiling_scratch_kwargs = None
        self._launch_buffers.clear()
        # The ladder keeps the buckets the plan keeps; their launches share one tmp buffer per device.
        plan = plan_megamoe_ladder(self._maxt_buckets, self._query_bucket_kernel_properties, "cuda")
        self._maxt_buckets = plan.buckets
        self._genphase_direct_input_buckets.update(plan.direct_input_buckets)
        self._padding_drop_buckets.update(plan.padding_drop_buckets)
        for max_T in self._maxt_buckets:
            provider = get_megamoe_symm_provider(
                process_group=self._ep_pg,
                world_size=self.ep_size,
                rank=self.ep_rank,
                hidden_size=self.hidden_size,
                max_tokens_per_rank=max_T,
                num_topk=top_k,
                output_dtype=self.dtype or torch.bfloat16,
                # Each rung's provider is sized for that rung's own combine format.
                combine_format=self._combine_format_for(max_T),
                shared_workspace_bytes=plan.shared_workspace_bytes[max_T],
                ugpu_weight_layout=self._ugpu_weight_layout,
            )
            self._symm_providers[max_T] = provider
        if self.tactic_autotune:
            # One deferred scratch provider covers every tuned bucket.
            self._profiling_scratch_kwargs = dict(
                process_group=self._ep_pg,
                world_size=self.ep_size,
                rank=self.ep_rank,
                hidden_size=self.hidden_size,
                max_tokens_per_rank=self._maxt_buckets[-1],
                num_topk=top_k,
                output_dtype=self.dtype or torch.bfloat16,
                combine_format=self._combine_format_for(self._maxt_buckets[-1]),
                shared_workspace_bytes=max(plan.shared_workspace_bytes.values()),
            )
        if len(self._maxt_buckets) + len(plan.dropped) > 1 and self.ep_rank == 0:
            logger.info(
                "[MegaMoECuteDsl] adaptive max_tokens_per_rank buckets=%s "
                "(one symmetric provider + kernel per bucket; per-launch bucket "
                "= smallest >= max(all_rank_num_tokens); shared tmp buffer %.2f GiB%s)",
                self._maxt_buckets,
                plan.tmp_bytes / 2**30,
                (
                    f"; left out {plan.dropped}, whose launches would grow it"
                    if plan.dropped
                    else ""
                ),
            )

    def load_weights(self, weights: List[Dict], allow_partial_loading: bool = False) -> None:
        if self.quant_method is None:
            self.create_weights()
        # Match CutlassFusedMoE.load_weights: callers pass ``[weights_dict]``.
        # ``FusedMoEMethodBase.load_expert_weights_to_dst`` treats the inner
        # value as a Dict (``weights[f"{expert_id}.w1.weight"]``), so unwrap
        # the single-element list before forwarding. Forward
        # ``weight_loading_mode`` explicitly because the base signature is
        # ``(module, weights, weight_loading_mode, allow_partial_loading=False)``;
        # passing ``allow_partial_loading`` (a bool) as the 3rd positional arg
        # would be interpreted as the mode and trip ``NotImplementedError``.
        # Same ``-O``-safe pattern as the constructor: validate caller-
        # supplied input with an explicit raise so the check is not
        # silently stripped in optimised builds.
        if len(weights) != 1:
            raise ValueError(
                "MegaMoECuteDsl.load_weights expects a single-element list, "
                f"got {len(weights)} entries."
            )
        weights = weights[0]

        self.quant_method.load_weights(
            self, weights, self.weight_loading_mode, allow_partial_loading=allow_partial_loading
        )

    def post_load_weights(self) -> None:
        if self.quant_method is None:
            self.create_weights()
        self.transform_weights()
        self.cache_derived_state()

    # Staged-hook guards: ConfigurableMoE delegates these straight to the
    # backend, and the base MoE implementations dereference
    # ``self.quant_method`` unguarded.
    def transform_weights(self) -> None:
        if self.quant_method is None:
            self.create_weights()
        super().transform_weights()
        # Both the model loader and bench_moe reach this after packing.
        if self._ugpu_weight_layout != "none" and self._ugpu_weight_owner is None:
            self._install_ugpu_localized_weights()

    def cache_derived_state(self) -> None:
        # A weights-removed reader runs materialize -> this hook and never
        # ``post_load_weights``, so the guard cannot move there: this is the
        # only place that pass can bind the quant method.
        if self.quant_method is None:
            self.create_weights()
        super().cache_derived_state()

    def pre_reload_weights(self) -> None:
        raise NotImplementedError(
            "MegaMoE-CuteDSL does not support hot weight reloading; its "
            "source weights are released after initial packing."
        )

    @property
    def maps_expert_slots(self) -> bool:
        """Whether this layer maps routed experts to slots itself (a static placement), so the
        scheduler hands it expert ids instead of running the balancer's routing."""
        return self._slot_of_expert is not None

    def _routing_table(self, global_assignments: List[int]) -> torch.Tensor:
        if self._replicated:
            return replica_slot_table(global_assignments, int(self.num_experts), int(self.ep_rank))
        return _slot_table(global_assignments)

    def _make_slot_table(self) -> Optional[torch.Tensor]:
        balancer = self.layer_load_balancer
        if balancer is None or not balancer.is_static_routing() or self.ep_size == 1:
            return None
        assignments = list(self.initial_global_assignments)
        if set(assignments) != set(range(self.num_experts)):
            return None
        self._replicated = self.num_slots != self.num_experts
        # A normal (not inference) tensor at a fixed address, rewritten in place when experts move.
        with torch.inference_mode(False):
            return self._routing_table(assignments).to(
                torch.device("cuda", torch.cuda.current_device())
            )

    def on_expert_placement_changed(self, global_assignments: List[int]) -> None:
        """The warmup placement moved experts between slots: rewrite the routing table in place, so
        CUDA graphs captured before the move route to the new slots. The caller moved the per-slot
        weights and the balancer's table, with the device idle."""
        with torch.inference_mode():
            self._slot_of_expert.copy_(self._routing_table(global_assignments))
            self._expert_of_slot.copy_(torch.tensor(global_assignments, dtype=torch.int32))

    def slots_of_experts(self, expert_ids: torch.Tensor) -> torch.Tensor:
        """The slots the static placement routes ``expert_ids`` [rows, top_k] to, as the launch does."""
        if self._replicated:
            return _replica_slots(self._slot_of_expert, expert_ids, int(self.num_experts))
        return torch.index_select(self._slot_of_expert, 0, expert_ids.reshape(-1)).view(
            expert_ids.shape
        )

    def experts_of_slots(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """The experts the static placement holds in ``slot_ids``."""
        return torch.index_select(self._expert_of_slot, 0, slot_ids.reshape(-1)).view(
            slot_ids.shape
        )

    def _build_weight_view(self) -> MegaMoECuteDslWeightView:
        """Bundle the MegaMoE-format weight tensors registered by the
        quant method. ``run_moe`` calls this once per chunk so the
        kernel sees the latest dynamic-EPLB migration outcome (once
        that path lands; currently the slots are static).
        """
        return MegaMoECuteDslWeightView(
            fc1_weight=self.mega_fc1_weight,
            fc1_weight_sf=self.mega_fc1_weight_sf,
            fc2_weight=self.mega_fc2_weight,
            fc2_weight_sf=self.mega_fc2_weight_sf,
            fc31_alpha=self.fc31_alpha,
            fc2_alpha=self.fc2_alpha,
            fc1_norm_const=self.fc1_norm_const,
        )

    # ------------------------------------------------------------------
    # MoE-contract methods
    # ------------------------------------------------------------------
    # The routing launch adds its picks to the warmup placement's counters.
    counts_routes = True
    # The routing launch returns expert IDs as a tensor of its own, which a replica plan's planner
    # reads; ``_run_moe`` then stages the planner's slots over whatever IDs the launch staged.
    replica_plan_fuses_route_quant = True

    def _route_quant_fuses(self) -> bool:
        # The fused launch quantizes x as is; a pre-quant scale (AWQ/ARC) must apply first.
        return self._fuses_route_quant and getattr(self, "fc31_act_scale", None) is None

    def takes_router_logit_partials(self) -> bool:
        return self._route_quant_fuses()

    def try_fused_route_quant(
        self,
        x: torch.Tensor,
        router_logits: Union[torch.Tensor, RouterLogitPartials],
        route_counters: Optional[RouteCounters] = None,
    ) -> Optional[MoEFusedRouteQuant]:
        """Sqrt-softplus routing and NVFP4 input quantization in one launch, written straight into
        the launch bucket's kernel inputs once the scheduler has chosen the bucket; a static
        placement's slots go into the bucket and ``route_counters`` get the picks. When
        ``router_logits`` is a ``DeferredRouterGemm``, SM103 fuses the router GEMM into the same
        launch."""
        if not self._route_quant_fuses():
            return None
        bucket = self._route_quant_bucket(x.shape[0], self.routing_method.top_k, x.device, x.dtype)
        table = self._slot_of_expert
        shared_target = self._shared_activation_target(x.shape[0])
        # A bucket whose kernel drops masked routes stages the padding requests' rows as -1 / 0,
        # as megamoe_stage_routes does on the other paths.
        word = None
        if bucket is not None and bucket[0].shape[0] in self._padding_drop_buckets:
            word = live_rows.current_word(x.device)
        ids, weights, x_fp4, x_sf, _ = dsv4_route_nvfp4_quant(
            router_logits,
            self.routing_method.e_score_correction_bias,
            x,
            self.fc31_input_scale,
            self.routing_method.top_k,
            self.routing_method.routed_scaling_factor,
            torch.float32,
            staged=bucket,
            slot_of_expert=None if bucket is None else table,
            replicas=bucket is not None and self._replicated,
            counters=route_counters,
            mxfp8=None if shared_target is None else shared_target[1:],
            live_row_word=word,
            native_sm103=self._sm103_lowm_route_quant,
        )
        if shared_target is not None:
            self._shared_quantized = (shared_target[0], x.shape[0])
        if bucket is not None:
            self._prestaged = (bucket[0], ids, weights, x_fp4, x_sf)
            # The activation rows are in the bucket as quantize_input leaves them, so a launch
            # given other routes (perfect router, calibrator replay) re-stages only the routes.
            self._quantized_into = _QuantizedRows(x_fp4, x_sf, bucket[2], x.shape[0])
        return MoEFusedRouteQuant(
            ids, weights, x_fp4, x_sf, routes_counted=route_counters is not None
        )

    def _route_quant_bucket(self, num_tokens: int, top_k: int, device, output_dtype):
        """The launch bucket's (ids, weights, activation, scales) when the fused launch can write them
        directly, else None: the hinted bucket, or without a hint (EP1, attention TP) the full bucket,
        which the next run launches on every rank."""
        if self._autotune_profiling() or num_tokens == 0:
            return None
        output_dtype = self._active_launch_output_dtype
        if output_dtype is None:
            return None
        launch_max_T = self._select_launch_max_tokens(self._active_launch_max_tokens)
        if num_tokens > launch_max_T or launch_max_T in self._genphase_direct_input_buckets:
            return None
        bufs = self._acquire_buffers(
            top_k=top_k,
            hidden=self.hidden_size,
            device=device,
            output_dtype=output_dtype,
            launch_max_T=launch_max_T,
        )
        return bufs.topk_idx_local, bufs.topk_weights, bufs.activation, bufs.activation_sf

    def quantize_input(
        self,
        x: Union[torch.Tensor, "Fp4QuantizedTensor"],
        *,
        post_quant_comm: bool = False,
        reserved_sms: int = 0,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """BF16 -> NVFP4 packed activation + plain K-major FP8 SF.

        Reuses ``torch.ops.trtllm.fp4_quantize`` with
        ``is_sf_swizzled=False`` so the SF tensor lands in the plain
        K-major layout expected by the MegaMoE kernel.
        ``self.fc31_input_scale`` is the per-tensor FP32 input scale
        registered by the quantization method's ``create_weights``; the
        value defaults to 1.0 until the checkpoint loader sets it.

        A checkpoint that carries a per-channel pre-quant scale (NVFP4_AWQ /
        NVFP4_ARC) gets it applied before quantization: the quantization
        method loads it into ``self.fc31_act_scale`` (``[1, hidden]``), and
        ``fc31_input_scale`` was calibrated on the scaled activation. The
        kernel itself only ever sees the quantized input.

        ``reserved_sms`` is the number of SMs left to the concurrent
        HALO-Q/TMA kernel of a replica plan; zero uses the default
        quantization overload.

        With an SF row that needs no padding, the rows are quantized straight
        into the staging of the bucket the next ``run_moe`` selects: the one
        ``set_adaptive_launch_tokens`` hinted, or without a hint (EP1, attention
        TP) the full bucket, once that staging is built (with the same SM
        reservation), and the returned tensors are views of it. On EP>1 that staging is the
        symmetric region every same-shape MegaMoE layer shares, so the views
        hold these rows only until the next MegaMoE ``quantize_input`` or
        ``run_moe``. That ``run_moe`` raises unless it launches exactly these
        rows from that staging.

        Empty input (``x.shape[0] == 0``) short-circuits to empty NVFP4
        + empty SF without launching a quantization kernel, so the
        ``FusedCommMoEScheduler`` can call ``quantize_input`` uniformly
        for zero-token chunks.
        """
        del post_quant_comm  # MegaMoE owns dispatch / combine in-kernel.
        del kwargs
        if isinstance(x, Fp4QuantizedTensor):
            raise NotImplementedError(
                "MegaMoECuteDsl.quantize_input expects BF16 activation; "
                "pre-quantized Fp4QuantizedTensor is not yet supported."
            )

        hidden = x.shape[1]
        sf_cols = megamoe_activation_sf_bytes_per_row(hidden)
        if x.shape[0] == 0:
            empty_x = torch.empty((0, hidden // 2), dtype=torch.uint8, device=x.device)
            empty_sf = torch.empty((0, sf_cols), dtype=torch.uint8, device=x.device)
            return empty_x, empty_sf
        x_bf16 = x.to(torch.bfloat16).contiguous()
        x_routed = self._activation_to_quantize(x)
        raw_cols = ceil_div(hidden, 16)
        # A forward that run_moe stages: quantize straight into the bucket's activation
        # rows, which run_moe recognizes by address and does not copy again.
        staged = (
            self._staging_of_next_run(x_bf16.shape[0], x_bf16.device)
            if sf_cols == raw_cols
            else None
        )
        if staged is not None:
            rows = x_bf16.shape[0]
            x_fp4 = staged.activation[:rows]
            x_sf = staged.activation_sf[:rows]
            # Positional, linear scale factors, and the replica plan's SMs left to HALO-Q/TMA.
            torch.ops.trtllm.fp4_quantize.into(
                x_routed, self.fc31_input_scale, x_fp4, x_sf, False, reserved_sms
            )
            shared_target = self._shared_activation_target(rows)
            if shared_target is not None:
                mxfp8_quantize_megamoe(x_bf16, shared_target[1], shared_target[2])
                self._shared_quantized = (shared_target[0], rows)
            self._quantized_into = _QuantizedRows(x_fp4, x_sf, staged.activation, rows)
            return x_fp4, x_sf
        # Leave a replica plan's SMs to its concurrent HALO-Q/TMA kernel. The
        # default overload remains unchanged without a plan.
        if reserved_sms > 0 and _fp4_quantize_has_sm_budget():
            # Positional: a keyword argument costs the op dispatch about a microsecond.
            x_fp4, x_sf = torch.ops.trtllm.fp4_quantize.sm_budget(
                x_routed, self.fc31_input_scale, 16, False, False, reserved_sms
            )
        else:
            x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(
                x_routed,
                self.fc31_input_scale,
                16,  # scaling_vector_size == Nvfp4BlockSize
                False,  # sf_use_ue8m0
                False,  # is_sf_swizzled - MegaMoE expects plain K-major
            )
        shared_target = self._shared_activation_target(x_bf16.shape[0])
        if shared_target is not None:
            # The shared expert takes the unscaled input.
            mxfp8_quantize_megamoe(x_bf16, shared_target[1], shared_target[2])
            self._shared_quantized = (shared_target[0], x_bf16.shape[0])
        # ``fp4_quantize(is_sf_swizzled=False)`` returns LINEAR layout
        # ``(rows, ceil(hidden/16))`` with no column pad. The kernel TMA
        # load needs ``pad_up(ceil_div(hidden, 16), 4)`` bytes per row
        # (== ``megamoe_activation_sf_bytes_per_row``), so
        # 32-aligned-but-not-64-aligned hidden sizes (1568, 1632, 2080)
        # come back 2 bytes short; pad the tail before returning.
        x_sf_raw = x_sf.view(x_bf16.shape[0], raw_cols)
        if sf_cols == raw_cols:
            return x_fp4, x_sf_raw
        padded_sf = torch.zeros((x_bf16.shape[0], sf_cols), dtype=torch.uint8, device=x_bf16.device)
        padded_sf[:, :raw_cols] = x_sf_raw
        return x_fp4, padded_sf

    def _activation_to_quantize(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` as the NVFP4 quantization reads it: contiguous bfloat16, times a checkpoint's
        per-channel pre-quant scale ``fc31_act_scale`` (``[1, hidden]``) if it has one, on which
        ``fc31_input_scale`` was calibrated."""
        x_bf16 = x.to(torch.bfloat16).contiguous()
        fc31_act_scale = getattr(self, "fc31_act_scale", None)
        if fc31_act_scale is not None:
            # Product stays bf16, which is what the quantization is given on
            # every route into it: ``_SUPPORTED_ACTIVATION_DTYPES`` admits bf16
            # activations only, so ``fc31_act_scale``, created at
            # ``module.dtype``, is bf16 as well.
            x_bf16 = x_bf16 * fc31_act_scale
        return x_bf16

    def supports_fused_prepare(self) -> bool:
        """Whether ``run_moe`` takes the BF16 activation (``x_sf`` None) and quantizes it in the
        launch that stages the routes (:meth:`_stage_bf16_inputs`). A layer with a replica plan
        keeps ``quantize_input``, which leaves SMs to the plan's concurrent HALO-Q/TMA kernel."""
        balancer = self.layer_load_balancer
        return hasattr(torch.ops.trtllm, "megamoe_stage_inputs") and (
            balancer is None
            or not (balancer.produces_replica_plan or balancer.is_dynamic_routing())
        )

    def _stage_bf16_inputs(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``x`` and stage the routes in one ``megamoe_stage_inputs`` launch, into the
        staging of the bucket the next launch selects.

        Returns the activation, its scale factors and the routes, which ``_run_moe`` finds staged.
        Without a staging (inputs read in place, tactic autotuning, SF rows that need padding)
        it quantizes alone and ``_run_moe`` stages the routes.
        """
        num_tokens, top_k = topk_idx.shape
        hidden = x.shape[1]
        staged = None
        if megamoe_activation_sf_bytes_per_row(hidden) == ceil_div(hidden, 16):
            staged = self._staging_of_next_run(num_tokens, x.device)
        if staged is None:
            return (*self.quantize_input(x), topk_idx)
        bufs = staged
        x_fp4, x_sf = bufs.activation[:num_tokens], bufs.activation_sf[:num_tokens]
        quantize = (self._activation_to_quantize(x), self.fc31_input_scale, x_fp4, x_sf)
        self._quantized_into = _QuantizedRows(x_fp4, x_sf, bufs.activation, num_tokens)
        shared_target = self._shared_activation_target(num_tokens)
        if shared_target is not None and num_tokens > 0:
            mxfp8_quantize_megamoe(
                x.to(torch.bfloat16).contiguous(), shared_target[1], shared_target[2]
            )
            self._shared_quantized = (shared_target[0], num_tokens)
        if self._slot_of_expert is not None:
            topk_idx = self.slots_of_experts(topk_idx)
        torch.ops.trtllm.megamoe_stage_inputs(
            *quantize,
            topk_idx,
            topk_weights,
            bufs.topk_idx_local,
            bufs.topk_weights,
            live_rows.current_word(x.device)
            if bufs.topk_idx_local.shape[0] in self._padding_drop_buckets
            else None,
        )
        staged_routes = bufs.topk_idx_local[:num_tokens]
        # The routes are staged with their gate weights: _routes_staged accepts them.
        self._handed_out_route_staging = (staged_routes, bufs.topk_idx_local)
        # Static IDs have already been mapped above; do not map the staged slots again.
        if self._slot_of_expert is not None:
            self._prestaged = (bufs.topk_idx_local, staged_routes, topk_weights, x_fp4, x_sf)
        return x_fp4, x_sf, staged_routes

    def _replica_plan_launch_args(self, replica_plan):
        """Validate and unpack the caller-owned per-forward replica plan."""
        if replica_plan is None:
            return None
        resident_experts = int(replica_plan.resident_experts_per_rank)
        compute_slots = int(replica_plan.compute_slots_per_rank)
        helper_slots = compute_slots - resident_experts
        expected_resident = int(self.expert_size_per_partition)
        expected_compute = self.compute_slot_count
        if resident_experts != expected_resident or compute_slots != expected_compute:
            raise RuntimeError(
                "MegaMoECuteDsl replica-plan geometry does not match its allocated "
                f"weights: plan H/M={resident_experts}/{compute_slots}, "
                f"backend H/M={expected_resident}/{expected_compute}."
            )
        generation = int(replica_plan.ready_generation)
        reserved_sms = int(replica_plan.reserved_sms)
        if helper_slots <= 0 or not 1 <= generation < (1 << 63) or reserved_sms <= 0:
            raise RuntimeError(
                "MegaMoECuteDsl received an invalid replica plan: "
                f"S={helper_slots}, generation={generation}, "
                f"reserved_sms={reserved_sms}."
            )
        return (
            compute_slots,
            helper_slots,
            replica_plan.ready_flags,
            generation,
            reserved_sms,
        )

    def _wait_rebalance_routes(self, replica_plan=None) -> None:
        """Order route consumers after HALO-Q.

        The activation, the gate weights and both tails stage before this wait, overlapping the
        HALO-Q copy; only the live rows' slot ids stage after it."""
        if replica_plan is not None:
            replica_plan.wait_for_routes()

    def run_moe(
        self,
        ctx: MoERunContext,
        *,
        workspace: Optional[dict] = None,
    ) -> torch.Tensor:
        """Run the fused MegaMoE CuteDSL kernel on pre-quantized inputs.

        Delegates the staging + kernel launch to :meth:`_run_moe`; staging widens
        the ``int32`` expert ids to the kernel's index type.
        """
        del workspace  # The symmetric buffer is this backend's own workspace.
        x = ctx.x
        token_selected_experts = ctx.token_selected_experts
        token_final_scales = ctx.token_final_scales
        x_sf = ctx.x_sf
        replica_plan = getattr(ctx, "replica_plan", None)
        output_dtype = ctx.output_dtype
        if output_dtype is None:
            output_dtype = self.dtype or torch.bfloat16
        self._active_launch_output_dtype = output_dtype
        if x_sf is None and not self.supports_fused_prepare():
            raise ValueError("MegaMoECuteDsl requires x_sf from quantize_input")

        # Surface a missing multi-rank symm provider BEFORE the weights
        # guard so callers can distinguish "no provider" from "weights
        # not loaded" in tests and runtime fallbacks.
        if self.ep_size > 1 and getattr(self, "_symm_provider", None) is None:
            raise MegaMoeCuteDslUnavailable(
                "MegaMoECuteDsl multi-rank run_moe requires the cuMem "
                "symmetric-memory provider, but no provider was allocated "
                "for this backend instance. The provider rendezvous runs at "
                "create_weights() time and needs a live torch.distributed "
                "EP ProcessGroup; spawn the workload via Ray / DeviceMesh "
                "or mpirun so the rendezvous can complete."
            )

        if not self._weights_created or self.quant_method is None:
            raise RuntimeError(
                "MegaMoECuteDsl.run_moe called before create_weights / "
                "load_weights / post_load_weights finished. The MegaMoE-"
                "format weight tensors are missing."
            )

        weight_view = self._build_weight_view()
        num_tokens = int(x.shape[0])
        hidden = self.hidden_size
        top_k = int(token_selected_experts.shape[-1])
        device = x.device

        topk_weights_f32 = token_final_scales
        if topk_weights_f32.dtype != torch.float32 or not topk_weights_f32.is_contiguous():
            topk_weights_f32 = topk_weights_f32.to(torch.float32).contiguous()
        if x_sf is None:
            x, x_sf, token_selected_experts = self._stage_bf16_inputs(
                x, token_selected_experts, topk_weights_f32
            )

        # Routes stay as produced: the route staging widens int32 to the
        # kernel's index dtype, and it is the first route reader.
        return self._run_moe(
            x=x,
            x_sf=x_sf,
            topk_idx=token_selected_experts,
            topk_weights=topk_weights_f32,
            weight_view=weight_view,
            num_tokens=num_tokens,
            top_k=top_k,
            hidden=hidden,
            device=device,
            output_dtype=output_dtype,
            replica_plan=replica_plan,
            before_launch=getattr(ctx, "before_launch", None),
        )

    def _ensure_local_staging(self, *, top_k: int, hidden: int, device, output_dtype, max_T: int):
        """Allocate (and cache) the per-instance local staging tensors.

        Always allocates ``topk_idx`` (the kernel reads it as a local-only
        buffer in BOTH topologies; peers never call
        ``peer_rank_ptr_mapper.map`` on it). The user-domain entries --
        ``activation`` / ``activation_sf`` / ``topk_weights`` /
        ``combine_output`` / ``shared_workspace`` -- are allocated only
        for ``ep_size == 1``; multi-rank pulls them from the symmetric
        provider's regions instead.

        All staging tensors are sized to ``max_T`` (the per-launch adaptive
        bucket) along dim 0 so the kernel's constexpr ``num_tokens`` matches the
        buffer-time ``max_tokens_per_rank``. Diverging the two would make
        ``_dispatch_prep`` round 3 (``MAX_SLOT_C = num_tokens * num_topk``
        in dispatch_kernel.py) write per-(expert, rank) advertise cards
        at the wrong stride relative to the symm allocation
        (``max_tokens_per_rank * num_topk`` in megamoe_kernel.py),
        silently corrupting multi-rank metadata. The cache is keyed by
        ``max_T`` so each bucket owns a distinct staging set.
        """
        max_T = int(max_T)
        cache_key = _StagingKey(max_T, top_k, hidden, str(device), output_dtype)
        cached = self._local_staging_cache
        if cache_key in cached:
            return cached[cache_key]

        # ``topk_idx`` defaults to -1 so dispatch_prep skips padded tail
        # rows (``if expert_id >= Int32(0):`` in dispatch_kernel.py).
        staging = {
            "topk_idx": torch.full(
                (max_T, top_k),
                -1,
                dtype=self._topk_idx_dtype,
                device=device,
            ),
        }
        if self.ep_size == 1:
            sf_bytes_per_row = megamoe_activation_sf_bytes_per_row(hidden)
            # ``topk_weights`` defaults to 0 so stale combine rows
            # contribute nothing. Multi-rank uses the symm provider's
            # topk_weights region instead.
            staging["topk_weights"] = torch.zeros(
                (max_T, top_k), dtype=torch.float32, device=device
            )
            staging["activation"] = torch.empty(
                (max_T, hidden // 2), dtype=torch.uint8, device=device
            )
            staging["activation_sf"] = torch.empty(
                (max_T, sf_bytes_per_row), dtype=torch.uint8, device=device
            )
            # Always 1: the kernel collapses the top-k axis in-op (TopkReduce
            # form-A / REDG form-B); the op aliases this as the 2D output.
            combine_k = 1
            staging["combine_output"] = torch.empty(
                (max_T, combine_k, hidden),
                dtype=torch.bfloat16,
                device=device,
            )
            # Shared-workspace probe lives behind ``IS_MEGAMOE_OP_AVAILABLE``
            # in cute_dsl_megamoe_custom_op so the import stays lazy.
            from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
                query_megamoe_kernel_properties,
            )

            properties = query_megamoe_kernel_properties(
                world_size=1,
                num_topk=top_k,
                num_experts_per_rank=self.compute_slot_count,
                hidden_size=hidden,
                intermediate_size_per_partition=int(self.intermediate_size_per_partition),
                expand_intermediate_size_per_partition=int(
                    self.expand_intermediate_size_per_partition
                ),
                max_tokens_per_rank=max_T,
                apply_topk_in_fc1=bool(self.apply_topk_in_fc1),
                gate_up_clamp=self.act_clamp,
                swiglu_alpha=(
                    self.act_alpha if self.activation_type is ActivationType.SwigluBias else None
                ),
                swiglu_beta=(
                    self.act_beta if self.activation_type is ActivationType.SwigluBias else None
                ),
                situ_beta=(self.act_alpha if self.activation_type is ActivationType.SiTu else None),
                situ_linear_beta=(
                    self.act_beta if self.activation_type is ActivationType.SiTu else None
                ),
                in_kernel_fc2_reduce=self._use_in_kernel_fc2_reduce(max_T),
                combine_format=self._combine_format_for(max_T),
                ugpu_weight_layout=self._ugpu_weight_layout,
                tactic_autotune=self.tactic_autotune,
            )
            if properties.supports_direct_inputs:
                self._genphase_direct_input_buckets.add(max_T)
            if properties.masks_invalid_routes:
                self._padding_drop_buckets.add(max_T)
            # zeros (not empty): the leading counter prefix is an atomic-add
            # target the kernel only tail-resets for the NEXT launch, so the
            # FIRST launch needs it pre-zeroed (one-time; cached per bucket).
            staging["shared_workspace"] = torch.zeros(
                properties.shared_workspace_bytes, dtype=torch.uint8, device=device
            )
        cached[cache_key] = staging
        return staging

    def _acquire_buffers(
        self, *, top_k: int, hidden: int, device, output_dtype, launch_max_T: int
    ) -> _MegaMoeBuffers:
        """Resolve the kernel's input/output buffers for the ``launch_max_T``
        adaptive bucket.

        This is the ONLY structural branch between single-rank and multi-
        rank execution; the source of activation / activation_sf /
        topk_weights / combine_output / shared_workspace differs per the
        :class:`_MegaMoeBuffers` contract. ``topk_idx_local`` always lives
        in plain CUDA memory. ``launch_max_T`` selects both the local staging
        set and (multi-rank) the symmetric provider, which MUST share the same
        ``max_T`` as the kernel's compile-time ``max_tokens_per_rank``.
        Each bundle is built once; views made under inference mode cannot be
        updated in place outside it, so the mode is part of the key.
        """
        key = (
            launch_max_T,
            top_k,
            hidden,
            device,
            output_dtype,
            torch.is_inference_mode_enabled(),
        )
        bufs = self._launch_buffers.get(key)
        if bufs is None:
            bufs = self._build_buffers(
                top_k=top_k,
                hidden=hidden,
                device=device,
                output_dtype=output_dtype,
                launch_max_T=launch_max_T,
            )
            self._launch_buffers[key] = bufs
        return bufs

    def _build_buffers(
        self, *, top_k: int, hidden: int, device, output_dtype, launch_max_T: int
    ) -> _MegaMoeBuffers:
        staging = self._ensure_local_staging(
            top_k=top_k, hidden=hidden, device=device, output_dtype=output_dtype, max_T=launch_max_T
        )
        if self.ep_size == 1:
            return _MegaMoeBuffers(
                activation=staging["activation"],
                activation_sf=staging["activation_sf"],
                topk_weights=staging["topk_weights"],
                combine_output=staging["combine_output"],
                shared_workspace=staging["shared_workspace"],
                peer_offsets=(0,),
                topk_idx_local=staging["topk_idx"],
            )
        # Multi-rank: the provider must have been rendezvous'd at
        # build time (``create_weights``) -- doing it at forward time
        # would violate the build-time collective rule and deadlock
        # under PP / layer-skip.
        if self._symm_provider is None:
            raise MegaMoeCuteDslUnavailable(
                f"MegaMoECuteDsl multi-rank (ep_size={self.ep_size}) "
                f"requires a symmetric-memory provider built at "
                f"create_weights time. self._symm_provider is None -- "
                f"check that the EP ProcessGroup was resolvable when the "
                f"backend was constructed (mapping.moe_ep_group_pg or a "
                f"named dist.new_group), or that "
                f"model_config.skip_create_weights_in_init was not set "
                f"without a follow-up create_weights() call."
            )
        # ``launch_max_T`` comes from ``_select_launch_max_tokens``, so it is
        # always a ladder member.
        provider = self._symm_providers[launch_max_T]
        if provider.num_topk != top_k:
            raise MegaMoeCuteDslUnavailable(
                f"MegaMoECuteDsl symm provider was built for top_k="
                f"{provider.num_topk} but run_moe called with "
                f"top_k={top_k}; recreate the backend."
            )
        regions = provider.get_regions()
        return _MegaMoeBuffers(
            activation=regions.activation,
            activation_sf=regions.activation_sf,
            topk_weights=regions.topk_weights,
            combine_output=regions.combine_output,
            shared_workspace=regions.shared_workspace,
            peer_offsets=regions.peer_offsets,
            topk_idx_local=staging["topk_idx"],
        )

    def _stage_inputs(
        self,
        *,
        bufs: _MegaMoeBuffers,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_tokens: int,
        top_k: int,
        stage_activation: bool,
        stage_weights: bool = True,
        replica_plan=None,
        live_row_word: Optional[torch.Tensor] = None,
    ) -> None:
        """Copy live rows of the user-domain inputs into the kernel's
        pre-allocated buffers and reset the padded tail. ``stage_activation``
        and ``stage_weights`` are cleared for what a fused route+quant launch
        already wrote there; under a replica plan that launch writes the gate
        weights and both tails too, so only the live rows' slot ids stage.

        Same code for single-rank (writes land in local CUDA) and
        multi-rank (writes land in symmetric heap regions visible to
        peers). The buffer source is selected upstream by
        :meth:`_acquire_buffers`.

        One op stages the routes of the whole bucket: rows ``[0,
        num_tokens)`` of ``topk_idx_local`` and ``topk_weights`` get the
        slot ids (widened to the kernel's index dtype) and gate weights,
        rows ``[num_tokens, max_T)`` get ``-1`` and ``0.0``. The kernel
        routes every row whose slot id is valid, and the combine writes
        one cell per ``(token, k in [0, top_k))`` whatever the id, so
        both tails are rewritten on every launch. The op depends on
        ``num_tokens`` alone, so a CUDA graph replay resets rows that an
        eager launch into the same bucket wrote after the capture.

        With ``live_row_word`` (the forward's word, ``moe/live_rows.py``),
        the op reads it on the device and stages only the leading live
        rows' routes; the rows of padding requests get ``-1`` and ``0.0``
        like the tail, so the kernel neither routes nor computes them.

        With a ``replica_plan`` the staging splits around its route wait:
        the gate weights and both tails before it, the live rows' slot ids
        (at most ``num_tokens`` rows) after it.
        """
        if topk_idx.shape[0] != num_tokens:
            raise ValueError(
                f"MegaMoECuteDsl staging got {topk_idx.shape[0]} route rows for {num_tokens} tokens"
            )
        if stage_activation and num_tokens > 0:
            bufs.activation[:num_tokens].copy_(x.view(torch.uint8), non_blocking=True)
            bufs.activation_sf[:num_tokens].copy_(x_sf.view(torch.uint8), non_blocking=True)
        if replica_plan is None:
            self._wait_rebalance_routes(replica_plan)  # nothing to wait for
            torch.ops.trtllm.megamoe_stage_routes(
                topk_idx, topk_weights, bufs.topk_idx_local, bufs.topk_weights, live_row_word
            )
            return
        # A replica plan's HALO-Q kernel rewrites the routes: the gate weights and both tails
        # stage while it runs, and only the live rows' slot ids wait for its routes.
        if stage_weights:
            torch.ops.trtllm.megamoe_stage_routes(
                topk_idx,
                topk_weights,
                bufs.topk_idx_local,
                bufs.topk_weights,
                live_row_word,
                live_ids=False,
            )
        self._wait_rebalance_routes(replica_plan)
        torch.ops.trtllm.megamoe_stage_routes(
            topk_idx,
            topk_weights,
            bufs.topk_idx_local,
            bufs.topk_weights,
            live_row_word,
            rest=False,
        )

    def _launch_megamoe_kernel(
        self,
        *,
        activation: torch.Tensor,
        activation_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        weight_view: MegaMoECuteDslWeightView,
        combine_output: torch.Tensor,
        shared_workspace: torch.Tensor,
        world_size: int,
        local_rank: int,
        top_k: int,
        hidden: int,
        peer_offsets: List[int],
        num_tokens: int,
        output_dtype: torch.dtype,
        launch_max_T: int,
        replica_plan=None,
        staged_inputs: bool = False,
        before_launch=None,
        restage: Optional[Callable[[], Tuple[torch.Tensor, ...]]] = None,
    ) -> torch.Tensor:
        """Launch the fused MegaMoE CuteDSL kernel and return its reduced output.

        Single-rank and multi-rank reach this point with identical kernel
        inputs; only the source of the staged buffers differs (decided
        upstream by :meth:`_acquire_buffers`). NVFP4 / FP8-SF dtype views
        happen through the module-level :func:`_as_nvfp4` /
        :func:`_as_fp8_sf` helpers (the kernel rejects raw uint8 byte
        tensors). ``staged_inputs`` states that activation, activation_sf,
        topk_idx and topk_weights are this bucket's launch buffers, whose cute
        views the op may then reuse. ``before_launch`` is
        ``MoERunContext.before_launch``, issued right before the op.
        ``restage`` (opt-in launches with direct inputs) stages them into
        those buffers and returns them, for a tactic whose kernel cannot take
        direct inputs.
        """
        generation_tensor = (
            replica_plan.ready_generation_tensor if replica_plan is not None else None
        )
        if generation_tensor is not None:
            self._parent_graph_bucket = launch_max_T
            self._wait_rebalance_routes(replica_plan)
        elif replica_plan is not None and launch_max_T == self._parent_graph_bucket:
            # Eager requests in the graph's launch bucket share its symmetric
            # barrier. Keep the same kernel and local phase counter.
            generation_tensor = self.layer_load_balancer.reuse_graph_generation(
                replica_plan.ready_generation
            )

        # Hand the symmetric profiling scratch (or a deferred factory) to the
        # op for tuning-mode profiling launches; cleared in the ``finally`` so
        # a later same-process call for a different shape never sees a stale
        # scratch (ownership: see ``_profiling_scratch_provider_ref``).
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            capture_megamoe_unreduced_bf16,
            run_cute_dsl_megamoe_nvfp4_blackwell,
            set_active_megamoe_cute_buffer_cache,
            set_active_megamoe_cute_weight_cache,
            set_active_megamoe_direct_input_restage,
            set_active_megamoe_profiling_scratch,
            set_active_megamoe_profiling_scratch_factory,
            set_active_megamoe_tuning_group,
        )

        scratch_kwargs = self._profiling_scratch_kwargs
        scratch_provider = (
            self._profiling_scratch_provider_ref()
            if self._profiling_scratch_provider_ref is not None
            else None
        )
        scratch_factory = None
        if scratch_provider is None and scratch_kwargs is not None and world_size > 1:
            if AutoTuner.get().is_tuning_mode:
                # Tuning after an engine's autotune warmup released the scratch
                # (a later warmup of this process): hand a DEFERRED factory -- a
                # cache-hitting tuning forward (e.g. the spec-decode draft)
                # must never allocate the multi-GiB scratch. It runs in the
                # op's profiling pre-hook (where the collective rendezvous is
                # lockstep-safe) and refreshes this module's weakref.
                from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
                    get_megamoe_profiling_scratch,
                )

                def _deferred_scratch_factory(
                    _self=self, _get=get_megamoe_profiling_scratch, _kwargs=scratch_kwargs
                ):
                    provider = _get(**_kwargs)
                    _self._profiling_scratch_provider_ref = weakref.ref(provider)
                    return provider.get_regions()

                scratch_factory = _deferred_scratch_factory
        in_kernel_fc2_reduce = self._use_in_kernel_fc2_reduce(launch_max_T)
        if in_kernel_fc2_reduce and num_tokens > 0:
            combine_output[:num_tokens].zero_()
        shared_kwargs = {}
        if self._shared_expert is not None:
            sm107 = get_sm_version() == 107
            shared_activation, shared_activation_sf = shared_activation_buffers(
                launch_max_T, hidden, combine_output.device
            )
            shared_kwargs = dict(
                shared_fc1_weight=self.shared_fc1_weight,
                shared_fc1_weight_sf=self.shared_fc1_weight_sf,
                shared_fc2_weight=self.shared_fc2_weight,
                shared_fc2_weight_sf=self.shared_fc2_weight_sf,
                shared_activation=shared_activation,
                shared_activation_sf=shared_activation_sf,
                shared_num_tokens=num_tokens,
                shared_intermediate_size=self._shared_expert["intermediate_size"],
                shared_gate_up_clamp=self._shared_expert["gate_up_clamp"],
                # The shared expert drops the rows the staging dropped from the routes: only the live rows of
                # the forward's word get its output, so the dropped rows of the result stay zero.
                # SM107 has no live-row bound (see below).
                shared_live_row_word=(
                    live_rows.current_word(combine_output.device)
                    if launch_max_T in self._padding_drop_buckets and not sm107
                    else None
                ),
            )
            reduce_shared_output = False
            if sm107:
                # The kernel writes the shared term of the launch's rows into its own BF16
                # buffer, the rows the staging dropped included (as a separate shared expert
                # would); the standalone top-k reduce adds it, the in-kernel one cannot (the
                # caller adds it after the launch then).
                reduce_shared_output = self._shared_reduced_in_kernel(launch_max_T)
                shared_kwargs.update(
                    shared_output=self._shared_outputs[launch_max_T],
                    reduce_shared_output=reduce_shared_output,
                )
            if num_tokens > 0 and (not sm107 or reduce_shared_output):
                # The bucket's combine buffer is overwritten by the next layer, and no add
                # copies the result out of it any more. The kernel ABI requires the output's
                # row count to keep the bucket's divisibility; rows past num_tokens are dropped.
                combine_output = torch.empty(
                    (pad_up(num_tokens, math.gcd(launch_max_T, 128)), 1, hidden),
                    dtype=combine_output.dtype,
                    device=combine_output.device,
                )

        set_active_megamoe_profiling_scratch(
            scratch_provider.get_regions()
            if (scratch_provider is not None and world_size > 1)
            else None
        )
        set_active_megamoe_profiling_scratch_factory(scratch_factory)
        # An opt-in launch tunes across the EP group its kernel spans.
        set_active_megamoe_tuning_group(self._ep_pg if self.tactic_autotune else None)
        set_active_megamoe_direct_input_restage(restage)
        # READY generation comes only from the caller-owned replica plan.
        # Helper-free launches (OFF and internal bucket priming) keep the
        # M-shaped allocation but compile out the READY gate with S=0.
        helper_ready_flags = None
        helper_ready_generation = 0
        compute_slots = self.compute_slot_count
        plan_args = self._replica_plan_launch_args(replica_plan)
        if plan_args is None:
            _S_active = 0
        else:
            (
                compute_slots,
                _S_active,
                helper_ready_flags,
                helper_ready_generation,
                _reserved_sms,
            ) = plan_args
        # Quantization, independent staging, output clears, and host setup
        # are already enqueued. The router inside this op first reads routes.
        self._wait_rebalance_routes(replica_plan)
        if before_launch is not None:
            before_launch()
        # Eager launches call the op's implementation directly: the custom-op
        # dispatch costs tens of microseconds of host time per layer.
        megamoe_op = (
            torch.ops.trtllm.cute_dsl_megamoe_nvfp4_blackwell
            if torch.compiler.is_compiling()
            else run_cute_dsl_megamoe_nvfp4_blackwell
        )
        defer_slot = self._pending_unreduced_slot
        if defer_slot is not None and defer_slot[0] is not None:
            raise RuntimeError(
                "MegaMoE-CuteDSL: defer_bf16_topk_reduce() supports only a single chunk per "
                "forward; a second launch arrived after an earlier chunk already skipped "
                "TopkReduce."
            )
        can_capture_unreduced = (
            defer_slot is not None
            and not live_rows.in_part_of_the_forward()
            and not torch.compiler.is_compiling()
            and num_tokens > 0
            and self.combine_format == "bf16"
            and not in_kernel_fc2_reduce
        )
        set_active_megamoe_cute_weight_cache(self._cute_weight_cache)
        # The provider owns its symmetric regions, so it owns their cute views.
        provider = self._symm_providers.get(launch_max_T) if staged_inputs else None
        set_active_megamoe_cute_buffer_cache(provider.cute_views if provider is not None else None)
        try:
            op_kwargs = dict(
                activation=_as_nvfp4(activation),
                activation_sf=_as_fp8_sf(activation_sf),
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                fc1_weight=_as_nvfp4(weight_view.fc1_weight),
                fc1_weight_sf=_as_fp8_sf(weight_view.fc1_weight_sf),
                fc2_weight=_as_nvfp4(weight_view.fc2_weight),
                fc2_weight_sf=_as_fp8_sf(weight_view.fc2_weight_sf),
                fc1_alpha=weight_view.fc31_alpha,
                fc2_alpha=weight_view.fc2_alpha,
                fc1_norm_const=weight_view.fc1_norm_const,
                combine_output=combine_output,
                shared_workspace=shared_workspace,
                world_size=world_size,
                local_rank=local_rank,
                num_topk=top_k,
                num_experts_per_rank=compute_slots,
                hidden_size=hidden,
                intermediate_size_per_partition=int(self.intermediate_size_per_partition),
                expand_intermediate_size_per_partition=int(
                    self.expand_intermediate_size_per_partition
                ),
                # Bucket max_T == the staging/symm buffer leading dim above.
                max_tokens_per_rank=int(launch_max_T),
                peer_offsets=peer_offsets,
                apply_topk_in_fc1=bool(self.apply_topk_in_fc1),
                gate_up_clamp=self.act_clamp,
                swiglu_alpha=(
                    self.act_alpha if self.activation_type is ActivationType.SwigluBias else None
                ),
                swiglu_beta=(
                    self.act_beta if self.activation_type is ActivationType.SwigluBias else None
                ),
                act_alpha=(self.act_alpha if self.activation_type is ActivationType.SiTu else None),
                act_beta=(self.act_beta if self.activation_type is ActivationType.SiTu else None),
                in_kernel_fc2_reduce=in_kernel_fc2_reduce,
                combine_format=self._combine_format_for(launch_max_T),
                tactic_autotune=bool(self.tactic_autotune),
                num_tokens=num_tokens,
                **shared_kwargs,
                # Helper-free launches omit the READY gate.
                helper_expert_count=_S_active,
                hot_expert_weight_ready_flags=helper_ready_flags,
                hot_expert_weight_ready_generation=int(helper_ready_generation),
                ugpu_weight_layout=self._ugpu_weight_layout,
                hot_expert_weight_ready_generation_tensor=generation_tensor,
            )
            if can_capture_unreduced:
                with capture_megamoe_unreduced_bf16() as captured:
                    megamoe_op(**op_kwargs)
                if defer_slot is not None:
                    defer_slot[0] = captured[0]
            else:
                megamoe_op(**op_kwargs)
        finally:
            # Always clear: a raising op call must not leave the factory
            # global alive (its closure strongly references this module).
            set_active_megamoe_profiling_scratch(None)
            set_active_megamoe_profiling_scratch_factory(None)
            set_active_megamoe_tuning_group(None)
            set_active_megamoe_direct_input_restage(None)
            set_active_megamoe_cute_weight_cache(None)
            set_active_megamoe_cute_buffer_cache(None)
        if num_tokens == 0:
            return torch.empty((0, hidden), dtype=output_dtype, device=combine_output.device)
        if "shared_output" in shared_kwargs and not shared_kwargs["reduce_shared_output"]:
            # A new tensor: the bucket's combine buffer is overwritten by the next layer.
            return combine_output[:num_tokens].squeeze(1) + shared_kwargs["shared_output"][
                :num_tokens
            ].to(output_dtype)
        # The kernel already collapsed the top-k axis into the (T, 1, hidden)
        # output (TopkReduce form-A / REDG form-B); just drop the singleton.
        return combine_output[:num_tokens].squeeze(1).to(output_dtype)

    def _prime_ladder(
        self,
        *,
        live_T: int,
        weight_view: MegaMoECuteDslWeightView,
        top_k: int,
        hidden: int,
        device,
        output_dtype: torch.dtype,
        primed_ladders: set,
        replica_plan=None,
    ) -> None:
        """Prime the other eager buckets without adding live tokens.

        Each zero-row launch compiles and fences one bucket. During collective tuning
        the profiling hook supplies synthetic routes. Dynamic EPLB launches use
        the replica plan's physical weights and READY generation.
        Direct layer launches also prime fused route+quant kernels when the decoder has not prewarmed them.
        """
        if not self._route_quant_primed:
            self._prime_route_quant()
        key = (
            tuple(self._maxt_buckets),
            self.ep_size,
            hidden,
            int(self.intermediate_size_per_partition),
            self.compute_slot_count,
            top_k,
            tuple(self._combine_format_for(b) for b in self._maxt_buckets),
            self.act_clamp,
            self.act_alpha,
            self.act_beta,
            self.apply_topk_in_fc1,
            str(device),
            output_dtype,
            None
            if self._shared_expert is None
            else (self._shared_expert["intermediate_size"], self._shared_expert["gate_up_clamp"]),
        )
        if self._ugpu_weight_layout != "none":
            key += (self._ugpu_weight_layout,)
        if self.tactic_autotune:
            group_ref = weakref.ref(self._ep_pg) if self._ep_pg is not None else None
            key += (self.tactic_autotune, group_ref)
        if key in primed_ladders:
            return
        primed = []
        self._prime_ladder_buckets(
            live_T=live_T,
            top_k=top_k,
            hidden=hidden,
            device=device,
            output_dtype=output_dtype,
            weight_view=weight_view,
            primed=primed,
            replica_plan=replica_plan,
        )
        primed_ladders.add(key)
        if self.ep_rank == 0:
            logger.debug(
                "[MegaMoECuteDsl] adaptive bucket priming complete: count=%s",
                len(primed),
            )

    def _resolve_bucket_properties(self) -> None:
        """Record which buckets read direct inputs and which drop padding rows before a warm-up
        depends on it. A multi-rank backend records them at build (``_alloc_symm_provider``); a
        single rank would otherwise learn a bucket's only when it first stages into it."""
        if self.ep_size > 1 or self._bucket_properties_resolved:
            return
        for max_T in self._maxt_buckets:
            properties = self._query_bucket_kernel_properties(max_T)
            if properties.supports_direct_inputs:
                self._genphase_direct_input_buckets.add(max_T)
            if properties.masks_invalid_routes:
                self._padding_drop_buckets.add(max_T)
        self._bucket_properties_resolved = True

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """The decoder warmup's prewarm hook: compile the fused route+quant kernels this layer's
        launches take (``_prime_route_quant``) before the first forward, whose router has at most
        ``max_num_tokens`` rows."""
        del verify_batches
        return self._prime_route_quant(max_router_rows=max_num_tokens)

    def _prime_route_quant(self, max_router_rows: Optional[int] = None) -> int:
        """Warm-up: compile every fused route+quant kernel a launch of this layer can take, and
        return how many it compiled.

        The scheduler fuses this layer's routing only under ``fused_route_quant_admits`` and without
        a per-layer dynamic replica plan. Which kernel a launch then takes depends on its bucket
        (the hinted one under attention DP at EP > 1, else the full bucket; a generation-phase
        bucket with direct inputs routes unstaged, as do the opt-in's tuning launches, and the
        others stage into the bucket, with the live-row word where its kernel drops masked routes;
        a single rank asks its kernels about its buckets first), on the warmup placement's counters
        (every launch of a layer it counts passes them, with a row mask under ``min_pos``), and on
        this rank's token count and router (CTA scoring up to 1280 tokens, logit partials from
        mid-size routers of up to ``max_router_rows`` rows when given). The warmup forwards reach
        only some of them: a rank with few tokens in a prefill bucket would otherwise compile one
        inside a serving step while its peers wait. Compiling is per process and cached, so later
        layers cost nothing.
        """
        from ..moe_scheduler import fused_route_quant_admits

        self._route_quant_primed = True
        balancer = self.layer_load_balancer
        if not (
            self._route_quant_fuses()
            and fused_route_quant_admits(self, self)
            and not (balancer and balancer.produces_replica_plan)
        ):
            return 0
        self._resolve_bucket_properties()
        placement = getattr(self, "_warmup_placement", None)
        index = getattr(self, "_warmup_placement_index", None)
        counters = (
            None if placement is None or index is None else placement.route_counters(index, 0)
        )
        settings = dict(
            num_experts=int(self.num_experts),
            top_k=self.routing_method.top_k,
            routed_scaling_factor=self.routing_method.routed_scaling_factor,
            hidden_size=self.hidden_size,
            weights_dtype=torch.float32,
            mxfp8=self._shared_expert is not None,
            logit_partials=self.takes_router_logit_partials(),
            count=counters is not None,
            count_mask=counters is not None and counters.mask is not None,
            max_router_rows=max_router_rows,
        )
        # A launch stages into the bucket the scheduler's hint selects (attention DP at EP > 1), or
        # without a hint (a single rank drops its token-count metadata; attention TP) into the full
        # bucket; a generation-phase bucket with direct inputs routes unstaged, as do the opt-in's
        # tuning launches. A bucket whose kernel drops masked routes also takes the live-row word.
        hinted = self.use_dp and self.ep_size > 1
        targets = self._maxt_buckets if hinted else self._maxt_buckets[-1:]
        staged = [b for b in targets if b not in self._genphase_direct_input_buckets]
        unstaged = [
            b
            for b in self._maxt_buckets
            if (b in targets and b not in staged) or self.tactic_autotune
        ]
        compiled = 0
        if unstaged:
            compiled += warm_dsv4_route_nvfp4_quant(max_tokens=max(unstaged), **settings)
        for drop_rows in (False, True):
            group = [b for b in staged if (b in self._padding_drop_buckets) == drop_rows]
            if group:
                compiled += warm_dsv4_route_nvfp4_quant(
                    max_tokens=max(group),
                    staged_index_dtype=self._topk_idx_dtype,
                    remap=self._slot_of_expert is not None,
                    replicas=self._replicated,
                    drop_rows=drop_rows,
                    **settings,
                )
        return compiled

    def _prime_ladder_buckets(
        self,
        *,
        live_T,
        top_k,
        hidden,
        device,
        output_dtype,
        weight_view,
        primed,
        replica_plan=None,
    ):
        """Prime each max-token bucket."""
        for max_T in self._maxt_buckets:
            if max_T == live_T or (replica_plan is not None and max_T == self._parent_graph_bucket):
                continue
            bufs = self._acquire_buffers(
                top_k=top_k,
                hidden=hidden,
                device=device,
                output_dtype=output_dtype,
                launch_max_T=max_T,
            )
            # A launch without rows: empty routes, so the op writes -1 and 0 into every row of the
            # bucket.
            self._stage_inputs(
                bufs=bufs,
                x=None,
                x_sf=None,
                topk_idx=bufs.topk_idx_local.new_empty((0, top_k)),
                topk_weights=bufs.topk_weights.new_empty((0, top_k)),
                num_tokens=0,
                top_k=top_k,
                stage_activation=False,
            )
            self._launch_megamoe_kernel(
                activation=bufs.activation,
                activation_sf=bufs.activation_sf,
                topk_idx=bufs.topk_idx_local,
                topk_weights=bufs.topk_weights,
                weight_view=weight_view,
                combine_output=bufs.combine_output,
                shared_workspace=bufs.shared_workspace,
                world_size=self.ep_size,
                local_rank=self.ep_rank,
                top_k=top_k,
                hidden=hidden,
                peer_offsets=bufs.peer_offsets,
                num_tokens=0,
                output_dtype=output_dtype,
                launch_max_T=max_T,
                replica_plan=replica_plan,
            )
            primed.append(max_T)

    def _run_moe(
        self,
        *,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        weight_view: MegaMoECuteDslWeightView,
        num_tokens: int,
        top_k: int,
        hidden: int,
        device,
        output_dtype: torch.dtype,
        replica_plan=None,
        before_launch=None,
    ) -> torch.Tensor:
        """Unified MegaMoE CuteDSL forward: acquire -> stage -> launch.

        The kernel is launched with ``T = launch_max_T`` -- the smallest
        adaptive bucket >= the lockstep cross-rank chunk token count (set by
        ``set_adaptive_launch_tokens``), capped at ``max_num_tokens``. Live
        tokens fill the first ``num_tokens`` rows and the tail is masked via
        ``topk_idx == -1`` (skipped by dispatch_kernel) and zero
        ``topk_weights`` (combine stale-data guard). An exact-size genphase
        bucket can consume the caller's inputs directly because it has no
        padded tail and only reads its routing inputs locally.

        ``FusedCommMoEScheduler`` invariant 7 forces every EP rank to
        cross the NVLink barrier even with zero local tokens; only
        single-rank short-circuits ``num_tokens == 0`` because no peer
        is waiting.
        """
        if self._ugpu_weight_layout != "none" and (
            self._ugpu_weight_owner is None or self._ugpu_weight_owner.closed
        ):
            raise RuntimeError("Localized MegaMoE launched before its weights were installed")
        launch_max_T, quantized_into = self._take_launch_preparation()
        if num_tokens > launch_max_T:
            # By construction num_tokens <= max(all_rank_num_tokens) <=
            # launch_max_T; fail loudly rather than desync the barrier.
            raise RuntimeError(
                f"MegaMoECuteDsl run_moe got {num_tokens} tokens but the "
                f"selected adaptive bucket is sized for {launch_max_T} "
                f"(buckets={self._maxt_buckets}, max_num_tokens="
                f"{self.max_num_tokens}). This indicates the scheduler's "
                f"lockstep chunk-max hint diverged from the staged tokens."
            )
        if self._shared_expert is not None:
            quantized, self._shared_quantized = self._shared_quantized, None
            if num_tokens > 0 and quantized != (launch_max_T, num_tokens):
                raise RuntimeError(
                    f"MegaMoECuteDsl: the fused shared expert's MXFP8 input was written for "
                    f"(bucket, tokens) = {quantized}, but this launch is ({launch_max_T}, "
                    f"{num_tokens}); route + quantize or quantize_input must precede run_moe."
                )
        if num_tokens == 0 and self.ep_size == 1:
            self._prestaged = None
            self._handed_out_route_staging = None
            return torch.empty((0, hidden), dtype=output_dtype, device=device)

        primed_ladders = None
        priming_plan = None
        if self.ep_size > 1:
            if self.tactic_autotune and replica_plan is not None:
                if replica_plan.ready_generation_tensor is None:
                    primed_ladders = _MEGAMOE_TUNED_LADDERS.get()
                    priming_plan = replica_plan
            elif _MEGAMOE_PRIME_LADDER:
                primed_ladders = _MEGAMOE_PRIMED_LADDERS
        if primed_ladders is not None and AutoTuner.get().is_tuning_mode:
            # The ladder launches the fused kernel too (MoERunContext.before_launch).
            if before_launch is not None:
                before_launch()
            self._prime_ladder(
                live_T=launch_max_T,
                weight_view=weight_view,
                top_k=top_k,
                hidden=hidden,
                device=device,
                output_dtype=output_dtype,
                primed_ladders=primed_ladders,
                replica_plan=priming_plan,
            )

        bufs = self._acquire_buffers(
            top_k=top_k,
            hidden=hidden,
            device=device,
            output_dtype=output_dtype,
            launch_max_T=launch_max_T,
        )
        prestaged, self._prestaged = self._prestaged, None
        in_bucket = prestaged is not None and prestaged[0] is bufs.topk_idx_local
        # The fused route+quant launch already wrote exactly these inputs into this bucket, as expert
        # slots when a static placement maps them.
        inputs_staged = in_bucket and all(
            a is b for a, b in zip((topk_idx, topk_weights, x, x_sf), prestaged[1:])
        )
        # Under a replica plan the launch wrote the weights, activation and scales there, and the
        # planner's slots replace the IDs it wrote.
        payload_staged = (
            in_bucket
            and replica_plan is not None
            and all(a is b for a, b in zip((topk_weights, x, x_sf), prestaged[2:]))
        )
        # Validate the handed-out slot view before any conversion can discard its identity.
        routes_staged = inputs_staged
        if not inputs_staged or self._handed_out_route_staging is not None:
            routes_staged = self._routes_staged(bufs, topk_idx, num_tokens, top_k, replica_plan)
        if not routes_staged:
            if replica_plan is None and (
                topk_idx.dtype != torch.int32 or not topk_idx.is_contiguous()
            ):
                topk_idx = topk_idx.to(torch.int32).contiguous()
            if self._slot_of_expert is not None:
                topk_idx = self.slots_of_experts(topk_idx)
        use_direct_inputs = (
            not inputs_staged
            and self._may_read_inputs_in_place(num_tokens, launch_max_T)
            and (not self.tactic_autotune or replica_plan is None)
            and x.shape == bufs.activation.shape
            and x_sf.shape == bufs.activation_sf.shape
            and x.is_contiguous()
            and x_sf.is_contiguous()
        )
        use_direct_routing_inputs = (
            use_direct_inputs
            and topk_idx.shape == (launch_max_T, top_k)
            and topk_weights.shape == (launch_max_T, top_k)
            and topk_idx.dtype == self._topk_idx_dtype
            and topk_weights.dtype == torch.float32
            and topk_idx.device == device
            and topk_weights.device == device
            and topk_idx.is_contiguous()
            and topk_weights.is_contiguous()
            and topk_idx.data_ptr() % 16 == 0
            and topk_weights.data_ptr() % 16 == 0
        )
        # quantize_input already quantized into this bucket's staging: x and x_sf are its
        # leading rows, so there is nothing to copy. The very views it returned need no storage
        # check.
        activation_staged = (
            quantized_into is not None
            and x is quantized_into.x
            and x_sf is quantized_into.x_sf
            and quantized_into.activation is bufs.activation
        )
        if not activation_staged:
            activation_staged = _is_staging_view(
                x, bufs.activation, num_tokens
            ) and _is_staging_view(x_sf, bufs.activation_sf, num_tokens)
            recorded = (
                None
                if quantized_into is None
                else (quantized_into.activation.data_ptr(), quantized_into.rows)
            )
            # Both sides decide the bucket: a mismatch would copy the rows again, or launch stale
            # ones.
            if not inputs_staged and recorded != (
                (bufs.activation.data_ptr(), num_tokens) if activation_staged else None
            ):
                raise RuntimeError(
                    f"MegaMoECuteDsl: quantize_input quantized (staging address, rows) "
                    f"{recorded}, but run_moe launches {num_tokens} rows at {x.data_ptr():#x} "
                    f"into bucket {launch_max_T}, whose staging is at "
                    f"{bufs.activation.data_ptr():#x}. Set the bucket hint before quantize_input "
                    f"and run_moe on its output."
                )
        if routes_staged:
            if not use_direct_inputs and not activation_staged and num_tokens > 0:
                bufs.activation[:num_tokens].copy_(x.view(torch.uint8), non_blocking=True)
                bufs.activation_sf[:num_tokens].copy_(x_sf.view(torch.uint8), non_blocking=True)
        elif not use_direct_routing_inputs:
            self._stage_inputs(
                bufs=bufs,
                x=x,
                x_sf=x_sf,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_tokens=num_tokens,
                top_k=top_k,
                stage_activation=not use_direct_inputs and not activation_staged,
                stage_weights=not payload_staged,
                replica_plan=replica_plan,
                live_row_word=(
                    live_rows.current_word(device)
                    if launch_max_T in self._padding_drop_buckets
                    else None
                ),
            )
        restage = None
        if use_direct_inputs and self.tactic_autotune:
            # A tuned tactic can run a kernel that reads peers' inputs from symmetric memory; the
            # op then stages the direct inputs into this bucket's buffers first.
            def restage():
                self._stage_inputs(
                    bufs=bufs,
                    x=x,
                    x_sf=x_sf,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    num_tokens=num_tokens,
                    top_k=top_k,
                    stage_activation=True,
                )
                return (
                    _as_nvfp4(bufs.activation),
                    _as_fp8_sf(bufs.activation_sf),
                    bufs.topk_idx_local,
                    bufs.topk_weights[:, :top_k],
                )

        return self._launch_megamoe_kernel(
            activation=x if use_direct_inputs else bufs.activation,
            activation_sf=x_sf if use_direct_inputs else bufs.activation_sf,
            topk_idx=topk_idx if use_direct_routing_inputs else bufs.topk_idx_local,
            topk_weights=topk_weights if use_direct_routing_inputs else bufs.topk_weights,
            weight_view=weight_view,
            combine_output=bufs.combine_output,
            shared_workspace=bufs.shared_workspace,
            world_size=self.ep_size,
            local_rank=self.ep_rank,
            top_k=top_k,
            hidden=hidden,
            peer_offsets=bufs.peer_offsets,
            num_tokens=num_tokens,
            output_dtype=output_dtype,
            launch_max_T=launch_max_T,
            replica_plan=replica_plan,
            # Direct routing inputs imply direct activation inputs.
            staged_inputs=not use_direct_inputs,
            before_launch=before_launch,
            restage=restage,
        )


# An alias, not a base class, so there is no second class to keep in step.
MegaMoECuteDsl = TrtllmCutedslMegaMoeNvfp4Impl
