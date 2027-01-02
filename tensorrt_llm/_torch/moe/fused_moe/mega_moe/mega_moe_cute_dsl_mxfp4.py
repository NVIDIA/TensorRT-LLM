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
"""MegaMoE CuteDSL on MXFP4 weights as loaded (``trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8``): MXFP8
activations times the checkpoint's E2M1 bytes and UE8M0 scales, only re-ordered; routed experts only, SM107."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import nn

from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    _max_active_clusters,
    megamoe_activation_sf_bytes_per_row,
    register_megamoe_release_hook,
    sm107_measured_genphase_schedule,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import QuantAlgo

from ....autotuner import AutoTuner
from ....utils import ActivationType
from ..impl_base import MoEImplBase
from ..impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEFusedRouteQuant,
    MoEProblem,
    MoERejectReason,
    MoERunContext,
    MoEStaticCapability,
)
from ..impl_identity import MoEImplDescriptor, MoEImplId, register_moe_impl
from ..interface import MoESchedulerKind, _reject
from ..moe_warmup_placement import RouteCounters
from ..quantization import EplbSupportStatus, MXFP4WeightFusedMoEMethod
from . import mega_moe_cute_dsl as _nvfp4_backend
from .mega_moe_cute_dsl import MegaMoeCuteDslUnavailable, TrtllmCutedslMegaMoeNvfp4Impl

__all__ = [
    "TrtllmCutedslMegaMoeW4a8Mxfp4Mxfp8Impl",
    "W4A8MXFP4MXFP8MegaMoECuteDslMethod",
    "mxfp4_ladder",
    "mxfp4_megamoe_tactic",
    "pack_mxfp4_megamoe_weights",
    "stage_mxfp8_inputs",
]

QUANT_KIND = "mxfp4_mxfp8"
_SF_VEC = 32  # elements per UE8M0 scale, weights and activations alike
_GATE_UP_INTERLEAVE = 16  # gate rows, then the matching up rows, per 32-row FC1 group
_STAGE_CHUNK = 512  # hidden elements per staging program
_CLUSTER_M = 4
_DECODE_LEAD = 14
# Generation-phase kernel up to the first limit; above the second the scale factors go as one flagged plane.
_GENPHASE_MAX_TOKENS_PER_RANK = 2048
_SF_LL_MAX_TOKENS_PER_RANK = 1024
# Extra SM107 buckets below 1024 rows, each with the 1024 bucket's K loop and ordered reduce (the same bits).
_EXTRA_RUNGS = (640, 768)
# Extra-rung geometry on SM107: tile N 128, one FC2 TMA stage, no claim gate; each output keeps its K loop (bitwise).
_RUNG_GEOMETRY: Dict[int, Dict[str, Any]] = {
    640: {"tile_n": 128, "fc2_stages": 1, "claim_gate_on_tma_a": False},
    768: {"tile_n": 128, "fc2_stages": 1, "claim_gate_on_tma_a": False},
}
# Hidden elements per staging program above 512 rows; 32-element blocks quantize alone, so chunking keeps the bytes.
_STAGE_CHUNK_WIDE = 1024


def mxfp4_ladder(base: List[int], sm_version: int) -> List[int]:
    """``base`` (the NVFP4 backend's ladder) plus the extra rungs below its top on SM107; rank-identical inputs give a
    rank-identical ladder (the NVLink-barrier invariant)."""
    if sm_version != 107 or not base:
        return list(base)
    top = int(base[-1])
    return sorted(set(int(b) for b in base) | {r for r in _EXTRA_RUNGS if r < top})


# Weight packing: the checkpoint's bytes, re-ordered.


def _interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``[slots, rows, k]`` gate and up -> ``[slots, 2 * rows, k]``: 16 gate rows, then the 16 matching up rows."""
    slots, rows, k = gate.shape
    g = _GATE_UP_INTERLEAVE
    return torch.stack(
        (gate.reshape(slots, rows // g, g, k), up.reshape(slots, rows // g, g, k)), dim=2
    ).reshape(slots, 2 * rows, k)


def _blocked_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Per-row UE8M0 scales ``[slots, rows, cols]`` -> the MMA's 128x4 scale atoms, one flat row per slot."""
    slots, rows, cols = sf.shape
    padded = torch.nn.functional.pad(sf, (0, -cols % 4, 0, -rows % 128))
    blocked = padded.view(slots, (rows + 127) // 128, 4, 32, (cols + 3) // 4, 4)
    return blocked.permute(0, 1, 4, 3, 2, 5).reshape(slots, -1).contiguous()


def pack_mxfp4_megamoe_weights(
    w3_w1: torch.Tensor,
    w3_w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's FC1 / FC2 weights and scale atoms from the loaded MXFP4 experts (uint8); every byte is the
    checkpoint's, only rows (gate and up interleaved by 16) and scales move."""
    inter = w3_w1.shape[1] // 2
    w3, w1 = w3_w1[:, :inter], w3_w1[:, inter:]
    s3, s1 = w3_w1_scale[:, :inter], w3_w1_scale[:, inter:]
    fc1 = _interleave_gate_up(w1, w3).contiguous()
    fc1_sf = _blocked_128x4(_interleave_gate_up(s1, s3))
    fc2 = w2.contiguous()
    fc2_sf = _blocked_128x4(w2_scale.contiguous())
    return fc1, fc1_sf, fc2, fc2_sf


def _fc1_sf_atoms(gate_up: int, hidden: int) -> int:
    return pad_up(gate_up, 128) * pad_up(hidden // _SF_VEC, 4)


def _fc2_sf_atoms(hidden: int, inter: int) -> int:
    return pad_up(hidden, 128) * pad_up(inter // _SF_VEC, 4)


class W4A8MXFP4MXFP8MegaMoECuteDslMethod(MXFP4WeightFusedMoEMethod):
    """Weight lifecycle of :class:`TrtllmCutedslMegaMoeW4a8Mxfp4Mxfp8Impl`: loads each slot's MXFP4 expert as stored,
    packs the kernel's tensors once and frees the loaded copies; online EPLB is not supported."""

    eplb_support_status = EplbSupportStatus.NOT_SUPPORTED
    _SOURCE_PARAMS = ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale")

    def create_weights(self, module: torch.nn.Module):
        self._online_eplb_not_supported(module)
        super().create_weights(module, torch.uint8, 2, torch.uint8, 1)
        slots = int(module.expert_size_per_partition)
        inter = int(module.intermediate_size_per_partition)
        hidden = int(module.hidden_size)
        for name, shape in (
            ("mega_fc1_weight", (slots, 2 * inter, hidden // 2)),
            ("mega_fc1_weight_sf", (slots, _fc1_sf_atoms(2 * inter, hidden))),
            ("mega_fc2_weight", (slots, hidden, inter // 2)),
            ("mega_fc2_weight_sf", (slots, _fc2_sf_atoms(hidden, inter))),
        ):
            module.register_parameter(
                name,
                nn.Parameter(
                    torch.empty(shape, dtype=torch.uint8, device=module.w3_w1_weight.device),
                    requires_grad=False,
                ),
            )

    def load_expert_w3_w1_weight_scale_mxfp4(
        self,
        module: torch.nn.Module,
        w1_weight_scale: torch.Tensor,
        w3_weight_scale: torch.Tensor,
        dst_w3_w1_weight_scale: torch.Tensor,
    ):
        dst_w3, dst_w1 = dst_w3_w1_weight_scale.chunk(2, dim=0)
        dst_w3.copy_(w3_weight_scale.contiguous().view(torch.uint8), non_blocking=True)
        dst_w1.copy_(w1_weight_scale.contiguous().view(torch.uint8), non_blocking=True)

    def load_expert_w2_weight_scale_mxfp4(
        self,
        module: torch.nn.Module,
        w2_weight_scale: torch.Tensor,
        dst_w2_weight_scale: torch.Tensor,
    ):
        dst_w2_weight_scale.copy_(w2_weight_scale.contiguous().view(torch.uint8), non_blocking=True)

    def setup_quant_scales(self, module: torch.nn.Module):
        # The kernel takes no per-expert global scale: everything it reads is in the four mega_* tensors.
        module.quant_scales = None

    def process_weights_after_loading(self, module: torch.nn.Module):
        packed = pack_mxfp4_megamoe_weights(
            module.w3_w1_weight.data,
            module.w3_w1_weight_scale.data,
            module.w2_weight.data,
            module.w2_weight_scale.data,
        )
        for name, value in zip(
            ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf"),
            packed,
        ):
            param = getattr(module, name)
            if tuple(param.shape) != tuple(value.shape):
                raise RuntimeError(
                    f"{name}: packed {tuple(value.shape)}, registered {tuple(param.shape)}"
                )
            param.data.copy_(value)
        # The kernel reads only the packed copies (MegaMoE-CuteDSL does not reload weights).
        for name in self._SOURCE_PARAMS:
            source = getattr(module, name)
            module.register_parameter(
                name,
                nn.Parameter(
                    torch.empty(0, dtype=source.dtype, device=source.device), requires_grad=False
                ),
            )


# Staging: MXFP8 activation + scales + routes, one launch.


@triton.jit
def _stage_mxfp8_kernel(
    x_ptr,
    idx_ptr,
    w_ptr,
    q_ptr,
    sf_ptr,
    out_idx_ptr,
    out_w_ptr,
    stride_x,
    stride_q,
    stride_sf,
    num_tokens,
    table_ptr,
    num_experts,
    TOP_K: tl.constexpr,
    K_POW2: tl.constexpr,
    CHUNK: tl.constexpr,
    SLOTS: tl.constexpr,
):
    """Row ``r`` of one launch bucket: its routes (``-1`` / ``0`` past ``num_tokens``; slots with ``SLOTS``) and, for a
    live row, the E4M3 activation with per-32 UE8M0 scales rounded up like ``cvt.rp.ue8m0``."""
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    if pid_c == 0:
        ks = tl.arange(0, K_POW2)
        km = ks < TOP_K
        if row < num_tokens:
            ids = tl.load(idx_ptr + row * TOP_K + ks, mask=km, other=-1)
            if SLOTS == 1:
                e = tl.where(km & (ids >= 0), ids, 0).to(tl.int64)
                ids = tl.where(ids >= 0, tl.load(table_ptr + e, mask=km, other=0), -1)
            elif SLOTS == 2:
                live = km & (ids >= 0)
                e = tl.where(live, ids, 0).to(tl.int64)
                meta = tl.load(table_ptr + e, mask=live, other=1 << 16).to(tl.int64)
                h = ((row * 0x9E3779B1) & 0xFFFFFFFF) >> 16
                copy = h % (meta >> 16)
                slot = tl.load(
                    table_ptr + (num_experts + (meta & 0xFFFF) + copy), mask=live, other=0
                )
                ids = tl.where(ids >= 0, slot, -1)
            ids = ids.to(tl.int32)
            ws = tl.load(w_ptr + row * TOP_K + ks, mask=km, other=0.0)
        else:
            ids = tl.full((K_POW2,), -1, dtype=tl.int32)
            ws = tl.zeros((K_POW2,), dtype=tl.float32)
        tl.store(out_idx_ptr + row * TOP_K + ks, ids, mask=km)
        tl.store(out_w_ptr + row * TOP_K + ks, ws, mask=km)
    if row >= num_tokens:
        return
    c = pid_c * CHUNK
    xv = tl.load(x_ptr + row * stride_x + c + tl.arange(0, CHUNK)).to(tl.float32)
    blocks: tl.constexpr = CHUNK // 32
    xb = tl.reshape(xv, (blocks, 32))
    amax = tl.max(tl.abs(xb), axis=1)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e8 = tl.minimum((bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 254)
    # 2**(127 - e8): the exact reciprocal of the decode scale (0 for an all-zero block).
    encode = tl.where(amax > 0.0, ((254 - e8) << 23).to(tl.float32, bitcast=True), 0.0)
    q = tl.reshape((xb * encode[:, None]).to(tl.float8e4nv), (CHUNK,)).to(tl.uint8, bitcast=True)
    cols = c + tl.arange(0, CHUNK)
    tl.store(q_ptr + row * stride_q + cols, q)
    col = c // 32 + tl.arange(0, blocks)
    tl.store(sf_ptr + row * stride_sf + col, e8.to(tl.uint8))


def _stage_chunk(bucket: int, hidden: int) -> int:
    if int(bucket) > 512 and int(hidden) % _STAGE_CHUNK_WIDE == 0:
        return _STAGE_CHUNK_WIDE
    return _STAGE_CHUNK


def stage_mxfp8_inputs(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    activation: torch.Tensor,
    activation_sf: torch.Tensor,
    out_idx: torch.Tensor,
    out_weights: torch.Tensor,
    slot_table: Optional[torch.Tensor] = None,
    num_experts: int = 0,
) -> None:
    """Stage one launch bucket: ``x`` to E4M3 rows and UE8M0 scales and the routes to ``out_idx`` / ``out_weights``
    (``-1`` / ``0`` past ``T``), mapping expert ids to slots when ``slot_table`` is given."""
    num_tokens, hidden = x.shape
    bucket, top_k = out_idx.shape
    chunk = _stage_chunk(bucket, hidden)
    if hidden % chunk:
        raise ValueError(f"MXFP8 MegaMoE staging needs hidden % {chunk} == 0, got {hidden}")
    if num_tokens > bucket:
        raise ValueError(f"{num_tokens} rows do not fit a {bucket}-row bucket")
    if slot_table is not None and slot_table.numel() < num_experts:
        raise ValueError(
            f"a slot table of {slot_table.numel()} words cannot map {num_experts} experts"
        )
    if num_tokens == 0:
        # No row reads them: hand the kernel tensors of the dtypes it was specialized for.
        x = x.new_empty((1, hidden))
        topk_idx, topk_weights = out_idx, out_weights
    _stage_mxfp8_kernel[(bucket, hidden // chunk)](
        x,
        topk_idx,
        topk_weights,
        activation.view(torch.uint8),
        activation_sf.view(torch.uint8),
        out_idx,
        out_weights,
        x.stride(0),
        activation.stride(0),
        activation_sf.stride(0),
        num_tokens,
        out_idx if slot_table is None else slot_table,
        int(num_experts),
        TOP_K=top_k,
        K_POW2=triton.next_power_of_2(top_k),
        CHUNK=chunk,
        SLOTS=0 if slot_table is None else (2 if slot_table.numel() > num_experts else 1),
        num_warps=4,
    )


# Kernel construction and launch.


def mxfp4_megamoe_tactic(max_tokens_per_rank: int) -> Tuple[int, int]:
    """(tile N, FC2 TMA stages) of one launch bucket on SM107: N64 up to 192 rows per rank, N128 up to 384, N256 with
    two FC2 stages from 512 on; the extra rungs take their own geometry (``_RUNG_GEOMETRY``)."""
    geometry = _RUNG_GEOMETRY.get(int(max_tokens_per_rank))
    if geometry is not None:
        return geometry["tile_n"], geometry["fc2_stages"]
    if max_tokens_per_rank <= 192:
        return 64, 1
    if max_tokens_per_rank <= 384:
        return 128, 1
    return 256, 2


@dataclass(frozen=True)
class KernelKey:
    """Everything a compiled kernel depends on: one per launch bucket, shared by every layer of the shape."""

    world_size: int
    slots_per_rank: int
    hidden: int
    gate_up: int
    top_k: int
    max_tokens: int
    clamp: Optional[float]

    @property
    def genphase(self) -> bool:
        return self.max_tokens <= _GENPHASE_MAX_TOKENS_PER_RANK


def build_kernel(key: KernelKey):
    """The bucket's Rubin MegaMoE kernel object (not compiled)."""
    import cutlass
    from cutlass.cute.nvgpu import OperandMajorMode

    from ...kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from ...kernels.cutedsl_megamoe.quant_def import CombineFormat, QuantKind
    from ...kernels.megamoe_kernels import RubinInferenceGenphaseMegaMoE, RubinInferenceMegaMoE

    qk = QuantKind(QUANT_KIND)
    inst_k = qk.instruction_k("2x")  # 64
    tile_k = 128 * 8 // int(qk.activation_dtype.width)  # 128
    tile_n, fc2_stages = mxfp4_megamoe_tactic(key.max_tokens)
    problem = dict(
        expert_count=key.slots_per_rank * key.world_size,
        intermediate_gateup_size=key.gate_up,
        hidden_size=key.hidden,
        quant_kind=qk.value,
        a_major_mode=OperandMajorMode.K,
        b_major_mode=OperandMajorMode.K,
        combine_format=CombineFormat.parse("bf16"),
        gate_up_clamp=key.clamp,
        swiglu_alpha=None,
        swiglu_beta=None,
        situ_beta=None,
        situ_linear_beta=None,
        world_size=key.world_size,
        topk=key.top_k,
        topk_index_dtype=cutlass.Int32,
        max_tokens_per_rank=key.max_tokens,
        # The routing weights scale the FC2 output, not the FC2 input.
        apply_topk_at_fc1=False,
    )
    impl = dict(
        mma_instruction_mnk=(256, tile_n, inst_k),
        mma_tiler_mnk=(256, tile_n, tile_k),
        mma_k_mode="2x",
        cluster_shape_mn=(_CLUSTER_M, 1),
        use_2cta_instrs=True,
        schedule_policy=("decode", _DECODE_LEAD) if key.genphase else ("phase_interleave", None),
        token_padding_block=64,
        sf_padding_block=128,
        work_id_mode="atomic_counter",
        fc2_use_bulk=True,
        fc2_tma_stages=fc2_stages,
        epi_flag_batches=(1, 1),
        launch_cluster_count=int(_max_active_clusters(_CLUSTER_M, get_sm_version())),
        fallback_cluster_shape_mn=None,
        preferred_cluster_count=None,
        fallback_cluster_count=None,
        token_in_flag_batch=1,
        token_back_mode="epi_warps",  # nosec B106 - a kernel transport mode, not a credential
        # The kernel's standalone top-k reduce phase: deterministic, and faster at decode rows.
        reduce_topk_in_kernel=False,
    )
    if key.genphase and key.max_tokens > _SF_LL_MAX_TOKENS_PER_RANK:
        impl["sf_plain_transport"] = True
    if key.genphase:
        impl.update(sm107_measured_genphase_schedule(key.max_tokens))
    geometry = _RUNG_GEOMETRY.get(int(key.max_tokens)) if key.genphase else None
    if geometry is not None:
        impl["claim_gate_on_tma_a"] = geometry["claim_gate_on_tma_a"]
    kernel_cls = RubinInferenceGenphaseMegaMoE if key.genphase else RubinInferenceMegaMoE
    return kernel_cls(ProblemDesc(problem), ImplDesc(impl))


def _to_cute(t: torch.Tensor, align: int = 16):
    import cutlass.torch as cutlass_torch

    ct = cutlass_torch.from_dlpack(t, assumed_align=align)
    return ct.mark_layout_dynamic(leading_dim=cutlass_torch.get_leading_dim(t))


def _to_cute_ptr(t: torch.Tensor, align: int = 128):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import AddressSpace

    return cute.runtime.make_ptr(
        cutlass.Uint8, t.data_ptr(), AddressSpace.gmem, assumed_align=align
    )


@dataclass
class _Buffers:
    """One launch bucket's kernel inputs and output; symmetric (EP > 1) or local (EP1)."""

    activation: torch.Tensor  # (max_T, H) uint8: E4M3 bytes
    activation_sf: torch.Tensor  # (max_T, pad_up(H / 32, 16)) uint8: UE8M0
    topk_idx: torch.Tensor  # (max_T, K) int32 slots, local
    topk_weights: torch.Tensor  # (max_T, K) fp32
    output: torch.Tensor  # (max_T, H) bf16
    shared_workspace: torch.Tensor  # uint8
    base: torch.Tensor  # the allocation the peer offsets are relative to
    peer_offsets: Tuple[int, ...]


class _BucketLaunch:
    """One bucket's kernel, shared by every layer of its shape: compiled once before any capture, with one local
    workspace paired with the bucket's shared one (the sense-reversing barrier keeps its phase in both)."""

    def __init__(self, key: KernelKey, device: torch.device):
        self.key = key
        self.kernel = build_kernel(key)
        local_bytes, self.shared_bytes = self.kernel.get_workspace_sizes()
        self.local_zero, self.shared_zero = (
            int(b) for b in self.kernel.require_zero_workspace_leading_bytes
        )
        self.local_workspace = torch.empty(
            pad_up(max(int(local_bytes), 1), 128), dtype=torch.uint8, device=device
        )
        self.local_workspace[: self.local_zero].zero_()
        from ...kernels.megamoe_kernels import RubinInferenceMegaMoE

        # the generation-phase kernel takes no scratch buffer; the general kernel sizes its own
        self.has_tmp_arg = isinstance(self.kernel, RubinInferenceMegaMoE)
        tmp_bytes = int(self.kernel.get_tmp_buffer_bytes()) if self.has_tmp_arg else 0
        self.tmp_buffer = (
            torch.empty(pad_up(tmp_bytes, 128), dtype=torch.uint8, device=device)
            if tmp_bytes
            else None
        )
        self.compiled = None

    def _fence(self, buffers: _Buffers, process_group) -> None:
        """Reset both barrier sides to phase 0 under a cross-rank fence, once per (local, shared) pairing."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MegaMoE-CuteDSL MXFP4: the {self.key.max_tokens}-token bucket reached CUDA-graph capture unfenced "
                "(an eager launch of the bucket fences it)."
            )
        distributed = process_group is not None and dist.is_available() and dist.is_initialized()
        torch.cuda.current_stream().synchronize()
        if distributed:
            dist.barrier(group=process_group)
        self.local_workspace[: self.local_zero].zero_()
        buffers.shared_workspace[: self.shared_zero].zero_()
        torch.cuda.current_stream().synchronize()
        if distributed:
            dist.barrier(group=process_group)

    def _kwargs_for(self, stream: int, b: _Buffers, weights: Tuple[torch.Tensor, ...], rank: int):
        from cuda.bindings import driver as cuda_drv

        from ...kernels.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
            SymmetricBufferHost,
        )

        fc1, fc1_sf, fc2, fc2_sf = weights
        kw = dict(
            activation=_to_cute(b.activation.view(torch.float8_e4m3fn), 16),
            activation_sf=_to_cute(b.activation_sf.view(torch.float8_e8m0fnu), 16),
            topk_indices=_to_cute(b.topk_idx, 16),
            topk_scores=_to_cute(b.topk_weights, 16),
            fc1_weight=_to_cute(fc1.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16),
            fc1_weight_sf=_to_cute(fc1_sf.view(torch.float8_e8m0fnu), 16),
            fc2_weight=_to_cute(fc2.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16),
            fc2_weight_sf=_to_cute(fc2_sf.view(torch.float8_e8m0fnu), 16),
            output_activation=_to_cute(b.output, 32),
            local_workspace=_to_cute_ptr(self.local_workspace, 128),
            shared_workspace=_to_cute_ptr(b.shared_workspace, 128),
            peer_rank_ptr_mapper_host=SymmetricBufferHost(
                base_address=int(b.base.data_ptr()),
                offsets=tuple(int(o) for o in b.peer_offsets),
                rank=int(rank),
                max_ranks=len(b.peer_offsets),
            ),
            stream=cuda_drv.CUstream(stream),
            fc1_alpha=None,
            fc2_alpha=None,
            fc1_norm_const=None,
        )
        if self.has_tmp_arg:
            kw["tmp_buffer"] = (
                _to_cute_ptr(self.tmp_buffer, 128) if self.tmp_buffer is not None else None
            )
        return kw

    def launch(
        self,
        buffers: _Buffers,
        weights: Tuple[torch.Tensor, ...],
        rank: int,
        process_group,
        kwargs_cache: Dict[tuple, Dict[str, Any]],
    ) -> None:
        """Launch the kernel; ``kwargs_cache`` is the calling layer's, so the cute views it keeps of that layer's
        weights and buffers die with the layer."""
        import cutlass.cute as cute

        if self.shared_bytes > buffers.shared_workspace.numel():
            raise ValueError(
                f"MegaMoE-CuteDSL MXFP4: the {self.key.max_tokens}-token bucket's shared workspace has "
                f"{buffers.shared_workspace.numel()} bytes; its kernel needs {self.shared_bytes}."
            )
        shared_ptr = int(buffers.shared_workspace.data_ptr())
        if _BARRIER_PARTNER.get(shared_ptr) is not self:
            # New pairing: both barrier sides back to phase 0 under a cross-rank fence (rank-uniform branch).
            self._fence(buffers, process_group)
            # The fence reset this launch's local side, so its earlier pairings are out of phase.
            for ptr in [p for p, partner in _BARRIER_PARTNER.items() if partner is self]:
                del _BARRIER_PARTNER[ptr]
            _BARRIER_PARTNER[shared_ptr] = self
        stream = int(torch.cuda.current_stream().cuda_stream)
        # The route staging is per inference mode while the symmetric activation is not.
        key = (
            self,  # the arguments hold this launch's workspace pointers
            stream,
            int(weights[0].data_ptr()),
            int(buffers.activation.data_ptr()),
            int(buffers.topk_idx.data_ptr()),
        )
        kw = kwargs_cache.get(key)
        if kw is None:
            kw = kwargs_cache[key] = self._kwargs_for(stream, buffers, weights, rank)
        if self.compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"MegaMoE-CuteDSL MXFP4: the {self.key.max_tokens}-token bucket's kernel was not compiled before "
                    "CUDA-graph capture (an eager launch of the bucket compiles it)."
                )
            self.compiled = cute.compile(self.kernel, **kw)
        self.compiled(**kw)


# Per (kernel key, device): the compiled kernel and its local workspace, shared by every layer of the key.
_LAUNCHES: Dict[Tuple[KernelKey, str], _BucketLaunch] = {}
# Per (device, bucket, top_k, hidden, inference mode): the EP1 buffers and the local route staging of every layer.
_LOCAL_BUFFERS: Dict[tuple, Dict[str, torch.Tensor]] = {}
# The ladders the tuning warm-up already primed (every bucket launched once, so each compiles eagerly).
_PRIMED_LADDERS: set = set()
# Shared workspace address -> the launch whose local workspace holds the other half of its barrier phase.
_BARRIER_PARTNER: Dict[int, "_BucketLaunch"] = {}


def _bucket_launch(key: KernelKey, device: torch.device) -> _BucketLaunch:
    launch = _LAUNCHES.get((key, str(device)))
    if launch is None:
        launch = _LAUNCHES[(key, str(device))] = _BucketLaunch(key, device)
    return launch


def _release_caches() -> None:
    """Drop the launches, buffers, primed ladders and barrier pairings with the symmetric providers they pair with."""
    _LAUNCHES.clear()
    _LOCAL_BUFFERS.clear()
    _PRIMED_LADDERS.clear()
    _BARRIER_PARTNER.clear()


register_megamoe_release_hook(_release_caches)


# Backend.


@register_moe_impl
class TrtllmCutedslMegaMoeW4a8Mxfp4Mxfp8Impl(TrtllmCutedslMegaMoeNvfp4Impl):
    """``trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8``: the MegaMoE CuteDSL kernels on MXFP4 weights as loaded
    and MXFP8 activations (SM107), routed experts only. See the module docstring."""

    descriptor = MoEImplDescriptor(
        identity=MoEImplId("trtllm", "cutedsl", "mega_moe_mxf8f6f4", "w4a8_mxfp4_mxfp8"),
        scheduler_kind=MoESchedulerKind.FUSED_COMM,
        # A static or warmup placement routes through the backend's slot table; no online or dynamic EPLB.
        capabilities=MoEStaticCapability(supports_eplb=True, supports_per_layer_dynamic_eplb=False),
        doc="MegaMoE CuteDSL fused kernels: MXFP4 weights as loaded, MXFP8 activations, SM107.",
    )
    scheduler_kind = descriptor.scheduler_kind
    capabilities = descriptor.capabilities
    input_requirement = descriptor.input_requirement
    _supports_ugpu_localization = False
    # run_moe stages the BF16 rows; try_fused_route_quant routes in one launch and counts the placement's picks.
    replica_plan_fuses_route_quant = False
    counts_routes = True

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        if d.env.sm != 107:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"MegaMoECuteDsl MXFP4 (W4A8) runs on SM107; got SM{d.env.sm}.",
            )
        if p.quant_algo != QuantAlgo.W4A8_MXFP4_MXFP8:
            return _reject(
                MoERejectReason.QUANT_UNSUPPORTED,
                f"MegaMoECuteDsl MXFP4 supports W4A8_MXFP4_MXFP8 only, got quant_algo={p.quant_algo}.",
            )
        if p.hidden_size is not None and (p.hidden_size <= 0 or p.hidden_size % _STAGE_CHUNK != 0):
            return _reject(
                MoERejectReason.SHAPE_UNALIGNED,
                f"MegaMoECuteDsl MXFP4 requires hidden_size divisible by {_STAGE_CHUNK}; got {p.hidden_size}.",
            )
        if p.intermediate_size is not None and (
            p.intermediate_size <= 0 or p.intermediate_size % 128 != 0
        ):
            return _reject(
                MoERejectReason.SHAPE_UNALIGNED,
                f"MegaMoECuteDsl MXFP4 requires intermediate_size divisible by 128; got {p.intermediate_size}.",
            )
        if (
            p.activation_type is not ActivationType.Swiglu
            or p.swiglu_gptoss_style
            or p.clamp_after_silu
            or p.activation_constants & {"alpha", "beta"}
        ):
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                "MegaMoECuteDsl MXFP4 runs a SwiGLU whose gate clamp precedes the SiLU, without alpha / beta.",
            )
        # What the constructor and create_weights refuse, so the layer falls back instead of failing to build.
        if d.megamoe_combine_format != "bf16":
            return _reject(
                MoERejectReason.TOPOLOGY_UNSUPPORTED,
                f"MegaMoECuteDsl MXFP4 combines in bf16; this layer's MegaMoE combine is {d.megamoe_combine_format}.",
            )
        if d.eplb_online:
            return _reject(
                MoERejectReason.EPLB_UNSUPPORTED,
                "MegaMoECuteDsl MXFP4 runs the static and warmup placements only, not online EPLB.",
            )
        if d.megamoe_ugpu_layout != "none":
            return _reject(
                MoERejectReason.TOPOLOGY_UNSUPPORTED,
                f"MegaMoECuteDsl MXFP4 has no die-localized weights; MEGAMOE_UGPU_LAYOUT={d.megamoe_ugpu_layout}.",
            )
        # The format-independent gates (dtype, topology, runtime, op availability) are the NVFP4 backend's.
        return TrtllmCutedslMegaMoeNvfp4Impl.can_implement(
            dataclasses.replace(p, quant=QuantAlgo.NVFP4.value), d
        )

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.combine_format != "bf16":
            raise ValueError(
                f"MegaMoECuteDsl MXFP4 combines in bf16; MEGAMOE_COMBINE_FORMAT={self.combine_format}"
            )
        balancer = self.layer_load_balancer
        if balancer is not None and (
            balancer.produces_replica_plan or balancer.is_dynamic_routing()
        ):
            raise ValueError(
                "MegaMoECuteDsl MXFP4 runs the static and warmup placements only (no online or per-layer EPLB)"
            )
        if self.num_fused_shared_expert:
            raise ValueError(
                "MegaMoECuteDsl MXFP4 runs the routed experts only (no fused shared expert)"
            )
        # Fixed tactics: never the tuning sweep's top-bucket launches.
        self.tactic_autotune = False
        # Each launch's kernel arguments (``_BucketLaunch.launch``), kept here so they never outlive the layer.
        self._launch_kwargs: Dict[tuple, Dict[str, Any]] = {}

    @staticmethod
    def _resolve_maxt_buckets(max_num_tokens: int) -> List[int]:
        """The NVFP4 backend's ladder plus this backend's SM107 rungs below its top (``_EXTRA_RUNGS``)."""
        base = TrtllmCutedslMegaMoeNvfp4Impl._resolve_maxt_buckets(max_num_tokens)
        return mxfp4_ladder(base, get_sm_version())

    # ---- the NVFP4 backend's format-specific hooks ------------------------------------------------------------------

    def _get_quant_method(self):
        if self.quant_config is None or self.quant_config.quant_algo != QuantAlgo.W4A8_MXFP4_MXFP8:
            raise NotImplementedError(
                "MegaMoECuteDsl MXFP4 supports W4A8_MXFP4_MXFP8 experts only."
            )
        return W4A8MXFP4MXFP8MegaMoECuteDslMethod()

    def cache_derived_state(self) -> None:
        if self.quant_method is None:
            self.create_weights()
        MoEImplBase.cache_derived_state(self)

    def on_expert_placement_changed(self, global_assignments) -> None:
        with torch.inference_mode():
            self._slot_of_expert.copy_(self._routing_table(global_assignments))
            self._expert_of_slot.copy_(torch.tensor(global_assignments, dtype=torch.int32))

    def can_fuse_shared_expert(self, shared_experts) -> bool:
        return False

    def _route_quant_fuses(self) -> bool:
        return False

    def try_fused_route_quant(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        route_counters: Optional[RouteCounters] = None,
        adaptive_route: Optional[tuple] = None,
    ) -> Optional[MoEFusedRouteQuant]:
        """The routes of the routing method's launch that also counts the warmup placement's picks
        (``apply_counted``), with ``x`` as it is for ``run_moe``'s staging; else None."""
        apply_counted = getattr(self.routing_method, "apply_counted", None)
        if route_counters is None or adaptive_route is not None or apply_counted is None:
            return None
        routes = apply_counted(router_logits, route_counters)
        if routes is None:
            return None
        ids, weights = routes
        return MoEFusedRouteQuant(ids, weights, x, None, routes_counted=True)

    def quantize_input(self, x, **kwargs):
        raise NotImplementedError(
            "MegaMoECuteDsl MXFP4 stages the BF16 rows in run_moe (supports_fused_prepare)"
        )

    def supports_fused_prepare(self) -> bool:
        return True

    def supports_deferred_bf16_topk_reduce(self, num_tokens: int) -> bool:
        return False

    def _use_in_kernel_fc2_reduce(self, max_tokens_per_rank: int) -> bool:
        return False

    def _build_weight_view(self):
        raise NotImplementedError("MegaMoECuteDsl MXFP4 launches its own kernel (run_moe)")

    def _kernel_key(self, max_T: int) -> KernelKey:
        return KernelKey(
            world_size=int(self.ep_size),
            slots_per_rank=int(self.compute_slot_count),
            hidden=int(self.hidden_size),
            gate_up=int(self.expand_intermediate_size_per_partition),
            top_k=int(self.routing_method.experts_per_token),
            max_tokens=int(max_T),
            clamp=None if self.act_clamp is None else float(self.act_clamp),
        )

    def _workspace_bytes(self, max_T: int) -> int:
        """A bucket's shared workspace (the kernel's own size probe)."""
        _, shared_bytes = build_kernel(self._kernel_key(max_T)).get_workspace_sizes()
        return int(shared_bytes)

    def _alloc_symm_provider(self):
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            get_megamoe_symm_provider,
        )

        if self._ep_pg is None:
            raise MegaMoeCuteDslUnavailable(
                "MegaMoECuteDsl MXFP4 multi-rank requires a torch.distributed EP ProcessGroup."
            )
        self._launch_buffers.clear()
        for max_T in self._maxt_buckets:
            self._symm_providers[max_T] = get_megamoe_symm_provider(
                process_group=self._ep_pg,
                world_size=self.ep_size,
                rank=self.ep_rank,
                hidden_size=self.hidden_size,
                max_tokens_per_rank=max_T,
                num_topk=self.routing_method.experts_per_token,
                output_dtype=torch.bfloat16,
                combine_format="bf16",
                shared_workspace_bytes=self._workspace_bytes(max_T),
                num_experts_per_rank=self.compute_slot_count,
                quant_kind=QUANT_KIND,
            )

    # ---- buffers and launch ---------------------------------------------------------------------------------------

    def _bucket_buffers(self, max_T: int, device: torch.device) -> _Buffers:
        top_k = int(self.routing_method.experts_per_token)
        hidden = int(self.hidden_size)
        key = (str(device), int(max_T), top_k, hidden, torch.is_inference_mode_enabled())
        local = _LOCAL_BUFFERS.get(key)
        if local is None:
            local = _LOCAL_BUFFERS[key] = {
                "topk_idx": torch.full((max_T, top_k), -1, dtype=torch.int32, device=device)
            }
        if self.ep_size == 1:
            if "activation" not in local:
                sf_bytes = megamoe_activation_sf_bytes_per_row(hidden, QUANT_KIND)
                local.update(
                    activation=torch.zeros((max_T, hidden), dtype=torch.uint8, device=device),
                    activation_sf=torch.zeros((max_T, sf_bytes), dtype=torch.uint8, device=device),
                    topk_weights=torch.zeros((max_T, top_k), dtype=torch.float32, device=device),
                    output=torch.zeros((max_T, hidden), dtype=torch.bfloat16, device=device),
                    shared_workspace=torch.zeros(
                        pad_up(max(self._workspace_bytes(max_T), 1), 128),
                        dtype=torch.uint8,
                        device=device,
                    ),
                )
            return _Buffers(
                activation=local["activation"],
                activation_sf=local["activation_sf"],
                topk_idx=local["topk_idx"],
                topk_weights=local["topk_weights"],
                output=local["output"],
                shared_workspace=local["shared_workspace"],
                base=local["activation"],
                peer_offsets=(0,),
            )
        provider = self._symm_providers.get(max_T)
        if provider is None:
            raise MegaMoeCuteDslUnavailable(
                f"MegaMoECuteDsl MXFP4: no symmetric provider for the {max_T}-token bucket (create_weights "
                "builds them collectively)."
            )
        regions = provider.get_regions()
        return _Buffers(
            activation=regions.activation,
            activation_sf=regions.activation_sf,
            topk_idx=local["topk_idx"],
            topk_weights=regions.topk_weights,
            output=regions.combine_output.view(max_T, hidden),
            shared_workspace=regions.shared_workspace,
            base=regions.base_buf,
            peer_offsets=tuple(regions.peer_offsets),
        )

    def _launch_bucket(
        self,
        max_T: int,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        before_launch=None,
        slot_table: Optional[torch.Tensor] = None,
    ) -> _Buffers:
        """Stage ``x`` and its routes into bucket ``max_T`` and launch its kernel; every rank launches every selected
        bucket, even with no rows, because the kernel's barrier is collective."""
        device = x.device
        bufs = self._bucket_buffers(max_T, device)
        launch = _bucket_launch(self._kernel_key(max_T), device)
        stage_mxfp8_inputs(
            x,
            topk_idx,
            topk_weights,
            bufs.activation,
            bufs.activation_sf,
            bufs.topk_idx,
            bufs.topk_weights,
            slot_table=slot_table,
            num_experts=int(self.num_experts) if slot_table is not None else 0,
        )
        if before_launch is not None:
            before_launch()
        launch.launch(
            bufs,
            (
                self.mega_fc1_weight,
                self.mega_fc1_weight_sf,
                self.mega_fc2_weight,
                self.mega_fc2_weight_sf,
            ),
            int(self.ep_rank),
            self._ep_pg if self.ep_size > 1 else None,
            self._launch_kwargs,
        )
        return bufs

    def _prime_buckets(self, live_T: int, x: torch.Tensor, before_launch=None) -> bool:
        """In the tuning warm-up, launch every other bucket once without rows so none first compiles in a capture or a
        serving step (every rank primes the same ladder); returns whether it primed (and ran ``before_launch``)."""
        key = (tuple(self._maxt_buckets), self._kernel_key(0), str(x.device))
        if key in _PRIMED_LADDERS:
            return False
        if before_launch is not None:
            before_launch()
        top_k = int(self.routing_method.experts_per_token)
        empty_x = x.new_empty((0, int(self.hidden_size)))
        empty_idx = torch.empty((0, top_k), dtype=torch.int32, device=x.device)
        empty_w = torch.empty((0, top_k), dtype=torch.float32, device=x.device)
        for max_T in self._maxt_buckets:
            if max_T != live_T:
                self._launch_bucket(max_T, empty_x, empty_idx, empty_w)
        _PRIMED_LADDERS.add(key)
        return True

    def run_moe(self, ctx: MoERunContext, *, workspace: Optional[dict] = None):
        """Stage this launch's BF16 rows and routes in one MXFP8 launch and run the bucket's kernel; returns the routed
        ``[T, H]`` output as a view of the bucket's rows."""
        del workspace  # The symmetric buffer is this backend's own workspace.
        if ctx.replica_plan is not None or ctx.route is not None:
            raise NotImplementedError(
                "MegaMoECuteDsl MXFP4 runs no balancer that plans or stages its routes"
            )
        if ctx.x_sf is not None:
            raise ValueError(
                "MegaMoECuteDsl MXFP4 takes BF16 activations (it quantizes them in its staging)"
            )
        if self.ep_size > 1 and self._symm_provider is None:
            raise MegaMoeCuteDslUnavailable(
                "MegaMoECuteDsl MXFP4 multi-rank run_moe requires the symmetric-memory providers that "
                "create_weights rendezvous."
            )
        if not self._weights_created or self.quant_method is None:
            raise RuntimeError(
                "MegaMoECuteDsl MXFP4: run_moe before the weights were created and loaded"
            )
        output_dtype = ctx.output_dtype or self.dtype or torch.bfloat16
        x = ctx.x
        num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
        device = x.device
        launch_max_T, _ = self._take_launch_preparation()
        if num_tokens > launch_max_T:
            raise RuntimeError(
                f"MegaMoECuteDsl MXFP4: {num_tokens} tokens exceed the selected {launch_max_T}-token bucket "
                f"(buckets={self._maxt_buckets})."
            )
        if num_tokens == 0 and self.ep_size == 1:
            return torch.empty((0, hidden), dtype=output_dtype, device=device)
        topk_idx = ctx.token_selected_experts
        slot_table = None
        if self._slot_of_expert is not None and num_tokens > 0:
            if topk_idx.is_cuda and topk_idx.is_contiguous():
                # The staging launch maps expert ids to their slots (no launch of its own).
                slot_table = self._slot_of_expert
            else:
                topk_idx = self.slots_of_experts(topk_idx)
        if slot_table is None and (topk_idx.dtype != torch.int32 or not topk_idx.is_contiguous()):
            topk_idx = topk_idx.to(torch.int32).contiguous()
        topk_weights = ctx.token_final_scales
        if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
            topk_weights = topk_weights.to(torch.float32).contiguous()
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            x = x.to(torch.bfloat16).contiguous()
        before_launch = ctx.before_launch
        if (
            self.ep_size > 1
            and _nvfp4_backend._MEGAMOE_PRIME_LADDER
            and AutoTuner.get().is_tuning_mode
        ):
            if self._prime_buckets(launch_max_T, x, before_launch):
                before_launch = None
        bufs = self._launch_bucket(
            launch_max_T, x, topk_idx, topk_weights, before_launch, slot_table=slot_table
        )
        logger.info_once(
            "[MegaMoECuteDsl] trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8 engaged: MXFP4 expert weights as "
            "loaded (QuantKind.mxfp4_mxfp8, no conversion, no global scales) x MXFP8 activations, "
            f"EP{self.ep_size}, buckets {self._maxt_buckets}",
            key="megamoe_mxfp4_w4a8_engaged",
        )
        if num_tokens == 0:
            return torch.empty((0, hidden), dtype=output_dtype, device=device)
        return bufs.output[:num_tokens].to(output_dtype)
