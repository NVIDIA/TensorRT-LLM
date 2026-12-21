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
"""Packed NVFP4 operands, staging buffers, and the fused MegaMoE execution boundary."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, List, Literal, Optional, Protocol, Tuple

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
        MegaMoeKernelProperties,
    )

MegaMoEUgpuWeightLayout = Literal["none", "expert_half", "n_split"]


class _WeightLayout(Protocol):
    def fingerprint(self) -> str: ...


def megamoe_nvfp4_storage_entries(
    hidden: int, intermediate: int, local_experts: int
) -> Iterator[tuple[str, tuple[int, ...], torch.dtype]]:
    """Yield the seven canonical storage planes before uGPU placement."""
    from ...kernels.megamoe_scheduler.sami.geometry import BundleLayout

    if local_experts < 0:
        raise ValueError(f"Expected a nonnegative local expert count, got {local_experts}")
    bundle = BundleLayout.create(hidden=hidden, intermediate=intermediate)
    for plane in bundle.planes:
        storage = plane.storage
        if storage is None:
            raise ValueError(f"{plane.name} has no canonical storage view")
        # An empty EPLB bank still needs the full per-slot shape.
        yield plane.name, (local_experts, *storage.shape), getattr(torch, storage.dtype)


@dataclass(frozen=True)
class MegaMoECuteDslWeightView:
    """References to the local packed weights and final per-expert scales.

    The kernel reads these planes directly, outside the symmetric heap.
    The optional layout describes the launch bank after placement.
    """

    # NVFP4 packed bytes, stored natural ``(slots, N, K_bytes)`` with K
    # (hidden//2 for fc1, intermediate//2 for fc2) innermost / stride-1.
    # ``uint8`` and ``float4_e2m1fn_x2`` are both 1 byte/element, so the
    # ``torch.float4_e2m1fn_x2`` re-view is a same-shape dtype reinterpret
    # (each byte holds 2 packed fp4 along K). The kernel-input prep in the
    # runner transposes the last two dims to a K-major ``(slots, K_bytes, N)``
    # VIEW (K stays stride-1) before the kernel call.
    # For n_split, the four byte planes use two die-major banks with half the
    # rows per slot. The three FP32 scale vectors still use logical slots.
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
    layout: _WeightLayout | None = None

    @classmethod
    def from_planes(
        cls, planes: Mapping[str, torch.Tensor], *, layout: _WeightLayout | None = None
    ) -> MegaMoECuteDslWeightView:
        """Use the resident planes as-is, including any placement or read-only mapping."""
        return cls(
            fc1_weight=planes["mega_fc1_weight"],
            fc1_weight_sf=planes["mega_fc1_weight_sf"],
            fc2_weight=planes["mega_fc2_weight"],
            fc2_weight_sf=planes["mega_fc2_weight_sf"],
            fc31_alpha=planes["fc31_alpha"],
            fc2_alpha=planes["fc2_alpha"],
            fc1_norm_const=planes["fc1_norm_const"],
            layout=layout,
        )

    def kernel_operands(self) -> dict[str, torch.Tensor]:
        """View the packed bytes as native FP4 and E4M3 without copying them."""
        return dict(
            fc1_weight=self.fc1_weight.view(torch.float4_e2m1fn_x2),
            fc1_weight_sf=self.fc1_weight_sf.view(torch.float8_e4m3fn),
            fc2_weight=self.fc2_weight.view(torch.float4_e2m1fn_x2),
            fc2_weight_sf=self.fc2_weight_sf.view(torch.float8_e4m3fn),
            fc1_alpha=self.fc31_alpha,
            fc2_alpha=self.fc2_alpha,
            fc1_norm_const=self.fc1_norm_const,
        )


def validate_megamoe_nvfp4_packed_layout(
    weights: MegaMoECuteDslWeightView,
    *,
    packed_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    local_experts: int,
) -> None:
    """Check the placed byte planes in packer order and the three logical-slot vectors."""
    fc1, fc1_sf, fc2, fc2_sf = packed_meta
    device = weights.fc1_weight.device

    def check_storage(
        name: str, actual: torch.Tensor, strides: tuple[int, ...], alignment: int
    ) -> None:
        if actual.stride() != strides or not actual.is_contiguous():
            raise ValueError(f"{name} must have packed strides {strides}, got {actual.stride()}")
        if actual.device != device:
            raise ValueError(f"{name} must share the expert weights' device {device}")
        if not actual.is_meta and actual.data_ptr() % alignment:
            raise ValueError(f"{name} requires {alignment}-byte alignment")

    for name, actual, expected in (
        ("fc1_weight", weights.fc1_weight, fc1),
        ("fc1_weight_sf", weights.fc1_weight_sf, fc1_sf),
        ("fc2_weight", weights.fc2_weight, fc2),
        ("fc2_weight_sf", weights.fc2_weight_sf, fc2_sf),
    ):
        if actual.shape != expected.shape:
            raise ValueError(f"{name} shape {actual.shape}, expected {expected.shape}")
        if actual.dtype != torch.uint8 or expected.dtype != torch.uint8:
            raise ValueError(
                f"{name} dtype {actual.dtype}, layout dtype {expected.dtype}; both must be torch.uint8"
            )
        check_storage(name, actual, expected.stride(), 16)
    for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const"):
        actual = getattr(weights, name)
        if actual.shape != (local_experts,) or actual.dtype != torch.float32:
            raise ValueError(f"{name} must be FP32 per slot")
        check_storage(name, actual, (1,), 4)


@dataclass(frozen=True)
class MegaMoeBuffers:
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
    combine_output: torch.Tensor  # (max_T, 1, hidden) bf16
    shared_workspace: torch.Tensor  # (shared_ws_bytes,) uint8
    peer_offsets: Tuple[int, ...]  # length == world_size; (0,) for single-rank
    topk_idx_local: torch.Tensor  # (max_T, top_k), int32 on Rubin, otherwise int64


# The producer takes BF16 rows, the quantization multiplier and the exact launch buffers.
MegaMoeFusedStage = Callable[[torch.Tensor, torch.Tensor, MegaMoeBuffers], None]


def pack_megamoe_nvfp4_scales(
    raw_sf: torch.Tensor,
    *,
    num_slots: int,
    gate_up_interleave_intermediate: Optional[int],
    n_pairs: Optional[int],
    expand_intermediate: int,
    flat_size: int,
) -> torch.Tensor:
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
        blocked = padded.view((rows + 127) // 128, 4, 32, (cols + 3) // 4, 4)
        per_slot.append(blocked.permute(0, 3, 2, 1, 4).reshape(-1))
    stacked = torch.stack(per_slot, dim=0).contiguous()
    if stacked.shape[-1] == flat_size:
        return stacked
    # Pad zero on the tail so the output shape matches the
    # registered Parameter shape.
    out = torch.zeros((num_slots, flat_size), dtype=stacked.dtype, device=device)
    out[:, : stacked.shape[-1]] = stacked
    return out


def pack_megamoe_nvfp4_weights(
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
    from ...kernels.megamoe_scheduler.sami.geometry import BundleLayout

    bundle = BundleLayout.create(
        hidden=hidden, intermediate=intermediate, expand_intermediate=expand_intermediate
    )
    planes = {plane.name: plane for plane in bundle.planes}

    def storage(name: str):
        view = planes[name].storage
        if view is None:
            raise RuntimeError(f"canonical live-weight plane {name!r} has no storage view")
        return view

    if intermediate % 16 != 0:
        raise ValueError(
            f"MegaMoE NVFP4 FC1 transform requires intermediate % 16 == 0"
            f" (Fc1GateUpInterleave); got intermediate={intermediate}."
        )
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
            f"got {tuple(raw_w2.shape)}, expected {fc2_storage_shape}"
        )
    mega_fc2 = raw_w2.detach().clone().contiguous()

    # ----- FC1 weight SF: same 16-atom interleave + to_blocked -----
    mega_fc1_sf = pack_megamoe_nvfp4_scales(
        raw_w3_w1_sf,
        num_slots=num_slots,
        gate_up_interleave_intermediate=intermediate,
        n_pairs=n_pairs,
        expand_intermediate=expand_intermediate,
        flat_size=storage("mega_fc1_weight_sf").elements_per_slot,
    )

    # ----- FC2 weight SF: per-slot to_blocked only (no gate/up) -----
    mega_fc2_sf = pack_megamoe_nvfp4_scales(
        raw_w2_sf,
        num_slots=num_slots,
        gate_up_interleave_intermediate=None,
        n_pairs=None,
        expand_intermediate=expand_intermediate,
        flat_size=storage("mega_fc2_weight_sf").elements_per_slot,
    )

    return mega_fc1, mega_fc1_sf, mega_fc2, mega_fc2_sf


def stage_megamoe_inputs(
    *,
    bufs: MegaMoeBuffers,
    x: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
    top_k: int,
    stage_activation: bool,
    stage_weights: bool = True,
    replica_plan=None,
    wait_rebalance_routes=None,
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
    wait_rebalance_routes(replica_plan)
    torch.ops.trtllm.megamoe_stage_routes(
        topk_idx,
        topk_weights,
        bufs.topk_idx_local,
        bufs.topk_weights,
        live_row_word,
        rest=False,
    )


def prepare_cutedsl_megamoe_nvfp4(
    *,
    bufs: MegaMoeBuffers,
    x: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
    top_k: int,
    stage_inputs: Callable = stage_megamoe_inputs,
    direct_inputs_eligible: bool = False,
    routes_staged: bool = False,
    activation_staged: bool = False,
    payload_staged: bool = False,
    replica_plan=None,
    live_row_word: torch.Tensor | None = None,
) -> MegaMoeBuffers:
    """Stage missing planes. An exact-size generation kernel may read caller storage."""
    direct = (
        direct_inputs_eligible
        and x.shape == bufs.activation.shape
        and x_sf.shape == bufs.activation_sf.shape
        and x.is_contiguous()
        and x_sf.is_contiguous()
        # A contiguous slice can still start between 16-byte boundaries.
        and x.storage_offset() % 16 == x_sf.storage_offset() % 16 == 0
    )
    direct_routes = (
        direct
        and topk_idx.shape == topk_weights.shape == bufs.topk_weights.shape
        and topk_idx.dtype == bufs.topk_idx_local.dtype
        and topk_weights.dtype == torch.float32
        and topk_idx.device == topk_weights.device == x.device
        and topk_idx.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_idx.data_ptr() % 16 == topk_weights.data_ptr() % 16 == 0
    )
    if routes_staged:
        if not direct and not activation_staged and num_tokens:
            bufs.activation[:num_tokens].copy_(x.view(torch.uint8), non_blocking=True)
            bufs.activation_sf[:num_tokens].copy_(x_sf.view(torch.uint8), non_blocking=True)
    elif not direct_routes:
        stage_inputs(
            bufs=bufs,
            x=x,
            x_sf=x_sf,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens=num_tokens,
            top_k=top_k,
            stage_activation=not direct and not activation_staged,
            stage_weights=not payload_staged,
            replica_plan=replica_plan,
            live_row_word=live_row_word,
        )
    if not direct:
        return bufs
    return replace(
        bufs,
        activation=x,
        activation_sf=x_sf,
        topk_idx_local=topk_idx if direct_routes else bufs.topk_idx_local,
        topk_weights=topk_weights if direct_routes else bufs.topk_weights,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MegaMoeProblem:
    """Layer constants that must agree between the workspace probe and every launch."""

    world_size: int
    local_rank: int
    top_k: int
    hidden: int
    intermediate: int
    local_experts: int
    apply_topk_in_fc1: bool
    combine_format: str = "bf16"
    gate_up_clamp: float | None = None
    situ_beta: float | None = None
    situ_linear_beta: float | None = None
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    ugpu_weight_layout: MegaMoEUgpuWeightLayout = "none"


@dataclass(frozen=True, slots=True)
class MegaMoeKernel:
    """A fixed tactic's size and device entry point. Only the kernel writes the buffers."""

    problem: MegaMoeProblem
    capacity: int
    in_kernel_fc2_reduce: bool
    properties: MegaMoeKernelProperties
    run: Callable[[MegaMoeKernel, MegaMoeBuffers, MegaMoECuteDslWeightView, int, bool], None]
    # Byte offset of a row-major BF16 [capacity, top_k, hidden] plane, if supported.
    deferred_offset: int | None = None
    fused_staging: bool = field(
        default_factory=lambda: hasattr(torch.ops.trtllm, "megamoe_stage_inputs")
    )


@dataclass(frozen=True, slots=True)
class MegaMoeLaunchBucket:
    kernel: MegaMoeKernel
    bufs: MegaMoeBuffers
    weight_cache: dict
    buffer_cache: dict | None


def bind_cutedsl_megamoe_nvfp4(
    problem: MegaMoeProblem,
    capacity: int,
    in_kernel_fc2_reduce: bool,
    *,
    helper_expert_count: int = 0,
) -> MegaMoeKernel:
    from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
        query_megamoe_kernel_properties,
    )

    query = partial(
        query_megamoe_kernel_properties,
        world_size=problem.world_size,
        num_topk=problem.top_k,
        num_experts_per_rank=problem.local_experts,
        hidden_size=problem.hidden,
        intermediate_size_per_partition=problem.intermediate,
        expand_intermediate_size_per_partition=2 * problem.intermediate,
        max_tokens_per_rank=capacity,
        apply_topk_in_fc1=problem.apply_topk_in_fc1,
        gate_up_clamp=problem.gate_up_clamp,
        swiglu_alpha=problem.swiglu_alpha,
        swiglu_beta=problem.swiglu_beta,
        situ_beta=problem.situ_beta,
        situ_linear_beta=problem.situ_linear_beta,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        combine_format=problem.combine_format,
        ugpu_weight_layout=problem.ugpu_weight_layout,
    )
    properties = query()
    if helper_expert_count:
        # Priming and steps without a replica plan use the same slots with zero helpers.
        helper = query(helper_expert_count=helper_expert_count)
        properties = replace(
            helper,
            shared_workspace_bytes=max(
                properties.shared_workspace_bytes, helper.shared_workspace_bytes
            ),
        )
    return MegaMoeKernel(problem, capacity, in_kernel_fc2_reduce, properties, _run_nvfp4_kernel)


def _run_nvfp4_kernel(
    kernel: MegaMoeKernel,
    bufs: MegaMoeBuffers,
    weights: MegaMoECuteDslWeightView,
    num_tokens: int,
    defer_topk_reduce: bool,
) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    problem = kernel.problem
    run = (
        torch.ops.trtllm.cute_dsl_megamoe_nvfp4_blackwell
        if torch.compiler.is_compiling()
        else op.run_cute_dsl_megamoe_nvfp4_blackwell
    )
    run(
        activation=bufs.activation.view(torch.float4_e2m1fn_x2),
        activation_sf=bufs.activation_sf.view(torch.float8_e4m3fn),
        topk_idx=bufs.topk_idx_local,
        topk_weights=bufs.topk_weights,
        **weights.kernel_operands(),
        combine_output=bufs.combine_output,
        shared_workspace=bufs.shared_workspace,
        world_size=problem.world_size,
        local_rank=problem.local_rank,
        num_topk=problem.top_k,
        num_experts_per_rank=problem.local_experts,
        hidden_size=problem.hidden,
        intermediate_size_per_partition=problem.intermediate,
        expand_intermediate_size_per_partition=2 * problem.intermediate,
        max_tokens_per_rank=kernel.capacity,
        peer_offsets=list(bufs.peer_offsets),
        apply_topk_in_fc1=problem.apply_topk_in_fc1,
        gate_up_clamp=problem.gate_up_clamp,
        swiglu_alpha=problem.swiglu_alpha,
        swiglu_beta=problem.swiglu_beta,
        act_alpha=problem.situ_beta,
        act_beta=problem.situ_linear_beta,
        in_kernel_fc2_reduce=kernel.in_kernel_fc2_reduce,
        combine_format=problem.combine_format,
        ugpu_weight_layout=problem.ugpu_weight_layout,
        num_tokens=num_tokens,
    )


def run_cutedsl_megamoe_nvfp4(
    *,
    bucket: MegaMoeLaunchBucket,
    x: torch.Tensor,
    x_sf: torch.Tensor | None,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    weight_view: MegaMoECuteDslWeightView,
    num_tokens: int,
    apply_topk_in_fc1: bool,
    input_scale: torch.Tensor | None = None,
    staged: bool = False,
    fused_stage: MegaMoeFusedStage | None = None,
    defer_topk_reduce: bool = False,
    live_row_word: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stage and launch once, including idle ranks. The result aliases the bucket.

    ``fused_stage`` writes the activation bytes, block scales and final routes before launch.
    The V1 scheduler can instead supply a complete packed bucket with ``staged=True``.
    """
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    kernel, bufs = bucket.kernel, bucket.bufs
    problem = kernel.problem
    if not 0 <= num_tokens <= kernel.capacity:
        raise ValueError(f"MegaMoE cannot fit {num_tokens} rows in bucket {kernel.capacity}")
    if apply_topk_in_fc1 != problem.apply_topk_in_fc1:
        raise ValueError("Routing weight placement does not match the bound MegaMoE kernel")
    plane = None
    if defer_topk_reduce:
        offset = kernel.deferred_offset
        if offset is None or not num_tokens or not apply_topk_in_fc1 or kernel.in_kernel_fc2_reduce:
            raise ValueError("This MegaMoE launch cannot return a weighted top-k plane")
        size = kernel.capacity * problem.top_k * problem.hidden * torch.bfloat16.itemsize
        if (
            offset < 0
            or offset % torch.bfloat16.itemsize
            or offset + size > bufs.shared_workspace.numel()
        ):
            raise ValueError("MegaMoE deferred plane exceeds the symmetric workspace")
        plane = bufs.shared_workspace[offset : offset + size].view(torch.bfloat16)
    if staged:
        if x_sf is None or input_scale is not None or live_row_word is not None:
            raise ValueError(
                "Fully staged MegaMoE inputs must include packed rows and final routes"
            )
        if x is not bufs.activation or x_sf is not bufs.activation_sf:
            raise ValueError("Staged MegaMoE activations must belong to the selected bucket")

    full_bucket_routes = staged or fused_stage is not None
    if full_bucket_routes:
        if topk_idx.shape != topk_weights.shape or topk_idx.shape != bufs.topk_weights.shape:
            raise ValueError("Staged MegaMoE inputs must cover the entire launch bucket")
        if topk_idx is bufs.topk_idx_local and topk_weights is bufs.topk_weights:
            inputs = bufs
        elif kernel.properties.supports_direct_inputs:
            inputs = replace(bufs, topk_idx_local=topk_idx, topk_weights=topk_weights)
        else:
            raise ValueError("This MegaMoE kernel must read the bucket's own staged routes")
        if fused_stage is not None:
            if staged or x_sf is not None or live_row_word is not None:
                raise ValueError("Fused MegaMoE staging owns quantization and final route masking")
            if (
                not num_tokens
                or x.shape != (num_tokens, problem.hidden)
                or x.dtype != torch.bfloat16
                or input_scale is None
            ):
                raise ValueError("Fused MegaMoE staging requires live BF16 rows and an input scale")
            fused_stage(x, input_scale, inputs)
    elif x_sf is None:
        if input_scale is None or x.dtype != torch.bfloat16:
            raise ValueError("BF16 MegaMoE input requires an NVFP4 input scale")
        if x.shape[0] != num_tokens or topk_idx.shape[0] != num_tokens:
            raise ValueError("BF16 MegaMoE activations and routes must contain num_tokens rows")
        if num_tokens and problem.hidden % 64 == 0 and kernel.fused_staging:
            torch.ops.trtllm.megamoe_stage_inputs(
                x.contiguous(),
                input_scale,
                bufs.activation[:num_tokens],
                bufs.activation_sf[:num_tokens],
                topk_idx,
                topk_weights,
                bufs.topk_idx_local,
                bufs.topk_weights,
                live_row_word,
            )
        else:
            if num_tokens:
                packed, sf = torch.ops.trtllm.fp4_quantize(
                    x.contiguous(), input_scale, 16, False, False
                )
                bufs.activation[:num_tokens].copy_(packed.view(torch.uint8))
                raw_cols = problem.hidden // 16
                dst = bufs.activation_sf[:num_tokens]
                dst[:, :raw_cols].copy_(sf.view(torch.uint8).view(num_tokens, raw_cols))
                if raw_cols < dst.shape[1]:
                    dst[:, raw_cols:].zero_()
            torch.ops.trtllm.megamoe_stage_routes(
                topk_idx, topk_weights, bufs.topk_idx_local, bufs.topk_weights, live_row_word
            )
        inputs = bufs
    else:
        if input_scale is not None:
            raise ValueError("Packed MegaMoE inputs already have NVFP4 block scales")
        inputs = prepare_cutedsl_megamoe_nvfp4(
            bufs=bufs,
            x=x,
            x_sf=x_sf,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens=num_tokens,
            top_k=problem.top_k,
            direct_inputs_eligible=(
                num_tokens == kernel.capacity
                and kernel.properties.supports_direct_inputs
                and live_row_word is None
            ),
            live_row_word=live_row_word,
        )
    if kernel.in_kernel_fc2_reduce and num_tokens:
        bufs.combine_output[:num_tokens].zero_()
    op.set_active_megamoe_cute_weight_cache(bucket.weight_cache)
    if full_bucket_routes and inputs is not bufs:
        # The bucket owns both activation planes, but the route slices can change each step.
        op.set_active_megamoe_cute_buffer_cache(bucket.buffer_cache, external_routes=True)
    else:
        op.set_active_megamoe_cute_buffer_cache(bucket.buffer_cache if inputs is bufs else None)
    try:
        kernel.run(kernel, inputs, weight_view, num_tokens, defer_topk_reduce)
    finally:
        op.set_active_megamoe_cute_weight_cache(None)
        op.set_active_megamoe_cute_buffer_cache(None)
    if plane is not None:
        return plane.view(kernel.capacity, problem.top_k, problem.hidden)[:num_tokens]
    return bufs.combine_output[:num_tokens].squeeze(1)
