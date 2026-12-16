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
"""The routed NVFP4 expert parameters shared by Kimi K3 CuTe DSL targets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CuteDslNvfp4LaunchLayout,
    assert_cutedsl_nvfp4_weights_match_layout,
    build_cutedsl_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.cutedsl.weights import NvFp4WeightView
from tensorrt_llm._torch.moe.core.cutedsl.weights.packing import pack_nvfp4_fc1_rows
from tensorrt_llm.logger import logger

from ..engine_settings import cutedsl_nvfp4_inter_part

SF_VEC_SIZE = 16


@dataclass(frozen=True)
class W:
    """One flat parameter allocated by the Kimi streaming loader."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    fill: float | int | None = None


@dataclass(frozen=True)
class K3CuteDslNvfp4WeightsSpec:
    """Declare packed parameters from the checkpoint's global expert widths and MoE TP size."""

    hidden_size: int
    intermediate_size: int
    sm: int
    impl_id: str
    tp_size: int = 1
    layout: CuteDslNvfp4LaunchLayout = field(init=False)

    @property
    def intermediate_size_per_partition(self) -> int:
        return self.intermediate_size // self.tp_size

    def __post_init__(self) -> None:
        padded_intermediate = cutedsl_nvfp4_inter_part(
            self.hidden_size,
            self.intermediate_size,
            self.tp_size,
            sm=self.sm,
            fc12=self.impl_id == "trtllm.cutedsl.fused_fc12.nvfp4",
        )
        layout = build_cutedsl_nvfp4_launch_layout(
            self.hidden_size, padded_intermediate, sm=self.sm, impl_id=self.impl_id
        )
        object.__setattr__(self, "layout", layout)

    def entries(self, num_local_experts: int) -> tuple[W, ...]:
        """Physical parameters of the current EP window, with their checkpoint-loader names."""
        e, h, i = num_local_experts, self.hidden_size, self.layout.inter_part
        return (
            W("w3_w1_weight", (e, 2 * i, h // 16), torch.int64),
            W("w2_weight", (e, h, i // 16), torch.int64),
            W("w3_w1_weight_scale", (e, 2 * i, h // 64), torch.int32, fill=1),
            W("w2_weight_scale", (e, h, i // 64), torch.int32, fill=1),
            W("fc31_input_scale", (), torch.float32, fill=1.0),
            W("fc2_input_scale", (), torch.float32, fill=1.0),
            W("fc31_alpha", (e,), torch.float32, fill=1.0),
            W("fc2_alpha", (e,), torch.float32, fill=1.0),
        )

    def create_weights(self, backend: K3Nvfp4Experts) -> None:
        for entry in self.entries(backend.expert_size_per_partition):
            tensor = (
                torch.empty(entry.shape, dtype=entry.dtype)
                if entry.fill is None
                else torch.full(entry.shape, entry.fill, dtype=entry.dtype)
            )
            backend.register_parameter(entry.name, nn.Parameter(tensor, requires_grad=False))

    def pack_fc1(
        self, dst: torch.Tensor, up: torch.Tensor, gate: torch.Tensor, tp_rank: int
    ) -> None:
        """Pack one expert's [I, H/2] weight bytes or [I, H/16] scale bytes into FC1."""

        # Use the slot itself as staging. Each TP half is padded before interleaving.
        raw = dst.view(torch.uint8)
        for half, source in zip(raw.chunk(2), (up, gate), strict=True):
            shard = tp_slice(source, self.tp_size, tp_rank, 0).to(dst.device)
            half.copy_(_pad_to(shard.view(torch.uint8), half), non_blocking=True)
        ordered = pack_nvfp4_fc1_rows(raw, sm=self.sm)
        if dst.dtype == torch.int32:
            ordered = torch.ops.trtllm.block_scale_interleave(ordered).view_as(raw)
        raw.copy_(ordered, non_blocking=True)

    def bind_layer(
        self, backend: K3Nvfp4Experts, expected: CuteDslNvfp4LaunchLayout
    ) -> NvFp4WeightView:
        """Bind the current Parameter objects after loading or DWDP window changes."""
        start, end = backend.slot_start, backend.slot_end
        count = backend.expert_size_per_partition
        if not 0 <= start < end <= backend.num_slots == backend.num_experts:
            raise ValueError(
                f"invalid local expert window [{start}, {end}) for {backend.num_experts} experts"
            )
        if end - start != count:
            raise ValueError(f"window [{start}, {end}) must contain {count} experts")
        weights = NvFp4WeightView(
            w3_w1_weight=backend.w3_w1_weight,
            fc1_weight_scale=backend.w3_w1_weight_scale,
            fc1_global_scale=backend.fc31_alpha,
            w2_weight=backend.w2_weight,
            fc2_weight_scale=backend.w2_weight_scale,
            fc2_global_scale=backend.fc2_alpha,
            slot_start=start,
            expert_size_per_partition=count,
            layout=self.layout,
        )
        assert_cutedsl_nvfp4_weights_match_layout(weights, expected)
        for name in ("fc31_input_scale", "fc2_input_scale"):
            scale = getattr(backend, name)
            if scale.shape != () or scale.dtype != torch.float32:
                raise ValueError(f"{name} must be a scalar float32 tensor")
            if scale.device != weights.w3_w1_weight.device:
                raise ValueError(f"{name} and expert weights must be on the same device")
        return weights


def ep_partition(num_experts: int, ep_size: int, ep_rank: int) -> tuple[int, int]:
    """``[start, end)`` of ``ep_rank``'s experts: ranks below ``num_experts % ep_size`` hold one
    expert more."""
    if num_experts < ep_size:
        raise ValueError(f"{num_experts} experts cannot be split over {ep_size} ranks")
    base, remainder = divmod(num_experts, ep_size)
    start = ep_rank * base + min(ep_rank, remainder)
    return start, start + base + (1 if ep_rank < remainder else 0)


def tp_slice(weight: torch.Tensor, tp_size: int, tp_rank: int, dim: int) -> torch.Tensor:
    """This rank's ceil-divided slice of ``weight`` along ``dim`` (``ceil(width / tp)`` per rank,
    the last rank the remainder); a dim of width 1 is not split."""
    if tp_size <= 1 or weight.shape[dim] == 1:
        return weight
    width = weight.shape[dim]
    step = -(-width // tp_size)
    return weight.narrow(dim, tp_rank * step, min((tp_rank + 1) * step, width) - tp_rank * step)


def _pad_to(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """``src`` zero-padded at the end of both dims to ``dst``'s 2D shape."""
    rows, cols = src.shape
    if (rows, cols) != tuple(dst.shape):
        src = torch.nn.functional.pad(
            src, (0, dst.shape[1] - cols, 0, dst.shape[0] - rows), "constant", 0
        ).contiguous()
    return src


def _swizzle_block_scales(dst: torch.Tensor) -> None:
    """Swizzle one expert's linear E4M3 block scales (int32-packed, in place) to the 128x4 layout."""
    swizzled = (
        torch.ops.trtllm.block_scale_interleave(dst.view(torch.uint8))
        .view(dst.dtype)
        .reshape(dst.shape)
    )
    if dst.is_cuda:
        torch.cuda.synchronize(dst.device)
    dst.copy_(swizzled)


class K3Nvfp4Experts(nn.Module):
    """One MoE layer's NVFP4 routed experts on this rank.

    Holds experts ``[slot_start, slot_end)`` (all of them under DWDP once the setup widened the
    range) as the kernels take them:

    * ``w3_w1_weight`` ``[E, N1, H / 16]`` int64 (16 E2M1 values each) and ``w3_w1_weight_scale``
      ``[E, N1, H / 64]`` int32 (4 E4M3 block scales each, 128x4-swizzled), ``N1 = align128(2 I)``;
      FC1 rows in the gate/up order declared by the target weight spec.
    * ``w2_weight`` ``[E, H, N1 / 32]`` int64 and ``w2_weight_scale`` ``[E, H, N1 / 128]`` int32
      (swizzled).
    * ``fc31_input_scale`` / ``fc2_input_scale``: the reciprocal of the largest checkpoint
      ``input_scale`` of the rank's experts (FC1 input, FC2 input); ``fc31_alpha`` / ``fc2_alpha``
      ``[E]``: the per-expert dequantization scales of the two GEMMs.

    The checkpoint streams in expert by expert (:meth:`load_expert`); :meth:`finalize` runs once
    the last of the rank's experts is in. The parameter names are the ones DWDP rebinds.

    ``tp_size`` / ``tp_rank``: MoE tensor parallelism, slicing every expert's intermediate dim (FC1
    rows, FC2 columns); ``ep_size`` / ``ep_rank``: which experts the rank holds.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        weights_spec: K3CuteDslNvfp4WeightsSpec,
        expected_layout: CuteDslNvfp4LaunchLayout,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
    ) -> None:
        super().__init__()
        if tp_size != weights_spec.tp_size or not 0 <= tp_rank < tp_size:
            raise ValueError(
                f"Expert TP rank {tp_rank}/{tp_size} is incompatible with spec TP {weights_spec.tp_size}"
            )
        self.weights_spec = weights_spec
        self._expected_layout = expected_layout
        self._bound_weights: NvFp4WeightView | None = None
        self._bound_for_dwdp = False
        self.num_experts = num_experts
        self.hidden_size = weights_spec.hidden_size
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.ep_size, self.ep_rank = ep_size, ep_rank
        self.intermediate_size_per_partition = weights_spec.intermediate_size_per_partition
        self.scaling_vector_size = SF_VEC_SIZE
        # DWDP's fixup re-materializes activation constants only on modules that declare one.
        self.activation = None
        self.set_expert_range(*ep_partition(num_experts, ep_size, ep_rank))
        self._staged: dict[str, dict[int, dict[str, torch.Tensor]]] | None = None
        self._streamed_expert_slots: set[int] = set()

    def set_expert_range(self, start: int, end: int) -> None:
        """Hold experts ``[start, end)`` (before the weights are created)."""
        self._invalidate_binding()
        self.num_slots = self.num_experts
        self.expert_size_per_partition = end - start
        self.slot_start, self.slot_end = start, end
        self.initial_local_expert_ids = list(range(start, end))
        self.initial_global_assignments = list(range(self.num_experts))

    def create_weights(self) -> None:
        self._invalidate_binding()
        self.weights_spec.create_weights(self)

    def _invalidate_binding(self) -> None:
        self._bound_weights = None
        self._bound_for_dwdp = False

    def bind_weights(self) -> None:
        """Validate this layer after packing, materialization or storage replacement."""
        self._invalidate_binding()
        if self._staged is not None:
            raise RuntimeError("Kimi NVFP4 expert load is incomplete")
        self._bound_weights = self.weights_spec.bind_layer(self, self._expected_layout)

    @property
    def bound_weights(self) -> NvFp4WeightView:
        if self._bound_weights is None:
            raise RuntimeError("Kimi NVFP4 experts must finish loading before execution")
        return self._bound_weights

    def bind_dwdp_weights(self) -> None:
        """Bind the widened window after wait_and_bind has installed the full tensors.

        DWDP fixup can replace the alpha Parameters. Repeated waits on the same layout repoint
        the four transported Parameters' .data to this layer's composite VA.
        """
        weights = self._bound_weights
        if (
            self._bound_for_dwdp
            and weights is not None
            and weights.slot_start == self.slot_start
            and weights.expert_size_per_partition == self.expert_size_per_partition
            and weights.fc1_global_scale is self.fc31_alpha
            and weights.fc2_global_scale is self.fc2_alpha
        ):
            return
        self.bind_weights()
        self._bound_for_dwdp = True

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Restore already-packed Parameters, including when a parent loads them recursively."""
        entries = self.weights_spec.entries(self.expert_size_per_partition)
        incoming = [entry for entry in entries if prefix + entry.name in state_dict]
        was_bound = self._bound_weights is not None
        prior_errors = len(error_msgs)
        if incoming:
            self._invalidate_binding()
            if self._staged is not None and self._streamed_expert_slots:
                error_msgs.append(f"Cannot restore {prefix} while streaming experts")
                return
            for entry in incoming:
                name = entry.name
                source = state_dict[prefix + name]
                # copy_ casts silently. The packed integers encode bytes, not numeric values.
                if not isinstance(source, torch.Tensor):
                    error_msgs.append(f"{prefix}{name} must be a packed tensor")
                    return
                if source.dtype != entry.dtype:
                    error_msgs.append(
                        f"{prefix}{name} must have dtype {entry.dtype}, got {source.dtype}"
                    )
                    return
                if not local_metadata.get("assign_to_params_buffers", False):
                    # DWDP may have released a parameter's storage without changing its shape.
                    operands = (self._parameters.get(name), source)
                    if any(
                        isinstance(t, torch.Tensor)
                        and t.layout == torch.strided
                        and not t.is_meta
                        and t.numel() > 0
                        and t.untyped_storage().nbytes() == 0
                        for t in operands
                    ):
                        error_msgs.append(f"Cannot copy {prefix}{name} with released storage")
                        return

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if not incoming or len(error_msgs) != prior_errors or self._staged is not None:
            return
        if not was_bound and len(incoming) != len(entries):
            return
        for entry in entries:
            name = entry.name
            param = self._parameters.get(name)
            if param is None or param.is_meta:
                return
            if param.layout != torch.strided:
                error_msgs.append(f"Expected a strided packed tensor for {prefix}{name}")
                return
            if not param.untyped_storage().nbytes():
                return
        try:
            self.bind_weights()
        except (AssertionError, ValueError) as exc:
            error_msgs.append(f"Invalid packed Kimi NVFP4 weights at {prefix or '<root>'}: {exc}")

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> K3Nvfp4Experts:
        # Rebind a loaded layer when Module.to() replaces its Parameters.
        was_bound = self._bound_weights is not None
        self._invalidate_binding()
        result = super()._apply(fn, recurse=recurse)
        if (
            was_bound
            and not self.w3_w1_weight.is_meta
            and self.w3_w1_weight.untyped_storage().nbytes()
        ):
            self.bind_weights()
        return result

    # ------------------------------------------------------------------
    # Loading: expert by expert, then one finalize per layer.
    # ------------------------------------------------------------------
    def prepare_streaming_load(self) -> None:
        """Create the per-layer staging the loader threads fill (before any of them runs)."""
        self._invalidate_binding()
        self._staged = {"input_scales": {}, "weight_scale_2": {}}
        self._streamed_expert_slots = set()

    def load_expert(
        self,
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
    ) -> None:
        """Load one checkpoint expert (packed E2M1 ``uint8`` weights, E4M3 block scales, FP32
        global scales) into ``local_slot_id``: this rank's slice of the intermediate dim, FC1 as
        ``[w3 | w1]`` padded to ``N1`` rows, block scales swizzled."""
        if not 0 <= local_slot_id < self.expert_size_per_partition:
            raise IndexError(
                f"local_slot_id={local_slot_id} is outside [0, {self.expert_size_per_partition})"
            )
        if global_expert_id != self.initial_local_expert_ids[local_slot_id]:
            raise ValueError(
                f"local slot {local_slot_id} holds expert "
                f"{self.initial_local_expert_ids[local_slot_id]}, got {global_expert_id}"
            )
        if self._staged is None:
            raise RuntimeError("prepare_streaming_load() must run before load_expert()")
        if local_slot_id in self._streamed_expert_slots:
            raise ValueError(f"NVFP4 local slot {local_slot_id} was loaded twice")
        h, i = self.hidden_size, self.weights_spec.intermediate_size
        for name, weight, scale, rows, k in (
            ("w1", w1_weight, w1_weight_scale, i, h),
            ("w3", w3_weight, w3_weight_scale, i, h),
            ("w2", w2_weight, w2_weight_scale, h, i),
        ):
            # Validate checkpoint extents before the TP slice or per-half padding can hide
            # missing rows or columns. Scale bytes may arrive as E4M3 or its raw storage.
            for key, tensor, cols, dtypes in (
                ("weight", weight, k // 2, (torch.uint8,)),
                ("weight_scale", scale, k // SF_VEC_SIZE, (torch.float8_e4m3fn, torch.uint8)),
            ):
                if tensor.shape != (rows, cols):
                    raise ValueError(
                        f"expert {global_expert_id} {name}.{key}: expected shape {(rows, cols)}, "
                        f"got {tuple(tensor.shape)}"
                    )
                if tensor.dtype not in dtypes:
                    raise TypeError(
                        f"expert {global_expert_id} {name}.{key}: expected dtype in {dtypes}, "
                        f"got {tensor.dtype}"
                    )

        for name, scale in (
            ("w1_input_scale", w1_input_scale),
            ("w2_input_scale", w2_input_scale),
            ("w3_input_scale", w3_input_scale),
            ("w1_weight_scale_2", w1_weight_scale_2),
            ("w2_weight_scale_2", w2_weight_scale_2),
            ("w3_weight_scale_2", w3_weight_scale_2),
        ):
            if scale.numel() != 1 or scale.dtype != torch.float32:
                raise ValueError(f"expert {global_expert_id} {name} must be one float32 value")

        self.weights_spec.pack_fc1(
            self.w3_w1_weight[local_slot_id], w3_weight, w1_weight, self.tp_rank
        )
        self.weights_spec.pack_fc1(
            self.w3_w1_weight_scale[local_slot_id], w3_weight_scale, w1_weight_scale, self.tp_rank
        )
        for dst, src in (
            (self.w2_weight[local_slot_id], w2_weight),
            (self.w2_weight_scale[local_slot_id], w2_weight_scale),
        ):
            raw = dst.view(torch.uint8)
            shard = tp_slice(src, self.tp_size, self.tp_rank, 1).to(dst.device)
            raw.copy_(_pad_to(shard.view(torch.uint8), raw), non_blocking=True)

        self._staged["weight_scale_2"][local_slot_id] = {
            "w1": w1_weight_scale_2,
            "w3": w3_weight_scale_2,
            "w2": w2_weight_scale_2,
        }
        self._staged["input_scales"][global_expert_id] = {
            "w1": w1_input_scale[...].reshape([]),
            "w3": w3_input_scale[...].reshape([]),
            "w2": w2_input_scale[...].reshape([]),
        }
        self._streamed_expert_slots.add(local_slot_id)

    def loaded_slots(self) -> set[int]:
        return self._streamed_expert_slots

    def finalize(self) -> None:
        """Swizzle FC2 scales and bind the packed experts once all slots have been loaded."""
        if self._staged is None:
            return
        if len(self._streamed_expert_slots) != self.expert_size_per_partition:
            missing = set(range(self.expert_size_per_partition)) - self._streamed_expert_slots
            raise RuntimeError(f"Kimi NVFP4 expert load is missing slots {sorted(missing)[:10]}")
        staged, self._staged = self._staged, None
        for slot in range(self.w2_weight_scale.shape[0]):
            _swizzle_block_scales(self.w2_weight_scale.data[slot])

        fc31_values, fc2_values = [], []
        for expert_id, entry in staged["input_scales"].items():
            if not torch.allclose(entry["w1"], entry["w3"]):
                raise ValueError(f"expert {expert_id}: w1 input_scale != w3 input_scale")
            fc31_values.append(entry["w1"])
            fc2_values.append(entry["w2"])
        if fc31_values:
            self.fc31_input_scale.data.copy_(torch.stack(fc31_values).max().reciprocal())
        if fc2_values:
            self.fc2_input_scale.data.copy_(torch.stack(fc2_values).max().reciprocal())

        fc31_input_scale = self.fc31_input_scale.data
        fc2_input_scale = self.fc2_input_scale.data
        for slot, scales in staged["weight_scale_2"].items():
            w1_ws2, w3_ws2 = scales["w1"], scales["w3"]
            if not torch.allclose(w1_ws2, w3_ws2):
                logger.warning(
                    f"w1_weight_scale_2 != w3_weight_scale_2 ({w1_ws2} != {w3_ws2}), "
                    "selecting the larger value. Accuracy may be affected."
                )
                w1_ws2 = torch.max(w1_ws2, w3_ws2)
            gate_ws2 = 1.0 / w1_ws2[...].reshape([])
            self.fc31_alpha.data[slot].copy_(1.0 / (fc31_input_scale * gate_ws2))
            w2_ws2 = 1.0 / scales["w2"][...].reshape([])
            self.fc2_alpha.data[slot].copy_(1.0 / (fc2_input_scale * w2_ws2))

        self.bind_weights()

    # ------------------------------------------------------------------
    # Die placement (two-die GPUs).
    # ------------------------------------------------------------------
    def place_die_alternating(self, measure_sm_dies: bool) -> bool:
        """Re-home ``w3_w1_weight`` and ``w2_weight`` into die-alternating memory.

        Each weight is copied (same shape, dtype and bytes) into one VA range whose 2 MiB chunks
        alternate between the two dies, its parameter is pointed at the copy and the original is
        released. With ``measure_sm_dies`` the SM -> die table is measured here too, ahead of
        CUDA graph capture. Returns whether the weights are die-alternating (placing twice is a
        no-op): not on devices with one die, or when the driver does not home a chunk as
        requested.
        """
        from ..kernels.k3r_moe.die_locality import (
            die_alternating_copy,
            is_die_alternating,
            sm_die_table,
        )

        names = ("w3_w1_weight", "w2_weight")
        if all(is_die_alternating(getattr(self, name).data) for name in names):
            return True
        copies = []
        for name in names:
            copy = die_alternating_copy(getattr(self, name).data)
            if copy is None:
                logger.warning_once(
                    "Kimi K3 FC12 die-major weights: the device has no die-alternating memory; "
                    "the expert weights keep the default placement",
                    key="k3r_fc12_die_layout_unavailable",
                )
                return False
            copies.append(copy)
        for name, copy in zip(names, copies):
            getattr(self, name).data = copy
        del copies
        # The originals' blocks back to the driver: the next layer's copies are driver
        # allocations outside the caching allocator.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if measure_sm_dies:
            sm_die_table(self.w3_w1_weight.device.index)
        return True
