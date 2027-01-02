# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tray-local projection and BF16 row exchange for SM103 DEP generation."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import cast

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed
from tensorrt_llm._torch.distributed.pg_utils import new_process_group
from tensorrt_llm.mapping import Mapping

from ....ops.gemm.mxfp8_linear import MXFP8_LOWM_MAX_M

GROUP_SIZE = 4
MIN_ROWS = 48
MAX_ROWS = 64
QKVG_OWNER_ROWS = range(18, 61, 6)
#: Override the row floor of the verify group with replicated weights. The QKVG
#: projection is split-K one on both the local and the grouped path, so any floor is bit-exact.
ENV_GROUP_MIN_ROWS = "TRTLLM_K31_NV_KDA_GROUP_MIN_ROWS"
#: The smallest verify: one request at draft length four.
LOWEST_ROWS = 5
# Eighteen 7168-wide rows contain 4032 quantization groups of 32 elements.
# Sixteen 256-thread CTAs cover each source once, within the narrow flag allocation.
QKVG_BROADCAST_BLOCKS = 16
QKVG_BROADCAST_TILE = 96
_GATHER_BLOCKS = 32
_WIDE_BLOCKS = 128


def enabled_for_tp(
    tp_size: int, gpus_per_node: int | None = None, *, frozen_ep: int | None = None
) -> bool:
    """Select the four-rank projection group with replicated NVFP4 weights."""
    size = os.environ.get("TRTLLM_K31_KDA_GROUP_SIZE", "").strip()
    if tp_size == 40:
        return frozen_ep == tp_size and gpus_per_node == GROUP_SIZE and size in ("", "4")
    if tp_size == 28:
        return (
            frozen_ep == tp_size
            and size == "4"
            and gpus_per_node == GROUP_SIZE
            and _wide_rows_override() not in (None, 0)
        )
    if size == "4":
        return tp_size in (24, 32) or (tp_size in (16, 20) and gpus_per_node == GROUP_SIZE)
    return tp_size == 32 and not size


def group_min_rows(default: int = MIN_ROWS) -> int:
    """Resolve the row floor of a replicated verify group."""
    raw = os.environ.get(ENV_GROUP_MIN_ROWS, "").strip()
    if not raw:
        return default
    rows = int(raw)
    if not LOWEST_ROWS <= rows <= MIN_ROWS:
        raise ValueError(f"{ENV_GROUP_MIN_ROWS}={raw}: expected {LOWEST_ROWS}..{MIN_ROWS}")
    return rows


#: Above MAX_ROWS, equal-row groups quantize each rank's input once, broadcast it,
#: and multiply the four batches in WIDE_TILE-row tiles with a full-K reduction.
ENV_GROUP_WIDE_ROWS = "TRTLLM_K31_NV_KDA_GROUP_WIDE_ROWS"
#: Largest ceiling accepted (four ranks x 128 rows = four 128-row tiles).
WIDE_ROWS_LIMIT = 128
DEP16_20_24_28_WIDE_ROWS_LIMIT = 96
#: Token tile of the extended group's GEMM: m_tiles = ceil(4 x rows / 128) CTAs per 128 weight rows, so 65-96 rows
#: run 288 CTAs (two waves on 148 SMs) instead of the 256-row tile's padded 512 columns.
WIDE_TILE = 128


def _wide_rows_override() -> int | None:
    raw = os.environ.get(ENV_GROUP_WIDE_ROWS, "").strip()
    if not raw:
        return None
    if raw == "0":
        return 0
    rows = int(raw)
    if not MAX_ROWS <= rows <= WIDE_ROWS_LIMIT:
        raise ValueError(
            f"{ENV_GROUP_WIDE_ROWS}={raw}: expected 0 or {MAX_ROWS}..{WIDE_ROWS_LIMIT}"
        )
    return rows


def group_wide_rows(tp_size: int = 32, default: int = MAX_ROWS) -> int:
    """Effective row ceiling of the replicated layout's verify group."""
    rows = _wide_rows_override()
    if rows is None:
        return default
    if rows == 0:
        return MAX_ROWS
    return min(rows, DEP16_20_24_28_WIDE_ROWS_LIMIT) if tp_size in (16, 20, 24, 28) else rows


def narrow_k5_profile(
    mapping: Mapping | None,
    frozen_ep: int | None,
    max_batch_size: int | None,
    num_drafts: int | None,
) -> bool:
    """Whether a replicated verify uses the four-peer k5 projection pipeline."""
    return (
        mapping is not None
        and mapping.world_size == mapping.tp_size == frozen_ep
        and frozen_ep in (32, 40)
        and mapping.enable_attention_dp
        and mapping.gpus_per_node == GROUP_SIZE
        and num_drafts == 5
        and max_batch_size is not None
        and (3 if frozen_ep == 40 else 5) <= max_batch_size <= 16
    )


def replicated_row_limits(
    mapping: Mapping | None,
    frozen_ep: int | None,
    max_batch_size: int | None,
    num_drafts: int | None,
) -> tuple[int, int]:
    """Size the four-peer QKVG exchange for the generation profile."""
    tp_size = mapping.tp_size if mapping is not None else 1
    min_rows, max_rows = MIN_ROWS, MAX_ROWS
    if narrow_k5_profile(mapping, frozen_ep, max_batch_size, num_drafts):
        assert max_batch_size is not None
        min_rows = 6
        # The narrow exchange serves up to 64 rows. Reserve the quantized
        # broadcast workspace only when this profile can capture a wider step.
        max_rows = max(MAX_ROWS, max_batch_size * min_rows)
    min_rows = group_min_rows(min_rows)
    if tp_size == 28:
        min_rows = MIN_ROWS
    return min_rows, group_wide_rows(tp_size, max_rows)


def tray_process_group(mapping: Mapping) -> dist.ProcessGroup:
    ensure_cutedsl_torch_distributed(mapping.world_size)
    begin = mapping.tp_rank // GROUP_SIZE * GROUP_SIZE
    ranks = mapping.tp_group[begin : begin + GROUP_SIZE]
    return cast(
        dist.ProcessGroup,
        new_process_group(ranks=ranks, backend="nccl", use_local_synchronization=True),
    )


class KdaVerifyProjectionGroup:
    """Each GPU produces one full projection for the four ranks' rows.

    The input barrier also retires the previous layer's reads of the projected rows.
    The output barrier publishes this layer's projections and retires its input reads.
    Both barriers and the recurrent consumer are ordered on the calling stream.
    """

    def __init__(
        self,
        mapping: Mapping,
        hidden_size: int,
        proj_size: int,
        device: torch.device,
        *,
        max_rows: int = MAX_ROWS,
        group: dist.ProcessGroup | None = None,
        wide_tile: int | None = None,
        row_owned_qkvg: bool = False,
    ) -> None:
        if group is None:
            group = tray_process_group(mapping)
        self.rank = dist.get_rank(group)
        self.max_rows = max_rows
        # Replicated weights use this token tile above MAX_ROWS. Tray-sharded weights select
        # the tile separately for QKVG and the output projection.
        self.wide_tile = wide_tile
        self.wide_from = MIN_ROWS if wide_tile is None else MAX_ROWS + 1
        self.first_rank = mapping.tp_rank - self.rank
        self.tp_size = mapping.tp_size
        self.verify_metadata_width = 40 if mapping.tp_size == 40 else 32
        input_width = (
            max(hidden_size, proj_size)
            if max_rows > MAX_ROWS and wide_tile is None
            else hidden_size
        )
        input_size = GROUP_SIZE * max_rows * input_width
        # Four int32 ready words per broadcast block and four for the output barrier.
        blocks = _WIDE_BLOCKS if max_rows > MAX_ROWS else _GATHER_BLOCKS
        flag_words = (blocks + 1) * GROUP_SIZE
        draft_columns = row_owned_qkvg and (hidden_size, proj_size) == (7168, 12288)
        draft_flag_words = 0
        compile_draft_exchange = None
        if draft_columns:
            from ....kernels.spec.dspark_mlp_exchange import DRAFT_COLUMN_BLOCKS
            from ....kernels.spec.dspark_mlp_exchange import _compiled as compile_draft_exchange

            draft_flag_words = DRAFT_COLUMN_BLOCKS * GROUP_SIZE
        storage = symm_mem.empty(
            input_size + 2 * (flag_words + 2 * draft_flag_words),
            dtype=torch.bfloat16,
            device=device,
        )
        self.gathered = storage[:input_size]
        storage[input_size:].view(torch.int32).zero_()
        output_rows = GROUP_SIZE * max_rows
        if draft_columns:
            # Reserve disjoint space for replicated 14,336-wide intermediate and 7,168-wide down output.
            draft_rows = min(max_rows // 6, 12) * 5
            draft_elems = draft_rows * (4 * 14336 + 7168)
            output_rows = max(output_rows, (draft_elems + proj_size - 1) // proj_size)
        self.output = symm_mem.empty((output_rows, proj_size), dtype=torch.bfloat16, device=device)
        self.input_handle = symm_mem.rendezvous(storage, group=group)
        self.output_handle = symm_mem.rendezvous(self.output, group=group)
        self.input_ptrs = tuple(self.input_handle.buffer_ptrs)
        self.input_flags = tuple(p + input_size * storage.element_size() for p in self.input_ptrs)
        self.output_flags = tuple(p + blocks * GROUP_SIZE * 4 for p in self.input_flags)
        self.outputs = [
            self.output_handle.get_buffer(i, self.output.shape, self.output.dtype)
            for i in range(GROUP_SIZE)
        ]
        self.qkvg_owner_ptrs = None
        self.draft_column_flags = None
        if draft_columns:
            self.draft_column_flags = tuple(
                tuple(p + 4 * (flag_words + phase * draft_flag_words) for p in self.input_flags)
                for phase in range(2)
            )
            projection_offset = self.rank * max_rows * proj_size * self.output.element_size()
            self.qkvg_owner_ptrs = torch.tensor(
                [ptr + projection_offset for ptr in self.output_handle.buffer_ptrs],
                dtype=torch.int64,
                device=device,
            )
            if device.type == "cuda" and compile_draft_exchange is not None:
                compile_draft_exchange(device, True)
                compile_draft_exchange(device, False)
        torch.cuda.current_stream(device).synchronize()
        dist.barrier(group=group)

    def quantized_qkvg(self, rows: int, panels: bool) -> bool:
        """The DEP40 B3 k5 contraction fits all four peers in a single 96-row tile."""
        return self.tp_size == 40 and rows == 18 and panels

    def gather(self, x: torch.Tensor, counts, columns: int):
        """Broadcast live rows into rank slots with a common pitch."""
        from ...kernels.kda_verify_exchange import exchange

        pitch = max(counts)
        width = x.shape[1]
        x = x[: counts[self.rank]].contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        exchange(
            x,
            self.input_ptrs,
            self.input_flags,
            self.rank,
            _GATHER_BLOCKS,
            broadcast=True,
            slot_vectors=pitch * width // 8,
        )
        total = GROUP_SIZE * pitch
        inputs = self.gathered[: total * width].view(total, width)
        outputs = [peer.view(-1)[: total * columns].view(total, columns) for peer in self.outputs]
        return inputs, outputs

    def collect(self, counts, outputs) -> tuple[torch.Tensor, ...]:
        from ...kernels.kda_verify_exchange import exchange

        exchange(self.gathered, self.input_ptrs, self.output_flags, self.rank, 1, broadcast=False)
        begin = self.rank * max(counts)
        return tuple(peer[begin : begin + counts[self.rank]] for peer in outputs)

    def project(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        *,
        rows_per_rank: tuple[int, ...] | None = None,
        output_projection: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_lowm_gemm import (
            run_mxfp8_lowm_gemm,
            select_lowm_tactic,
        )

        rows = x.shape[0]
        counts = rows_per_rank if rows_per_rank is not None else (rows,) * GROUP_SIZE
        if (
            self.qkvg_owner_ptrs is not None
            and not output_projection
            and rows in QKVG_OWNER_ROWS
            and weight.shape == (12288, 7168)
            and all(n == rows for n in counts)
        ):
            from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_lowm_gemm import (
                is_weight_panels,
                project_qkvg_to_row_owners,
            )

            from ...kernels.kda_verify_exchange import project_tray_rows, publish_projection

            if self.quantized_qkvg(rows, is_weight_panels(weight)):
                aligned = x.contiguous()
                if aligned.data_ptr() % 16:
                    aligned = aligned.clone()
                project_tray_rows(
                    aligned,
                    weight,
                    scale,
                    self.output[: GROUP_SIZE * rows],
                    self,
                    split_k=1,
                    blocks=QKVG_BROADCAST_BLOCKS,
                    tile=QKVG_BROADCAST_TILE,
                    owner_ptrs=self.qkvg_owner_ptrs,
                )
            else:
                inputs, _ = self.gather(x, counts, weight.shape[0])
                project_qkvg_to_row_owners(inputs, weight, scale, self.qkvg_owner_ptrs)
            publish_projection(self)
            return (
                self.output[: GROUP_SIZE * self.max_rows]
                .view(GROUP_SIZE, self.max_rows, -1)[:, :rows]
                .unbind(0)
            )
        full_columns = weight.shape[0] * GROUP_SIZE
        if (
            self.max_rows > MAX_ROWS
            and self.wide_from <= rows <= MXFP8_LOWM_MAX_M
            and all(n == rows for n in counts)
            and (full_columns, x.shape[1]) in ((49152, 7168), (7168, 12288))
        ):
            from ...kernels.kda_verify_exchange import project_tray_rows, publish_projection

            total = GROUP_SIZE * rows
            columns = weight.shape[0]
            outputs = [
                peer.view(-1)[: total * columns].view(total, columns) for peer in self.outputs
            ]
            split_k = select_lowm_tactic(rows, full_columns, x.shape[1]).split_k
            aligned = x.contiguous()
            if aligned.data_ptr() % 16:
                aligned = aligned.clone()
            direct_owners = (
                self.qkvg_owner_ptrs
                if (
                    self.qkvg_owner_ptrs is not None
                    and not output_projection
                    and weight.shape == (12288, 7168)
                    and split_k == 1
                )
                else None
            )
            project_tray_rows(
                aligned,
                weight,
                scale,
                outputs[self.rank],
                self,
                split_k,
                _WIDE_BLOCKS,
                self.wide_tile,
                owner_ptrs=direct_owners,
            )
            if direct_owners is not None:
                publish_projection(self)
                return (
                    self.output[: GROUP_SIZE * self.max_rows]
                    .view(GROUP_SIZE, self.max_rows, -1)[:, :rows]
                    .unbind(0)
                )
            return self.collect(counts, outputs)
        inputs, outputs = self.gather(x, counts, weight.shape[0])
        dest = outputs[self.rank]
        pitch, width = max(counts), x.shape[1]
        # QKVG always uses split-K one. For o_proj keep the full-width
        # accumulation order, including when neighboring owners use different splits.
        splits = (
            {select_lowm_tactic(n, full_columns, width).split_k for n in counts if n}
            if output_projection
            else set()
        )
        if len(splits) > 1:
            for peer, n in enumerate(counts):
                if n:
                    region = slice(peer * pitch, peer * pitch + n)
                    run_mxfp8_lowm_gemm(
                        inputs[region],
                        weight,
                        scale,
                        out=dest[region],
                        tactic=select_lowm_tactic(n, full_columns, width),
                    )
        else:
            for start in range(0, inputs.shape[0], MXFP8_LOWM_MAX_M):
                end = min(start + MXFP8_LOWM_MAX_M, inputs.shape[0])
                tactic = None
                if splits:
                    tactic = replace(
                        select_lowm_tactic(end - start, full_columns, width),
                        split_k=next(iter(splits)),
                    )
                run_mxfp8_lowm_gemm(
                    inputs[start:end], weight, scale, out=dest[start:end], tactic=tactic
                )
        return self.collect(counts, outputs)
