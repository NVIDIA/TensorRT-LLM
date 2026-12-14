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
"""Copy-engine exchange of Ulysses head groups on a prepared, reserved transport."""

import traceback
from collections.abc import Callable
from itertools import accumulate
from types import ModuleType
from typing import Any

import torch

from tensorrt_llm._utils import CUASSERT
from tensorrt_llm.logger import logger

from .ce_transport import CeTransport, CeTransportUnrecoverableError


def _copy_head_stripe(
    dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream, cudart: ModuleType
) -> None:
    """Copy [B, S, width, D] head stripes directly between source and final row pitches."""
    batch, rows, width, dim = src.shape
    elem = src.element_size()
    row_bytes = width * dim * elem
    src_base, dst_base = src.data_ptr(), dst.data_ptr()
    # A size-one row axis can legally have any stride, even when CUDA requires pitch >= width.
    src_pitch = max(src.stride(1) * elem, row_bytes)
    dst_pitch = max(dst.stride(1) * elem, row_bytes)
    for b in range(batch):
        CUASSERT(
            cudart.cudaMemcpy2DAsync(
                dst_base + b * dst.stride(0) * elem,
                dst_pitch,
                src_base + b * src.stride(0) * elem,
                src_pitch,
                row_bytes,
                rows,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                stream.cuda_stream,
            )
        )
    # The producer may drop its last reference while this side stream is still reading.
    src.record_stream(stream)


def _head_contiguous(x: torch.Tensor) -> torch.Tensor:
    # BHSD outputs transposed to BSHD and arbitrary input views may separate adjacent heads.
    # The pitched descriptor below needs the trailing [width, D] span and independent rows.
    if (
        x.stride(3) != 1
        or (x.size(2) > 1 and x.stride(2) != x.size(3))
        or x.stride(1) < x.size(2) * x.size(3)
    ):
        return x.contiguous()
    return x


def ulysses_ce_exchange(
    transport: CeTransport,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    groups: tuple[int, ...],
    attention_fn: Callable[..., torch.Tensor],
    *,
    heads_first: bool,
    **kwargs: Any,
) -> torch.Tensor:
    """Exchange BF16 ``[B, S_local, H, D]`` Q/K/V and attend by head group.

    The caller supplies an already prepared and reserved ``transport`` and matching
    ``groups`` on every rank. Forward copies each sender's token rows into
    ``[3, B, S, group_heads, D]``. Reverse copies each sender's head columns into
    ``[B, S_local, H, D]``. Each rank writes disjoint slices in both directions.
    The returned tensor owns its storage when the next exchange reuses the slot.
    """
    batch, rows, heads, dim = q.shape
    size = transport.pool.world_size
    rank = transport.pool.rank
    if heads % size:
        raise ValueError(f"Head count {heads} must be divisible by group size {size}")
    local_heads = heads // size
    sequence = size * rows
    if not groups or any(width < 1 for width in groups) or sum(groups) != local_heads:
        raise ValueError(f"Head groups must be positive and sum to {local_heads}, got {groups}")
    if transport.interrupted:
        raise CeTransportUnrecoverableError(
            "Previous Ulysses exchange could not recover. Restart the process group."
        )
    plane_size = batch * sequence * dim
    slot_bytes = 4 * local_heads * plane_size * q.element_size()
    if (
        not transport.pool.reserved
        or transport.pool.slot_nbytes < slot_bytes
        or transport.pool.channels < 2 * len(groups) + 1
    ):
        raise ValueError("The CE transport must be reserved for this exchange before use")
    # CE setup has already checked this optional dependency on every rank.
    from cuda.bindings import runtime as cudart

    offsets = tuple(accumulate(groups, initial=0))
    output_offset = 3 * local_heads * plane_size
    capturing = torch.cuda.is_current_stream_capturing()
    compute = torch.cuda.current_stream(transport.pool.device)
    call_kwargs = dict(kwargs, batch_size=batch, seq_len=sequence, seq_len_kv=sequence)
    # Every group's Q/K/V is already in its consumer's full-sequence layout.
    slots = [transport.pool.peer_slot(peer, 0).view(q.dtype) for peer in range(size)]
    outputs = [slot.narrow(0, output_offset, q.numel()).view_as(q) for slot in slots]
    inputs = tuple(_head_contiguous(tensor) for tensor in (q, k, v))

    def group_input(peer: int, g: int) -> torch.Tensor:
        return (
            slots[peer]
            .narrow(0, 3 * offsets[g] * plane_size, 3 * groups[g] * plane_size)
            .view(3, batch, sequence, groups[g], dim)
        )

    def send_input(g: int) -> tuple[torch.cuda.Event, ...]:
        def copy_to(peer: int) -> None:
            head = peer * local_heads + offsets[g]
            dst = group_input(peer, g).narrow(2, rank * rows, rows)
            stream = torch.cuda.current_stream(transport.pool.device)
            for src, target in zip(inputs, dst.unbind(0)):
                block = src.narrow(2, head, groups[g])
                if peer == rank:
                    target.copy_(block)
                else:
                    _copy_head_stripe(target, block, stream, cudart)

        published = transport.push(
            2 * g,
            copy_to,
            # Receiving the peer's input does not prove that our outgoing signal
            # has run. Join it before FMHA occupies the SMs needed by the signal.
            record_publication=True,
        )
        copy_to(rank)
        return published

    def send_output(g: int, out: torch.Tensor) -> None:
        out = _head_contiguous(out)
        head = rank * local_heads + offsets[g]

        def copy_to(peer: int) -> None:
            src = out.narrow(1, peer * rows, rows)
            dst = outputs[peer].narrow(2, head, groups[g])
            if peer == rank:
                dst.copy_(src)
            else:
                _copy_head_stripe(
                    dst, src, torch.cuda.current_stream(transport.pool.device), cudart
                )

        transport.push(2 * g + 1, copy_to)
        copy_to(rank)

    expected = ((src, ch) for ch in range(2 * len(groups)) for src in transport.peers)
    try:
        with transport.boundary(expected=expected):
            published = send_input(0)
            for g in range(len(groups)):
                following = send_input(g + 1) if g + 1 < len(groups) else ()
                transport.wait_many((src, 2 * g) for src in transport.peers)
                # FMHA may occupy every SM. Publish this group's Q/K/V to every peer
                # before starting it, so a peer's input signal cannot sit behind our FMHA.
                for event in published:
                    compute.wait_event(event)
                published = following
                qkv = group_input(rank, g)
                if heads_first:
                    qkv = qkv.transpose(2, 3)
                qg, kg, vg = qkv.unbind(0)
                out = attention_fn(q=qg, k=kg, v=vg, **call_kwargs)
                send_output(g, out.transpose(1, 2) if heads_first else out)
            # All returned head groups share one consumer: the final copy out of scratch.
            transport.wait_many(
                (src, 2 * g + 1) for g in range(len(groups)) for src in transport.peers
            )
            # Releasing the slot lets the next invocation overwrite it.
            output = outputs[rank].clone()
    except Exception as exc:
        if not transport.interrupted:
            raise
        if capturing:
            raise CeTransportUnrecoverableError(
                "Ulysses graph capture failed. Restart the process group."
            ) from exc
        # A peer may have reached the completion fence already. Report the original
        # failure before recovery, which then waits until the process-group deadline.
        logger.error(f"Rank {rank} interrupted its Ulysses exchange:\n{traceback.format_exc()}")
        try:
            recovered = transport.recover()
        except Exception as recovery_exc:
            raise CeTransportUnrecoverableError(
                "Ulysses exchange recovery failed. Restart the process group."
            ) from recovery_exc
        if not recovered:
            raise CeTransportUnrecoverableError(
                "Ulysses exchange could not recover. Restart the process group."
            ) from exc
        # A cached graph can replay directly on another stream after the exception.
        compute.synchronize()
        raise
    return output
