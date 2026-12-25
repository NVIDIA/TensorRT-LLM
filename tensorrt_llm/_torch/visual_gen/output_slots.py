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
"""Output slots: fixed device buffers for the media of one-shot responses.

Without output slots, rank 0 of the worker group shares the media tensors of
each response through new CUDA IPC handles. The client opens these handles,
copies the media and closes the handles again. Each open and each close is a
driver call, and such a call can wait for other processes on the node.

With ``TLLM_VISUAL_GEN_OUTPUT_SLOTS=K`` (K > 0), rank 0 copies the media of a
response into one of K slots. A slot has one device buffer for each media
field. The worker exports each buffer once. The client maps each buffer once,
with the first response that uses it.

Two CUDA events for each slot order the device work of the two processes. The
worker records the write event of the slot after its copy into the slot. The
client records the return event of the slot after its copy out of the slot. A
shared host array tells the worker which slots the client returned. When no
slot is free, the worker uses per-response handles for that response.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._torch.shared_tensor.shared_tensor import _cuda_import_device, str_to_torch_dtype
from tensorrt_llm._torch.visual_gen.slot_pool import StreamBuffer, make_return_events, make_view
from tensorrt_llm.logger import logger

OUTPUT_SLOTS_ENV = "TLLM_VISUAL_GEN_OUTPUT_SLOTS"
# The key of the READY payload that holds the offer of the worker.
OFFER_KEY = "output_slots"
# The key of the dict that replaces a media tensor that went into a slot.
SLOT_REF_KEY = "output_slot"
# Buffer sizes are multiples of this value, so that a small change of the media
# size does not make a new buffer.
_BUFFER_ALIGN = 2 << 20


def output_slot_count() -> int:
    """Return the number of output slots that ``TLLM_VISUAL_GEN_OUTPUT_SLOTS`` sets.

    The number is zero when the variable is unset or empty.

    Raises:
        ValueError: The value is not a non-negative integer.
    """
    value = os.environ.get(OUTPUT_SLOTS_ENV, "").strip()
    if not value:
        return 0
    try:
        count = int(value)
    except ValueError:
        count = -1
    if count < 0:
        raise ValueError(f"{OUTPUT_SLOTS_ENV} must be a non-negative integer, got {value!r}")
    return count


def _device_media(output: Any) -> Dict[str, torch.Tensor]:
    """Return the CUDA tensors among the fields of ``output``, by field name."""
    media = {}
    for field in fields(output):
        value = getattr(output, field.name)
        if isinstance(value, torch.Tensor) and value.is_cuda:
            media[field.name] = value
    return media


@dataclass
class _SlotBuffer:
    """The device buffer of one media field in one slot."""

    generation: int
    buffer: StreamBuffer
    # True after a response carried the handle of the buffer to the client.
    handle_sent: bool = False


@dataclass
class SlotDelivery:
    """One response that the worker put in a slot, with the data that ``abandon`` needs."""

    slot_id: int
    handles: List[_SlotBuffer]


class OutputSlotProducer:
    """The output slots of rank 0 of a worker group.

    ``offer()`` goes to the client once, in the READY payload. The client maps
    the offer and then sets the first element of the shared host array to 1.
    ``deliver()`` uses a slot only after that.
    """

    def __init__(self, num_slots: int, device: torch.device) -> None:
        if num_slots < 1:
            raise ValueError("output slots need at least one slot")
        self._num_slots = num_slots
        self._device = device
        # Element 0 is 1 while the client has the offer mapped. Element 1 + i is
        # the sequence number of the last use of slot i that the client returned.
        # The export moves the array to shared memory, so the export comes first.
        state = torch.zeros(1 + num_slots, dtype=torch.int64)
        self._state_handle = SharedTensorContainer.from_tensor(state).dump_to_dict()
        self._state = state
        self._write_events = make_return_events(num_slots, device, local=False)
        self._return_events = make_return_events(num_slots, device, local=False)
        # The sequence number of the last use of each slot.
        self._issued = [0] * num_slots
        self._buffers: List[Dict[str, _SlotBuffer]] = [{} for _ in range(num_slots)]
        self._enabled = True
        self.delivered = 0
        # The number of responses that used per-response handles, by reason.
        self.fallbacks: Dict[str, int] = {"not mapped": 0, "no free slot": 0}

    def offer(self) -> Dict[str, Any]:
        """Return the data that the client needs to map the slots. Send it exactly once."""
        return {
            "num_slots": self._num_slots,
            "device": self._device.index,
            "device_uuid": str(torch.cuda.get_device_properties(self._device).uuid),
            "state": self._state_handle,
            "write_events": [event.ipc_handle() for event in self._write_events],
            "return_events": [event.ipc_handle() for event in self._return_events],
        }

    def _free_slot(self) -> Optional[int]:
        """Return the free slot with the lowest index, or None.

        A slot is free when the client returned its last use.
        """
        for slot_id in range(self._num_slots):
            if int(self._state[1 + slot_id]) == self._issued[slot_id]:
                return slot_id
        return None

    def deliver(self, output: Any, request_id: Optional[int] = None) -> Optional[SlotDelivery]:
        """Copy the CUDA media of ``output`` into a free slot, then put slot references
        in place of the tensors.

        Returns None and keeps ``output`` when the output has no CUDA media on the
        slot device, when the client did not map the offer, or when no slot is free.
        """
        if not self._enabled:
            return None
        media = _device_media(output)
        if not media or any(tensor.device != self._device for tensor in media.values()):
            return None
        if int(self._state[0]) != 1:
            self._fall_back("not mapped", request_id)
            return None
        slot_id = self._free_slot()
        if slot_id is None:
            self._fall_back("no free slot", request_id)
            return None
        try:
            self._make_buffers(slot_id, media)
            return self._write(slot_id, media, output)
        except RuntimeError as error:
            # Stop the slots: a retry would fail again and make each response slower.
            self._enabled = False
            logger.warning(f"Output slots are off: {error}")
            return None

    def _fall_back(self, reason: str, request_id: Optional[int]) -> None:
        self.fallbacks[reason] += 1
        count = self.fallbacks[reason]
        if count == 1 or count % 100 == 0:
            logger.info(
                f"Output slots: {reason}; request {request_id} uses per-response handles "
                f"({count} times for this reason)"
            )

    def _make_buffers(self, slot_id: int, media: Dict[str, torch.Tensor]) -> None:
        """Make a buffer for each field that has no buffer in the slot, or a buffer
        that is too small."""
        slot = self._buffers[slot_id]
        for name, tensor in media.items():
            nbytes = tensor.numel() * tensor.element_size()
            entry = slot.get(name)
            if entry is not None and entry.buffer.nbytes >= nbytes:
                continue
            size = -(-max(nbytes, 1) // _BUFFER_ALIGN) * _BUFFER_ALIGN
            if entry is not None and not entry.handle_sent:
                entry.buffer.release_handle()
            generation = 1 if entry is None else entry.generation + 1
            slot[name] = _SlotBuffer(generation, StreamBuffer(size, self._device, local=False))
            logger.info(
                f"Output slots: slot {slot_id} has a new {name} buffer of {size >> 20} MiB "
                f"(generation {generation})"
            )

    def _write(self, slot_id: int, media: Dict[str, torch.Tensor], output: Any) -> SlotDelivery:
        """Copy ``media`` into slot ``slot_id``, then put the slot references in ``output``."""
        stream = torch.cuda.current_stream(self._device)
        # The copy into the slot waits for the copy of the client out of the slot.
        self._return_events[slot_id].wait(stream)
        for name, tensor in media.items():
            buffer = self._buffers[slot_id][name].buffer
            buffer.view(tuple(tensor.shape), tensor.dtype).copy_(tensor)
        self._write_events[slot_id].record(stream)
        # The slot is in use from here. Nothing below can fail.
        self._issued[slot_id] += 1
        delivery = SlotDelivery(slot_id, [])
        for name, tensor in media.items():
            entry = self._buffers[slot_id][name]
            handle = None
            if not entry.handle_sent:
                handle = entry.buffer.handle
                entry.handle_sent = True
                delivery.handles.append(entry)
            ref = {
                "slot": slot_id,
                "sequence": self._issued[slot_id],
                "generation": entry.generation,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "buffer": handle,
            }
            setattr(output, name, {SLOT_REF_KEY: ref})
        self.delivered += 1
        return delivery

    def abandon(self, delivery: SlotDelivery) -> None:
        """Undo a delivery whose response does not go to the client."""
        self._issued[delivery.slot_id] -= 1
        self.delivered -= 1
        for entry in delivery.handles:
            entry.handle_sent = False


class OutputSlotConsumer:
    """The client side of the output slots: the mapped buffers and the opened events.

    Use an instance on one thread only.
    """

    def __init__(self, offer: Dict[str, Any]) -> None:
        index = _cuda_import_device(
            {"storage_device": offer["device"], "device_uuid": offer["device_uuid"]}
        )
        self._device = torch.device("cuda", index)
        self._num_slots = int(offer["num_slots"])
        self._state = SharedTensorContainer.from_dict(offer["state"]).get_local_view()
        self._write_events = [
            torch.cuda.Event.from_ipc_handle(self._device, handle)
            for handle in offer["write_events"]
        ]
        self._return_events = [
            torch.cuda.Event.from_ipc_handle(self._device, handle)
            for handle in offer["return_events"]
        ]
        # (slot, field) -> (generation, the flat uint8 mapping of the buffer).
        self._buffers: Dict[Tuple[int, str], Tuple[int, torch.Tensor]] = {}
        self.mapped = 0
        self.taken = 0
        # Last: the worker uses the slots only after this.
        self._state[0] = 1
        logger.info(f"VisualGen client: maps {self._num_slots} output slots")

    def _buffer(self, slot_id: int, name: str, ref: Dict[str, Any]) -> torch.Tensor:
        key = (slot_id, name)
        if ref.get("buffer") is not None:
            mapped = SharedTensorContainer.from_dict(ref["buffer"]).get_local_view()
            # This drops the mapping of an older generation and releases it to the worker.
            self._buffers[key] = (ref["generation"], mapped)
            self.mapped += 1
            logger.info(
                f"VisualGen client: mapped the {name} buffer of output slot {slot_id} "
                f"({mapped.numel() >> 20} MiB, generation {ref['generation']})"
            )
            return mapped
        known = self._buffers.get(key)
        if known is None or known[0] != ref["generation"]:
            raise RuntimeError(
                f"the {name} buffer of output slot {slot_id}, generation {ref['generation']}, "
                "is not mapped"
            )
        return known[1]

    def take(self, output: Any, refs: Dict[str, Dict[str, Any]]) -> None:
        """Copy the media of ``refs`` out of their slot into new tensors, put the
        tensors in ``output``, and return the slot to the worker."""
        slots = {(ref["slot"], ref["sequence"]) for ref in refs.values()}
        if len(slots) != 1:
            raise RuntimeError(f"one response refers to more than one output slot: {slots}")
        slot_id, sequence = slots.pop()
        stream = torch.cuda.current_stream(self._device)
        try:
            # The copies out of the slot wait for the copy of the worker into the slot.
            self._write_events[slot_id].wait(stream)
            for name, ref in refs.items():
                buffer = self._buffer(slot_id, name, ref)
                view = make_view(buffer, tuple(ref["shape"]), str_to_torch_dtype(ref["dtype"]))
                setattr(output, name, view.clone())
        finally:
            # The next copy of the worker into the slot waits for the copies above.
            self._return_events[slot_id].record(stream)
            self._state[1 + slot_id] = sequence
        self.taken += 1

    def release(self) -> None:
        """Tell the worker not to use the slots again, then unmap the buffers."""
        self._state[0] = 0
        # The copies out of the slots finish before their mappings go.
        torch.cuda.current_stream(self._device).synchronize()
        self._buffers.clear()
        self._write_events = []
        self._return_events = []


def accept_output_slot_offer(offer: Optional[Dict[str, Any]]) -> Optional[OutputSlotConsumer]:
    """Map the offer from the READY payload of the worker.

    Returns None when there is no offer, or when the offer does not map. The
    worker then keeps per-response handles.
    """
    if offer is None:
        return None
    try:
        return OutputSlotConsumer(offer)
    except (RuntimeError, ValueError, KeyError, TypeError) as error:
        logger.warning(f"VisualGen client: cannot map the output slots: {error}")
        return None


def take_output_slots(output: Any, consumer: Optional[OutputSlotConsumer]) -> None:
    """Put tensors of the client in place of the slot references in ``output``.

    Raises:
        RuntimeError: ``output`` refers to output slots, and ``consumer`` is None.
    """
    refs = {}
    for field in fields(output):
        value = getattr(output, field.name)
        if isinstance(value, dict) and SLOT_REF_KEY in value:
            refs[field.name] = value[SLOT_REF_KEY]
    if not refs:
        return
    if consumer is None:
        raise RuntimeError("a response refers to output slots that the client did not map")
    consumer.take(output, refs)


__all__ = [
    "OFFER_KEY",
    "OUTPUT_SLOTS_ENV",
    "OutputSlotConsumer",
    "OutputSlotProducer",
    "SlotDelivery",
    "accept_output_slot_offer",
    "output_slot_count",
    "take_output_slots",
]
