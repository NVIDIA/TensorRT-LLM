# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Caller-owned byte workspaces carved into typed, aligned sections."""

import math
import threading
from dataclasses import dataclass

import torch

WORKSPACE_ALIGNMENT = 256
WORKSPACE_DTYPES = (torch.int8, torch.uint8)
SIGNED_INT32_MAX = (1 << 31) - 1

CONSTANT_TENSOR_LOCK = threading.Lock()
CONSTANT_TENSOR_CACHE: dict[
    tuple[int, torch.dtype, int | float, int], torch.Tensor
] = {}
STRIDED_OFFSET_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


@dataclass(frozen=True)
class WorkspaceSection:
    """One typed tensor view owned by a caller-provided byte workspace."""

    byte_offset: int
    byte_size: int
    shape: tuple[int, ...]
    dtype: torch.dtype


def align_up(value: int, alignment: int = WORKSPACE_ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def append_workspace_section(
    byte_end: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    reserve_elems: int = 0,
) -> tuple[WorkspaceSection, int]:
    byte_offset = align_up(byte_end)
    byte_size = math.prod(shape) * dtype_itemsize(dtype)
    reserved = max(byte_size, reserve_elems * dtype_itemsize(dtype))
    return (
        WorkspaceSection(byte_offset, byte_size, shape, dtype),
        byte_offset + reserved,
    )


def dtype_itemsize(dtype: torch.dtype) -> int:
    itemsize = {
        torch.int8: 1,
        torch.uint8: 1,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int32: 4,
        torch.float32: 4,
    }
    try:
        return itemsize[dtype]
    except KeyError as error:
        raise TypeError(f"unsupported workspace section dtype {dtype}") from error


def validate_workspace_buffer(
    workspace_buffer: torch.Tensor,
    *,
    device: torch.device,
    required_bytes: int,
) -> None:
    if not isinstance(workspace_buffer, torch.Tensor):
        raise TypeError("workspace_buffer must be a torch.Tensor")
    if workspace_buffer.dtype not in WORKSPACE_DTYPES:
        raise TypeError("workspace_buffer must have dtype torch.int8 or torch.uint8")
    if workspace_buffer.device != device:
        raise ValueError(
            f"workspace_buffer must be on {device}, got {workspace_buffer.device}"
        )
    if not workspace_buffer.is_contiguous():
        raise ValueError("workspace_buffer must be contiguous")
    if workspace_buffer.data_ptr() % 32 != 0:
        raise ValueError("workspace_buffer data pointer must be 32-byte aligned")
    available_bytes = workspace_buffer.numel() * workspace_buffer.element_size()
    if available_bytes < required_bytes:
        raise ValueError(
            "workspace_buffer is too small: requires at least "
            f"{required_bytes} bytes, got {available_bytes}"
        )


def get_cached_constant_tensor(
    device: torch.device,
    *,
    numel: int,
    dtype: torch.dtype,
    fill_value: int | float = 0,
) -> torch.Tensor:
    """Return a read-only process-lifetime contiguous 1-D constant tensor.

    Backings are power-of-two bucketed per ``(device, dtype, fill_value)`` and
    never evicted, so captured CUDA graphs referencing slices remain valid even
    after the planning wrapper is dropped.
    """
    if numel <= 0:
        raise ValueError(f"numel must be positive, got {numel}")
    if device.type == "cuda":
        device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        alloc_device = torch.device("cuda", device_index)
    else:
        device_index = -1
        alloc_device = device
    capacity = 1 << (numel - 1).bit_length()
    key = (device_index, dtype, fill_value, capacity)
    with CONSTANT_TENSOR_LOCK:
        backing = CONSTANT_TENSOR_CACHE.get(key)
        if backing is None:
            if device.type == "cuda":
                with torch.cuda.device(device_index):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "warm up outside CUDA Graph capture before allocating "
                            "read-only constant buffers"
                        )
                    if fill_value == 0:
                        backing = torch.zeros(
                            (capacity,), dtype=dtype, device=alloc_device
                        )
                    else:
                        backing = torch.full(
                            (capacity,), fill_value, dtype=dtype, device=alloc_device
                        )
                    # Finish one-time initialization before publishing so any stream
                    # on this device can safely read the slice without extra events.
                    torch.cuda.current_stream(alloc_device).synchronize()
            else:
                if fill_value == 0:
                    backing = torch.zeros((capacity,), dtype=dtype, device=alloc_device)
                else:
                    backing = torch.full(
                        (capacity,), fill_value, dtype=dtype, device=alloc_device
                    )
            CONSTANT_TENSOR_CACHE[key] = backing
    return backing[:numel]


def get_cached_strided_offsets(
    device: torch.device,
    *,
    count: int,
    stride: int,
) -> torch.Tensor:
    """Return a read-only process-lifetime Int32 tensor ``[0, stride, ..., (count-1)*stride]``.

    Never evicted, so captured CUDA graphs reading uniform route offsets remain
    valid after the planning wrapper is dropped.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if stride < 0:
        raise ValueError(f"stride must be nonnegative, got {stride}")
    if (count - 1) * stride > SIGNED_INT32_MAX:
        raise OverflowError(
            f"strided offsets exceed signed int32: count={count}, stride={stride}"
        )
    if device.type == "cuda":
        device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        alloc_device = torch.device("cuda", device_index)
    else:
        device_index = -1
        alloc_device = device
    capacity = 1 << (count - 1).bit_length()
    if stride > 0 and (capacity - 1) * stride > SIGNED_INT32_MAX:
        capacity = count
    key = (device_index, stride, capacity)
    with CONSTANT_TENSOR_LOCK:
        backing = STRIDED_OFFSET_CACHE.get(key)
        if backing is None:
            for (
                cached_dev,
                cached_stride,
                cached_cap,
            ), cached in STRIDED_OFFSET_CACHE.items():
                if (
                    cached_dev == device_index
                    and cached_stride == stride
                    and cached_cap >= count
                ):
                    backing = cached
                    break
        if backing is None:
            if device.type == "cuda":
                with torch.cuda.device(device_index):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "warm up outside CUDA Graph capture before allocating "
                            "read-only route offset tables"
                        )
                    backing = (
                        torch.arange(capacity, dtype=torch.int64, device=alloc_device)
                        * int(stride)
                    ).to(torch.int32)
                    # Finish one-time initialization before publishing so any stream
                    # on this device can safely read the slice without extra events.
                    torch.cuda.current_stream(alloc_device).synchronize()
            else:
                backing = (
                    torch.arange(capacity, dtype=torch.int64, device=alloc_device)
                    * int(stride)
                ).to(torch.int32)
            STRIDED_OFFSET_CACHE[key] = backing
    return backing[:count]


def is_cuda_stream_capturing(device: torch.device | int | None = None) -> bool:
    """Return whether ``device``'s current CUDA stream is capturing a graph."""
    if not torch.cuda.is_initialized():
        return False
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    if isinstance(device, int):
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    return torch.cuda.is_current_stream_capturing()


def workspace_section_view(
    workspace_buffer: torch.Tensor, section: WorkspaceSection
) -> torch.Tensor:
    workspace_bytes = workspace_buffer.reshape(-1).view(torch.uint8)
    section_bytes = workspace_bytes[
        section.byte_offset : section.byte_offset + section.byte_size
    ]
    return section_bytes.view(section.dtype).view(section.shape)
