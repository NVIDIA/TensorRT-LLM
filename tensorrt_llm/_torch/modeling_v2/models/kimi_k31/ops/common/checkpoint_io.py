# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared safetensors range-read helper for Kimi K3.1 SM 10.3 checkpoint loaders."""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, Iterable, Optional

import torch

_SAFETENSORS_DTYPES = {
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
}


def read_safetensors_slices(
    path: str, names: Iterable[str], get_buffer: Callable[[int], torch.Tensor]
) -> Optional[Dict[str, torch.Tensor]]:
    """Read the named tensors of one safetensors file with a few large preadv calls.

    The tensors' byte ranges are merged across gaps under 1 MiB and read into the
    uint8 tensor ``get_buffer(nbytes)`` returns (at least ``nbytes`` long). The result
    maps every name found in the file to a view of that buffer, valid until the buffer
    is reused. Each range starts at a buffer offset congruent to its file offset mod
    64, so the views keep the file's alignment. Returns None when a requested tensor
    has a dtype this reader does not map or the file ends early.
    """
    with open(path, "rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len))
    data_start = 8 + header_len
    entries = []
    for name in names:
        meta = header.get(name)
        if meta is None:
            continue
        dtype = _SAFETENSORS_DTYPES.get(meta["dtype"])
        if dtype is None:
            return None
        start, end = meta["data_offsets"]
        entries.append((start, end, name, dtype, meta["shape"]))
    entries.sort()
    ranges = []
    for start, end, *_ in entries:
        if ranges and start - ranges[-1][1] < (1 << 20):
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    placements = []
    buf_size = 0
    for start, end in ranges:
        buf_off = (buf_size + 63) // 64 * 64 + start % 64
        placements.append(buf_off)
        buf_size = buf_off + end - start
    buf = get_buffer(buf_size)
    view = memoryview(buf.numpy())
    fd = os.open(path, os.O_RDONLY)
    try:
        for (start, end), buf_off in zip(ranges, placements):
            done = 0
            while done < end - start:
                got = os.preadv(
                    fd,
                    [view[buf_off + done : buf_off + end - start]],
                    data_start + start + done,
                )
                if got <= 0:
                    return None
                done += got
    finally:
        os.close(fd)
    tensors = {}
    range_idx = 0
    for start, end, name, dtype, shape in entries:
        while end > ranges[range_idx][1]:
            range_idx += 1
        buf_off = placements[range_idx] + start - ranges[range_idx][0]
        tensors[name] = buf[buf_off : buf_off + end - start].view(dtype).view(shape)
    return tensors
