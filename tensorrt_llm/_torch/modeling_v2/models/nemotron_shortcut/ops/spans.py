# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a kernel sees of a tensor through its data pointer, for the family's `is_valid`.

A byte range comes from the tensor's own data pointer, shape and strides, never from its
storage: two views of one allocation can have different storages, for example after two DLPack
imports, so a storage tells nothing about overlap. A kernel that takes a tensor by pointer also
reads its stored bits as they are, so a lazily negated or conjugated view shows it other values
than PyTorch does. It also reads every pointer on the device of its launch: the current CUDA
device, which the caller makes the device of the operands.
"""

from __future__ import annotations

import torch


def byte_span(t: torch.Tensor) -> tuple[int, int]:
    """The first byte `t` addresses and the byte after its last one; `(p, p)` when it is empty."""
    start = t.data_ptr()
    if t.numel() == 0:
        return start, start
    low = sum((n - 1) * s for n, s in zip(t.shape, t.stride()) if s < 0)
    high = sum((n - 1) * s for n, s in zip(t.shape, t.stride()) if s > 0)
    return start + low * t.element_size(), start + (high + 1) * t.element_size()


def one_device(*tensors: torch.Tensor | None) -> bool:
    """Whether the tensors sit on one device. A launch passes the pointers of all its tensors
    to one device, and a pointer to the memory of another device faults there, or reads and
    writes that memory outside the stream order of the launch. The ops launch on the current
    CUDA device and stream; the caller makes that device the device of the operands, which
    this check does not see."""
    return len({t.device for t in tensors if t is not None}) <= 1


def plain_bits(*tensors: torch.Tensor | None) -> bool:
    """Whether each tensor's storage holds the values the tensor shows: no lazy negation or
    conjugation, which PyTorch applies on reading and a kernel given the pointer does not."""
    return all(t is None or not (t.is_neg() or t.is_conj()) for t in tensors)


def spans_apart(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether the byte ranges of `a` and `b` do not meet, so no byte of one is a byte of the
    other."""
    (a0, a1), (b0, b1) = byte_span(a), byte_span(b)
    return a0 == a1 or b0 == b1 or a1 <= b0 or b1 <= a0
