# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device capabilities for recurrent kernels and their cache layouts."""

import functools
import importlib
from dataclasses import dataclass

import torch

from tensorrt_llm._utils import (
    get_sm_version,
    is_flashinfer_gdn_decode_supported_arch,
    is_flashinfer_gdn_prefill_supported_arch,
    is_sm_100f,
)


@functools.cache
def _cute_dsl_arch() -> str | None:
    try:
        return importlib.import_module("cutlass.cutlass_dsl").CuTeDSL._get_dsl().envar.arch
    except (ImportError, AttributeError, RuntimeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class RecurrentDevice:
    """Only CuTe kernels depend on the process target associated with device zero."""

    sm: int
    device_zero_sm: int

    @property
    def supports_pdl(self) -> bool:
        return self.sm >= 90

    @property
    def supports_cached_replay(self) -> bool:
        return self.sm >= 80

    @property
    def is_sm100(self) -> bool:
        return is_sm_100f(self.sm)

    @property
    def native_cute_target(self) -> bool:
        return self.sm == self.device_zero_sm or _cute_dsl_arch() == f"sm_{self.sm}a"

    @property
    def supports_mtp_replay(self) -> bool:
        return self.is_sm100 and is_sm_100f(self.device_zero_sm) and self.native_cute_target

    @property
    def supports_flashinfer_prefill(self) -> bool:
        return is_flashinfer_gdn_prefill_supported_arch(self.sm) and self.native_cute_target

    @property
    def supports_flashinfer_decode(self) -> bool:
        return is_flashinfer_gdn_decode_supported_arch(self.sm) and self.native_cute_target


@functools.cache
def _for_index(index: int) -> RecurrentDevice:
    prop = torch.cuda.get_device_properties(index)
    return RecurrentDevice(prop.major * 10 + prop.minor, get_sm_version())


def current(device: torch.device | None = None) -> RecurrentDevice:
    """Resolve the operand device or active worker on each call and cache by CUDA ordinal."""
    if device is not None and device.type == "cuda" and device.index is not None:
        return _for_index(device.index)
    if torch.cuda.is_initialized() or torch.cuda.is_available():
        return _for_index(torch.cuda.current_device())
    return RecurrentDevice(-1, -1)
