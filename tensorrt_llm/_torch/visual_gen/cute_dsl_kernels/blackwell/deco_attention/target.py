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
"""Compile targets and the hardware capabilities the kernels branch on at trace time.

* The target is the architecture the running compilation produces code for: CUTE_DSL_ARCH when set (offline builds),
  else that of CUDA device 0.
* Kernels never test architecture names directly; they ask for a capability. A further target is added by its row in
  the tables below and an implementation of each capability that differs; sm_107a runs the same kernels that way.
* sm_120a (RTX PRO 6000) kernels use warp-level MMAs and form their own family, deco_attention/sm120 (kernel_family()).
* The tables name the architecture-specific targets, those the kernels are built and validated for.
"""

import functools
import importlib
from types import ModuleType

from cutlass import Arch
from cutlass.cutlass_dsl import BaseDSL


def _archs(*names: str) -> frozenset[Arch]:
    """Return the architectures of these names that the installed CuTe DSL defines."""
    return frozenset(getattr(Arch, n) for n in names if hasattr(Arch, n))


# kind::mxf4nvf4 MMA with K = 96
_K96_FP4_MMA = _archs("sm_103a")
# kind::mxf4nvf4 MMA with K = 128 (SM107MmaMXF4NVF4Op): the 128 head channels of the QK in one instruction
_K128_FP4_MMA = _archs("sm_107a")
# kind::f8f6f4 MMA with K = 64 (SM107MmaFP8Op)
_K64_FP8_MMA = _archs("sm_107a")
# tcgen05.ld.red: a TMEM load that also returns the max (or max |x|) of the loaded values
_TMEM_LD_RED = _archs("sm_103a", "sm_107a")
# redux.sync on f32: the maximum of a value over the lanes of a warp in one instruction
_REDUX_F32 = _archs("sm_100a", "sm_103a", "sm_107a")
# the tcgen05 targets -> their name without the feature suffix, which CuTe's TMEM helpers take
_NAMES = {a: name for name in ("sm_100", "sm_103", "sm_107") for a in _archs(name + "a")}
# Kernel family and default compensation channels per term for each supported target.
_TARGETS = {
    **dict.fromkeys(_archs("sm_100a", "sm_103a"), ("tcgen05", 32)),
    **dict.fromkeys(_archs("sm_107a"), ("tcgen05", 64)),
    **dict.fromkeys(_archs("sm_120a"), ("sm120", 32)),
}


@functools.cache
def arch() -> Arch:
    """Return the architecture enum of the current compilation (NotImplementedError for a target without DeCo kernels:
    the one error a caller may answer with another implementation); cached, as the target is fixed per process."""
    a = BaseDSL._get_dsl().get_arch_enum()
    if a not in _TARGETS:
        raise NotImplementedError(f"no DeCo attention kernels for {a}")
    return a


@functools.cache
def kernel_family() -> str:
    """Return the kernel family of the current target, deco_attention/<family>: "tcgen05" (B200, GB300, Rubin) or
    "sm120" (warp-level MMAs: RTX PRO 6000); cached, as the target is fixed per process."""
    return _TARGETS[arch()][0]


def default_rank(qk: str = "nvfp4") -> int:
    """Return the default number of channels for each compensation term on the current target and QK format."""
    base = _TARGETS[arch()][1]
    return base // 2 if qk == "mxfp8" else base


@functools.cache
def family() -> ModuleType:
    """Return the package of the kernel family of the current target, deco_attention/<family>, imported on first
    use."""
    return importlib.import_module(f".{kernel_family()}", __package__)


def arch_name() -> str:
    """Return the target's name without the feature suffix ("sm_100", "sm_103", "sm_107"); tcgen05 targets only."""
    return _NAMES[arch()]


def has_k96_fp4_mma() -> bool:
    return arch() in _K96_FP4_MMA


def has_k128_fp4_mma() -> bool:
    return arch() in _K128_FP4_MMA


def has_k64_fp8_mma() -> bool:
    return arch() in _K64_FP8_MMA


def has_k64_mxf8_mma() -> bool:
    return arch() in _K64_FP8_MMA


def has_tmem_ld_red() -> bool:
    return arch() in _TMEM_LD_RED


def has_redux_f32() -> bool:
    return arch() in _REDUX_F32
