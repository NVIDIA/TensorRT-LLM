# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two device facts the target's JIT-built CUDA libraries need, read once for every fast path
that builds one (``dispatch.JIT_TOOLCHAIN`` / ``dispatch.MNNVL_FABRIC``): the A2A libraries
(``ops/comm/_a2a``, and the stack's host-code glue ``ops/moe/_prerouted``), the vocab-parallel
head's (``ops/head/_lm_head``), the die-local attention's (``ops/attention/_dielocal``), the
sliding-window kernel's (``ops/attention/_swa_persist``) and the owned context FMHA's
(``ops/attention/_fuse_fmha``). Module functions with no module-level import, so the
target imports without a GPU and a CPU test can stand each one in at one place."""

from __future__ import annotations


def jit_toolchain_available() -> bool:
    """``ninja`` and ``nvcc`` (``CUDA_HOME/bin/nvcc``), which torch's extension loader builds with."""
    import pathlib

    from torch.utils import cpp_extension

    home = cpp_extension.CUDA_HOME
    return bool(
        cpp_extension.is_ninja_available()
        and home
        and (pathlib.Path(home) / "bin" / "nvcc").is_file()
    )


def mnnvl_available() -> bool:
    """Whether MNNVL fabric memory is supported here (the check the NVLinkOneSided MoE path uses)."""
    try:
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        return bool(MnnvlMemory.supports_mnnvl())
    except Exception:  # noqa: BLE001 - no fabric support is an answer, not an error
        return False
