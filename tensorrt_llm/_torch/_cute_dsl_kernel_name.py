# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profiler symbols for CuTe DSL attention device entries."""


def set_attention_kernel_name(entry, *, family: str = "", variant: str = "") -> None:
    """Keep the declaring class and method, including for classes defined inside a factory."""
    name = entry.__qualname__.rsplit("<locals>.", 1)[-1].replace(".", "_")
    prefix = "_".join(part for part in (family, name, variant) if part)
    entry.set_name_prefix(prefix, remove_cutlass_symbol=True, keep_mangled_name=False)
