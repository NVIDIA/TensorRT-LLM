# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL device names for TensorRT-LLM and FlashInfer kernels."""

from collections.abc import Callable


def kernel_name(func: Callable) -> str | None:
    """Keep the declaring class and method, including for classes in factories."""
    module = func.__module__ or ""
    if not module.startswith(("tensorrt_llm.", "flashinfer.")):
        return None
    name = func.__qualname__.rsplit("<locals>.", 1)[-1].replace(".", "_")
    if name == "kernel":
        # Standalone kernels such as the two FP4 MLA variants share this name.
        return f"{module.rsplit('.', 1)[-1]}_{name}"
    return name


def install_kernel_name_mangler() -> None:
    """Use qualified device names when CuTe supports them and the caller has no policy."""
    from cutlass import cute

    if hasattr(cute, "get_kernel_name_mangler") and cute.get_kernel_name_mangler() is None:
        cute.set_kernel_name_mangler(kernel_name)
