# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility helper: rank-process pool pytest hooks live in ``visual_gen/conftest.py`` so
multi-GPU tests outside ``multi_gpu/`` (such as ``modeling_v2/``) inherit the same deadline,
failure-fence, module-lifetime, and session-end pool management."""

from ._worker_pool import lifetime, shutdown_all


def end_of_module() -> None:
    """Module-teardown action: under lifetime ``module``, shut the pools down."""
    if lifetime() == "module":
        shutdown_all()


__all__ = ["end_of_module"]
