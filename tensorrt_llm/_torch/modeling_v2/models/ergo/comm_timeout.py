# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch-time limits for Ergo kernels that wait for other ranks."""


class CommTimeout:
    """Expose the engine's current communication timeout in GPU global timer units."""

    def __init__(self, name: str, default_seconds: int) -> None:
        self.name = name
        self._default_seconds = default_seconds
        self.set_timeout_seconds(None)

    def register(self) -> None:
        """Select the current budget when the model constructs this backend."""
        from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import (
            register_moe_comm_timeout_proxy,
        )

        register_moe_comm_timeout_proxy(self)

    def set_timeout_seconds(self, seconds: int | None) -> None:
        self.timeout_ns = (self._default_seconds if seconds is None else seconds) * 1_000_000_000
