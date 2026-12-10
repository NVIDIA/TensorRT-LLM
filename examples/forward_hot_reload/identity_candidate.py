# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke candidate for a core whose baseline forward is its class method.

Replace the body with optimized computation using the existing core's weights.
Do not call core.forward here: that is this function after installation.
This template intentionally does not support a pre-existing instance override.
"""


def forward(core, *args, **kwargs):
    return type(core).forward(core, *args, **kwargs)
