# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this target's native ops.

The loader imports this module after finding the target in the family library, so a fake for an undefined op fails
the load.
"""

from .msa_ctx.producer import register_fake

register_fake()
