# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this ModelCore's native ops, registered when the loader finds the ModelCore in the
family library. Each area that builds native ops keeps its fakes next to its Python code."""

from .attention import fake_ops as _attention_fakes  # noqa: F401
from .layers import fake_ops as _layers_fakes  # noqa: F401
from .spec import fake_ops as _spec_fakes  # noqa: F401
