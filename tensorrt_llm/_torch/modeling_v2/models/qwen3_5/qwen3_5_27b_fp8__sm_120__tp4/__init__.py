# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5/3.6-27B-FP8 / sm_120 / tp4.

Importing this package imports no modeling code and loads no native library: the
family's `route` imports `.claim` and `.options` to decide, and `.modeling` only on the
branch that returns the target.
"""
