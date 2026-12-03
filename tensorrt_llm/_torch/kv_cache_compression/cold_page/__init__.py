# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cold-page method of the cache levels of KV cache manager v2, with its option "first N / last N window"
(``cold_page.py``)."""

from .cold_page import ColdPage, create_cold_page_method

__all__ = ["ColdPage", "create_cold_page_method"]
