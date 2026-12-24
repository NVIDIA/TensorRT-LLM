# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo-specific draft preparation, verification, and sampling."""

# The history commit handles up to sixteen rows sharing a padding slot.
DEP16_MAX_BATCH = 16
TP_LINEAR_MAX_BATCH = 12
