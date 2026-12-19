# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor wire fixtures shared by tests and the standalone transfer precheck."""

# No communication state, no cache state, and not arbitrary. The CPU binding
# regression verifies this fixture by deserializing and reserializing it.
EMPTY_DATA_TRANSCEIVER_STATE = bytes((0, 0, 0))
