# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent BF16 expert launch for the BF16 edge-expert layers' stacked calls of 1..32 rows (knob
``MUSESPARK_OPEN_EDGE_PEX=1``, default off; hooked in ``replicated_experts/ring_buddy.py``)."""
