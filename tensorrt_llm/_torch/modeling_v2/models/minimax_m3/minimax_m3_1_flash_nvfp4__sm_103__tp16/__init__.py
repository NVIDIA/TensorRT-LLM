# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash NVFP4 / sm_103 / tp16: the low-latency decode worker on 16 GB300 GPUs, two TP8 replica groups
with the routed experts of each decode step split between them (``hybrid.py``)."""
