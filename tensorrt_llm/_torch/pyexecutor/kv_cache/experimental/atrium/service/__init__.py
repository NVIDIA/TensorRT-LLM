# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The atrium directory service: one process per deployment wrapping the core (``service.py`` and its mixins), its
wire protocol (``protocol.py``) and the engine-side channel to it (``client.py``). Run: ``trtllm-atrium service
--help``."""
