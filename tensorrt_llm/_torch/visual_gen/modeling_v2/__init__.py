# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VisualGen Modeling V2: model-agnostic ops (``catalog``) and per-family pipelines (``models``).

A family hooks into the built-in pipeline registry through its router (see
``models/flux3/routing.py``); nothing here is imported unless a router selects V2.
"""
