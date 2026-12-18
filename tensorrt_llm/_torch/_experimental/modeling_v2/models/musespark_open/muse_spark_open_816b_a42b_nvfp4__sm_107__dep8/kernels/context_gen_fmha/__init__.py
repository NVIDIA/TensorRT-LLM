# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the context_gen_fmha fast path: the engagement and cost model (``route``) and
the engine-side context library and kernel choices (``library``, imported by the installer)."""
