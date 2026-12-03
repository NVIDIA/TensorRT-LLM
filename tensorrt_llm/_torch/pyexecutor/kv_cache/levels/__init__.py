# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels of KV cache manager v2: a level is one hardware tier at one precision.

Modules: ``table`` (the levels and their shares), ``matrix`` (the transition matrix), ``transfer`` (moving pages
between levels), ``hooks`` (the decision points of the manager), ``methods`` (main's features as level methods:
first N / last N of the mixed-precision dtype, cold-page compression), ``read`` (reading a low-precision GPU level
where it is: the dense staging, the sparse gather after top-k, the page formats), ``manager`` (the levels inside
``KVCacheManagerV2``), ``switch``, ``events`` and ``reuse``.
"""
