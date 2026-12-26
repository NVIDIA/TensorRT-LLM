# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained copy of the FLA chunked gated-delta-rule Triton kernels (prefill).

Copy of ``tensorrt_llm/_torch/modules/fla/`` (``chunk``, ``chunk_delta_h``, ``chunk_o``,
``chunk_scaled_dot_kkt``, ``cumsum``, ``solve_tril``, ``wy_fast``, ``l2norm``, ``index``, ``op``,
``utils``). ``index.py`` also handles a zero-length sequence id, and ``utils.py`` and ``op.py`` differ
from the shared files. A fix to the shared files does not reach this copy: apply it to both.
"""
