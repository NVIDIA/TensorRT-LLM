# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementation of the persistent MXFP8 GEMM native op (csrc/czieMxfp8WsOp.cpp).

Imported from the target's ``fake_ops.py`` only when the loaded library defines the op. It writes into the
caller-provided ``out`` tensors and returns nothing.
"""

import torch

from tensorrt_llm._torch._experimental.modeling_v2._native import namespace_of

# namespace_of maps a module of the target package to the target's torch namespace.
_NS = namespace_of(__name__)


@torch.library.register_fake(f"{_NS}::czie_mxfp8_ws_mm")
def _(xq, xs, w, s, out, bn, bk, stages, epi, ctas):
    return None
