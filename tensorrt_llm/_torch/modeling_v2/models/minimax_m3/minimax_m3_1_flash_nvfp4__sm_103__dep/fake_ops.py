# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this target's native ops, built from its csrc/.

The loader imports this module right after the target is found in the family library, so a fake for an op the
library does not define fails the load. Each area of the target registers its own ops' fakes.
"""

from tensorrt_llm._torch.modeling_v2._native import namespace_of

from . import _fakes_attention, _fakes_moe, _fakes_spec

_NS = namespace_of(__name__)

for _area in (_fakes_attention, _fakes_moe, _fakes_spec):
    _area.register(_NS)
