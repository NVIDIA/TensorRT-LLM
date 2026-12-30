# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tail of the GLM-5.2 MoE block under TP8 over MNNVL (three-kernel form) in one CuTe DSL kernel (Blackwell).

``moe_tail`` computes this rank's shared-expert partial from the head's hidden rows, hands it to every rank
through the multicast exchange rows, sums every rank's routed and shared partials with the residual and applies
the next RMSNorm. ``prepare`` compiles it and must run before graph capture. Importing this package imports the
CuTe DSL.
"""

from .op import (
    H_WORDS,
    MAX_TOKENS,
    XCH_SETS,
    describe,
    exchange_bytes,
    exchange_shape,
    fill_empty,
    grid,
    make_exchange,
    moe_tail,
    prepare,
    supported,
)

__all__ = [
    "H_WORDS",
    "MAX_TOKENS",
    "XCH_SETS",
    "describe",
    "exchange_bytes",
    "exchange_shape",
    "fill_empty",
    "grid",
    "make_exchange",
    "moe_tail",
    "prepare",
    "supported",
]
