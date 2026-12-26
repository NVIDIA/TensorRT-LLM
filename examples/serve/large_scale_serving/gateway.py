#!/usr/bin/env python3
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
"""CLI entrypoint and compatibility shim for the ``gateway`` package."""

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import gateway as _pkg  # noqa: E402
from gateway import *  # noqa: E402, F401, F403


class _GatewayShimModule(types.ModuleType):
    """Forward attribute patches on spec-loaded gateway.py to the gateway package."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in _pkg._OWNER:
            setattr(_pkg, name, value)


if __name__ != "__main__" and __name__ in sys.modules:
    sys.modules[__name__].__class__ = _GatewayShimModule

if __name__ == "__main__":
    sys.exit(_pkg.main())
