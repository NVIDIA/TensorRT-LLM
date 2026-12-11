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
"""``KvRoundTripCtxCore`` and the mixins it inherits define disjoint names.

A name defined in two of these classes would be resolved by method resolution order without any error, so
one definition would silently shadow the other.
"""

import itertools
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only


def _own_names(cls):
    return {name for name in vars(cls) if not (name.startswith("__") and name.endswith("__"))}


def test_ctx_core_and_mixins_define_disjoint_names():
    ctx_core = F.round_trip_module("ctx_core").KvRoundTripCtxCore
    classes = [ctx_core] + [base for base in ctx_core.__mro__[1:] if base is not object]
    assert len(classes) == 6, [c.__name__ for c in classes]
    for a, b in itertools.combinations(classes, 2):
        shared = _own_names(a) & _own_names(b)
        assert not shared, f"{a.__name__} and {b.__name__} both define {sorted(shared)}"


def test_facade_exports_the_split_classes():
    core = F.core
    assert core.KvRoundTripCtxCore is F.round_trip_module("ctx_core").KvRoundTripCtxCore
    assert core.KvRoundTripGenCore is F.round_trip_module("gen_core").KvRoundTripGenCore
