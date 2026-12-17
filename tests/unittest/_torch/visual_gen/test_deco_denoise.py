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
"""Persistent compensation directions belong to one layer and one denoising trajectory."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.attention.backends.deco_basis import DenoiseBasis


def test_step_scope():
    cache = DenoiseBasis()
    assert DenoiseBasis.refreshing() is None
    workspace = torch.randn(4, 8)
    expected = workspace.clone()

    def prepare(basis=None):
        return SimpleNamespace(basis=workspace if basis is None else basis)

    with cache.step(0):
        assert DenoiseBasis.refreshing() is True
        DenoiseBasis.prepare(1, prepare)
        workspace.zero_()
        DenoiseBasis.prepare(2, prepare)
    assert DenoiseBasis.prepare(1, prepare).basis is workspace
    with cache.step(1):
        assert DenoiseBasis.refreshing() is False
        saved = DenoiseBasis.prepare(1, prepare).basis
        assert torch.equal(saved, expected)
        assert not DenoiseBasis.prepare(2, prepare).basis.any()
        with pytest.raises(RuntimeError, match="refresh"):
            DenoiseBasis.prepare(3, prepare)
    workspace.fill_(7)
    with cache.step(0):
        DenoiseBasis.prepare(1, prepare)
    with cache.step(1):
        current = DenoiseBasis.prepare(1, prepare).basis
        assert current is saved
        assert torch.equal(current, workspace)
    cache.clear()
    with pytest.raises(RuntimeError, match="refresh"), cache.step(1):
        DenoiseBasis.prepare(1, prepare)
    assert DenoiseBasis.refreshing() is None


def test_step_scope_keeps_both_bases_and_restores_caller():
    cache = DenoiseBasis()
    pair = (torch.randn(4), torch.randn(4))

    def prepare(basis=None):
        return SimpleNamespace(basis=pair if basis is None else basis)

    with cache.step(0):
        DenoiseBasis.prepare(0, prepare)
    with cache.step(1):
        with pytest.raises(RuntimeError, match="refresh"), DenoiseBasis().step(1):
            DenoiseBasis.prepare(0, prepare)
        saved = DenoiseBasis.prepare(0, prepare).basis
        for a, b in zip(saved, pair, strict=True):
            assert torch.equal(a, b) and a is not b
