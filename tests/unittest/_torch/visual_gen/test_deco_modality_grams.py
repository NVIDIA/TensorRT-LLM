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
"""Per-modality DeCo Gram matrices against a scalar selection and FP64 reference."""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.modality import (
    modality_grams,
)


def _priority(position: int) -> int:
    """Position hash used by the original tagged DeCo calibration draw."""
    mask = (1 << 30) - 1
    x = (position + 0x9E3779B9) & mask
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
    return x ^ (x >> 16)


def _reference(q, k, tags, mask, q_rows, k_rows):
    batch, seq_len, heads, dim = q.shape
    tags = tags.cpu().tolist()
    valid = mask.cpu().tolist() if mask is not None else [[True] * seq_len] * batch
    result = torch.zeros((2, batch, heads, dim, dim), dtype=torch.float64)
    for operand, (x, budget) in enumerate(((q, q_rows), (k, k_rows))):
        x = x.cpu().double()
        for b in range(batch):
            visual = sorted(
                (i for i in range(seq_len) if valid[b][i] and tags[i] == 0), key=_priority
            )[:budget]
            other = [i for i in range(seq_len) if valid[b][i] and tags[i] > 0]
            for rows, weight in ((visual, 0.7 if other else 1.0), (other, 0.3 if visual else 1.0)):
                if rows:
                    values = x[b, rows].transpose(0, 1)
                    result[operand, b] += weight * (values.mT @ values) / len(rows)
    return result


def _inputs(device):
    batch, seq_len, heads, dim = 4, 117, 2, 128
    gen = torch.Generator(device=device).manual_seed(138)
    # Two separate projections, with different batch, sequence and head strides.
    q = torch.randn(batch, seq_len, 3, heads, dim, device=device, generator=gen).bfloat16()[:, :, 1]
    k = torch.randn(batch, heads, seq_len, 2, dim, device=device, generator=gen).bfloat16()
    k = k[:, :, :, 1].transpose(1, 2)
    positions = torch.arange(seq_len, device=device)
    tags = torch.where(positions % 3 == 0, 0, positions % 2 + 1)
    tags[::13] = -1
    # One mixed sample with holes, one visual-only, one text/audio-only, one empty.
    mask = torch.stack((positions % 5 != 1, tags == 0, tags > 0, tags < -1))
    return q, k, tags, mask


@pytest.mark.parametrize("masked", [False, True])
def test_modality_grams_match_fp64(require_deco_kernels, masked):
    q, k, tags, mask = _inputs(require_deco_kernels())
    mask = mask if masked else None
    # Q and K use different prefixes of the priority-ordered valid visual tokens.
    actual = modality_grams(q, k, tags, mask, q_rows=7, k_rows=23)
    assert actual.is_contiguous() and actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.cpu().double(), _reference(q, k, tags, mask, 7, 23), rtol=2e-5, atol=2e-5
    )


def test_modality_grams_h3_sampling_budget(require_deco_kernels):
    device = require_deco_kernels()
    seq_len, other_count = 73512, 936
    budget = seq_len // 64
    visual_count = seq_len - other_count
    tags = torch.zeros(seq_len, device=device, dtype=torch.int32)
    tags[visual_count::2] = 1
    tags[visual_count + 1 :: 2] = 2
    order = sorted(range(visual_count), key=_priority)
    # Mark the last sampled and first unsampled visual rows, and one row of each other modality.
    q = torch.zeros(1, seq_len, 1, 128, dtype=torch.bfloat16, device=device)
    q[0, order[budget - 1], 0, 0] = 16
    q[0, order[budget], 0, 0] = 64
    q[0, -2, 0, 1] = 16
    q[0, -1, 0, 1] = 32
    k = q * 2
    actual = modality_grams(q, k, tags, None, q_rows=budget, k_rows=budget)
    expected = torch.zeros(128, 128, dtype=torch.float32)
    expected[0, 0] = 0.7 * 16**2 / budget
    expected[1, 1] = 0.3 * (16**2 + 32**2) / other_count
    torch.testing.assert_close(actual[:, 0, 0].cpu(), torch.stack((expected, 4 * expected)))


def test_modality_grams_graph_replays_tag_and_mask_changes(require_deco_kernels):
    q, k, tags, mask = _inputs(require_deco_kernels())
    # Both visual budgets exceed this test's valid visual count.
    warm = modality_grams(q, k, tags, mask, q_rows=71, k_rows=99)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = modality_grams(q, k, tags, mask, q_rows=71, k_rows=99)
    graph.replay()
    torch.testing.assert_close(actual, warm, rtol=0, atol=0)
    tags.copy_(tags.roll(3))
    mask.copy_(mask.roll(1, dims=0))
    graph.replay()
    assert not torch.equal(actual, warm)
    torch.testing.assert_close(
        actual.cpu().double(), _reference(q, k, tags, mask, 71, 99), rtol=2e-5, atol=2e-5
    )
