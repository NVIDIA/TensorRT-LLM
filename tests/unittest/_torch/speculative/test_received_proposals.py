# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-kernel fixed proposals of the rejection sampler against its torch expression."""

import pytest
import torch

from tensorrt_llm._torch.speculative.received_proposals import fixed_rows_onehot

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(probs, tokens, prob_lens):
    g, k, v = probs.shape
    fixed = torch.arange(k, device=probs.device)[None, :] >= prob_lens[:g, None]
    vocab = torch.arange(v, dtype=torch.int32, device=probs.device)
    return torch.where(fixed.unsqueeze(-1), tokens.unsqueeze(-1) == vocab, probs)


@torch.inference_mode()
@pytest.mark.parametrize("gens", [1, 3])
def test_fixed_rows_match_torch_under_graph_replay(gens):
    k, v = 5, 129280
    gen = torch.Generator(device="cuda").manual_seed(41)
    probs = torch.rand(gens, k, v, generator=gen, device="cuda")
    probs[0, 1, 7] = float("nan")
    tokens = torch.randint(0, v, (gens, k), generator=gen, device="cuda", dtype=torch.int32)
    tokens[-1, -1] = -1  # an out-of-vocabulary id has no point mass
    prob_lens = torch.zeros(8, dtype=torch.int32, device="cuda")
    fixed_rows_onehot(probs, tokens, prob_lens)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = fixed_rows_onehot(probs, tokens, prob_lens)
    for lens in ([0, 0, 0], [5, 2, 0], [5, 5, 5], [3, 5, 1]):
        prob_lens[:gens].copy_(torch.tensor(lens[:gens], dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        want = _reference(probs, tokens, prob_lens)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
