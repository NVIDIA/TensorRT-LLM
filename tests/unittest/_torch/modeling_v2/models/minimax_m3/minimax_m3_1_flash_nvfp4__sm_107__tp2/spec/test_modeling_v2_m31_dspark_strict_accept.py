# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""N3 A2 in this target's DSpark worker: the fused strict acceptance takes only the steps it computes right.

The worker's override is driven on a bare worker (no model) against the in-tree method of its base class on the same
inputs. A step with a context row, or a ragged verify, must take the in-tree path (the fused op reads every row as a
uniform verify row); over a run that alternates eligible and ineligible steps, with fractional forced acceptance (the
RNG pool path), the accepted tokens, counts and RNG counter follow the all-in-tree run step for step. The fused ops'
own cells are held bitwise to the in-tree torch path in ``ops/dspark/test_modeling_v2_spec_strict_accept.py``.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (  # noqa: E501
        dspark,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._torch.speculative.dspark import DSparkWorker

VOCAB = 200064

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def _worker(force: float = 0.0):
    w = dspark.M3DSparkWorker.__new__(dspark.M3DSparkWorker)
    nn.Module.__init__(w)
    w.force_num_accepted_tokens = force
    w._force_accept_rng_counter = None
    w._force_accept_rng_pool = None
    w.calls = 0
    return w


def _metadata(ragged: bool = False, graph: bool = False):
    return SimpleNamespace(is_ragged_verify=ragged, is_cuda_graph=graph)


def _fixed_sampler(tokens: torch.Tensor):
    """The in-tree sampler stands in as a fixed function of the logits: the overrides must call it once."""

    def sample(self, logits, spec_metadata, num_contexts, batch_size):
        self.calls += 1
        return tokens

    return sample


def _step(n_req: int, draft_len: int, gen: torch.Generator):
    k1 = draft_len + 1
    tokens = torch.randint(0, VOCAB, (n_req * k1,), generator=gen, device="cuda").to(torch.int32)
    draft = tokens.view(n_req, k1)[:, :draft_len].clone().to(torch.int32)
    cut = torch.randint(0, draft_len + 1, (n_req,), generator=gen, device="cuda")
    pos = torch.arange(draft_len, device="cuda").unsqueeze(0)
    draft = torch.where(pos == cut.unsqueeze(1), (draft + 1) % VOCAB, draft)
    logits = torch.zeros(
        n_req * k1, 8, device="cuda"
    )  # shape only: the sampler stand-in ignores the values
    return logits, draft, tokens


def _in_tree(w, logits, draft, num_contexts, batch_size, md):
    return DSparkWorker._sample_and_accept_draft_tokens_base(
        w, logits, draft, num_contexts, batch_size, md
    )


def test_forced_acceptance_alternating_steps_matches_in_tree(monkeypatch):
    """Fractional forced AL (the RNG pool path) over eligible, ragged (ineligible) and graph-warmup steps: the
    counts and the RNG counter follow the all-in-tree run step for step."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    w, ref = _worker(force=1.6), _worker(force=1.6)
    served = 0
    for step in range(12):
        logits, draft, tokens = _step(8, 3, gen)
        num_contexts, batch_size = 0, 8
        if step % 3 == 2:
            # An ineligible step: one context row ahead of the 8 generation requests (the in-tree path runs).
            ctx_token = torch.randint(0, VOCAB, (1,), generator=gen, device="cuda").to(tokens.dtype)
            tokens = torch.cat([ctx_token, tokens])
            logits = torch.zeros(tokens.numel(), 8, device="cuda")
            num_contexts, batch_size = 1, 9
        monkeypatch.setattr(
            dspark.M3DSparkWorker, "_sample_tokens_for_batch", _fixed_sampler(tokens)
        )
        md = _metadata(graph=(step == 4))
        eligible = w._n3a_eligible(logits, draft, num_contexts, batch_size, md)
        assert eligible == (num_contexts == 0), step
        served += int(eligible)
        acc, num = w._sample_and_accept_draft_tokens_base(
            logits, draft, num_contexts, batch_size, md
        )
        racc, rnum = _in_tree(ref, logits, draft, num_contexts, batch_size, md)
        # A context row defines only column 0 (the in-tree path leaves the rest uninitialized).
        assert torch.equal(acc[:num_contexts, 0], racc[:num_contexts, 0]), step
        assert torch.equal(acc[num_contexts:], racc[num_contexts:]) and torch.equal(num, rnum), step
        if ref._force_accept_rng_counter is not None:
            assert torch.equal(w._force_accept_rng_counter, ref._force_accept_rng_counter), step
    assert served == 8
    # A ragged verify step is declined (the in-tree ragged path keeps it).
    logits, draft, _ = _step(8, 3, gen)
    assert not w._n3a_eligible(logits, draft, 0, 8, _metadata(ragged=True))
