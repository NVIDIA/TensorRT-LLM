# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rejection sampler's row kernels against the stock torch ops, and its in-place slot rows against the row
kernels, in a draft-and-verify step under graph replay."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as fused_sampling
from tensorrt_llm._torch.speculative import sampler_rows
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase, rejection_sampling_one_model
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Worker(SpecWorkerBase):
    """A worker with the stock block store, whose draft sampler writes the proposals in place."""

    @property
    def max_draft_len(self) -> int:
        return 3

    def _forward_impl(self, *args, **kwargs):
        raise NotImplementedError


class _Step:
    """One draft-and-verify step of the one-model rejection sampler on static buffers (graph-capturable): the worker's
    glue, which takes the row kernels (``rows``), or the stock torch ops that the kernels replace; with
    ``slot_reads`` the proposals are written and read in place in their slot rows."""

    def __init__(self, gens, k, vocab, slots_capacity, seed, rows, slot_reads=False):
        dev = "cuda"
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.g, self.k, self.v, self.rows = gens, k, vocab, rows
        self.slot_reads = slot_reads
        self.worker = _Worker()
        self.draft_src = torch.randn(gens, k, vocab, generator=gen, device=dev) * 4
        self.target_src = (torch.randn(gens * (k + 1), vocab, generator=gen, device=dev) * 4).to(
            torch.bfloat16
        )
        self.draft_logits = torch.empty_like(self.draft_src)
        self.target_logits = torch.empty_like(self.target_src)
        dummy = slots_capacity
        self.meta = SimpleNamespace(
            # Live requests never share a slot; only padding rows share the dummy row, which no live request reads.
            batch_slot_ids=torch.arange(gens, dtype=torch.long, device=dev),
            dummy_slot_row=dummy,
            is_ragged_verify=False,
            draft_probs=torch.zeros(dummy + 1, k, vocab, device=dev),
            draft_prob_lens=torch.full((gens,), k, dtype=torch.int32, device=dev),
            advanced_sampling_mode=AdvancedSamplingMode.FULL,
        )
        rows = gens * k
        self.draft_params = (
            torch.ones(rows, device=dev),
            torch.full((rows,), torch.iinfo(torch.int32).max, dtype=torch.int32, device=dev),
            torch.ones(rows, device=dev),
            torch.zeros(rows, device=dev),
        )
        rows_t = gens * (k + 1)
        self.target_params = (
            torch.ones(rows_t, device=dev),
            torch.full((rows_t,), torch.iinfo(torch.int32).max, dtype=torch.int32, device=dev),
            torch.ones(rows_t, device=dev),
            torch.zeros(rows_t, device=dev),
        )
        self.draft_seed = torch.arange(rows, dtype=torch.long, device=dev) + 1234
        self.draft_offset = torch.arange(rows, dtype=torch.long, device=dev) * 7
        self.accept_seed = torch.arange(gens, dtype=torch.long, device=dev) + 99
        self.accept_offset = torch.arange(gens, dtype=torch.long, device=dev) * 3

    def set_params(self, padded, gen):
        """Per-row filters and temperatures (greedy rows included); padding requests keep the defaults."""
        for params, rows in ((self.draft_params, self.k), (self.target_params, self.k + 1)):
            n = self.g * rows
            pad = padded.repeat_interleave(rows)
            temps = torch.tensor([0.0, 0.7, 1.0, 1.0])[torch.randint(0, 4, (n,), generator=gen)]
            top_ks = torch.where(
                torch.rand(n, generator=gen) < 0.3, 50, torch.iinfo(torch.int32).max
            )
            top_ps = torch.where(torch.rand(n, generator=gen) < 0.3, 0.9, 1.0)
            min_ps = torch.where(torch.rand(n, generator=gen) < 0.2, 0.05, 0.0)
            defaults = (1.0, torch.iinfo(torch.int32).max, 1.0, 0.0)
            for buf, val, default in zip(params, (temps, top_ks, top_ps, min_ps), defaults):
                buf.copy_(torch.where(pad, torch.tensor(default, dtype=val.dtype), val))

    def _zero_padding(self, logits, rows_per_request):
        meta = self.meta
        if self.rows:
            zeroed = SpecWorkerBase._zero_padding_rows(logits, meta, 0, self.g, rows_per_request)
            assert zeroed.data_ptr() == logits.data_ptr(), "the in-place row kernel did not run"
            return zeroed
        padding = meta.batch_slot_ids[: self.g] == meta.dummy_slot_row
        return logits.masked_fill(padding.repeat_interleave(rows_per_request).unsqueeze(-1), 0.0)

    def _store_and_gather(self, slots, draft_tokens, probs):
        g, k, v, meta = self.g, self.k, self.v, self.meta
        if self.rows:
            SpecWorkerBase._store_block_draft_probs(meta.draft_probs, slots, probs)
            gathered, fixed = SpecWorkerBase._gather_draft_prob_rows(
                meta, slots, draft_tokens, v, v
            )
            assert fixed, "the gather kernel did not fix the positions past the proposal lengths"
            return gathered
        meta.draft_probs[slots, :k, :v] = probs
        gathered = meta.draft_probs[slots, :k, :v]
        fixed = torch.arange(k, device=probs.device)[None, :] >= meta.draft_prob_lens[:g, None]
        vocab = torch.arange(v, dtype=torch.int32, device=probs.device)
        return torch.where(fixed.unsqueeze(-1), draft_tokens.unsqueeze(-1) == vocab, gathered)

    def run(self):
        g, k, v, meta = self.g, self.k, self.v, self.meta
        slots = meta.batch_slot_ids[:g]
        self.draft_logits.copy_(self.draft_src)
        logits = self._zero_padding(self.draft_logits.view(g * k, v), k)
        if self.slot_reads:
            tokens = self.worker._sample_block_into_slots(
                meta, logits, *self.draft_params, self.draft_seed, self.draft_offset, 0, g, k
            )
            assert tokens is not None, "the in-place draft store did not run"
        else:
            tokens, probs = fused_sampling.fused_sample_from_logits_with_probs(
                logits, *self.draft_params, seed=self.draft_seed, offset=self.draft_offset
            )
        draft_tokens = tokens.view(g, k).to(torch.int32)
        if not self.slot_reads:
            gathered = self._store_and_gather(slots, draft_tokens, probs.view(g, k, v))
        self.target_logits.copy_(self.target_src)
        target = self._zero_padding(self.target_logits, k + 1)
        target_probs = fused_sampling.fused_compute_probs_from_logits(
            target, *self.target_params
        ).view(g, k + 1, v)
        if self.slot_reads:
            out = sampler_rows.chain_sampling_from_slot_rows(
                meta.draft_probs,
                slots,
                draft_tokens,
                target_probs,
                self.accept_seed,
                self.accept_offset,
                meta.draft_prob_lens,
            )
            assert out is not None, "the in-place verification did not run"
            return (draft_tokens, *out)
        accepted, num = rejection_sampling_one_model(
            gathered,
            draft_tokens,
            target_probs,
            self.accept_seed,
            self.accept_offset,
        )
        return draft_tokens, accepted, num


def _capture(step):
    step.run()  # compile and warm up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = step.run()
    return graph, outs


@torch.inference_mode()
@pytest.mark.parametrize("gens,vocab", [(5, 1000), (289, 129280)])
def test_row_kernels_match_stock_ops_under_graph_replay(gens, vocab):
    k, capacity = 3, gens + 8
    graphs = {}
    for rows in (False, True):
        step = _Step(gens, k, vocab, capacity, seed=7, rows=rows)
        graphs[rows] = (step, *_capture(step))
    gen = torch.Generator(device="cpu").manual_seed(3)
    for trial in range(4):
        slots = torch.randperm(capacity, generator=gen)[:gens]
        padded = torch.rand(gens, generator=gen) < 0.2
        padded[-1] = trial % 2 == 0  # trailing padding rows, as a CUDA-graph batch has them
        slots[padded] = capacity
        lens = torch.randint(0, k + 1, (gens,), generator=gen, dtype=torch.int32)
        results = {}
        for rows, (step, graph, outs) in graphs.items():
            step.meta.batch_slot_ids.copy_(slots)
            step.meta.draft_prob_lens.copy_(lens)
            graph.replay()
            torch.cuda.synchronize()
            results[rows] = (*outs, step.meta.draft_probs[:capacity])
        for want, got in zip(results[False], results[True]):
            assert want.dtype == got.dtype and want.shape == got.shape
            assert torch.equal(want.view(torch.int32), got.view(torch.int32))


@torch.inference_mode()
@pytest.mark.parametrize("gens", [5, 40, 289, 336])
def test_slot_reads_match_fused_step_under_graph_replay(gens):
    """Proposals written straight into their slot rows and read there by the rejection kernel (fixed positions as
    point masses in-kernel) give the row-kernel step's tokens, acceptances and whole slot buffer bit for bit."""
    k, vocab, capacity = 3, 129280, gens + 8
    graphs = {}
    for slot_reads in (False, True):
        step = _Step(gens, k, vocab, capacity, seed=11, rows=True, slot_reads=slot_reads)
        graphs[slot_reads] = (step, *_capture(step))
    gen = torch.Generator(device="cpu").manual_seed(5)
    for trial in range(4):
        slots = torch.randperm(capacity, generator=gen)[:gens]
        padded = torch.rand(gens, generator=gen) < 0.2
        padded[-1] = trial % 2 == 0
        slots[padded] = capacity
        lens = torch.randint(0, k + 1, (gens,), generator=gen, dtype=torch.int32)
        params_seed = int(torch.randint(0, 1 << 30, (1,), generator=gen))
        results = {}
        for slot_reads, (step, graph, outs) in graphs.items():
            step.meta.batch_slot_ids.copy_(slots)
            step.meta.draft_prob_lens.copy_(lens)
            step.set_params(padded, torch.Generator().manual_seed(params_seed))
            graph.replay()
            torch.cuda.synchronize()
            results[slot_reads] = (*outs, step.meta.draft_probs)
        for want, got in zip(results[False], results[True]):
            assert want.dtype == got.dtype and want.shape == got.shape
            assert torch.equal(want.view(torch.int32), got.view(torch.int32))
