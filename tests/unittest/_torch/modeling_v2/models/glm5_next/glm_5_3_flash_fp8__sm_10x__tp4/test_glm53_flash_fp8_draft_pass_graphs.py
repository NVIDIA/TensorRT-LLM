# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 tp4 target's worker replays the later draft passes of steps with context rows from CUDA
graphs: which steps take the graphs, and that a replay computes what the eager pass computes.

The built-in pass methods are replaced by small deterministic stand-ins (a forward that reads live
per-request lengths, a draw that stores draft probabilities), so the checks hold the worker's
capture, replay and buffer handling to the eager results without a model.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4 import (
    spec_worker,
)
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

_Worker = spec_worker.Glm53MTPEagleWorker


def _worker(rows: int = 8) -> _Worker:
    """A worker with the built-in loop's configuration of this target, without its constructor
    (which loads flashinfer and reads the engine's configs)."""
    worker = object.__new__(_Worker)
    nn.Module.__init__(worker)
    worker._pass_graphs = spec_worker.PassGraphs()
    worker._pass_graphs.rows = rows
    worker._forward_state_key = lambda md: (md.kv_lens_cuda.data_ptr(),)
    worker._graph_passes = False
    worker._probs_last_dim = {}
    worker.guided_decoder = None
    worker.sa_enhancer = None
    worker._d2t = None
    worker.draft_head = None
    worker.fused_draft_head = None
    worker.spec_decode_fast_paths = False
    worker._uses_external_shared_target_kv = False
    worker.use_separate_draft_kv_cache = False
    return worker


def _step(num_contexts=2, num_seqs=5, **spec):
    manager = object()
    attn = SimpleNamespace(num_contexts=num_contexts, num_seqs=num_seqs, kv_cache_manager=manager)
    fields = dict(
        runtime_draft_len=3,
        is_warmup=False,
        is_cuda_graph=False,
        all_rank_num_tokens=None,
        max_num_requests=8,
    )
    fields.update(spec)
    return attn, SimpleNamespace(**fields)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change, takes",
    [
        ({}, True),
        ({"num_contexts": 0}, False),
        ({"runtime_draft_len": 1}, False),
        ({"is_warmup": True}, False),
        ({"is_cuda_graph": True}, False),
        ({"all_rank_num_tokens": [3, 3]}, False),
        ({"num_seqs": 9}, False),
        ({"guided_decoder": object()}, False),
        ({"sa_enhancer": object()}, False),
        ({"spec_decode_fast_paths": True}, False),
        ({"disabled": True}, False),
    ],
    ids=[
        "eligible",
        "generation-only",
        "one-draft",
        "warmup",
        "graph-metadata",
        "attention-dp",
        "over-capacity",
        "guided",
        "sa-drafts",
        "fast-paths",
        "disabled",
    ],
)
def test_which_steps_replay_their_later_passes(monkeypatch, change, takes):
    """Only an eager step with context rows on the plain loop, within the buffers' rows."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=7))
    worker = _worker()
    attn_fields = {k: change[k] for k in ("num_contexts", "num_seqs") if k in change}
    spec_fields = {
        k: v
        for k, v in change.items()
        if k in ("runtime_draft_len", "is_warmup", "is_cuda_graph", "all_rank_num_tokens")
    }
    for name in ("guided_decoder", "sa_enhancer", "spec_decode_fast_paths"):
        if name in change:
            setattr(worker, name, change[name])
    if change.get("disabled"):
        worker._pass_graphs = None
    attn, spec = _step(**attn_fields, **spec_fields)
    assert worker._replays_later_passes(attn, spec, resource_manager=None) is takes


@pytest.mark.cpu_only
def test_a_separate_draft_cache_keeps_the_built_in_passes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=7))
    attn, spec = _step()
    worker = _worker()
    monkeypatch.setattr(_Worker, "get_draft_kv_cache_manager", lambda self, rm: object())
    assert not worker._replays_later_passes(attn, spec, resource_manager=None)
    monkeypatch.setattr(
        _Worker, "get_draft_kv_cache_manager", lambda self, rm: attn.kv_cache_manager
    )
    assert worker._replays_later_passes(attn, spec, resource_manager=None)


@pytest.mark.cpu_only
def test_the_engine_teardown_releases_the_graphs():
    resets = []
    worker = _worker()
    worker._pass_graphs.graphs.update(
        {key: SimpleNamespace(reset=lambda key=key: resets.append(key)) for key in ("a", "b")}
    )
    worker.clear_blocks_cuda_graph(release_nccl_window_owners=True)
    assert sorted(resets) == ["a", "b"] and not worker._pass_graphs.graphs


@pytest.mark.cpu_only
def test_only_linear_mtp_eagle_takes_this_worker(monkeypatch):
    built = []
    monkeypatch.setattr(
        spec_worker, "Glm53MTPEagleWorker", lambda *args, **kwargs: built.append(kwargs) or "own"
    )

    def config(eagle: bool, tree: bool = False):
        mode = SimpleNamespace(is_mtp_eagle_one_model=lambda: eagle)
        return SimpleNamespace(spec_dec_mode=mode, use_dynamic_tree=tree)

    def build(cfg):
        return spec_worker.build_spec_worker(
            cfg,
            None,
            None,
            use_separate_draft_kv_cache=False,
            forward_state_key=lambda md: (),
            fallback=lambda: "built-in",
        )

    assert build(config(True)) == "own"
    assert build(config(True, tree=True)) == "built-in"
    assert build(config(False)) == "built-in"
    assert len(built) == 1


# ---- GPU: replays against the eager stand-ins ----

_HIDDEN = 64
_VOCAB = 96


def _eager_forward(self, draft_model, inputs, spec_metadata, step_idx):
    """The stand-in MTP forward: reads its inputs and the live per-request lengths."""
    md = inputs["attn_metadata"]
    hidden, ids = inputs["hidden_states"], inputs["input_ids"]
    lengths = md.kv_lens_cuda[: hidden.shape[0]].to(hidden.dtype)
    out = torch.tanh(hidden @ draft_model.weight) + lengths[:, None] + ids[:, None].to(hidden.dtype)
    return out, None


def _eager_sample(
    self,
    logits,
    spec_metadata,
    batch_size,
    *,
    num_contexts=0,
    draft_step=None,
    mapping_lm_head_tp=None,
    out=None,
    vocab_sharded=None,
):
    """The stand-in draw: tokens from the logits and the step, and the stored draft probabilities."""
    probs = torch.softmax(logits.float(), dim=-1)
    slots = spec_metadata.batch_slot_ids[:batch_size]
    spec_metadata.draft_probs[slots, draft_step, : probs.shape[-1]] = probs
    spec_metadata.draft_probs_last_dim = probs.shape[-1]
    return (torch.argmax(logits, dim=-1) + draft_step).to(torch.int32)


def _spec_metadata(device):
    return SimpleNamespace(
        wants_advanced_draft_sampling=True,
        is_all_greedy_sample=False,
        advanced_sampling_mode="fused",
        dummy_slot_row=8,
        batch_slot_ids=torch.arange(8, device=device).flip(0),
        draft_probs=torch.zeros(9, 3, _VOCAB, device=device),
        draft_probs_last_dim=0,
    )


def _loop(worker, draft_model, md, spec, first_ids, first_hidden, draft_len=3):
    """The later passes as the built-in loop runs them: forward, LM head, draw, lengths + 1."""
    tokens, ids, hidden = [], first_ids, first_hidden
    for i in range(1, draft_len):
        inputs = {
            "input_ids": ids,
            "position_ids": None,
            "hidden_states": hidden,
            "attn_metadata": md,
            "spec_metadata": spec,
        }
        out, _ = worker._run_draft_forward(draft_model, inputs, spec, i)
        hidden = out[: md.num_seqs]
        logits = hidden @ draft_model.head
        ids = worker.sample_draft_tokens(logits, spec, md.num_seqs, draft_step=i)
        tokens.append(ids)
        md.kv_lens_cuda[: md.num_seqs] += 1
    return torch.stack(tokens, dim=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_replays_compute_the_eager_passes(monkeypatch):
    """Over steps of several request counts, the replayed passes give the eager tokens, draft
    probabilities and lengths; each pass's tokens survive the replays after it."""
    monkeypatch.setattr(Eagle3OneModelWorker, "_run_draft_forward", _eager_forward)
    monkeypatch.setattr(SpecWorkerBase, "sample_draft_tokens", _eager_sample)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    draft_model = SimpleNamespace(
        weight=torch.randn(_HIDDEN, _HIDDEN, device=device, generator=gen) / 8,
        head=torch.randn(_HIDDEN, _VOCAB, device=device, generator=gen),
    )
    graphed, eager = _worker(), _worker()
    spec_graph, spec_eager = _spec_metadata(device), _spec_metadata(device)
    lengths_graph = torch.randint(10, 100, (8,), device=device, generator=gen, dtype=torch.int32)
    lengths_eager = lengths_graph.clone()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step, rows in enumerate((3, 5, 3, 3, 5, 1, 3)):
            ids = torch.randint(0, _VOCAB, (rows,), device=device, generator=gen, dtype=torch.int32)
            hidden = torch.randn(rows, _HIDDEN, device=device, generator=gen)
            md_graph = SimpleNamespace(num_contexts=0, num_seqs=rows, kv_lens_cuda=lengths_graph)
            md_eager = SimpleNamespace(num_contexts=0, num_seqs=rows, kv_lens_cuda=lengths_eager)
            graphed._graph_passes = True
            spec_graph.draft_probs_last_dim = 0
            got = _loop(graphed, draft_model, md_graph, spec_graph, ids, hidden)
            want = _loop(eager, draft_model, md_eager, spec_eager, ids, hidden)
            torch.cuda.synchronize()
            assert torch.equal(got, want), f"step {step}, {rows} rows"
            assert torch.equal(lengths_graph, lengths_eager)
            assert torch.equal(spec_graph.draft_probs, spec_eager.draft_probs)
            assert spec_graph.draft_probs_last_dim == _VOCAB
    # One forward graph and one draw graph per pass, per request count.
    assert len(graphed._pass_graphs.graphs) == 3 * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_step_without_graph_passes_runs_the_built_in_passes(monkeypatch):
    calls = []

    def forward(self, draft_model, inputs, spec_metadata, step_idx):
        calls.append(step_idx)
        return inputs["hidden_states"], None

    monkeypatch.setattr(Eagle3OneModelWorker, "_run_draft_forward", forward)
    worker = _worker()
    hidden = torch.zeros(2, _HIDDEN, device="cuda")
    md = SimpleNamespace(num_contexts=0, num_seqs=2, kv_lens_cuda=torch.zeros(8, device="cuda"))
    inputs = {"input_ids": torch.zeros(2, dtype=torch.int32, device="cuda"), "hidden_states": hidden,
              "attn_metadata": md}  # fmt: skip
    for step_idx in (0, 1, 2):
        out, _ = worker._run_draft_forward(None, inputs, None, step_idx)
        assert out is hidden
    assert calls == [0, 1, 2]
    assert not worker._pass_graphs.graphs
