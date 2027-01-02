# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Encoder recovery (stock's CED replay) on the dep, tep8 and dep16 targets, as the dep2 target and stock apply it.

With block reuse a context request whose Encoder pages were not kept gets an `EncoderReplay`: its chunk starts at the
replay start and its rows below the replay's Global end are historical. The core reads the plans of the engine's
`context_requests` before the forward and consumes them only after it succeeds (stock's
`DeepseekV41ForCausalLM.forward`); a context step's Encoder SWA reads start at the recovery floor; the historical rows
publish no GLOBAL / INDEX rows (stock compresses each owner from `hist_end - hist_end % ratio` on,
`CSA2TrtllmMetadata._prepare_owner_tables`); and `on_step` seeds a new request's Engram look-back before the replay
start. Before this the targets planned only the Decoder pass: historical rows rewrote the reused GLOBAL rows, the
Encoder read below its floor, and the unconsumed plan failed the next chunk's `prepare_context_replay` check.

The owners compress only each request's live suffix, so the historical rows also write no compressor state: their
pages can be retired."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_history_slots import (
    EngramHistorySlots,
)
from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderCheckpoint, EncoderReplay

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="imports the target (CUDA build)"
)
_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
TARGETS = {
    "dep": "flash_nvfp4__sm_103__dep",
    "tep8_moe_tp4_ep2": "flash_nvfp4__sm_103__tep8_moe_tp4_ep2",
    "dep16": "flash_nvfp4__sm_107__dep16",
}
DEV = "cuda"


def _modules(target):
    base = f"{_PKG}.{TARGETS[target]}"
    return importlib.import_module(f"{base}.modeling"), importlib.import_module(f"{base}.attention")


def _requests():
    replay = EncoderReplay(request_id=7, cache_identity=1, global_end=40, start=8)
    checkpoint = EncoderCheckpoint(request_id=8, cache_identity=2, global_end=512)
    return [
        NS(py_request_id=7, py_ced_replay=replay),
        NS(py_request_id=8, py_ced_replay=checkpoint),
    ]


def _core(mod, fail=False):
    """The real core's `forward` (its recovery bookkeeping) around a stub body that records what it ran with."""
    core = object.__new__(mod.ModelingV2Core)
    nn.Module.__init__(core)
    core._recovery, core._recovery_logged, core.seen = None, False, []

    def body(attn_metadata, input_ids, position_ids, inputs_embeds, lora_params, **kwargs):
        core.seen.append((core._recovery, dict(kwargs)))
        if fail:
            raise RuntimeError("forward failed")
        return torch.zeros(1)

    core._forward = body
    return core


@pytest.mark.parametrize("target", TARGETS)
def test_the_replay_is_read_before_the_body_and_consumed_after_it(target):
    mod, _ = _modules(target)
    core, reqs = _core(mod), _requests()
    core(NS(seq_lens=[40, 208]), input_ids=torch.zeros(4, dtype=torch.int32), context_requests=reqs)
    ((recovery, kwargs),) = core.seen
    assert recovery == (
        [40, 0],
        [8, 0],
    )  # the replay's Global end and floor (its start), per request row
    assert (
        kwargs["context_requests"] is reqs
    )  # the replay plan of the Decoder pass still reads them
    assert core._recovery is None
    assert reqs[0].py_ced_replay.consumed and reqs[0].py_ced_replay.num_tokens == 0


@pytest.mark.parametrize("target", TARGETS)
def test_a_failed_forward_leaves_the_replay_pending(target):
    mod, _ = _modules(target)
    core, reqs = _core(mod, fail=True), _requests()
    with pytest.raises(RuntimeError):
        core(
            NS(seq_lens=[40, 208]),
            input_ids=torch.zeros(4, dtype=torch.int32),
            context_requests=reqs,
        )
    assert core._recovery is None
    assert not reqs[0].py_ced_replay.consumed and reqs[0].py_ced_replay.num_tokens == 32


@pytest.mark.parametrize("target", TARGETS)
def test_the_context_step_reads_from_the_recovery_floor_and_knows_the_global_end(target):
    """dep and dep16 build the floor per row in `PrefillTarget.forward`; tep8 per request in `_step_ctx`. None carries
    one without a recovery, nor on a generation step."""
    mod, att = _modules(target)
    pos = torch.tensor([8, 9, 10, 100, 101], dtype=torch.int32, device=DEV)
    rid = torch.tensor([0, 0, 0, 1, 1], device=DEV)
    if target in ("dep", "dep16"):
        seen = []
        step = NS(capturing=False, positions=pos, bounds=[(0, 3), (3, 5)], tok_req=rid)
        core = NS(
            _recovery=([10, 0], [8, 0]),
            _step_ctx=lambda step, md, segs, paged: att.StepCtx(pos=pos, rid=rid, cs=None, ce=None, segs=segs,
                                                                 kvm=None, rope=None, nreq=2),
            _run_layers=lambda step, ctx, md, ids, **kw: seen.append(ctx),
        )  # fmt: skip
        mod.PrefillTarget().forward(core, step, NS(), None)
        assert seen[0].floor.tolist() == [8, 8, 8, 0, 0] and seen[0].hist_end == [10, 0]
        core._recovery = None
        mod.PrefillTarget().forward(core, step, NS(), None)
        assert seen[1].floor is None and seen[1].hist_end is None
        return
    step = NS(
        positions=pos, tok_req=rid, cs=None, ce=None, nreq=2, uniform=False, bounds=[(0, 3), (3, 5)]
    )
    core = NS(_recovery=([10, 0], [8, 0]), rope=None, cfg=NS(num_hidden_layers=2))
    md = NS(
        kv_cache_manager=None, kv_cache_block_offsets=torch.zeros(2, 2, 2, 4, dtype=torch.int32)
    )
    ctx = mod.ModelingV2Core._step_ctx(core, step, md, segs=[], paged=False)
    assert ctx.floor.tolist() == [8, 0] and ctx.hist_end == [10, 0]  # per request, on the host
    assert ctx.floor.dtype == torch.int64
    paged = mod.ModelingV2Core._step_ctx(core, step, md, segs=[], paged=True)
    assert paged.floor is None and paged.hist_end is None  # generation steps carry no recovery
    core._recovery = None
    plain = mod.ModelingV2Core._step_ctx(core, step, md, segs=[], paged=False)
    assert plain.floor is None and plain.hist_end is None


def _engine_slots(starts, lengths, ratio, pages, page_size):
    """The engine's owner slots and compressed batch (`CSA2TrtllmMetadata._refresh_owner_slots`)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    n, nreq = int(lengths.sum()), lengths.numel()
    slots, first = (
        torch.empty(n, dtype=torch.int64, device=DEV),
        torch.empty(n, dtype=torch.int32, device=DEV),
    )
    batch = tuple(torch.empty(k, dtype=torch.int32, device=DEV) for k in (nreq, nreq, nreq + 1))
    CSA2TrtllmMetadata._refresh_owner_slots(
        starts, lengths, torch.zeros_like(starts), ratio, page_size, pages, slots, first, *batch
    )
    cu = batch[2] if ratio == 2 else torch.cat([lengths.new_zeros(1), lengths.cumsum(0).int()])
    return slots, first, cu


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("hist_end", [(40, 0, 77), (41, 3, 64)])
def test_replay_owner_plan_is_stocks(
    target: str, ratio: int, hist_end: tuple[int, int, int]
) -> None:
    """An Encoder replay's owner compresses from `prefix - prefix % ratio` on, as stock's owner tables do.

    The narrowed plan then has stock's GLOBAL slots, first positions and compression batch.
    """
    _, att = _modules(target)
    page_size = 128 // ratio
    starts = [8, 0, 60]  # each chunk starts at its replay start
    lengths = [45, 12, 41]
    ends = [s + k for s, k in zip(starts, lengths)]
    pages = torch.arange(3 * 8, dtype=torch.int32, device=DEV).view(3, 8).flip(1).contiguous()
    segs, t0 = [], 0
    for r, (k, e) in enumerate(zip(lengths, ends)):
        segs.append((t0, t0 + k, r, e))
        t0 += k
    ctx = NS(
        pos=torch.zeros(t0, dtype=torch.int32, device=DEV),
        segs=segs,
        nreq=3,
        cache={("t", 3, att.GLOBAL): pages},
    )
    slices = att._replay_sources(segs, list(hist_end), ratio)
    plan = att._context_owner_plan(ctx, [3], {3: ratio}, slices)
    # stock's encoder-replay owner geometry: source starts at max(start, prefix - prefix % ratio)
    owner_starts = [
        s if p == 0 else min(e, max(s, p - p % ratio)) for s, e, p in zip(starts, ends, hist_end)
    ]
    assert [s.stop - s.start for s in slices] == [e - s for s, e in zip(owner_starts, ends)]
    assert all(s.stop == t1 for s, (_, t1, _, _) in zip(slices, segs))
    owner_starts = torch.tensor(owner_starts, dtype=torch.int32, device=DEV)
    owner_lengths = torch.tensor(ends, dtype=torch.int32, device=DEV) - owner_starts
    slots, first, cu = _engine_slots(owner_starts, owner_lengths, ratio, pages, page_size)
    got = plan["owners"][3]
    outputs = int(cu[-1])
    assert torch.equal(got[1][:outputs], slots[:outputs])
    assert torch.equal(got[2][:outputs], first[:outputs])
    if ratio == 2:
        assert torch.equal(got[7], cu)
    assert plan["lengths"].tolist() == owner_lengths.tolist() and plan["ends"].tolist() == ends


class _Core(NS):
    hist = property(lambda self: self.engram_slots.hist)
    req_slot = property(lambda self: self.engram_slots.req_slot)


@pytest.mark.parametrize("target", TARGETS)
def test_on_step_seeds_the_look_back_before_the_replay_start(target):
    mod, _ = _modules(target)
    vocab = 64
    core = _Core(
        engram_slots=EngramHistorySlots(mod._RING, -7, mod._MAX_REQS, DEV),
        cfg=NS(engram_max_ngram_size=3), _prev_reqs=0, _prev_ids=None, _staging={},
        engram_hash=NS(token_map=torch.arange(vocab, device=DEV, dtype=torch.int64) * 3),
        _host_token_map=None,
    )  # fmt: skip
    tokens = [(7 * i + 1) % vocab for i in range(64)]
    ranges = []
    req = NS(py_request_id=11, is_context_init_state=True, context_current_position=40,
             py_ced_replay=EncoderReplay(request_id=11, cache_identity=1, global_end=40, start=24),
             get_tokens_range=lambda beam, a, b: ranges.append((a, b)) or tokens[a:b])  # fmt: skip
    mod.ModelingV2Core.on_step(core, NS(context_requests=[req], generation_requests=[]), None)
    torch.cuda.synchronize()
    assert ranges == [(22, 24)]  # the step's first position is the replay start, 24
    slot = core.engram_slots.row_of(11)
    assert [int(core.hist[slot, p % mod._RING]) for p in (22, 23)] == [
        tokens[22] * 3,
        tokens[23] * 3,
    ]
