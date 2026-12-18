# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the drafter context hoist (gen lever ``drafter_ctx_hoist``, ``speculative/dflash.py``).

The real ``DFlashWorker`` path: ``_launch_ctx_hoist`` (side stream) then ``prepare_1st_drafter_inputs``, which joins
the hoist (``_join_ctx_hoist``) before the first use of its tensors, against the same worker state with the hoist
off (the in-line ``project_target_hidden`` + ``precompute_context_kv``). The drafter is a small stand-in whose
``project_target_hidden`` first spins the GPU for ~1 ms on the stream it runs on, so the side stream finishes long
after the main stream reached the join: a missing or misplaced wait reads unfinished K / V. The main stream also
spins after the launch, as acceptance would, and the stand-in's acceptance writes ``num_accepted`` only then.

Checked over several steps, eagerly and as a CUDA-graph replay of the hoisted step (new captured rows, new
acceptance and the arena state carried over between replays): the arena K / V, ``_ctx_len`` and every returned
input bitwise the hoist-off worker's; the hoisted path reads nothing acceptance writes (its inputs are the captured
rows, ``_batch_to_slot`` and the step-start ``_ctx_len``), which the post-launch acceptance writes would expose.

The same by construction (``DFlashWorker._forward_impl`` on a generation-only step, the only step the hoist takes).
The hoist reads: the captured rows (``spec_metadata.get_hidden_states``: the target forward's capture buffer),
``_batch_to_slot[0:num_gens]``, ``_ctx_len`` at those slots, the drafter's weights, norms and RoPE tables (through
``project_target_hidden`` / ``precompute_context_kv``, whose only tensor inputs are the projected rows and the
positions; neither reads an arena buffer). Every main-stream write between ``_launch_ctx_hoist`` and the join in
``prepare_1st_drafter_inputs``:
  1. ``_execute_guided_decoder_if_present``: the target logits (no guided decoder in the deployment);
  2. ``sample_and_accept_draft_tokens``: occurrence penalties on the target logits, the sampled target tokens, the
     accepted tokens and counts (fresh tensors), the occurrence counts, the RNG offsets, the draft-probability
     buffers of rejection sampling;
  3. ``update_mamba_states`` (Mamba cache managers only: not this model);
  4. ``_prepare_attn_metadata_for_dflash``: the attention metadata's saved seq-len fields;
  5. ``_prepare_kv_for_draft_forward``: ``attn_metadata.kv_lens_cuda`` (+1) and the worker's ``_kv_rewind_*`` fields;
  6. the ``num_contexts > 0`` block (``_store_prefill_context``, the ``_batch_to_slot`` copy): not run, the hoist
     requires ``num_contexts == 0``;
  7. ``prepare_1st_drafter_inputs`` before the join: fresh tensors only (the bonus tokens, ``ctx_len_now`` -- clamped in
     place, but it is the fresh sum, not ``_ctx_len`` --, the query / context positions, the noise embedding, cloned
     before its in-place write).
None of them is a hoist input. The writes to the hoist's inputs are elsewhere: the capture buffer by the target forward
(before the launch); ``_batch_to_slot`` by ``DFlashSpecMetadata.prepare`` (its H2D copy is enqueued on the main stream
before the forward, and the side stream waits for the main stream at the launch) / ``_assign_slot`` and the context-step
block above; ``_ctx_len`` by ``_ensure_spec_dec_state_restored`` (``SpecWorkerBase.forward``'s ``finally``: after the
previous step's ``_forward_impl``), the context-step stores, and ``prepare_1st_drafter_inputs``' commit (the
``_commit_context``: ``_ctx_len[slots] += num_accepted``, the dummy slot emptied) -- after the join, which the built-in
``prepare_1st_drafter_inputs`` makes when it hands the hoisted tensors to ``_store_step_context``; the drafter's weights
and RoPE tables at load. The arena K / V buffers are written only after the join and are not read by the hoist."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import dflash as _dflash

assert torch.cuda.is_available(), "the drafter context hoist test needs a CUDA device"

B, K, H, P, L, NKV, HD, SLOTS, COLS, MAXCTX = 4, 7, 64, 32, 2, 2, 8, 6, 96, 80
SPIN = 1_500_000  # cycles: ~1 ms on the side stream before its first kernel


class Drafter(torch.nn.Module):
    """Stand-in drafter: the two methods the hoist moves, deterministic and GPU-only."""

    def __init__(self):
        super().__init__()
        g = torch.Generator(device="cuda").manual_seed(3)
        fc = (torch.randn(P, H, generator=g, device="cuda") / 8).to(
            torch.bfloat16
        )  # BF16, as the drafter's fc
        self.fc = torch.nn.Parameter(fc, requires_grad=False)
        self.hidden_norm = torch.nn.Identity()
        self.wk = torch.randn(L, NKV * HD, P, generator=g, device="cuda") / 4
        self.wv = torch.randn(L, NKV * HD, P, generator=g, device="cuda") / 4
        embed = torch.nn.Embedding(1000, H, device="cuda")
        self.draft_model_full = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
        self.mask_token_id = 7

    def project_target_hidden(self, hs):
        torch.cuda._sleep(SPIN)  # on whatever stream runs it: the side stream under the hoist
        return torch.nn.functional.linear(hs, self.fc)

    def precompute_context_kv(self, proj, pos):
        rope = torch.cos(pos.float())[:, None, None, None]  # [n, 1, 1, 1] against [n, L, NKV, HD]
        k = torch.einsum("np,lkp->nlk", proj.float(), self.wk).reshape(-1, L, NKV, HD) * rope
        v = torch.einsum("np,lkp->nlk", proj.float(), self.wv).reshape(-1, L, NKV, HD)
        return k.to(proj.dtype), v.to(proj.dtype)


def make_worker(hoist: bool):
    w = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    w.spec_config = SimpleNamespace(max_draft_len=K)
    w._resolved_mask_token_id = 7
    w._compute_block_size = K + 1
    w._ctx_buf_inited = True
    w._ctx_len = torch.tensor([5, 9, 0, 3, 11, 0], dtype=torch.long, device="cuda")
    w._batch_to_slot = torch.tensor([4, 0, 3, 1, 5, 2], dtype=torch.long, device="cuda")
    w._dummy_slot = (
        SLOTS - 1
    )  # the built-in commit empties it every step (no step row is on it here)
    w._max_ctx = MAXCTX
    w._ctx_base = None
    w._ctx_block_tables = None
    w._ctx_keep = False
    w._ctx_paged = False
    w._ctx_off = None
    w._ctx_k_buf = torch.zeros(SLOTS, L, COLS, NKV, HD, dtype=torch.bfloat16, device="cuda")
    w._ctx_v_buf = torch.zeros_like(w._ctx_k_buf)
    w._ctx_kv_buf = None  # the paged pool (unused on the VANILLA path)
    w._ctx_page_table = None
    w._ctx_hoist = None
    w._hoist_wanted = hoist
    return w


class Step:
    """One generation-only step's inputs in static buffers (graph-replayable)."""

    def __init__(self):
        self.captured = torch.zeros(B * (K + 1), H, dtype=torch.bfloat16, device="cuda")
        self.accepted = torch.zeros(B, K + 1, dtype=torch.long, device="cuda")
        self.num_accepted = torch.zeros(B, dtype=torch.long, device="cuda")
        self.num_accepted_src = torch.zeros(B, dtype=torch.long, device="cuda")
        self.spec = SimpleNamespace(
            hidden_size=H, runtime_draft_len=K, get_hidden_states=lambda n: self.captured[:n]
        )
        self.attn = SimpleNamespace(
            num_contexts=0,
            num_seqs=B,
            num_ctx_tokens=0,
            _seq_lens_cuda=torch.zeros(B, dtype=torch.int32, device="cuda"),
            _seq_lens=torch.zeros(B, dtype=torch.int32),
        )

    def fill(self, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.captured.copy_(
            torch.randn(self.captured.shape, generator=g, device="cuda").to(torch.bfloat16)
        )
        self.accepted.copy_(torch.randint(10, 900, self.accepted.shape, generator=g, device="cuda"))
        self.num_accepted_src.copy_(torch.randint(1, K + 2, (B,), generator=g, device="cuda"))


def run_step(w, drafter, step):
    """The _forward_impl order for a generation-only step: hoist launch, acceptance (main stream, after a spin),
    then prepare_1st_drafter_inputs (which joins the hoist), then the trailing join."""
    if w._hoist_wanted:
        w._ctx_hoist = w._launch_ctx_hoist(drafter, step.spec, step.attn, B * (K + 1), 0, B)
        assert w._ctx_hoist is not None
    torch.cuda._sleep(SPIN // 4)  # sampling / acceptance on the main stream
    step.num_accepted.copy_(step.num_accepted_src)  # acceptance writes after the launch
    inputs = w.prepare_1st_drafter_inputs(
        input_ids=None,
        position_ids=None,
        hidden_states=None,
        accepted_tokens=step.accepted,
        num_accepted_tokens=step.num_accepted,
        attn_metadata=step.attn,
        spec_metadata=step.spec,
        draft_model=drafter,
        total_target_tokens=B * (K + 1),
    )
    w._join_ctx_hoist()
    return inputs


def snapshot(w, inputs):
    keys = ("noise_embedding", "query_positions", "num_ctx_per_req", "first_prev_tokens")
    return [w._ctx_k_buf.clone(), w._ctx_v_buf.clone(), w._ctx_len.clone()] + [
        inputs[k].clone() for k in keys
    ]


def same(a, b):
    return all(
        x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b)
    )


@pytest.fixture
def hoist_on(monkeypatch):
    monkeypatch.setattr(_dflash, "_DRAFT_CTX_HOIST_SOURCE", "test")


def test_the_hoist_applies_only_to_generation_only_steps(hoist_on, monkeypatch):
    w, d, s = make_worker(True), Drafter(), Step()
    assert (
        w._launch_ctx_hoist(d, s.spec, s.attn, B * (K + 1), 1, B - 1) is None
    )  # a context request in the step
    assert w._launch_ctx_hoist(d, s.spec, s.attn, B * (K + 1), 0, 0) is None
    no_features = SimpleNamespace(project_target_hidden=d.project_target_hidden)
    assert w._launch_ctx_hoist(no_features, s.spec, s.attn, B * (K + 1), 0, B) is None
    monkeypatch.setattr(_dflash, "_DRAFT_CTX_HOIST_SOURCE", "")
    assert w._launch_ctx_hoist(d, s.spec, s.attn, B * (K + 1), 0, B) is None  # off
    assert w._join_ctx_hoist() is None


def test_eager_steps_are_bitwise_the_in_line_path(hoist_on):
    d = Drafter()
    off, on = make_worker(False), make_worker(True)
    s_off, s_on = Step(), Step()
    for seed in range(5):
        s_off.fill(seed)
        s_on.fill(seed)
        a = snapshot(off, run_step(off, d, s_off))
        b = snapshot(on, run_step(on, d, s_on))
        torch.cuda.synchronize()
        assert same(a, b), f"step {seed}: the hoisted step differs from the in-line one"
        assert on._ctx_hoist is None


def test_a_graph_replayed_step_is_bitwise_the_in_line_path(hoist_on):
    d = Drafter()
    off, on = make_worker(False), make_worker(True)
    s_off, s_on = Step(), Step()
    s_on.fill(100)
    run_step(on, d, s_on)  # warm-up (eager), as before a capture
    s_off.fill(100)
    run_step(off, d, s_off)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            captured_inputs = run_step(on, d, s_on)
    torch.cuda.synchronize()
    # the capture itself executed nothing: restore the hoist-on worker to the hoist-off worker's state
    on._ctx_k_buf.copy_(off._ctx_k_buf)
    on._ctx_v_buf.copy_(off._ctx_v_buf)
    on._ctx_len.copy_(off._ctx_len)
    for seed in range(101, 106):
        s_off.fill(seed)
        s_on.fill(seed)
        a = snapshot(off, run_step(off, d, s_off))
        graph.replay()
        torch.cuda.synchronize()
        assert same(a, snapshot(on, captured_inputs)), (
            f"replay {seed}: differs from the in-line step"
        )
