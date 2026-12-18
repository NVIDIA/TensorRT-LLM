# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rs_slot_chain (TRTLLM_RS_SLOT_CHAIN): the rejection kernel reading slot rows in place is bitwise the stock
gather + flashinfer chain_speculative_sampling, and the gate falls back to the gather where it must."""

import pytest
import torch

from tensorrt_llm._torch.speculative import rs_slot_chain as rsc


def _buf(slots=9, k=7, vocab=4096, device="cpu"):
    return torch.zeros(slots, k, vocab, dtype=torch.float32, device=device)


@pytest.mark.parametrize(
    "env,ragged,stored,target,draft_len,expect",
    [
        ("1", False, 4096, 4096, 7, True),
        ("0", False, 4096, 4096, 7, False),  # off by default / when off
        ("1", True, 4096, 4096, 7, False),  # ragged verification keeps the gather
        ("1", False, 2048, 4096, 7, False),  # d2t (draft vocab != target vocab) keeps the gather
        ("1", False, 4096, 4096, 8, False),  # longer than the buffer
    ],
)
def test_usable_gate(monkeypatch, env, ragged, stored, target, draft_len, expect):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA tensors")
    monkeypatch.setenv(rsc.ENV, env)
    buf = _buf(device="cuda")
    slots = torch.arange(3, dtype=torch.int64, device="cuda")
    assert rsc.usable(buf, slots, draft_len, stored, target, ragged) is expect


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("vocab", [4096, 202048])
def test_bitwise_vs_stock(monkeypatch, vocab):
    flashinfer = pytest.importorskip("flashinfer")
    monkeypatch.setenv(rsc.ENV, "1")
    dev = "cuda"
    b, k, s = 27, 7, 33
    g = torch.Generator(device=dev).manual_seed(5)
    buf = torch.softmax(torch.randn(s, k, vocab, device=dev, generator=g) * 3, dim=-1)
    for i in range(12):
        slots = torch.randperm(s - 1, device=dev, generator=g)[:b].to(torch.int64)
        draft = buf[slots, :k, :]
        ids = (
            torch.multinomial(draft.reshape(-1, vocab), 1, generator=g)
            .reshape(b, k)
            .to(torch.int32)
        )
        mix = [0.0, 0.5, 0.9, 1.0][i % 4]
        rnd = torch.softmax(torch.randn(b, k + 1, vocab, device=dev, generator=g) * 3, dim=-1)
        tgt = rnd.clone()
        tgt[:, :k] = mix * draft + (1 - mix) * rnd[:, :k]
        seed = torch.randint(0, 2**62, (1,), device=dev, generator=g, dtype=torch.int64)
        off = torch.randint(0, 2**20, (1,), device=dev, generator=g, dtype=torch.int64)
        acc = torch.zeros(b, dtype=torch.int32, device=dev)
        emi = torch.zeros(b, dtype=torch.int32, device=dev)
        o_ref, _, e_ref = flashinfer.sampling.chain_speculative_sampling(
            draft,
            ids,
            tgt,
            maybe_output_accepted_token_num=acc,
            maybe_output_emitted_draft_token_num=emi,
            deterministic=True,
            generator=None,
            seed=seed,
            offset=off,
        )
        o_new, e_new = rsc.rejection_sampling_slots(
            rsc.SlotRows(buf, slots, k), ids, tgt, True, seed, off
        )
        assert torch.equal(o_ref, o_new), f"trial {i}: token ids differ"
        assert torch.equal(e_ref + 1, e_new), f"trial {i}: emitted counts differ"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_graph_replay_reads_current_slots(monkeypatch):
    """Captured once, replayed with new slot ids / drafts written into the captured tensors: matches stock."""
    flashinfer = pytest.importorskip("flashinfer")
    monkeypatch.setenv(rsc.ENV, "1")
    dev, b, k, s, vocab = "cuda", 8, 7, 17, 4096
    g = torch.Generator(device=dev).manual_seed(9)
    buf = torch.softmax(torch.randn(s, k, vocab, device=dev, generator=g) * 3, dim=-1)
    slots = torch.zeros(b, dtype=torch.int64, device=dev)
    ids = torch.zeros(b, k, dtype=torch.int32, device=dev)
    tgt = torch.zeros(b, k + 1, vocab, device=dev)
    seed = torch.zeros(1, dtype=torch.int64, device=dev)
    off = torch.zeros(1, dtype=torch.int64, device=dev)
    rsc.prepare()
    outs = {}

    def run():
        outs["o"], outs["e"] = rsc.rejection_sampling_slots(
            rsc.SlotRows(buf, slots, k), ids, tgt, True, seed, off
        )

    run()
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        run()
    for i in range(4):
        slots.copy_(torch.randperm(s - 1, device=dev, generator=g)[:b])
        ids.copy_(
            torch.multinomial(buf[slots, :k, :].reshape(-1, vocab), 1, generator=g).reshape(b, k)
        )
        tgt.copy_(torch.softmax(torch.randn(b, k + 1, vocab, device=dev, generator=g) * 3, dim=-1))
        tgt[:, :k] = 0.5 * tgt[:, :k] + 0.5 * buf[slots, :k, :]
        seed.fill_(1234 + i)
        off.fill_(77 * i)
        gph.replay()
        o_ref, _, e_ref = flashinfer.sampling.chain_speculative_sampling(
            buf[slots, :k, :], ids, tgt, deterministic=True, generator=None, seed=seed, offset=off
        )
        torch.cuda.synchronize()
        assert torch.equal(o_ref, outs["o"]) and torch.equal(e_ref + 1, outs["e"]), f"replay {i}"
