# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The in-place windowed drafter arena drafts bit for bit like the shifted windowed arena.

``WindowArenaInplace`` (installed by a model target, e.g. the Muse Spark dep8 gen option
``drafter_arena_inplace``) keeps every generation slot's drafter window where it was written and
moves a per-slot column offset instead of shifting the window left every verify step; the drafter
reads the slot through a one-column-stride view. Two workers -- the shifted windowed arena and the
in-place one -- are driven through the same prefill chunks, verify steps (random accepted counts,
CUDA-graph padding entries on the dummy slot), slot evictions and re-admissions, eagerly and under
CUDA-graph capture/replay, with a real DFlash 2 drafter (``DFlashForCausalLM``, VANILLA attention =
flash_attn_with_kvcache). Every step's drafter hidden states of the real requests, the context
lengths and query positions handed to the drafter, and every live slot's logical window must be
equal bit for bit. Option A (disaggregated drafter state) capture / install moves the same logical
window either way.

``run_ab`` is also the harness of the real-shape run (5 layers, 64 / 8 heads of 128, window 2,048,
26 requests + 6 padding entries, runway 256).
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import dflash
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping


def _has_flash_attn():
    try:
        import flash_attn  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_flash_attn(),
    reason="the drafter's VANILLA attention needs CUDA + flash_attn",
)

TINY = dict(
    layers=2,
    heads=4,
    kv_heads=2,
    head_dim=128,
    hidden=64,
    inter=128,
    vocab=512,
    window=16,
    ncap=2,
    requests=3,
    padding=2,
    runway=5,
    prefill=(40, 23, 31),
    chunk=17,
    steps=60,
    graph_steps=40,
    evict_every=17,
)
REAL = dict(
    layers=5,
    heads=64,
    kv_heads=8,
    head_dim=128,
    hidden=256,
    inter=256,
    vocab=512,
    window=2048,
    ncap=5,
    requests=26,
    padding=6,
    runway=256,
    prefill=None,
    chunk=1024,
    steps=150,
    graph_steps=300,
    evict_every=97,
)


def _relocate_reference(k_buf, v_buf, slots, off, ncols, runway):
    """Host-side relocation (stand-in for a target op when none is given)."""
    seen = set()
    for slot, o, n in zip(slots.tolist(), off.tolist(), ncols.tolist()):
        if slot in seen:
            continue
        seen.add(slot)
        if o > runway and n > 0:
            for buf in (k_buf, v_buf):
                if buf is not None:
                    buf[slot, :, :n] = buf[slot, :, o : o + n].clone()


def _relocate_torch(k_buf, v_buf, slots, off, ncols, runway):
    """The same moves as fixed-shape device ops (no host read: CUDA-graph safe), one batch entry at a time."""
    region = k_buf.shape[2]
    cols = torch.arange(region, device=slots.device)
    zero = torch.zeros((), dtype=off.dtype, device=off.device)
    for b in range(slots.shape[0]):
        first = (slots[:b] != slots[b]).all()
        move = first & (off[b] > runway)
        src = (cols + torch.where(move, off[b], zero)).clamp(max=region - 1)
        live = cols < torch.where(move, ncols[b], zero)
        for buf in (k_buf, v_buf):
            if buf is None:
                continue
            index = slots[b : b + 1]
            row = buf.index_select(0, index)
            moved = row.index_select(2, src)
            keep = live.view(1, 1, -1, *([1] * (buf.dim() - 3)))
            buf.index_copy_(0, index, torch.where(keep, moved, row))


def build_drafter(cfg, seed=11):
    from transformers import Qwen3Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

    hidden, vocab, layers = cfg["hidden"], cfg["vocab"], cfg["layers"]
    config = Qwen3Config.from_dict(
        dict(
            architectures=["DFlash2DraftModel"],
            model_type="qwen3",
            is_causal=False,
            block_size=8,
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_attention_heads=cfg["heads"],
            num_key_value_heads=cfg["kv_heads"],
            head_dim=cfg["head_dim"],
            intermediate_size=cfg["inter"],
            hidden_act="silu",
            rms_norm_eps=1e-6,
            vocab_size=vocab,
            max_position_embeddings=1 << 20,
            rope_theta=500000.0,
            rope_scaling=None,
            attention_bias=False,
            torch_dtype="bfloat16",
            num_target_layers=cfg["ncap"] + 1,
            tie_word_embeddings=False,
            layer_types=["sliding_attention"] * layers,
            sliding_window=cfg["window"],
            use_sliding_window=True,
            dflash_config=dict(
                block_size=8,
                conv_group_size=16,
                conv_kernel_size=2,
                mask_token_id=vocab - 2,
                selector_rank=8,
                selector_top_k=4,
                target_layer_ids=list(range(cfg["ncap"])),
            ),
        )
    )
    model_config = ModelConfig(pretrained_config=config, attn_backend="TRTLLM")
    drafter = DFlashForCausalLM(model_config, dflash_attention_backend="VANILLA").to("cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g, device="cuda") * 0.05).to(torch.bfloat16)

    heads, kvh, hd, inter = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["inter"]
    groups = hidden // 16
    w = {
        "fc.weight": rnd(hidden, hidden * cfg["ncap"]),
        "hidden_norm.weight": rnd(hidden) + 1.0,
        "norm.weight": rnd(hidden) + 1.0,
        "candidate_selector.predecessor_codebook": rnd(vocab, 8),
        "candidate_selector.successor_codebook": rnd(vocab, 8),
        "candidate_selector.hidden_projection.weight": rnd(8, hidden),
    }
    for i in range(layers):
        p = f"layers.{i}."
        w[p + "self_attn.q_proj.weight"] = rnd(heads * hd, hidden)
        w[p + "self_attn.k_proj.weight"] = rnd(kvh * hd, hidden)
        w[p + "self_attn.v_proj.weight"] = rnd(kvh * hd, hidden)
        w[p + "self_attn.o_proj.weight"] = rnd(hidden, heads * hd)
        w[p + "self_attn.q_norm.weight"] = rnd(hd) + 1.0
        w[p + "self_attn.k_norm.weight"] = rnd(hd) + 1.0
        w[p + "input_layernorm.weight"] = rnd(hidden) + 1.0
        w[p + "post_attention_layernorm.weight"] = rnd(hidden) + 1.0
        w[p + "mlp.gate_proj.weight"] = rnd(inter, hidden)
        w[p + "mlp.up_proj.weight"] = rnd(inter, hidden)
        w[p + "mlp.down_proj.weight"] = rnd(hidden, inter)
        for name in ("attention_conv", "mlp_conv"):
            w[p + f"{name}.base_kernel"] = rnd(2, 2, hidden)
            w[p + f"{name}.kernel_projection.weight"] = rnd(2 * 2 * groups, hidden)
    drafter.load_weights(w)
    emb = drafter.draft_model_full.model.embed_tokens
    with torch.no_grad():
        emb.weight.copy_(rnd(*emb.weight.shape))
    return drafter


class _Spec(SimpleNamespace):
    def get_hidden_states(self, n):
        return self.captured[:n]


def _worker(drafter, cfg, inplace, relocate):
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7, attention_backend="VANILLA"), Mapping())
    old = dflash._WINDOW_ARENA_INPLACE
    try:
        dflash._WINDOW_ARENA_INPLACE = None
        if inplace:
            dflash.set_window_arena_inplace(relocate, cfg["runway"], "test")
        # As served: the graph batch (requests + padding entries) is at most max_batch_size.
        spec = _Spec(max_num_requests=cfg["requests"] + cfg["padding"])
        attn = SimpleNamespace(max_seq_len=1 << 18)
        w._lazy_init_ctx_buffers(drafter, spec, attn)
    finally:
        dflash._WINDOW_ARENA_INPLACE = old
    assert w._ctx_keep == cfg["window"], (w._ctx_keep, cfg["window"])
    assert (w._ctx_off is not None) == inplace
    return w


def _window(w, slot):
    """(K, V) of a slot's live logical window."""
    phys = int(w._ctx_len[slot] - w._ctx_base[slot])
    off = int(w._ctx_off[slot]) if w._ctx_off is not None else 0
    return w._ctx_k_buf[slot, :, off : off + phys], w._ctx_v_buf[slot, :, off : off + phys]


def _bits(t):
    return t.contiguous().view(torch.int16)


def _prefill(workers, drafter, cfg, rids, lengths, gen, chunk):
    """Context-only steps: every request in ``rids`` prefills ``lengths`` tokens in chunks."""
    hidden = cfg["hidden"] * cfg["ncap"]
    done = {r: 0 for r in rids}
    while any(done[r] < n for r, n in zip(rids, lengths)):
        batch = [
            (r, done[r], min(chunk, n - done[r])) for r, n in zip(rids, lengths) if done[r] < n
        ]
        total = sum(c for _, _, c in batch)
        captured = (torch.randn(total, hidden, generator=gen, device="cuda") * 0.5).to(
            torch.bfloat16
        )
        pos = torch.cat([torch.arange(s, s + c) for _, s, c in batch])
        spec = _Spec(
            captured=captured, request_ids=[r for r, _, _ in batch], host_position_ids=pos.tolist()
        )
        attn = SimpleNamespace(
            num_ctx_tokens=total,
            num_contexts=len(batch),
            _seq_lens=torch.tensor([c for _, _, c in batch], dtype=torch.int32),
        )
        for w in workers:
            w._store_prefill_context(drafter, spec, attn, pos.cuda(), total)
        for r, s, c in batch:
            done[r] = s + c


class _Step:
    """One verify step's static inputs and the worker's prepare + drafter forward on them."""

    def __init__(self, w, drafter, cfg, rids):
        self.w, self.d, self.cfg = w, drafter, cfg
        b = len(rids) + cfg["padding"]
        self.b = b
        self.acc_tok = torch.zeros(b, 8, dtype=torch.int32, device="cuda")
        self.acc_num = torch.ones(b, dtype=torch.int32, device="cuda")
        self.captured = torch.zeros(
            b * 8, cfg["hidden"] * cfg["ncap"], dtype=torch.bfloat16, device="cuda"
        )
        self.spec = _Spec(captured=self.captured, runtime_draft_len=7, hidden_size=cfg["hidden"])
        self.attn = SimpleNamespace(
            num_contexts=0,
            num_seqs=b,
            num_ctx_tokens=0,
            _seq_lens=torch.full((b,), 8, dtype=torch.int32),
            _seq_lens_cuda=torch.full((b,), 8, dtype=torch.int32, device="cuda"),
        )
        self.rebind(rids)

    def rebind(self, rids):
        mapping = [self.w._req_to_slot[r] for r in rids] + [self.w._dummy_slot] * self.cfg[
            "padding"
        ]
        self.w._batch_to_slot[: self.b].copy_(torch.tensor(mapping, dtype=torch.long))

    def __call__(self):
        inputs = self.w.prepare_1st_drafter_inputs(
            input_ids=None,
            position_ids=None,
            hidden_states=self.captured,
            accepted_tokens=self.acc_tok,
            num_accepted_tokens=self.acc_num,
            attn_metadata=self.attn,
            spec_metadata=self.spec,
            draft_model=self.d,
            total_target_tokens=self.b * 8,
        )
        out = self.d.dflash_forward(
            noise_embedding=inputs["noise_embedding"],
            query_positions=inputs["query_positions"],
            num_ctx_per_req=inputs["num_ctx_per_req"],
            ctx_k_cache=inputs["ctx_k_cache"],
            ctx_v_cache=inputs["ctx_v_cache"],
            ctx_cache_batch_idx=inputs["ctx_cache_batch_idx"],
            ctx_kv_cache=inputs["ctx_kv_cache"],
            ctx_page_table=inputs["ctx_page_table"],
        )
        return out, inputs["num_ctx_per_req"], inputs["query_positions"]


def run_ab(cfg, relocate=None, seed=5, log=print):
    """Drive the shifted and the in-place arena through the same steps; assert bitwise equality.

    Returns counts: verify steps compared (eager, graph), relocations seen, evictions, windows compared.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    relocate = relocate or _relocate_torch
    drafter = build_drafter(cfg)
    w_off = _worker(drafter, cfg, False, relocate)
    w_on = _worker(drafter, cfg, True, relocate)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n = cfg["requests"]
    rids = list(range(100, 100 + n))
    # The arena has requests + padding slots; park the spare ones so every eviction's slot is the
    # one the next admission gets (a recycled, moved slot).
    for w in (w_off, w_on):
        for k in range(cfg["padding"]):
            assert w._assign_slot(-1 - k) is not None
    lengths = (
        list(cfg["prefill"])
        if cfg["prefill"]
        else [rng.randint(cfg["window"] // 2, 2 * cfg["window"]) for _ in rids]
    )
    _prefill((w_off, w_on), drafter, cfg, rids, lengths, gen, cfg["chunk"])
    assert not w_off._free_slots and not w_on._free_slots
    steps = [_Step(w, drafter, cfg, rids) for w in (w_off, w_on)]
    stats = dict(eager=0, graph=0, relocations=0, evictions=0, windows=0)
    rows = n * 8
    next_rid = 1000

    def check_windows():
        for r in rids:
            s0, s1 = w_off._req_to_slot[r], w_on._req_to_slot[r]
            assert s0 == s1
            for a, b in zip(_window(w_off, s0), _window(w_on, s1)):
                assert a.shape == b.shape and torch.equal(_bits(a), _bits(b)), (
                    f"window of request {r}"
                )
            stats["windows"] += 1

    def draw():
        acc = torch.tensor([rng.randint(1, 8) for _ in range(steps[0].b)], dtype=torch.int32)
        tok = torch.randint(
            0, cfg["vocab"] - 2, (steps[0].b, 8), generator=gen, device="cuda", dtype=torch.int32
        )
        cap = (
            torch.randn(steps[0].b * 8, cfg["hidden"] * cfg["ncap"], generator=gen, device="cuda")
            * 0.5
        ).to(torch.bfloat16)
        for st in steps:
            st.acc_num.copy_(acc)
            st.acc_tok.copy_(tok)
            st.captured.copy_(cap)

    def compare(results, kind):
        (o0, c0, q0), (o1, c1, q1) = results
        assert torch.equal(c0[:n], c1[:n]) and torch.equal(q0[:n], q1[:n]), (
            f"{kind}: lengths/positions"
        )
        assert torch.equal(_bits(o0[:rows]), _bits(o1[:rows])), (
            f"{kind}: drafter hidden states differ"
        )
        stats[kind] += 1

    def evict_and_admit(step_idx):
        nonlocal next_rid
        victim = rids[step_idx % n]
        for w in (w_off, w_on):
            slot = w._req_to_slot.pop(victim)
            w._req_ctx_pos.pop(victim, None)
            w._free_slots.append(slot)
            w._write_ctx_len({slot: 0})
        rids[rids.index(victim)] = next_rid
        _prefill(
            (w_off, w_on),
            drafter,
            cfg,
            [next_rid],
            [rng.randint(cfg["window"] // 2, 2 * cfg["window"])],
            gen,
            cfg["chunk"],
        )
        next_rid += 1
        for st in steps:
            st.rebind(rids)
        stats["evictions"] += 1

    def count_relocations(before):
        after = w_on._ctx_off.clone()
        stats["relocations"] += int(((before > 0) & (after == 0)).sum())

    for i in range(cfg["steps"]):
        draw()
        before = w_on._ctx_off.clone()
        compare([st() for st in steps], "eager")
        count_relocations(before)
        if i % 5 == 0:
            check_windows()
        if cfg["evict_every"] and i % cfg["evict_every"] == cfg["evict_every"] - 1:
            evict_and_admit(i)
    torch.cuda.synchronize()
    # CUDA graphs: capture one verify step per worker (as the served decode graphs do), replay.
    # One warm-up step on a side stream first (both workers, compared like the eager steps).
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        draw()
        compare([st() for st in steps], "eager")
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graphs, outs = [], []
    for st in steps:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs.append(st())
        torch.cuda.synchronize()
        graphs.append(g)
    for i in range(cfg["graph_steps"]):
        draw()
        before = w_on._ctx_off.clone()
        for g in graphs:
            g.replay()
        torch.cuda.synchronize()
        compare(outs, "graph")
        count_relocations(before)
        if i % 10 == 0:
            check_windows()
    check_windows()
    if cfg.get("time_replays"):
        # Device time of one verify step's prepare + drafter forward, shifted vs in place (graph replays).
        for name, g in zip(("ms_shifted", "ms_inplace"), graphs):
            trials = []
            for _ in range(7):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(20):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                trials.append(e0.elapsed_time(e1) / 20)
            stats[name] = sorted(trials)[3]
    log(f"arena in-place A/B: {stats}")
    assert stats["relocations"] > 0, "no slot relocated: the relocation path was not exercised"
    return stats


def test_inplace_arena_drafts_bitwise_like_the_shifted_arena(monkeypatch):
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    stats = run_ab(TINY)
    assert (
        stats["eager"] == TINY["steps"] + 1
        and stats["graph"] == TINY["graph_steps"]
        and stats["evictions"] >= 2
    )


def test_inplace_arena_with_the_dep8_relocation_op(monkeypatch):
    """The same A/B with the Muse Spark dep8 target's relocation kernel (when the target ships)."""
    try:
        from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.arena_relocate import (  # noqa: E501
            arena_relocate,
        )
    except ImportError:
        pytest.skip("the dep8 target's arena_relocate op is not installed")
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("the dep8 op is sm_107")
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    run_ab(TINY, relocate=arena_relocate)


def test_option_a_moves_the_logical_window_either_way(monkeypatch):
    """Context staging and generation install address the logical window [0, capacity) of a slot whose
    offset is 0, so a context server and a generation server may run the switch independently."""
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    L, cap, nkv, hd, runway, slots = 2, 40, 2, 16, 7, 4
    g = torch.Generator(device="cuda").manual_seed(3)

    def worker(inplace):
        w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
        region = cap + (runway if inplace else 0)
        w._ctx_k_buf = torch.randn(slots, L, region, nkv, hd, generator=g, device="cuda").to(
            torch.bfloat16
        )
        w._ctx_v_buf = torch.randn(slots, L, region, nkv, hd, generator=g, device="cuda").to(
            torch.bfloat16
        )
        w._ctx_len = torch.zeros(slots, dtype=torch.long, device="cuda")
        w._ctx_base = torch.zeros(slots, dtype=torch.long, device="cuda")
        w._ctx_len_host, w._ctx_base_host = [0] * slots, [0] * slots
        w._ctx_keep, w._ctx_cols, w._ctx_buf_inited = 32, cap, True
        if inplace:
            hook = dflash.WindowArenaInplace(_relocate_reference, runway, "test")
            w._init_ctx_inplace(hook, slots, L, cap, region, nkv, hd)
        return w

    for ctx_inplace, gen_inplace in ((True, False), (False, True), (True, True)):
        ctx_w, gen_w = worker(ctx_inplace), worker(gen_inplace)
        st = dflash.DFlashDisaggState()
        st.attach(lambda ptr, nbytes: None)
        assert st.ensure_pool(L, cap, nkv, hd, torch.bfloat16, default_slots=2)
        ctx_w._ctx_len_host[1], ctx_w._ctx_base_host[1] = 1000, 968
        st.capture(ctx_w, 7, 1)
        st._gen_pending[9] = (st._ctx_by_req[7][0], 7)
        assert st.install(gen_w, 9, 2) is True
        torch.cuda.synchronize()
        for a, b in ((ctx_w._ctx_k_buf, gen_w._ctx_k_buf), (ctx_w._ctx_v_buf, gen_w._ctx_v_buf)):
            assert torch.equal(_bits(b[2, :, :cap]), _bits(a[1, :, :cap])), (
                ctx_inplace,
                gen_inplace,
            )
        assert gen_w._ctx_len_host[2] == 1000 and gen_w._ctx_base_host[2] == 968
        if gen_inplace:
            assert int(gen_w._ctx_off[2]) == 0


def test_a_reset_slot_starts_its_window_at_column_zero(monkeypatch):
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
    w._ctx_len = torch.tensor([5, 9, 7], dtype=torch.long, device="cuda")
    w._ctx_base = torch.zeros(3, dtype=torch.long, device="cuda")
    w._ctx_off = torch.tensor([3, 4, 6], dtype=torch.long, device="cuda")
    w._ctx_len_host, w._ctx_base_host = [5, 9, 7], [0, 0, 0]
    w._write_ctx_len({0: 0, 2: 11})
    assert w._ctx_off.tolist() == [0, 4, 6]
    assert w._ctx_len.tolist() == [0, 9, 11]


def test_the_dummy_slot_is_emptied_with_its_window_offset(monkeypatch):
    """_advance_ctx_len empties the dummy slot (CUDA-graph padding, attention-DP dummies) after every add; in
    place its window offset is part of "empty", as for a slot reset to length 0, so the next step's padding rows
    store from column 0 and the window advance sees (0, 0, 0)."""
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
    w._ctx_len = torch.tensor([50, 9, 12], dtype=torch.long, device="cuda")
    w._ctx_base = torch.tensor([20, 0, 4], dtype=torch.long, device="cuda")
    w._ctx_off = torch.tensor([5, 0, 3], dtype=torch.long, device="cuda")
    w._dummy_slot, w._max_ctx = 2, 1000
    w._advance_ctx_len(
        torch.tensor([0, 2, 2], device="cuda"), torch.tensor([3, 4, 4], device="cuda")
    )
    torch.cuda.synchronize()
    assert w._ctx_len.tolist() == [53, 9, 0]
    assert w._ctx_base.tolist() == [20, 0, 0] and w._ctx_off.tolist() == [5, 0, 0]


def test_settle_advances_the_window_in_place(monkeypatch):
    """_settle_context compacts a windowed dense arena; in place it advances the window offset instead (the
    same base update) and relocates only past the runway."""
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    L, cols, nkv, hd, runway, slots_n = 2, 12, 1, 8, 3, 3
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
    w._ctx_k_buf = torch.zeros(
        slots_n, L, cols + runway, nkv, hd, dtype=torch.bfloat16, device="cuda"
    )
    w._ctx_v_buf = torch.zeros_like(w._ctx_k_buf)
    w._ctx_len = torch.tensor([14, 9, 0], dtype=torch.long, device="cuda")
    w._ctx_base = torch.tensor([0, 0, 0], dtype=torch.long, device="cuda")
    w._ctx_len_host, w._ctx_base_host = [14, 9, 0], [0, 0, 0]
    w._ctx_keep, w._ctx_paged, w._ctx_block_tables, w._dummy_slot = 10, False, None, 2
    moves = []

    def relocate(k_buf, v_buf, slots, off, ncols, rw):
        moves.append((slots.tolist(), off.tolist(), ncols.tolist()))
        _relocate_reference(k_buf, v_buf, slots, off, ncols, rw)

    w._init_ctx_inplace(
        dflash.WindowArenaInplace(relocate, runway, "test"),
        slots_n,
        L,
        cols,
        cols + runway,
        nkv,
        hd,
    )
    moves.clear()  # the init's no-op build launch
    monkeypatch.setattr(
        w, "_compact_ctx_window", lambda slots: pytest.fail("in place never compacts")
    )
    slots = torch.tensor([0, 1], device="cuda")
    num_ctx = w._settle_context(slots, torch.arange(2, device="cuda"))
    torch.cuda.synchronize()
    assert w._ctx_base.tolist() == [4, 0, 0] and w._ctx_off.tolist() == [
        0,
        0,
        0,
    ]  # 4 > runway: relocated to 0
    assert moves == [([0, 1], [4, 0], [10, 9])]
    assert num_ctx.tolist() == [10, 9]
    inputs = w._drafter_inputs(None, None, num_ctx, slots, None, None)
    assert inputs["ctx_k_cache"] is w._ctx_k_view and inputs["ctx_v_cache"] is w._ctx_v_view
    assert inputs["ctx_cache_batch_idx"].tolist() == [0, L * (cols + runway)]
