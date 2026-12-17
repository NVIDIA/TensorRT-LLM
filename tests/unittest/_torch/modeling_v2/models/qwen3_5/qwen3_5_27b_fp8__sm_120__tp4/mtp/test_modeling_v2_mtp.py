# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the MTP drafter layer and head (TP4 per-rank geometry).

The layer runs random FP8 weights through its real ops over a real paged bf16 KV pool, as one
context pass (12 tokens), one MTP-3 verify pass (4 rows) and one decode pass (1 row) of the same
sequence. The reference runs the same sequence in one shot with torch for everything but the FP8
GEMM (the op itself): norms, qk-norm + mRoPE, causal attention, gate, SwiGLU, the row-parallel fc
and the sums of the TP reductions, which the test performs by driving the four ranks' pass
generators in lockstep on one GPU."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import mtp as M
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.attention.attention_bf16 import (
    AttentionBatch,
    attention_bf16,
    make_spec_decode_params,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.attention.qkv_gemma_rmsnorm_rope_gate import (  # noqa: E501
    qkv_gemma_rmsnorm_rope_gate,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm import (
    fp8_block_scale_mm as fp8mm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.norm.gemma_add_rmsnorm import (
    gemma_add_rmsnorm,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

H, V = 5120, 1024  # hidden; a small vocabulary (the gather and head are vocabulary-size generic)
HQ, HKV, D, ROT, SECTION = 6, 1, 256, 64, (11, 11, 10)
INTER, EPS, TPB = 4352, 1e-6, 32
N_CTX, N_VER, N_DEC = 12, 4, 1
# Relative RMS of the final hidden state vs the reference. The two differ by bf16-level attention
# noise (0.5% after the attention block), which the MLP's FP8 activation quantization (3 mantissa
# bits, a discontinuous rounding) turns into a few percent; a wiring error (gate, residual, norm
# weight, fc chunk, a missing reduction) is far larger.
TOL = 0.06
N_ALL = N_CTX + N_VER + N_DEC
MAX_SEQS, NUM_PAGES, MAX_BLOCKS = 4, 8, 4


def _cos_sin(n_pos):
    j = torch.arange(ROT // 2, dtype=torch.float32, device="cuda")
    ang = (
        torch.arange(n_pos, dtype=torch.float32, device="cuda")[:, None]
        * (1e7 ** (-2 * j / ROT))[None]
    )
    return torch.stack([ang.cos(), ang.sin()], dim=1).contiguous()  # [P, 2, ROT/2]


def _fp8_weight(n, k, gen, scale=0.03):
    w = torch.randn(n, k, generator=gen, device="cuda") * scale
    blocks = w.view(n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    grid = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / grid[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(n, k)
    return q, fp8mm.kernel_scale(q, grid)


def _bf16(shape, gen, scale=1.0):
    return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(torch.bfloat16)


def _replicated(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "embed_tokens.weight": _bf16((V, H), g, 0.5),
        "mtp.fc.weight": _bf16((H, 2 * H), g, 0.02),
        "mtp.pre_fc_norm_embedding.weight": _bf16((H,), g, 0.1),
        "mtp.pre_fc_norm_hidden.weight": _bf16((H,), g, 0.1),
        "mtp.norm.weight": _bf16((H,), g, 0.1),
        "mtp.layers.0.input_layernorm.weight": _bf16((H,), g, 0.1),
        "mtp.layers.0.post_attention_layernorm.weight": _bf16((H,), g, 0.1),
        "mtp.layers.0.self_attn.q_norm.weight": _bf16((D,), g, 0.1),
        "mtp.layers.0.self_attn.k_norm.weight": _bf16((D,), g, 0.1),
    }


def _rank_weights(rank, shared, tp=1):
    """The tensors of one rank of a ``tp``-way group: the replicated ones as they are, the embedding table as the
    rank's vocabulary shard (the whole table for ``tp=1``)."""
    g = torch.Generator(device="cuda").manual_seed(100 + rank)
    w = dict(shared)
    rows = V // tp
    w["embed_tokens.weight"] = shared["embed_tokens.weight"][rank * rows : (rank + 1) * rows]
    p = "mtp.layers.0"
    for name, (n, k) in {
        f"{p}.self_attn.qkv_proj": ((2 * HQ + 2 * HKV) * D, H),
        f"{p}.self_attn.o_proj": (H, HQ * D),
        f"{p}.mlp.gate_up": (2 * INTER, H),
        f"{p}.mlp.down": (H, INTER),
    }.items():
        w[f"{name}.weight"], w[f"{name}.weight_scale"] = _fp8_weight(n, k, g)
    w["lm_head.weight"] = _bf16((V // 4, H), g, 0.05)
    return w


class RankEnv:
    """One rank's paged bf16 KV pool (one sequence) and the step metadata of each pass."""

    def __init__(self):
        self.pool = torch.zeros(NUM_PAGES, 2, HKV, TPB, D, dtype=torch.bfloat16, device="cuda")
        self.pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
        self.pool_pointers[0, 0] = self.pool.data_ptr()
        self.pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
        self.block_offsets = torch.zeros(
            1, MAX_SEQS, 2, MAX_BLOCKS, dtype=torch.int32, device="cuda"
        )
        for j in range(MAX_BLOCKS):
            self.block_offsets[0, 0, 0, j] = 2 * j
            self.block_offsets[0, 0, 1, j] = 2 * j + 1
        self.workspace = torch.empty(0, dtype=torch.int8, device="cuda")

    def step(self, cached, new, context):
        total = cached + new
        kv = torch.tensor([total], dtype=torch.int32)
        ctx_len = torch.tensor([new if context else N_CTX], dtype=torch.int32)
        batch = AttentionBatch(
            kv_lens=kv.cuda(),
            host_kv_lens=kv,
            host_total_kv_lens=torch.tensor(
                [total, 0] if context else [0, total], dtype=torch.int32
            ),
            context_lengths=ctx_len.cuda(),
            host_context_lengths=ctx_len,
            request_types=torch.tensor([0 if context else 1], dtype=torch.int32),
            block_offsets=self.block_offsets,
            pool_pointers=self.pool_pointers,
            pool_mapping=self.pool_mapping,
            workspace=self.workspace,
            max_num_requests=MAX_SEQS,
            max_seq_len=MAX_BLOCKS * TPB,
            tokens_per_block=TPB,
            spec=make_spec_decode_params(MAX_SEQS, new - 1) if (not context and new > 1) else None,
        )
        return M.AttentionStep(
            batch, 1 if context else 0, new if context else 0, 1 if context else new
        )


def _head_only_weights(rank, shared):
    """The replicated tensors and this rank's LM-head shard: all the attach and head tests read, without
    generating and packing the FP8 projections of the layer."""
    g = torch.Generator(device="cuda").manual_seed(100 + rank)
    return {**shared, "lm_head.weight": _bf16((V // 4, H), g, 0.05)}


def _services(w, env_holder, tp, rank, cos_sin, allreduce, attention_step=None):
    return M.MtpHostServices(
        weights=w,
        eps=EPS,
        tp_size=tp,
        tp_rank=rank,
        heads_q=HQ,
        heads_kv=HKV,
        head_dim=D,
        rotary_dim=ROT,
        mrope_section=SECTION,
        cos_sin=cos_sin,
        fp8=lambda x, name: fp8mm.fp8_block_scale_mm(
            x, w[f"{name}.weight"], w[f"{name}.weight_scale"]
        ),
        allreduce=allreduce,
        attention_step=attention_step or (lambda md: md["step"]),
        pool_row=lambda md: 0,
    )


def _layer(host):
    cfg = SimpleNamespace(num_hidden_layers=64, num_nextn_predict_layers=1)
    layer = M.Qwen3527BMtpLayer(SimpleNamespace(pretrained_config=cfg), 64)
    layer.attach(host)
    return layer


def _sum(parts):
    return torch.stack([p.float() for p in parts]).sum(0).to(parts[0].dtype)


def _reference(ws, tp, ids, hidden, cos_sin):
    """The drafter pass over the whole sequence at once (causal); fp8 GEMMs through the op."""
    n = ids.shape[0]
    sh = ws[0]
    ref = gemma_add_rmsnorm.reference
    zeros = torch.zeros(n, H, dtype=torch.bfloat16, device="cuda")
    emb, _ = ref(
        sh["embed_tokens.weight"][ids.long()],
        zeros,
        sh["mtp.pre_fc_norm_embedding.weight"],
        EPS,
        False,
    )
    hid, _ = ref(hidden, zeros, sh["mtp.pre_fc_norm_hidden.weight"], EPS, False)
    cat = torch.cat([emb, hid], dim=-1)
    c = cat.shape[1] // tp
    parts = [
        (
            cat[:, r * c : (r + 1) * c].float()
            @ sh["mtp.fc.weight"][:, r * c : (r + 1) * c].float().t()
        ).to(torch.bfloat16)
        for r in range(tp)
    ]
    x = _sum(parts)
    x, res = ref(x, zeros, sh["mtp.layers.0.input_layernorm.weight"], EPS, False)
    pos = torch.arange(n, dtype=torch.int32, device="cuda").expand(3, -1).contiguous()
    p = "mtp.layers.0"
    outs = []
    for r in range(tp):
        w = ws[r]
        qkv = fp8mm.fp8_block_scale_mm(
            x, w[f"{p}.self_attn.qkv_proj.weight"], w[f"{p}.self_attn.qkv_proj.weight_scale"]
        )
        qkv, gate = qkv_gemma_rmsnorm_rope_gate.reference(
            qkv,
            w[f"{p}.self_attn.q_norm.weight"],
            w[f"{p}.self_attn.k_norm.weight"],
            cos_sin,
            pos,
            EPS,
            HQ,
            HKV,
            D,
            ROT,
            SECTION,
        )
        q, k, v = qkv.split((HQ * D, HKV * D, HKV * D), dim=-1)
        o = attention_bf16.reference(q, k, v, [n], [n], HQ, HKV, D)
        o = (o.float() * torch.sigmoid(gate.reshape(n, HQ * D).float())).to(torch.bfloat16)
        outs.append(
            fp8mm.fp8_block_scale_mm(
                o, w[f"{p}.self_attn.o_proj.weight"], w[f"{p}.self_attn.o_proj.weight_scale"]
            )
        )
    x, res = ref(_sum(outs), res, sh[f"{p}.post_attention_layernorm.weight"], EPS, False)
    outs = []
    for r in range(tp):
        w = ws[r]
        gu = fp8mm.fp8_block_scale_mm(
            x, w[f"{p}.mlp.gate_up.weight"], w[f"{p}.mlp.gate_up.weight_scale"]
        )
        a = torch.nn.functional.silu(gu[:, :INTER].float()) * gu[:, INTER:].float()
        outs.append(
            fp8mm.fp8_block_scale_mm(
                a.to(torch.bfloat16), w[f"{p}.mlp.down.weight"], w[f"{p}.mlp.down.weight_scale"]
            )
        )
    x, _ = ref(_sum(outs), res, sh["mtp.norm.weight"], EPS, False)
    return x


def _drive_lockstep(layers, ids, hidden, mds):
    """Run every rank's pass generator, summing the yielded partials across ranks."""
    gens = [
        layer._passes(ids, layer._positions(pos_ids), hidden, md)
        for layer, md, pos_ids in zip(layers, mds, [mds[0]["pos"]] * len(layers))
    ]
    parts = [next(g) for g in gens]
    outs = [None] * len(gens)
    while True:
        red = _sum(parts)
        nxt, done = [], 0
        for i, g in enumerate(gens):
            try:
                nxt.append(g.send(red.clone()))
            except StopIteration as e:
                outs[i] = e.value
                done += 1
        if done:
            assert done == len(gens)
            return outs
        parts = nxt


def _rel_rms(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def test_attach_slices_fc_and_validates_layer_index():
    tp, cs = 4, _cos_sin(4)
    shared = _replicated()
    full = shared["mtp.fc.weight"].clone()
    for rank in range(tp):
        w = _head_only_weights(rank, shared)
        w["mtp.fc.weight"] = full
        layer = _layer(_services(w, None, tp, rank, cs, lambda x: x))
        cols = 2 * H // tp
        assert layer._fc.shape == (H, cols)
        assert torch.equal(layer._fc, full[:, rank * cols : (rank + 1) * cols])
        assert w["mtp.fc.weight"] is layer._fc  # the replicated copy is dropped from the host dict
    cfg = SimpleNamespace(
        pretrained_config=SimpleNamespace(num_hidden_layers=64, num_nextn_predict_layers=1)
    )
    with pytest.raises(ValueError):
        M.Qwen3527BMtpLayer(cfg, 63)
    two = SimpleNamespace(
        pretrained_config=SimpleNamespace(num_hidden_layers=64, num_nextn_predict_layers=2)
    )
    with pytest.raises(ValueError):
        M.Qwen3527BMtpLayer(two, 64)


def test_positions_layouts():
    t = torch.arange(5, dtype=torch.int32, device="cuda")
    want = t.expand(3, -1)
    for given in (t, t.reshape(1, -1)):  # text only: all three sections equal
        got = M.Qwen3527BMtpLayer._positions(given)
        assert got.shape == (3, 5) and torch.equal(got, want)
    # Three distinct axes (temporal, height, width) must survive as they are in both 3-axis layouts.
    axes = torch.stack([t, t + 100, t * 2 + 7]).contiguous()
    for given in (axes, axes.reshape(3, 1, 5).contiguous()):
        got = M.Qwen3527BMtpLayer._positions(given)
        assert got.shape == (3, 5) and torch.equal(got, axes)


def test_tp4_passes_match_reference_over_context_verify_decode():
    tp, cs = 4, _cos_sin(N_ALL)
    shared = _replicated()
    ws = [_rank_weights(r, shared, tp) for r in range(tp)]
    ref_ws = [dict(w) for w in ws]  # the layers pop/replace the fc entry of their dicts
    ref_ws[0]["embed_tokens.weight"] = shared[
        "embed_tokens.weight"
    ]  # the reference looks up the whole table
    envs = [RankEnv() for _ in range(tp)]
    layers = [_layer(_services(ws[r], envs[r], tp, r, cs, lambda x: x)) for r in range(tp)]
    g = torch.Generator(device="cuda").manual_seed(7)
    ids = torch.randint(0, V, (N_ALL,), generator=g, device="cuda", dtype=torch.int32)
    hidden = _bf16((N_ALL, H), g, 1.0)
    want = _reference(ref_ws, tp, ids, hidden, cs)
    start = 0
    for new, context in ((N_CTX, True), (N_VER, False), (N_DEC, False)):
        sl = slice(start, start + new)
        pos = (
            torch.arange(start, start + new, dtype=torch.int32, device="cuda")
            .expand(3, -1)
            .reshape(3, 1, new)
            .contiguous()
        )
        mds = [{"step": env.step(start, new, context), "pos": pos} for env in envs]
        outs = _drive_lockstep(layers, ids[sl].contiguous(), hidden[sl].contiguous(), mds)
        torch.cuda.synchronize()
        for o in outs[1:]:
            assert torch.equal(o, outs[0])  # every rank holds the same reduced result
        err = _rel_rms(outs[0], want[sl])
        assert err < TOL, (new, context, err)
        start += new


def test_forward_matches_reference_tp1():
    cs = _cos_sin(N_ALL)
    shared = _replicated()
    w = _rank_weights(0, shared)
    ref_w = dict(w)
    env = RankEnv()
    layer = _layer(_services(w, env, 1, 0, cs, lambda x: x))
    g = torch.Generator(device="cuda").manual_seed(8)
    ids = torch.randint(0, V, (N_ALL,), generator=g, device="cuda", dtype=torch.int32)
    hidden = _bf16((N_ALL, H), g, 1.0)
    want = _reference([ref_w], 1, ids, hidden, cs)
    start = 0
    for new, context in ((N_CTX, True), (N_VER, False), (N_DEC, False)):
        sl = slice(start, start + new)
        pos = (
            torch.arange(start, start + new, dtype=torch.int32, device="cuda")
            .expand(3, -1)
            .reshape(3, 1, new)
            .contiguous()
        )
        md = {"step": env.step(start, new, context)}
        out = layer(ids[sl].contiguous(), pos, hidden[sl].contiguous(), None, md)
        torch.cuda.synchronize()
        assert _rel_rms(out, want[sl]) < TOL, (new, context)
        start += new


def test_head_returns_last_row_shard_logits():
    shared = _replicated()
    w = _head_only_weights(1, shared)
    cs = _cos_sin(4)
    layer = _layer(_services(dict(w), None, 4, 1, cs, lambda x: x))
    g = torch.Generator(device="cuda").manual_seed(3)
    hidden = _bf16((7, H), g)
    md = SimpleNamespace(seq_lens_cuda=torch.tensor([3, 4], dtype=torch.int32, device="cuda"))
    got = layer.shared_head(hidden, None, md)
    want = hidden[[2, 6]].float() @ w["lm_head.weight"].float().t()
    assert got.shape == (2, V // 4)
    torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=2e-2)
    allrows = layer.shared_head(hidden, None, md, True)
    assert allrows.shape == (7, V // 4)
    # Every row, not the last row broadcast: the logits of all seven rows against the reference projection.
    torch.testing.assert_close(
        allrows.float(), hidden.float() @ w["lm_head.weight"].float().t(), rtol=2e-2, atol=2e-2
    )


def test_embed_tokens_reads_the_target_table():
    table = _replicated()["embed_tokens.weight"]
    emb = M.MtpEmbedTokens(lambda: table, 0, lambda x: x)
    ids = torch.tensor([0, 5, V - 1], dtype=torch.int32, device="cuda")
    assert torch.equal(emb(ids), table[ids.long()])
    assert emb.weight is table
    # The wrapper reads the target's table at every call: a replaced table (the target loads weights
    # after the drafter is built) is what the next gather and `.weight` return.
    other = table + 1
    holder = {"t": table}
    live = M.MtpEmbedTokens(lambda: holder["t"], 0, lambda x: x)
    assert live.weight is table
    holder["t"] = other
    assert live.weight is other
    assert torch.equal(live(ids), other[ids.long()])
    assert not torch.equal(live(ids), table[ids.long()])


def test_embed_tokens_looks_up_a_vocab_shard_and_sums_over_the_ranks():
    """Each rank holds a quarter of the table. A rank's lookup is zero for ids of the other shards and the sum over
    the four ranks is the full lookup, bit for bit (the other three terms are zero). The sum runs on 2-D rows."""
    tp, rows = 4, V // 4
    table = _replicated()["embed_tokens.weight"]
    ids = torch.tensor(
        [[0, rows - 1, rows], [2 * rows + 3, V - 1, 7]], dtype=torch.int32, device="cuda"
    )
    seen, partials = [], []
    for rank in range(tp):
        shard = table[rank * rows : (rank + 1) * rows]

        def allreduce(x):
            seen.append(tuple(x.shape))
            return x

        emb = M.MtpEmbedTokens(lambda s=shard: s, rank * rows, allreduce)
        out = emb(ids)
        assert out.shape == (2, 3, H)
        partials.append(out)
        inside = (ids >= rank * rows) & (ids < (rank + 1) * rows)
        assert torch.equal(out[~inside], torch.zeros_like(out[~inside]))
    assert seen == [(6, H)] * tp
    assert torch.equal(sum(p.float() for p in partials).to(torch.bfloat16), table[ids.long()])


def _engine_like_md(env, cached, new, context, kv_lens_cuda):
    """What the production step builder reads off the engine's ``AttentionMetadata``: the host-side fields of the
    pass, and ``kv_lens_cuda_runtime`` as a view of the same device buffer as ``kv_lens_cuda`` (as the TRTLLM
    backend sets it), so an in-place ``kv_lens_cuda += 1`` reaches the step."""
    b = env.step(cached, new, context).batch
    return SimpleNamespace(
        num_tokens=new,
        num_seqs=1,
        num_contexts=1 if context else 0,
        num_ctx_tokens=new if context else 0,
        kv_lens_cuda=kv_lens_cuda,
        kv_lens_cuda_runtime=None if kv_lens_cuda is None else kv_lens_cuda[:1],
        kv_lens_runtime=b.host_kv_lens,
        host_total_kv_lens=b.host_total_kv_lens,
        prompt_lens_cuda_runtime=b.context_lengths,
        prompt_lens_cpu_runtime=b.host_context_lengths,
        host_request_types=b.request_types,
        kv_cache_block_offsets=b.block_offsets,
        host_kv_cache_pool_pointers=b.pool_pointers,
        host_kv_cache_pool_mapping=b.pool_mapping,
        effective_workspace=b.workspace,
        max_num_requests=b.max_num_requests,
        max_seq_len=b.max_seq_len,
        tokens_per_block=b.tokens_per_block,
    )


def test_forward_applies_kv_lens_increment_before_attention_reads_the_lengths():
    """The draft loop's deferred `kv_lens += 1` is done before the attention step is built: the step the production
    builder hands to attention sees N_CTX + 1 for a pass that starts at length N_CTX with kv_lens_increment=1,
    and a row outside the count (the second buffer entry) is unchanged."""
    cs = _cos_sin(N_ALL)
    w = _rank_weights(0, _replicated())
    env = RankEnv()
    seen = []

    def step_builder(md):
        step = M.build_attention_step(md, None)  # the production builder, on engine-like metadata
        seen.append(step.batch.kv_lens.clone())  # the lengths attention receives
        return step

    layer = _layer(_services(w, env, 1, 0, cs, lambda x: x, attention_step=step_builder))
    g = torch.Generator(device="cuda").manual_seed(8)
    ids = torch.randint(0, V, (N_ALL,), generator=g, device="cuda", dtype=torch.int32)
    hidden = _bf16((N_ALL, H), g, 1.0)

    def pos(start, new):
        return (
            torch.arange(start, start + new, dtype=torch.int32, device="cuda")
            .expand(3, -1)
            .reshape(3, 1, new)
            .contiguous()
        )

    ctx_lens = torch.tensor([N_CTX], dtype=torch.int32, device="cuda")
    ctx = _engine_like_md(env, 0, N_CTX, True, None)
    ctx.kv_lens_cuda_runtime = ctx_lens
    layer(ids[:N_CTX].contiguous(), pos(0, N_CTX), hidden[:N_CTX].contiguous(), None, ctx)
    kv_lens = torch.tensor([N_CTX, 5], dtype=torch.int32, device="cuda")
    dec = _engine_like_md(env, N_CTX, 1, False, kv_lens)
    seen.clear()
    layer(
        ids[N_CTX : N_CTX + 1].contiguous(),
        pos(N_CTX, 1),
        hidden[N_CTX : N_CTX + 1].contiguous(),
        None,
        dec,
        kv_lens_increment=1,
    )
    torch.cuda.synchronize()
    assert seen[0].tolist() == [N_CTX + 1]  # what attention received
    assert kv_lens.tolist() == [N_CTX + 1, 5]  # and the entry outside the count is untouched
