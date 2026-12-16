# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KDA layers' core of a breakable-graph step with context rows (``KdaLayer.graph_prologue``, ``mixed_core`` on
the step's ``KdaMixedStep``, ``graph_epilogue`` on the step's ``KdaGraphState``) against ``recurrent_core``: bit for
bit the same rows, recurrent states, conv pools and replay caches, over several layers of one step that share the
plan's scratch.

The step is packed as the engine prepares it: context rows first, then ``1 + num_spec`` verify rows per
generation request, then padding up to the graph's bucket. The hybrid-cache metadata and the cache manager are
stand-ins with the fields the layer reads; every pool is a view into wider per-slot records, as the hybrid
cache manager lays them out. Also: the planned prefill convolution and recurrence against the ops they plan, and
the in-graph ops against their references and the ops they stand in for.
"""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.kda import (  # noqa: E501
    KdaGraphState,
    KdaLayer,
    KdaLayerCaches,
    KdaMixedStep,
    KdaProjections,
    KdaWeights,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.norm.rms_norm_gated_token_major import (  # noqa: E501
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.ssm.kda_mixed_graph import (  # noqa: E501
    bounds_values,
    kda_commit_conv_windows,
    kda_mixed_epilogue,
    kda_reset_fresh_rows,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.ssm.kda_prefill import (  # noqa: E501
    kda_prefill,
    kda_prefill_planned,
    plan_kda_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.ssm.kda_prefill_conv import (  # noqa: E501
    kda_prefill_conv,
    kda_prefill_conv_planned,
    plan_kda_prefill_conv,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.schedule import (  # noqa: E501
    StepSchedule,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAReplayLayerCache
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103), reason="certified on sm_100 and sm_103"
)

#: GLM-5.3-Flash's KDA at TP4: 16 of 64 heads, K = V = 128, conv width 4.
HEADS, HEAD_DIM, WINDOW = 16, 128, 3
DIM = HEADS * HEAD_DIM
#: The [f_a | g_a | b] projection's row width at TP4 (padded to 8): beta is the H columns after f_a / g_a.
BFA_WIDTH = 2 * HEAD_DIM + HEADS
LOWER_BOUND, EPS = -5.0, 1e-5
#: Elements past each slot's row in its record (the other layers' rows in the real manager).
SLOT_PAD = 256

# (context lengths, fresh contexts, generation requests, drafts per request, bucket rows, pool slots).
STEPS = {
    "decomposition, verify rows": ((700, 37, 1300), (False, True, False), 5, 3, 2560, 16),
    "decomposition, no fresh context": ((513, 64), (False, False), 9, 3, 1024, 16),
    "engine route, verify rows": (
        (300, 17, 64, 1, 900, 33, 128),
        (True,) * 2 + (False,) * 5,
        6,
        3,
        2048,
        16,
    ),
    "context rows only": ((1500, 200), (True, False), 0, 3, 2048, 8),
    "one verify row group per request, MTP-4": ((96,), (False,), 3, 4, 128, 8),
    "decode rows (no drafts)": ((40, 41), (True, False), 4, 0, 128, 8),
}


def _weights(gen: torch.Generator) -> KdaWeights:
    def rnd(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    conv = rnd(3 * DIM, WINDOW + 1, scale=0.3)
    o_norm = 1 + rnd(HEAD_DIM, scale=0.1)
    return KdaWeights(
        proj=rnd(1, 1),
        qkv=rnd(1, 1),
        fa_ga_b=rnd(1, 1),
        fb_gb=rnd(1, 1),
        fb_gb_t=rnd(1, 1),
        o_proj=rnd(1, 1),
        a_log=torch.empty(HEADS, device="cuda").uniform_(1, 16, generator=gen).log(),
        dt_bias=torch.empty(DIM, device="cuda").uniform_(
            math.log(1e-3), math.log(1e-1), generator=gen
        ),
        o_norm=o_norm,
        o_norm_f32=o_norm.float(),
        conv=conv,
        conv_t=tuple(t.t().contiguous() for t in conv.split(DIM)),
        conv_f32=tuple(t.float().contiguous() for t in conv.split(DIM)),
        conv_bias=torch.zeros(DIM, dtype=torch.bfloat16, device="cuda"),
    )


def _layer_cache(gen: torch.Generator, pool: int, num_spec: int) -> KDAReplayLayerCache:
    """One layer's pools as views into per-slot records, with what a previous round would have left."""

    def records(width, dtype, values):
        record = torch.full((pool, width + SLOT_PAD), 7.0, dtype=dtype, device="cuda")
        record[:, :width] = values.reshape(pool, width).to(dtype)
        return record[:, :width]

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    cols = WINDOW + max(num_spec, 1)
    state = records(
        HEADS * HEAD_DIM * HEAD_DIM,
        torch.float32,
        rnd(pool, HEADS * HEAD_DIM * HEAD_DIM, scale=0.05),
    )
    conv = records(3 * DIM * WINDOW, torch.bfloat16, rnd(pool, 3 * DIM * WINDOW, scale=0.5))
    replay = [
        records(cols * DIM, torch.bfloat16, rnd(pool, cols * DIM, scale=0.5))
        .view(pool, cols, DIM)
        .transpose(1, 2)
        for _ in range(3)
    ]
    spec = max(num_spec, 1)
    keys = rnd(pool, spec, HEADS, HEAD_DIM)
    keys = keys / keys.norm(dim=-1, keepdim=True)
    k_cache = records(spec * DIM, torch.bfloat16, keys).view(pool, spec, DIM)
    g_cache = records(
        spec * DIM, torch.float32, LOWER_BOUND * torch.sigmoid(rnd(pool, spec, DIM))
    ).view(pool, spec, DIM)
    v_cache = records(
        spec * DIM, torch.bfloat16, torch.nn.functional.silu(rnd(pool, spec, DIM))
    ).view(pool, spec, DIM)
    beta_cache = records(spec * HEADS, torch.bfloat16, torch.sigmoid(rnd(pool, spec, HEADS))).view(
        pool, spec, HEADS
    )
    accepted = torch.zeros(pool, 4, dtype=torch.int32, device="cuda")
    accepted[:, 0] = torch.randint(
        0, spec + 1, (pool,), generator=gen, device="cuda", dtype=torch.int32
    )
    return KDAReplayLayerCache(
        conv=conv.view(pool, 3 * DIM, WINDOW),
        temporal=state.view(pool, HEADS, HEAD_DIM, HEAD_DIM),
        prev_num_accepted_tokens=accepted[:, 0],
        kda_conv_q=replay[0],
        kda_conv_k=replay[1],
        kda_conv_v=replay[2],
        kda_k_cache=k_cache,
        kda_g_cache=g_cache,
        kda_v_cache=v_cache,
        kda_beta_cache=beta_cache,
    )


class _Manager:
    def __init__(self, caches: dict) -> None:
        self.caches = caches

    def mamba_layer_cache(self, layer_idx: int) -> KDAReplayLayerCache:
        return self.caches[layer_idx]


def _step(name: str, gen: torch.Generator, layers: list[int]):
    """``(step, inputs)``: the step's schedule on stand-in metadata, and each layer's projections."""
    lens, fresh, num_gens, num_spec, bucket, pool = STEPS[name]
    num_contexts = len(lens)
    width = 1 + num_spec
    batch = num_contexts + num_gens
    c = sum(lens)
    n = c + num_gens * width
    assert n <= bucket and batch <= pool
    slots = torch.randperm(pool, generator=gen, device="cuda")[:batch].to(torch.int32)
    state_indices = torch.zeros(pool, dtype=torch.int32, device="cuda")
    state_indices[:batch] = slots
    has_init = torch.zeros(pool, dtype=torch.bool, device="cuda")
    has_init[:num_contexts] = torch.tensor([not f for f in fresh], device="cuda")
    has_init_cpu = has_init.cpu()
    starts = torch.zeros(pool + 1, dtype=torch.int32, device="cuda")
    starts[1 : num_contexts + 1] = torch.tensor(list(itertools.accumulate(lens)), device="cuda")
    starts_long = starts.long()
    order = sorted(range(num_contexts), key=lambda i: (-lens[i], i))
    chunks = [0, *itertools.accumulate((length + 15) // 16 for length in lens)]
    schedule = torch.zeros(2, (pool + 1 + 3) // 4 * 4, dtype=torch.int32, device="cuda")
    schedule[0, :num_contexts] = torch.tensor(order, dtype=torch.int32, device="cuda")
    schedule[1, : num_contexts + 1] = torch.tensor(chunks, dtype=torch.int32, device="cuda")
    generation = state_indices[num_contexts:batch]
    aligned = None
    if num_gens and generation.data_ptr() % 16:
        aligned = torch.empty(pool, dtype=torch.int32, device="cuda")[:num_gens]
        aligned.copy_(generation)
    hybrid = SimpleNamespace(
        state_indices=state_indices,
        replay_state_indices=state_indices,
        has_initial_states=has_init,
        has_initial_states_cpu=has_init_cpu,
        generation_state_indices=aligned,
        generation_replay_state_indices=aligned,
        query_start_loc=starts,
        query_start_loc_long=starts_long,
        kda_max_seqlen=max(lens),
        kda_seq_order=schedule[0, :num_contexts],
        kda_cu_chunks=schedule[1, : num_contexts + 1],
    )
    manager = _Manager({i: _layer_cache(gen, pool, num_spec) for i in layers})
    metadata = SimpleNamespace(mamba_metadata=hybrid, kv_cache_manager=manager)
    step = StepSchedule(
        num_contexts=num_contexts,
        num_ctx_tokens=c,
        num_generations=num_gens,
        gen_tokens_per_request=width,
        ctx_cu_seqlens=[0, *itertools.accumulate(lens)],
        cached_lens=[0] * batch,
        kv_lens=torch.zeros(batch, dtype=torch.int32, device="cuda"),
        block_tables=torch.zeros(batch, 1, dtype=torch.long, device="cuda"),
        metadata=metadata,
    )
    inputs = {}
    for i in layers:
        qkv = (torch.randn(bucket, 3 * DIM, generator=gen, device="cuda")).to(torch.bfloat16)
        bfa = torch.randn(bucket, BFA_WIDTH, generator=gen, device="cuda").to(torch.bfloat16)
        gates = torch.randn(2, bucket, DIM, generator=gen, device="cuda").to(torch.bfloat16)
        inputs[i] = (qkv, bfa[:, 2 * HEAD_DIM :], gates[0], gates[1])
    return step, inputs


def _snapshot(cache: KDAReplayLayerCache) -> list[torch.Tensor]:
    return [
        getattr(cache, name).clone()
        for name in (
            "conv",
            "temporal",
            "kda_conv_q",
            "kda_conv_k",
            "kda_conv_v",
            "kda_k_cache",
            "kda_g_cache",
            "kda_v_cache",
            "kda_beta_cache",
        )
    ]


def _restore(cache: KDAReplayLayerCache, saved: list[torch.Tensor]) -> None:
    for name, value in zip(
        (
            "conv",
            "temporal",
            "kda_conv_q",
            "kda_conv_k",
            "kda_conv_v",
            "kda_k_cache",
            "kda_g_cache",
            "kda_v_cache",
            "kda_beta_cache",
        ),
        saved,
    ):
        getattr(cache, name).copy_(value)


def _layers(gen: torch.Generator, indices: list[int]) -> dict[int, KdaLayer]:
    dims = SimpleNamespace(
        kda_heads_local=HEADS,
        kda_head_dim=HEAD_DIM,
        kda_channels_local=DIM,
        kda_gate_lower_bound=LOWER_BOUND,
        rms_eps=EPS,
    )
    return {i: KdaLayer(_weights(gen), dims, i, None) for i in indices}


@pytest.mark.parametrize("name", list(STEPS))
def test_mixed_core_matches_recurrent_core(name) -> None:
    """Three layers of one step: every row of ``out`` (live rows the core, padding zero) and every pool the
    layers write equal ``recurrent_core``'s, bit for bit."""
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, name)))
    indices = [0, 2, 5]
    layers = _layers(gen, indices)
    step, inputs = _step(name, gen, indices)
    manager = step.metadata.kv_cache_manager
    c, n = step.num_ctx_tokens, step.num_ctx_tokens + step.num_generation_tokens
    saved = {i: _snapshot(manager.caches[i]) for i in indices}
    expected, pools = {}, {}
    for i in indices:
        qkv, beta, forget, gate = inputs[i]
        projected = KdaProjections(qkv, beta, forget, gate)
        generation = projected.rows(c, n) if step.num_generations else None
        cores = layers[i].recurrent_core(step, step.metadata, projected.rows(0, c), generation)
        out = torch.zeros(qkv.shape[0], DIM, dtype=torch.bfloat16, device="cuda")
        out[:n] = cores
        expected[i] = out
        pools[i] = _snapshot(manager.caches[i])
        _restore(manager.caches[i], saved[i])
    caches = KdaLayerCaches()
    hybrid = step.metadata.mamba_metadata
    state = KdaGraphState(hybrid.state_indices.shape[0], hybrid.state_indices.device)
    state.prepare(step)
    plan = None
    for i in indices:
        qkv, beta, forget, gate = inputs[i]
        if plan is None:
            plan = KdaMixedStep(step, layers[i], beta, caches)
        out = torch.full((qkv.shape[0], DIM), 3.0, dtype=torch.bfloat16, device="cuda")
        raw = torch.full_like(out, 5.0)
        cache = caches.get(manager, i)
        layers[i].graph_prologue(state, cache)
        layers[i].mixed_core(plan, qkv, beta, forget, gate, raw, out)
        layers[i].graph_epilogue(state, cache, raw, gate, out)
        assert torch.equal(out, expected[i]), f"layer {i}: rows differ from recurrent_core"
        for got, want in zip(_snapshot(manager.caches[i]), pools[i]):
            assert torch.equal(got, want), f"layer {i}: a pool differs from recurrent_core's"


def test_layer_caches_follow_the_manager() -> None:
    """Kept views are dropped when the manager is another object (on any call) or its pools moved."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    first = _Manager({0: _layer_cache(gen, 4, 3), 2: _layer_cache(gen, 4, 3)})
    caches = KdaLayerCaches()
    caches.refresh(first, 0)
    assert caches.get(first, 2) is first.caches[2]
    second = _Manager({0: _layer_cache(gen, 4, 3), 2: _layer_cache(gen, 4, 3)})
    # The engine replaces the manager it sized the cache with; a lookup before the next refresh
    # must not return the first manager's views.
    assert caches.get(second, 2) is second.caches[2]
    caches.refresh(second, 0)
    assert caches.get(second, 2) is second.caches[2]
    second.caches[0] = _layer_cache(gen, 4, 3)
    second.caches[2] = _layer_cache(gen, 4, 3)
    caches.refresh(second, 0)
    assert caches.get(second, 2) is second.caches[2]


@pytest.mark.parametrize("name", ["decomposition, verify rows", "engine route, verify rows"])
def test_planned_ops_match_the_ops(name) -> None:
    """The planned convolution and recurrence of one layer's context rows: the planned ops' outputs and pools
    equal the ops' bit for bit, and the outputs stay within the references' bands."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    layer = _layers(gen, [0])[0]
    step, inputs = _step(name, gen, [0])
    cache = step.metadata.kv_cache_manager.caches[0]
    hybrid = step.metadata.mamba_metadata
    c, num_contexts = step.num_ctx_tokens, step.num_contexts
    qkv, beta, forget, _ = inputs[0]
    slots, has_init = hybrid.state_indices[:num_contexts], hybrid.has_initial_states[:num_contexts]
    starts, starts_long = (
        hybrid.query_start_loc[: num_contexts + 1],
        hybrid.query_start_loc_long[: num_contexts + 1],
    )
    saved = _snapshot(cache)
    q, k, v = kda_prefill_conv(
        qkv[:c], layer.w.conv, cache.conv, starts, slots, has_init, hybrid.kda_max_seqlen
    )
    g = forget[:c].unflatten(-1, (HEADS, HEAD_DIM)).unsqueeze(0)
    args = (
        beta[:c].unsqueeze(0),
        cache.temporal,
        slots,
        starts_long,
        layer.w.a_log,
        layer.w.dt_bias,
    )
    o = kda_prefill(
        q,
        k,
        v,
        g,
        *args,
        layer.scale,
        LOWER_BOUND,
        "auto",
        hybrid.kda_max_seqlen,
        hybrid.kda_seq_order,
        hybrid.kda_cu_chunks,
        0,
    )
    want_pools = _snapshot(cache)
    _restore(cache, saved)
    conv_plan = plan_kda_prefill_conv(
        tokens=c,
        heads=HEADS,
        starts=starts,
        slots=slots,
        has_init=has_init,
        max_seqlen=hybrid.kda_max_seqlen,
    )
    q2, k2, v2 = (torch.full_like(q, 5.0) for _ in range(3))
    ref_q, ref_k, ref_v, ref_conv = kda_prefill_conv_planned.reference(
        conv_plan, qkv[:c], layer.w.conv, cache.conv, q2, k2, v2
    )
    kda_prefill_conv_planned(conv_plan, qkv[:c], layer.w.conv, cache.conv, q2, k2, v2)
    assert torch.equal(q2, q) and torch.equal(k2, k) and torch.equal(v2, v)
    assert torch.equal(cache.conv, want_pools[0])
    for got, ref in ((q2, ref_q), (k2, ref_k), (v2, ref_v)):
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cache.conv.float(), ref_conv.float(), atol=0, rtol=0)
    prefill_plan = plan_kda_prefill(
        tokens=c,
        heads=HEADS,
        state_dtype=cache.temporal.dtype,
        cu_seqlens=starts_long,
        state_indices=slots,
        seq_order=hybrid.kda_seq_order,
        cu_chunks=hybrid.kda_cu_chunks,
        scale=layer.scale,
        lower_bound=LOWER_BOUND,
        beta_row_stride=beta.stride(0),
    )
    assert prefill_plan.decomp == name.startswith("decomposition")
    o2 = torch.full_like(o, 5.0)
    dt_bias = layer.w.dt_bias.view(HEADS, HEAD_DIM)
    ref_o, ref_pool = kda_prefill_planned.reference(
        prefill_plan, q, k, v, g, beta[:c].unsqueeze(0), cache.temporal, layer.w.a_log, dt_bias, o2
    )
    kda_prefill_planned(
        prefill_plan, q, k, v, g, beta[:c].unsqueeze(0), cache.temporal, layer.w.a_log, dt_bias, o2
    )
    assert torch.equal(o2, o)
    assert torch.equal(cache.temporal, want_pools[1])
    scale = ref_o.float().abs().max()
    assert ((o2.float() - ref_o.float()).abs().max() / scale).item() <= 2e-2
    used = slots.long()
    state_scale = ref_pool[used].float().abs().max()
    assert (
        (cache.temporal[used].float() - ref_pool[used].float()).abs().max() / state_scale
    ).item() <= 1e-2


def test_mixed_epilogue_matches_the_norm_op() -> None:
    """The epilogue's context rows equal ``rms_norm_gated_token_major``'s bit for bit (same operations and program
    layout), its padding rows are zero, the rows between untouched; and all are within the reference."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    for tokens, c, n in ((256, 100, 140), (128, 128, 128), (128, 1, 5), (2048, 1789, 1900)):
        x = torch.randn(tokens * HEADS, HEAD_DIM, generator=gen, device="cuda").to(torch.bfloat16)
        gates = torch.randn(2, tokens, DIM, generator=gen, device="cuda").to(torch.bfloat16)
        z = gates[1].view(tokens, HEADS, HEAD_DIM)
        weight = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen, device="cuda")).to(torch.bfloat16)
        bounds = torch.tensor(bounds_values(c, n, 1), dtype=torch.int32, device="cuda")
        out = torch.full((tokens * HEADS, HEAD_DIM), 3.0, dtype=torch.bfloat16, device="cuda")
        ref = kda_mixed_epilogue.reference(x, z, weight, EPS, bounds, out)
        kda_mixed_epilogue(x, z, weight, EPS, bounds, out)
        normed = rms_norm_gated_token_major(
            x[: c * HEADS], z[:c], weight, EPS, gate_activation="sigmoid"
        )
        assert torch.equal(out[: c * HEADS], normed)
        assert torch.equal(
            out[c * HEADS : n * HEADS], torch.full_like(out[c * HEADS : n * HEADS], 3.0)
        )
        assert not out[n * HEADS :].any()
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_reset_and_commit_follow_the_device_counts() -> None:
    """Fresh rows of the counted context requests zeroed, nothing else; the counted requests' windows copied into
    their replay rows, nothing else; both equal their references bit for bit."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    cache = _layer_cache(gen, 8, 3)
    slots = torch.tensor([5, 2, 7, 1], dtype=torch.int32, device="cuda")
    replay = torch.tensor([3, 0, 6, 4], dtype=torch.int32, device="cuda")
    has_init = torch.tensor([False, True, False, False], device="cuda")
    for contexts in (0, 1, 3):
        bounds = torch.tensor(bounds_values(10, 20, contexts), dtype=torch.int32, device="cuda")
        pool_ref = kda_reset_fresh_rows.reference(cache.temporal, slots, has_init, bounds)
        kda_reset_fresh_rows(cache.temporal, slots, has_init, bounds)
        assert torch.equal(cache.temporal, pool_ref)
        caches = (cache.kda_conv_q, cache.kda_conv_k, cache.kda_conv_v)
        ref = kda_commit_conv_windows.reference(cache.conv, *caches, slots, replay, bounds)
        kda_commit_conv_windows(cache.conv, *caches, slots, replay, bounds)
        for got, want in zip(caches, ref):
            assert torch.equal(got, want)
        cache = _layer_cache(gen, 8, 3)


def _ids(cells):
    return [c.why[:44] for c in cells]


@pytest.mark.parametrize("cell", kda_reset_fresh_rows.CELLS, ids=_ids(kda_reset_fresh_rows.CELLS))
def test_reset_fresh_rows_cells(cell) -> None:
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, cell.why)))
    pool = _layer_cache(gen, spec["pool"], 3).temporal
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    has_init = torch.tensor(spec["has_init"], device="cuda")
    bounds = torch.tensor(bounds_values(0, 0, spec["contexts"]), dtype=torch.int32, device="cuda")
    ref = kda_reset_fresh_rows.reference(pool, slots, has_init, bounds)
    kda_reset_fresh_rows(pool, slots, has_init, bounds)
    assert torch.equal(pool, ref)


@pytest.mark.parametrize(
    "cell", kda_commit_conv_windows.CELLS, ids=_ids(kda_commit_conv_windows.CELLS)
)
def test_commit_conv_windows_cells(cell) -> None:
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, cell.why)))
    conv = _layer_cache(gen, spec["pool"], spec["spec"]).conv
    caches = _layer_cache(gen, spec["replay_pool"], spec["spec"])
    replay_caches = (caches.kda_conv_q, caches.kda_conv_k, caches.kda_conv_v)
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    replay = torch.tensor(spec["replay"], dtype=torch.int32, device="cuda")
    bounds = torch.tensor(bounds_values(0, 0, spec["contexts"]), dtype=torch.int32, device="cuda")
    ref = kda_commit_conv_windows.reference(conv, *replay_caches, slots, replay, bounds)
    kda_commit_conv_windows(conv, *replay_caches, slots, replay, bounds)
    for got, want in zip(replay_caches, ref):
        assert torch.equal(got, want)


@pytest.mark.parametrize("cell", kda_mixed_epilogue.CELLS, ids=_ids(kda_mixed_epilogue.CELLS))
def test_mixed_epilogue_cells(cell) -> None:
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, cell.why)))
    tokens, heads = spec["tokens"], spec["heads"]
    x = torch.randn(tokens * heads, HEAD_DIM, generator=gen, device="cuda").to(torch.bfloat16)
    gates = torch.randn(2, tokens, heads * HEAD_DIM, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    z = gates[1].view(tokens, heads, HEAD_DIM)
    weight = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen, device="cuda")).to(torch.bfloat16)
    bounds = torch.tensor(
        bounds_values(spec["context"], spec["live"], 1), dtype=torch.int32, device="cuda"
    )
    out = torch.full((tokens * heads, HEAD_DIM), 3.0, dtype=torch.bfloat16, device="cuda")
    ref = kda_mixed_epilogue.reference(x, z, weight, EPS, bounds, out)
    kda_mixed_epilogue(x, z, weight, EPS, bounds, out)
    # One bf16 rounding of the fp32 norm: within an ulp of the reference.
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=8e-3)


def _prefill_cell(spec: dict, gen: torch.Generator):
    """A planned prefill cell's operands, laid out as the KDA layer hands them over."""
    heads, lens, pool = spec["heads"], spec["seq_lens"], spec["pool"]
    tokens = sum(lens)
    shape = (1, tokens, heads, HEAD_DIM)
    q, k, v = (
        torch.randn(*shape, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(3)
    )
    gates = torch.randn(2, tokens, heads * HEAD_DIM, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    g = gates[0].view(shape)
    bfa = torch.randn(tokens, 2 * HEAD_DIM + heads, generator=gen, device="cuda").to(torch.bfloat16)
    beta = bfa[:, 2 * HEAD_DIM :].unsqueeze(0)
    a_log = torch.empty(heads, device="cuda").uniform_(1, 16, generator=gen).log()
    dt_bias = torch.empty(heads, HEAD_DIM, device="cuda").uniform_(
        math.log(1e-3), math.log(1e-1), generator=gen
    )
    state = torch.randn(pool, heads, HEAD_DIM, HEAD_DIM, generator=gen, device="cuda") * 0.05
    for slot, fresh in zip(spec["slots"], spec["fresh"]):
        if fresh:
            state[slot].zero_()
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int64, device="cuda")
    n = len(lens)
    order = sorted(range(n), key=lambda i: (-lens[i], i))
    chunks = [0, *itertools.accumulate((length + 15) // 16 for length in lens)]
    schedule = torch.zeros(2, (n + 1 + 3) // 4 * 4, dtype=torch.int32, device="cuda")
    schedule[0, :n] = torch.tensor(order, dtype=torch.int32, device="cuda")
    schedule[1, : n + 1] = torch.tensor(chunks, dtype=torch.int32, device="cuda")
    return q, k, v, g, beta, state, slots, cu, a_log, dt_bias, schedule[0, :n], schedule[1, : n + 1]


@pytest.mark.parametrize("cell", kda_prefill_planned.CELLS, ids=_ids(kda_prefill_planned.CELLS))
def test_prefill_planned_cells(cell) -> None:
    """Bit for bit ``kda_prefill``'s output and state rows; within the recurrence's bands of the reference."""
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, cell.why)))
    q, k, v, g, beta, state, slots, cu, a_log, dt_bias, order, chunks = _prefill_cell(
        cell.spec, gen
    )
    tokens, heads = q.shape[1], q.shape[2]
    plan = plan_kda_prefill(
        tokens=tokens,
        heads=heads,
        state_dtype=state.dtype,
        cu_seqlens=cu,
        state_indices=slots,
        seq_order=order,
        cu_chunks=chunks,
        scale=HEAD_DIM**-0.5,
        lower_bound=LOWER_BOUND,
        beta_row_stride=beta.stride(1),
    )
    base = state.clone()
    want = kda_prefill(
        q,
        k,
        v,
        g,
        beta,
        base,
        slots,
        cu,
        a_log,
        dt_bias.reshape(-1),
        HEAD_DIM**-0.5,
        LOWER_BOUND,
        "auto",
        max(cell.spec["seq_lens"]),
        order,
        chunks,
        0,
    )
    out = torch.full_like(q, 5.0)
    ref_o, ref_pool = kda_prefill_planned.reference(
        plan, q, k, v, g, beta, state, a_log, dt_bias, out
    )
    kda_prefill_planned(plan, q, k, v, g, beta, state, a_log, dt_bias, out)
    assert torch.equal(out, want) and torch.equal(state, base)
    assert ((out.float() - ref_o.float()).abs().max() / ref_o.float().abs().max()).item() <= 2e-2
    used = slots.long()
    scale = ref_pool[used].abs().max()
    assert ((state[used] - ref_pool[used]).abs().max() / scale).item() <= 1e-2


@pytest.mark.parametrize(
    "cell", kda_prefill_conv_planned.CELLS, ids=_ids(kda_prefill_conv_planned.CELLS)
)
def test_prefill_conv_planned_cells(cell) -> None:
    """Bit for bit ``kda_prefill_conv``'s outputs and history write-back; within the reference."""
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(sum(map(ord, cell.why)))
    heads, lens = spec["heads"], spec["seq_lens"]
    tokens, channels = sum(lens), 3 * heads * HEAD_DIM
    src = torch.randn(tokens, spec.get("src_width", channels), generator=gen, device="cuda").to(
        torch.bfloat16
    )
    weight = (torch.randn(channels, 4, generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    conv = (torch.randn(spec["pool"], channels, 3, generator=gen, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    starts = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32, device="cuda")
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    has_init = torch.tensor(spec["has_init"], device="cuda")
    base = conv.clone()
    want = kda_prefill_conv(src, weight, base, starts, slots, has_init, max(lens))
    plan = plan_kda_prefill_conv(
        tokens=tokens,
        heads=heads,
        starts=starts,
        slots=slots,
        has_init=has_init,
        max_seqlen=max(lens),
    )
    outs = [
        torch.full((1, tokens, heads, HEAD_DIM), 5.0, dtype=torch.bfloat16, device="cuda")
        for _ in range(3)
    ]
    *refs, ref_conv = kda_prefill_conv_planned.reference(plan, src, weight, conv, *outs)
    kda_prefill_conv_planned(plan, src, weight, conv, *outs)
    for got, exact, ref in zip(outs, want, refs):
        assert torch.equal(got, exact)
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(conv, base) and torch.equal(conv, ref_conv)
