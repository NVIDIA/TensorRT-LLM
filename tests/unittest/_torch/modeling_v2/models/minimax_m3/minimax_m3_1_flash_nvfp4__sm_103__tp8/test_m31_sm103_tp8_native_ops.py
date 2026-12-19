# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's single-GPU kernels against their references, bit for bit, on one
sm_103 GPU. The ModelCore takes each of these paths unconditionally, on the strength of these equalities:

* `minimax_m31_tp8_draft_splitk_seq` (the drafter's context K / V projection) against `F.linear` (cuBLAS's split-K
  GEMM + reduce) at every row count it serves;
* `minimax_m31_tp8_draft_od_seq` (the drafter's o_proj / down_proj) against `F.linear` at every row count and K it
  serves, and its push into the all-reduce exchange against the canonicalized rows at each slot's call parity;
* the family's `minimax_m31_fc_shard_gemm` with the configs the ModelCore takes on this device (`shard_cfgs`: the
  full fc's top cuBLASLt heuristic config per row count) against the matching columns of `F.linear` over the full
  fc, at every row count the drafter fc's column shards serve;
* the ModelCore's four-launch block verification against the stock `block_verify`;
* the drafter context store's k_norm read in place on the fused K / V GEMM's output against `F.rms_norm` on the
  contiguous K rows, at every row count the store serves;
* `minimax_m31_tp8_router_tc_rows` against the shared `trtllm::minimax_m3_router_tc`;
* `minimax_m31_tp8_sparse_decode_lc8` against the shared `trtllm::minimax_m3_tp8_sparse_decode_lc8`;
* `minimax_m31_tp8_select_token_major` against the CPU reference of MSA's forced-tail selection in
  `_m3_test_inputs`;
* the MXFP8 copy of `minimax_m31_tp8_mc_allreduce_norm_ordered` and the MoE kernel's MXFP8 block quantization on
  adjacent blocks whose scale codes are 0 and 1: the code-0 block quantizes to zeros, never NaN.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

__extra_import_path__ = [".."]
from _m3_test_inputs import select_token_major_case, select_token_major_ref  # noqa: E402

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_TP8 = f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_103__tp8"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)


@pytest.fixture(scope="module")
def ops():
    from tensorrt_llm._torch.modeling_v2._native import load_target_ops
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        tp8 = load_target_ops(_TP8)
    except NoTarget as exc:
        pytest.skip(str(exc))
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers the shared trtllm ops)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

    fc_shard = importlib.import_module(f"{_TP8}.ops.gemm.m31_fc_shard")
    return SimpleNamespace(
        tp8=tp8,
        fc_shard_gemm=family_ops().minimax_m31_fc_shard_gemm,
        fc_shard=fc_shard,
        block_verify=importlib.import_module(f"{_TP8}.ops.sampling.m31_block_verify_fast"),
        ctx_store=importlib.import_module(f"{_TP8}.ops.spec_decode.dspark_ctx_store"),
        router_tc=torch.ops.trtllm.minimax_m3_router_tc,
        sparse_decode_lc8_ref=torch.ops.trtllm.minimax_m3_tp8_sparse_decode_lc8,
    )


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def test_draft_splitk_seq_matches_cublas(ops):
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(1280, 6144, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    for rows in range(1, 9):
        x = (torch.randn(rows, 6144, generator=g, device="cuda") * 3.0).to(torch.bfloat16)
        y = torch.empty(rows, 1280, dtype=torch.bfloat16, device="cuda")
        ops.tp8.minimax_m31_tp8_draft_splitk_seq(x, w, y, 2048, True)
        assert _same(y, F.linear(x, w)), f"{rows} rows"


@pytest.mark.parametrize("k", [1024, 1536])
def test_draft_od_seq_matches_cublas(ops, k):
    g = torch.Generator(device="cuda").manual_seed(k)
    w = (torch.randn(6144, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    for rows in range(1, 9):
        x = torch.randn(rows, k, generator=g, device="cuda").to(torch.bfloat16)
        y = torch.empty(rows, 6144, dtype=torch.bfloat16, device="cuda")
        ops.tp8.minimax_m31_tp8_draft_od_seq(x, w, y, True, None, 0, 0, 1, 8)
        assert _same(y, F.linear(x, w)), f"{rows} rows"


def test_draft_od_seq_push_writes_the_exchange_slots(ops):
    n, k, world, rank, maxt, rows = 6144, 1024, 8, 5, 8, 7
    g = torch.Generator(device="cuda").manual_seed(1)
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, k, generator=g, device="cuda").to(torch.bfloat16)
    flags = torch.randint(0, 4, (maxt * 8,), generator=g, device="cuda", dtype=torch.int32)
    empty = -(2**31)
    exchange = torch.full((2, maxt, world, n // 2), empty, dtype=torch.int32, device="cuda")
    y = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
    ops.tp8.minimax_m31_tp8_draft_od_seq(
        x, w, y, True, flags, exchange.data_ptr(), rank, world, maxt
    )
    assert _same(y, F.linear(x, w))
    halves = y.view(torch.int16).to(torch.int32) & 0xFFFF
    halves = torch.where(halves == 0x8000, torch.zeros_like(halves), halves)
    words = (halves[:, 0::2] | (halves[:, 1::2] << 16)).to(torch.int32)
    want = torch.full_like(exchange, empty)
    parity = (flags.view(maxt, 8)[:rows] & 1).repeat_interleave(n // 2 // 8, dim=1)
    for p in (0, 1):
        want[p, :rows, rank] = torch.where(parity == p, words, want[p, :rows, rank])
    assert torch.equal(exchange, want)


def test_fc_shard_matches_the_full_fc(ops):
    k, n, tp = 30720, 6144, 8
    g = torch.Generator(device="cuda").manual_seed(2)
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.01).to(torch.bfloat16)
    cols = n // tp
    for rank in (0, tp - 1):
        shard = w[rank * cols : (rank + 1) * cols].contiguous()
        cfgs = ops.fc_shard.shard_cfgs(w, shard)
        assert cfgs is not None
        for rows in range(1, ops.fc_shard.MAX_ROWS + 1):
            x = torch.randn(rows, k, generator=g, device="cuda")
            # a real-scale row block and one with 128-column blocks scaled by 2^-12 .. 2^12
            e = torch.randint(-12, 13, (rows, k // 128), generator=g, device="cuda").float()
            for probe in (x, x * torch.pow(2.0, e).repeat_interleave(128, dim=1)):
                probe = probe.to(torch.bfloat16)
                want = F.linear(probe, w)[:, rank * cols : (rank + 1) * cols]
                got = ops.fc_shard_gemm(probe, shard, cfgs[rows])
                assert _same(got, want), f"rank {rank}, {rows} rows"


@pytest.mark.parametrize("batch,num_drafts,by_slot", [(1, 7, True), (3, 4, False)])
def test_block_verify_matches_the_stock_block_verify(ops, batch, num_drafts, by_slot):
    from tensorrt_llm._torch.speculative.block_verification import block_verify, counter_uniforms

    vocab = 20000
    g = torch.Generator(device="cuda").manual_seed(batch * 100 + num_drafts)
    target = torch.softmax(
        torch.randn(batch, num_drafts + 1, vocab, generator=g, device="cuda") * 4, -1
    )
    draft = torch.softmax(torch.randn(batch, num_drafts, vocab, generator=g, device="cuda") * 4, -1)
    # drafts that are the target's likely tokens, so the accepted lengths spread over 0..K
    tokens = target[:, :num_drafts].argmax(-1).to(torch.int32)
    tokens[:, ::3] = torch.randint(0, vocab, tokens[:, ::3].shape, generator=g, device="cuda").to(
        torch.int32
    )
    seed = torch.randint(0, 2**40, (batch,), generator=g, device="cuda")
    offset = torch.randint(0, 2**20, (batch,), generator=g, device="cuda")
    slot_ids = None
    rows = draft
    if by_slot:
        # the sampler's per-slot store: more slots and positions than the step uses, read in place
        slot_ids = torch.arange(batch, device="cuda", dtype=torch.int64) * 2 + 1
        rows = torch.zeros(2 * batch + 2, num_drafts + 1, vocab, device="cuda")
        rows[slot_ids, :num_drafts] = draft

    def sample_emitted(weights):
        return weights.log().argmax(-1)

    got = ops.block_verify.block_verify_override(
        rows, slot_ids, tokens, target, seed, offset, sample_emitted
    )
    assert got is not None
    want = block_verify(
        tokens,
        draft,
        target,
        counter_uniforms(seed, offset, num_drafts),
        sample_emitted=sample_emitted,
    )
    for a, b in zip(got, want):
        assert torch.equal(a, b)


def test_in_place_k_norm_matches_rms_norm(ops):
    store = ops.ctx_store
    # The switch is process-wide: it is turned off again after the test, whatever the outcome.
    try:
        if not store.enable_in_place_k_norm(True):
            pytest.skip(
                "this torch does not route F.rms_norm to the kernel the store reads in place"
            )
        norm = store._k_norm_rows[0]
        layers, head_dim, eps = 4, 128, 1e-6
        width = layers * 2 * head_dim
        g = torch.Generator(device="cuda").manual_seed(3)
        for rows in range(1, 9):
            x = torch.randn(rows, width, generator=g, device="cuda")
            heavy = x * torch.exp(1.5 * torch.randn(rows, width, generator=g, device="cuda"))
            e = torch.randint(-12, 13, (rows * layers * 2, 1), generator=g, device="cuda").float()
            scaled = x * torch.pow(2.0, e).view(rows, -1).repeat_interleave(head_dim, dim=1)
            for probe in (x, heavy, scaled):
                kv = probe.to(torch.bfloat16)
                want = F.rms_norm(
                    kv.view(rows, layers, 2, head_dim)[:, :, 0].contiguous(), (head_dim,), eps=eps
                )
                got = norm(kv.view(rows * layers, 2 * head_dim)[:, :head_dim], eps)
                assert got is not None and _same(got.view_as(want), want), f"{rows} rows"
    finally:
        store.enable_in_place_k_norm(False)


@pytest.mark.parametrize("rows", [17, 48])
@pytest.mark.parametrize("nvfp4", [False, True])
def test_router_tc_rows_matches_the_shared_router(ops, rows, nvfp4):
    k = 6144
    g = torch.Generator(device="cuda").manual_seed(rows)
    w = torch.randn(128, k, generator=g, device="cuda") * 0.02
    x = (torch.randn(rows, k + 64, generator=g, device="cuda") * 30.0).to(torch.bfloat16)[:, :k]
    sf_scale = torch.tensor([448.0 * 6.0 / 8.0], device="cuda") if nvfp4 else None
    got = ops.tp8.minimax_m31_tp8_router_tc_rows(x, w, sf_scale, False)
    want = ops.router_tc(x, w, sf_scale, False)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert _same(a, b)


def _e4m3_bytes(shape, g, lo=0.02, hi=2.0):
    v = torch.rand(shape, generator=g, device="cuda") * (hi - lo) + lo
    sign = torch.where(torch.rand(shape, generator=g, device="cuda") < 0.5, -1.0, 1.0)
    return (v * sign).to(torch.float8_e4m3fn).view(torch.uint8)


@pytest.mark.parametrize(
    "seq_lens,query_len,linear_softmax,prewait",
    [((20000,), 8, False, True), ((5000, 0, 12345), 4, True, False)],
)
def test_sparse_decode_lc8_matches_the_shared_kernel(
    ops, seq_lens, query_len, linear_softmax, prewait
):
    g = torch.Generator(device="cuda").manual_seed(sum(seq_lens))
    reqs = len(seq_lens)
    tokens = reqs * query_len
    max_blocks = max((s + 127) // 128 for s in seq_lens)
    pages = reqs * max_blocks + 4
    k = torch.randint(0, 256, (pages, 1, 128, 64), generator=g, device="cuda", dtype=torch.uint8)
    v = torch.randint(0, 256, (pages, 1, 128, 64), generator=g, device="cuda", dtype=torch.uint8)
    k_scale = _e4m3_bytes((pages, 1, 128, 8), g)
    v_scale = _e4m3_bytes((pages, 1, 128, 8), g)
    k_global = torch.tensor([0.37], device="cuda")
    v_global = torch.tensor([1.9], device="cuda")
    q = _e4m3_bytes((tokens, 8, 128), g, 0.01, 4.0)
    block_table = (
        torch.randperm(pages, generator=g, device="cuda")[: reqs * max_blocks]
        .view(reqs, max_blocks)
        .int()
    )
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    topk = torch.full((tokens, 16), -1, dtype=torch.int32, device="cuda")
    for tok in range(tokens):
        req, off = divmod(tok, query_len)
        blocks = (max(seq_lens[req] - query_len + off + 1, 0) + 127) // 128
        if blocks:
            picked = torch.randperm(blocks, generator=g, device="cuda")[:16].int()
            topk[tok, : picked.numel()] = picked
    results = []
    for run in (ops.tp8.minimax_m31_tp8_sparse_decode_lc8, ops.sparse_decode_lc8_ref):
        out = torch.zeros(tokens, 1024, dtype=torch.bfloat16, device="cuda")
        q8 = torch.zeros(128, 1024, dtype=torch.uint8, device="cuda")
        sf = torch.zeros(128 * 32, dtype=torch.uint8, device="cuda")
        run(q, k, v, k_scale, v_scale, k_global, v_global, topk, block_table, lens, out, q8, sf, 8,
            query_len, 0.0883883, linear_softmax, True, prewait)  # fmt: skip
        results.append((out, q8, sf))
    for a, b in zip(*results):
        assert _same(a, b)


@pytest.mark.parametrize("cols", [257, 2000])
@pytest.mark.parametrize("outlier", ["none", "ranked", "last"])
@pytest.mark.parametrize("release", [False, True])
def test_select_token_major_matches_the_reference(ops, cols, outlier, release):
    scores, row_n, rows_per_head, heads = select_token_major_case(cols, outlier)
    got = torch.full((rows_per_head * heads, 1, 16), -1, dtype=torch.int32, device="cuda")
    ops.tp8.minimax_m31_tp8_select_token_major(scores, row_n, got, rows_per_head, heads, release)
    want = select_token_major_ref(scores, row_n, rows_per_head, heads)
    assert torch.equal(got.view(rows_per_head, heads, 16).cpu(), want)


def _mx_scale_probe(kernel_module: str, amax: torch.Tensor) -> torch.Tensor:
    """The ModelCore's in-kernel MXFP8 block quantization (`_mx_osc`, `_mx_words`) run on device for each block
    absolute max: [UE8M0 code, the E4M3 word of (amax, 0, -amax, 0)] per block."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    k = importlib.import_module(kernel_module)

    @cute.kernel
    def probe(a: cute.Tensor, out: cute.Tensor):
        i = cute.arch.thread_idx()[0]
        v = a[i]
        code, osc = k._mx_osc(v)
        words = k._mx_words([v, cutlass.Float32(0.0), -v, cutlass.Float32(0.0)], osc)
        out[i, 0] = code
        out[i, 1] = words[0]

    @cute.jit
    def run(a: cute.Tensor, out: cute.Tensor, n: cutlass.Constexpr):
        probe(a, out).launch(grid=(1, 1, 1), block=(n, 1, 1))

    out = torch.zeros(amax.numel(), 2, dtype=torch.int32, device="cuda")
    run(from_dlpack(amax), from_dlpack(out), amax.numel())
    torch.cuda.synchronize()
    return out


def _e4m3_word(values: torch.Tensor) -> int:
    return int.from_bytes(
        bytes(values.to(torch.float8_e4m3fn).view(torch.uint8).tolist()), "little"
    )


def _check_mx_scale_codes_0_and_1(kernel_module: str):
    # Adjacent blocks: amax 2^-130 rounds to scale code 0, amax 2^-118 to scale code 1 (scale 2^-126).
    amax = torch.tensor([2.0**-130, 2.0**-118], device="cuda")
    got = _mx_scale_probe(kernel_module, amax).cpu()
    assert got[:, 0].tolist() == [0, 1]
    # Code 0: every element of the block quantizes to a signed zero, never to NaN.
    assert got[0, 1].item() & 0x7F7F7F7F == 0
    # Code 1: the elements are scaled by 2^126.
    v = 2.0**-118
    assert got[1, 1].item() == _e4m3_word(torch.tensor([v, 0.0, -v, 0.0]) * 2.0**126)


def test_moe_mx_scale_codes_0_and_1():
    _check_mx_scale_codes_0_and_1(f"{_TP8}.ops.m3_moe.m3_moe_kernel")


def test_mc_allreduce_norm_mxfp8_scale_codes_0_and_1(ops):
    hidden, max_rows, empty = 6144, 8, -(2**31)
    x = torch.zeros(1, hidden, dtype=torch.bfloat16, device="cuda")
    residual = torch.ones(1, hidden, dtype=torch.bfloat16, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    norm_w = torch.randn(hidden, generator=g, device="cuda").to(torch.bfloat16)
    # Block 0 (columns 0..31) rounds to scale code 0 and block 1 to scale code 1; half of each block is zero.
    norm_w[0:16], norm_w[16:32] = 2.0**-130, 0.0
    norm_w[32:48], norm_w[48:64] = 2.0**-118, 0.0
    ws = torch.full((2 * max_rows * (hidden // 2),), empty, dtype=torch.int32, device="cuda")
    flags = torch.zeros(max_rows * 8, dtype=torch.int32, device="cuda")
    normed, _, q, sf = ops.tp8.minimax_m31_tp8_mc_allreduce_norm_ordered(
        x, None, residual, norm_w, 1e-6, ws, ws.data_ptr(), flags, 0, 1, 8, False, max_rows, 0, 7, None, None, 0,
        True,
    )  # fmt: skip
    q = q.view(torch.uint8)[0]
    assert sf[0].item() == 0 and sf[1].item() == 1
    assert bool((q[:32] == 0).all())
    want = (normed[0, 32:64].float() * 2.0**126).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(q[32:64], want)
    assert not bool(((q & 0x7F) == 0x7F).any())
