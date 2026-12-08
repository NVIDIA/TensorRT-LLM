# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 draft head: streaming GEMV, fused shard argmax and key decode."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="needs SM100/SM103",
)

N_VOCAB_SHARD = 31040  # 248320 / TP8
K = 4096
INT64_MIN = -(1 << 63)


def _mod():
    from tensorrt_llm._torch.modules import mxfp8_draft_head as m

    return m


def _weights(n, k=K, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn((n, k), generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    return w


def _acts(m, k=K, seed=1, scale=3.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((m, k), generator=g, device="cuda") * scale).to(torch.bfloat16)


def _ref_logits(x, values, scales):
    deq = _mod().dequantize_mxfp8_rows(values, scales).double()
    return x.double() @ deq.T


def _keys_to_ids(keys):
    return ((~keys) & 0xFFFFFFFF).to(torch.int64)


@pytest.mark.parametrize("m", [1, 9, 16])
def test_logits_and_argmax_keys_match_reference(m):
    from tensorrt_llm._torch.distributed.ll_exchange import pack_argmax_keys

    mod = _mod()
    values, scales = mod.quantize_mxfp8_rows(_weights(N_VOCAB_SHARD, seed=m))
    x = _acts(m, seed=m + 1)
    logits = torch.empty((m, N_VOCAB_SHARD), dtype=torch.float32, device="cuda")
    mod.mxfp8_head_gemv(x, values, scales, logits, argmax=False)
    keys = torch.full((m,), INT64_MIN, dtype=torch.int64, device="cuda")
    offset = 5 * N_VOCAB_SHARD
    mod.mxfp8_head_gemv(
        x, values, scales, keys.view(torch.int32).view(m, 2), argmax=True, vocab_offset=offset
    )
    torch.cuda.synchronize()
    ref = _ref_logits(x, values, scales)
    # Exact products, FP32 sums of 4096 terms: bound by a few ulps of sum |x||w|.
    bound = x.double().abs() @ mod.dequantize_mxfp8_rows(values, scales).double().abs().T
    err = (logits.double() - ref).abs()
    assert torch.all(err <= 1e-5 * bound + 1e-6), float((err / (bound + 1e-9)).max())
    # The fused keys are bit-identical to comm's packing of the same kernel's FP32 logits.
    vmax, imax = torch.max(logits, dim=-1)
    assert torch.equal(keys, pack_argmax_keys(vmax, imax, offset))


def test_ties_resolve_to_smallest_id_across_ctas_and_shards():
    mod = _mod()
    n = N_VOCAB_SHARD
    w = _weights(n, seed=5)
    x = _acts(1, seed=6)
    # Make two far-apart rows (different CTAs) identical winners.
    win = (x.float() / x.float().norm()).to(torch.bfloat16)[0] * 4
    w[9000] = win
    w[20000] = win
    values, scales = mod.quantize_mxfp8_rows(w)
    keys = torch.full((1,), INT64_MIN, dtype=torch.int64, device="cuda")
    mod.mxfp8_head_gemv(x, values, scales, keys.view(torch.int32).view(1, 2), argmax=True)
    torch.cuda.synchronize()
    assert int(_keys_to_ids(keys)[0]) == 9000
    # Shards: the same winner in shards 2 and 6 -> the global id of shard 2.
    shard_keys = []
    for r in range(8):
        k = torch.full((1,), INT64_MIN, dtype=torch.int64, device="cuda")
        wr = _weights(n, seed=100 + r)
        if r in (2, 6):
            wr[123] = win
        v, s = mod.quantize_mxfp8_rows(wr)
        mod.mxfp8_head_gemv(
            x, v, s, k.view(torch.int32).view(1, 2), argmax=True, vocab_offset=r * n
        )
        shard_keys.append(k)
    gathered = torch.cat(shard_keys)
    local = torch.full((1,), 7, dtype=torch.int64, device="cuda")
    tokens = mod.decode_keys(gathered, 8, local)
    torch.cuda.synchronize()
    assert int(tokens[0]) == 2 * n + 123
    assert int(local[0]) == INT64_MIN  # re-armed


@pytest.mark.parametrize("ranks,shard", [(16, 15520), (8, 31040)])
def test_sharded_argmax_equals_global_argmax(ranks, shard):
    mod = _mod()
    m = 4
    w = _weights(ranks * shard, seed=7)
    n = shard
    x = _acts(m, seed=8)
    keys = []
    refs = []
    for r in range(ranks):
        v, s = mod.quantize_mxfp8_rows(w[r * n : (r + 1) * n].contiguous())
        k = torch.full((m,), INT64_MIN, dtype=torch.int64, device="cuda")
        mod.mxfp8_head_gemv(
            x, v, s, k.view(torch.int32).view(m, 2), argmax=True, vocab_offset=r * n
        )
        keys.append(k)
        refs.append(_ref_logits(x, v, s))
    local = torch.empty((m,), dtype=torch.int64, device="cuda")
    tokens = mod.decode_keys(torch.cat(keys), ranks, local)
    torch.cuda.synchronize()
    ref = torch.cat(refs, dim=1)
    got = ref.gather(1, tokens.long()[:, None]).squeeze(1)
    assert torch.all(ref.max(1).values - got <= 1e-5 * ref.max(1).values.abs() + 1e-5)


def test_graph_replay_rearms_keys():
    mod = _mod()
    w = _weights(N_VOCAB_SHARD, seed=11)
    values, scales = mod.quantize_mxfp8_rows(w)

    class _Head(mod.MXFP8DraftHead):
        def __init__(self):  # noqa: D401 - test double without an LMHead
            self.values, self.scales = values, scales
            self.vocab_offset = 0
            self.k = K
            self.mapping = None
            self.keys = torch.full((mod.MAX_ROWS,), INT64_MIN, dtype=torch.int64, device="cuda")
            self.slice_blocks = mod.default_slice_blocks(K)
            self.use_pdl = True

    head = _Head()
    xs = torch.empty((2, K), dtype=torch.bfloat16, device="cuda")
    xs.copy_(_acts(2, seed=12))
    head.sample(xs)  # warmup / compile
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            tokens = head.sample(xs)
    for seed in range(13, 18):
        xs.copy_(_acts(2, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        ref = _ref_logits(xs, values, scales)
        got = ref.gather(1, tokens.long()[:, None]).squeeze(1)
        assert torch.all(ref.max(1).values - got <= 1e-5 * ref.max(1).values.abs() + 1e-5)
        assert torch.all(head.keys == INT64_MIN)


def test_pdl_waits_for_a_delayed_producer():
    """A producer that releases its dependents immediately and writes the activation ~200 us later:
    the PDL-launched head must still read the new activation (no load above griddepcontrol.wait).
    Positive control: a PDL-launched copy without a dependency wait reads the old activation."""
    import triton
    import triton.language as tl

    if os.environ.get("TRTLLM_ENABLE_PDL", "1") != "1":
        pytest.skip("PDL disabled")
    try:
        from triton.language.extra.cuda import gdc_launch_dependents
    except ImportError:
        pytest.skip("Triton without gdc_launch_dependents")

    @triton.jit
    def _late_writer(src, dst, n, delay_ns: tl.constexpr, BLOCK: tl.constexpr):
        gdc_launch_dependents()
        t0 = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l,r", [n], dtype=tl.int64, is_pure=False, pack=1
        )
        t = t0
        while t - t0 < delay_ns:
            t = tl.inline_asm_elementwise(
                "mov.u64 $0, %globaltimer;", "=l,r", [n], dtype=tl.int64, is_pure=False, pack=1
            )
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)

    @triton.jit
    def _copy_no_wait(src, dst, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)

    mod = _mod()
    w = _weights(N_VOCAB_SHARD, seed=21)
    values, scales = mod.quantize_mxfp8_rows(w)
    x_old = _acts(1, seed=22)
    x_new = _acts(1, seed=23)
    ref_new = int(_ref_logits(x_new, values, scales).argmax(1)[0])
    ref_old = int(_ref_logits(x_old, values, scales).argmax(1)[0])
    assert ref_new != ref_old
    xs = x_old.clone()
    keys = torch.full((1,), INT64_MIN, dtype=torch.int64, device="cuda")
    snap = torch.empty_like(xs)

    def head():
        mod.mxfp8_head_gemv(xs, values, scales, keys.view(torch.int32).view(1, 2), argmax=True)

    def copy_no_wait():
        # pyrefly: ignore [unexpected-keyword]
        _copy_no_wait[(K // 1024,)](xs, snap, K, BLOCK=1024, launch_pdl=True)

    def run(consumer, observe):
        # Producer and consumer back to back in one CUDA graph (eager host launch gaps exceed the delay).
        consumer()
        _late_writer[(K // 1024,)](x_new, xs, K, delay_ns=200_000, BLOCK=1024)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                _late_writer[(K // 1024,)](x_new, xs, K, delay_ns=200_000, BLOCK=1024)
                consumer()
        got = []
        for _ in range(5):
            xs.copy_(x_old)
            keys.fill_(INT64_MIN)
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            got.append(observe())
        return got

    stale = run(copy_no_wait, lambda: torch.equal(snap, x_old))
    assert any(stale), "the delayed producer did not overlap a PDL dependent: the test is not valid"
    assert run(head, lambda: int(_keys_to_ids(keys)[0])) == [ref_new] * 5


def test_persistent_gemm_path_handles_large_batches_and_graph_replay():
    """Rows above MAX_ROWS route through the fused MXFP8 persistent GEMM argmax epilogue."""
    from tensorrt_llm._torch.modules.embedding import LMHead

    mod = _mod()
    rows, vocab, hidden = 32, 4096, 1024
    head_mod = LMHead(vocab, hidden, dtype=torch.bfloat16).cuda()
    head_mod.weight.data.copy_(_weights(vocab, k=hidden, seed=31))
    draft_head = mod.build_mxfp8_draft_head(head_mod, mapping=None)
    assert draft_head is not None
    assert draft_head.supports(rows)

    x = _acts(rows, k=hidden, seed=32)
    got = draft_head.sample(x)
    torch.cuda.synchronize()
    ref = _ref_logits(x, draft_head.values, draft_head.scales)
    picked = ref.gather(1, got.long()[:, None]).squeeze(1)
    assert torch.all(ref.max(1).values - picked <= 0.1 * ref.max(1).values.abs() + 0.1)
    assert torch.all(draft_head._gemm_u64_keys[:rows] == 0)

    # CUDA graph capture and replay re-arms the u64 scratch and updates tokens for new inputs.
    import gc
    import weakref
    from unittest.mock import patch

    assert draft_head._gemm_u64_keys is not None and draft_head._gemm_signed_keys is not None
    u64_ref = weakref.ref(draft_head._gemm_u64_keys)
    signed_ref = weakref.ref(draft_head._gemm_signed_keys)
    initial_cap = draft_head._gemm_u64_keys.numel()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            graph_tokens = draft_head.sample(x)
    # Failed growth of the second buffer must leave both existing buffer identities untouched.
    x_big = _acts(initial_cap + 1, k=hidden, seed=34)
    with patch("torch.full", side_effect=torch.OutOfMemoryError("injected")):
        with pytest.raises(torch.OutOfMemoryError):
            draft_head.sample(x_big)
    assert draft_head._gemm_u64_keys is u64_ref()
    assert draft_head._gemm_signed_keys is signed_ref()
    # Restored growth succeeds and production retains retired buffers for the captured graph.
    big_tokens = draft_head.sample(x_big)
    torch.cuda.synchronize()
    assert draft_head._gemm_u64_keys is not None
    assert draft_head._gemm_u64_keys.numel() >= initial_cap * 2
    assert big_tokens.shape == (initial_cap + 1,)
    gc.collect()
    assert u64_ref() is not None and signed_ref() is not None

    x_new = _acts(rows, k=hidden, seed=33)
    x.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()
    ref_new = _ref_logits(x_new, draft_head.values, draft_head.scales)
    picked_new = ref_new.gather(1, graph_tokens.long()[:, None]).squeeze(1)
    assert torch.all(ref_new.max(1).values - picked_new <= 0.1 * ref_new.max(1).values.abs() + 0.1)
    retired_u64 = u64_ref()
    assert retired_u64 is not None
    assert torch.all(retired_u64[:rows] == 0)

    # Prewarm reserves key buffers for max_rows even when representative bucket < max_rows,
    # allowing immediate CUDA graph capture at 513 rows without an intervening eager call.
    h_pw = LMHead(shard_vocab := 2049, hidden, dtype=torch.bfloat16).cuda()
    dh_pw = mod.build_mxfp8_draft_head(h_pw, mapping=None)
    assert dh_pw is not None
    dh_pw.prewarm_fused_gemm(513)
    assert dh_pw._gemm_u64_keys is not None and dh_pw._gemm_u64_keys.numel() >= 513
    x_513 = _acts(513, k=hidden, seed=35)
    g_513 = torch.cuda.CUDAGraph()
    s_513 = torch.cuda.Stream()
    with torch.cuda.stream(s_513):
        with torch.cuda.graph(g_513, stream=s_513):
            out_513 = dh_pw.sample(x_513)
    g_513.replay()
    torch.cuda.synchronize()
    assert out_513.shape == (513,)

    # Signed key ordering across shards + partial-tile scale padding (2049 % 128 != 0):
    # last valid row (2048) wins on shard 1 over negative winner (11) on shard 0.
    shard_rows = mod.MAX_ROWS + 4
    x_s = torch.zeros((shard_rows, hidden), dtype=torch.bfloat16, device="cuda")
    x_s[:, 0] = 2.0
    h0 = LMHead(shard_vocab, hidden, dtype=torch.bfloat16).cuda()
    h0.weight.data.zero_()
    h0.weight.data[:, 0] = -2.0
    h0.weight.data[11, 0] = -1.0  # best logit on shard 0 is -2.0 (negative)
    dh0 = mod.build_mxfp8_draft_head(h0, mapping=None)
    assert dh0 is not None
    h1 = LMHead(shard_vocab, hidden, dtype=torch.bfloat16).cuda()
    h1.weight.data.zero_()
    h1.weight.data[:, 0] = -2.0
    h1.weight.data[29, 0] = 0.5  # smaller positive logit in first tile
    h1.weight.data[shard_vocab - 1, 0] = 1.0  # best logit at last valid row (2048)
    dh1 = mod.build_mxfp8_draft_head(h1, mapping=None)
    assert dh1 is not None
    dh1.vocab_offset = shard_vocab
    k0 = dh0.local_keys(x_s).clone()
    k1 = dh1.local_keys(x_s).clone()
    scratch = torch.empty((shard_rows,), dtype=torch.int64, device="cuda")
    # Decoding shard 0 alone must still pick token 11 when every logit is negative.
    only0 = mod.decode_keys(k0.clone(), 1, scratch)
    merged = mod.decode_keys(torch.cat([k0, k1]), 2, scratch)
    torch.cuda.synchronize()
    assert torch.all(only0 == 11)
    assert torch.all(merged == shard_vocab + (shard_vocab - 1))

    # Rank-uniform GEMM eligibility under TP: empty final shard and peer veto must disable
    # supports(MAX_ROWS + 1), while an all-eligible TP group keeps it enabled.
    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    tp2 = SimpleNamespace(tp_size=2, tp_rank=0, enable_attention_dp=False)

    class _ShardedLMHeadStub:
        def __init__(self, w: torch.Tensor, global_vocab: int):
            self.weight = torch.nn.Parameter(w)
            self.out_features = w.shape[0]
            self.num_embeddings = global_vocab
            self.tp_size = 2
            self.tp_rank = 0
            self.tp_mode = TensorParallelMode.COLUMN

    def _veto_all_reduce(tensor, op=None):
        assert op == torch.distributed.ReduceOp.MIN
        tensor.zero_()

    def _pass_all_reduce(tensor, op=None):
        assert op == torch.distributed.ReduceOp.MIN
        return None

    # Empty final shard: global vocab == local_vocab leaves rank 1 with 0 valid rows.
    empty_tail_head = _ShardedLMHeadStub(
        torch.randn((128, hidden), dtype=torch.bfloat16, device="cuda"), global_vocab=128
    )
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce", side_effect=_pass_all_reduce),
    ):
        dh_empty_tail = mod.build_mxfp8_draft_head(empty_tail_head, mapping=tp2)
    assert dh_empty_tail is not None
    assert not dh_empty_tail.supports(mod.MAX_ROWS + 1)

    # Locally eligible shard (rank 0 of 2, global vocab=256, local_vocab=128) with peer veto vs ok.
    sharded_head = _ShardedLMHeadStub(
        torch.randn((128, hidden), dtype=torch.bfloat16, device="cuda"), global_vocab=256
    )

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce", side_effect=_veto_all_reduce),
    ):
        dh_vetoed = mod.build_mxfp8_draft_head(sharded_head, mapping=tp2)
    assert dh_vetoed is not None
    assert not dh_vetoed.supports(mod.MAX_ROWS + 1)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce", side_effect=_pass_all_reduce),
    ):
        dh_eligible = mod.build_mxfp8_draft_head(sharded_head, mapping=tp2)
    assert dh_eligible is not None
    assert dh_eligible.supports(mod.MAX_ROWS + 1)


def test_cache_derived_state_mxfp8_shared_head_exclusion():
    """SpecDecOneEngineForCausalLM.cache_derived_state skips MXFP8DraftHead when any MTP layer's
    shared_head requires preprocessing (non-plain), and builds it when all layers are plain."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
    from tensorrt_llm._torch.modules.bf16_draft_head import is_plain_mtp_shared_head

    class _PlainSharedHead(torch.nn.Module):
        plain_lm_head_projection = True

    class _PreprocSharedHead(torch.nn.Module):
        plain_lm_head_projection = False

    plain_shared_head = _PlainSharedHead()
    preproc_shared_head = _PreprocSharedHead()
    assert is_plain_mtp_shared_head(plain_shared_head)
    assert not is_plain_mtp_shared_head(preproc_shared_head)

    def _make_fake_model(shared_heads):
        m = SpecDecOneEngineForCausalLM.__new__(SpecDecOneEngineForCausalLM)
        m.spec_config = SimpleNamespace(
            spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
            draft_lm_head_dtype="mxfp8",
        )
        m.spec_worker = SimpleNamespace(
            draft_head="stale",
            key_exchange="kx",
            build_fused_draft_head=lambda _dm: None,
        )
        m.draft_model = SimpleNamespace(
            mtp_layers=[SimpleNamespace(shared_head=sh) for sh in shared_heads],
            lm_head="draft_lm",
        )
        m.lm_head = "target_lm"
        m.model_config = SimpleNamespace(mapping="map")
        return m

    # Bypass DecoderModelForCausalLM.cache_derived_state super() call on this lightweight stub.
    sentinel_head = object()
    with (
        patch(
            "tensorrt_llm._torch.models.modeling_utils.DecoderModelForCausalLM.cache_derived_state"
        ),
        patch(
            "tensorrt_llm._torch.modules.mxfp8_draft_head.build_mxfp8_draft_head",
            return_value=sentinel_head,
        ) as mock_build,
    ):
        mixed = _make_fake_model([plain_shared_head, preproc_shared_head])
        mixed.cache_derived_state()
        assert mixed.spec_worker.draft_head is None
        assert mock_build.call_count == 0

        all_plain = _make_fake_model([plain_shared_head, plain_shared_head])
        all_plain.cache_derived_state()
        assert all_plain.spec_worker.draft_head is sentinel_head
        assert mock_build.call_count == 1
