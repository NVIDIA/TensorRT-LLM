# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 DSpark group projection and draft preparation."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _torch.speculative.test_dspark_fused_accept import _StubWorker

from tensorrt_llm._torch.attention.kernels.blackwell.dspark import draft_routing, tp_argmax
from tensorrt_llm._torch.attention.kernels.blackwell.dspark.fused_w2_argmax import w2_argmax
from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
    cute_dsl_dspark_rmsnorm_rope_draft_block,
)
from tensorrt_llm._torch.speculative import group_sharded_draft_head as group
from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 103, reason="Requires SM103")


def _bf16(*dims: int) -> torch.Tensor:
    return torch.randn(dims, device="cuda", dtype=torch.bfloat16)


@torch.inference_mode()
@pytest.mark.parametrize("rows", [64, 132])
def test_w2_tiles_and_exchange(rows: int) -> None:
    """Check every partial winner, including a partial M tile and the wider vocabulary shard."""
    cols, offset = 32384, 32256
    tiles = cols // 128
    w = _bf16(cols, 256)
    x = _bf16(rows, 256)
    base = _bf16(rows, 3, cols)[:, 1]
    x[:4].zero_()
    x[0, 0] = 1
    w[0, 0], w[16, 0] = 2.0**117, 2.0**118
    base[0, 0] = base[0, 16] = 2.0**126
    base[1].fill_(-float("inf"))
    base[2, 61] = base[2, -1] = float("nan")
    base[3, 0], base[3, 1] = -0.0, 0.0
    base[3, 2:].fill_(-1)
    packet = torch.empty((rows, tiles, 2), dtype=torch.float32, device="cuda")
    w2_argmax(x, w, base, offset, packet)
    scores = base.float() + torch.nn.functional.linear(x, w).float()
    top, index = scores.view(rows, tiles, 128).max(-1)
    index += offset + 128 * torch.arange(tiles, device="cuda")
    torch.testing.assert_close(packet[..., 0], top, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(packet[..., 1], index.float())
    assert packet[0, 0, 1].item() == offset + 16

    # Four distinct local slots check publication without an IPC fixture.
    slots = torch.zeros((4, 4, rows, 2), device="cuda", dtype=torch.int64)
    peers = torch.tensor([slot.data_ptr() for slot in slots], device="cuda")
    call = torch.tensor([9], device="cuda")
    group._publish_tiles_kernel[(rows,)](
        packet, peers, call, 0, 2, rows, TILES=tiles, NRANKS=4, num_warps=1
    )
    assert (slots[:, 2] >> 32 == 9).all()
    assert torch.equal(slots[:, 2, :, 1] & 0xFFFFFFFF, (scores.argmax(1) + offset).expand(4, -1))


def test_strided_draft_block() -> None:
    """Read the KV slice from a BF16 projection and check all padding rows."""
    x = _bf16(2, 3, 1792)[..., 1280:]
    w = _bf16(512)
    freqs = torch.randn(6, 32, 2, device="cuda")
    norm = cute_dsl_dspark_rmsnorm_rope_draft_block
    assert torch.equal(norm(x, w, freqs, 1e-6), norm(x.contiguous(), w, freqs, 1e-6))


def test_direct_argmax_column() -> None:
    packet = torch.tensor(
        [[[0.0, 2.0]], [[4.0, 3.0]], [[0.0, 5.0]], [[float("nan"), 7.0]]], device="cuda"
    )
    out = torch.full((2, 3), -1, device="cuda")
    weight = _bf16(8, 256)
    latent = _bf16(2, 256)
    tp_argmax.global_argmax(packet, out[:, 1], 8, embedding_weight=weight, embedding_output=latent)
    assert torch.equal(out, torch.tensor([[-1, 2, -1], [-1, 7, -1]], device="cuda"))
    assert torch.equal(latent, weight[[2, 7]])


def test_routing_pdl() -> None:
    logits = torch.randn(15, 128, device="cuda")
    bias = torch.randn(128, device="cuda")
    args = (logits, bias, None, None, 3, 1.5)
    with patch.object(draft_routing, "TRTLLM_ENABLE_PDL", False):
        expected = draft_routing.dspark_draft_routing(*args)
    with patch.object(draft_routing, "TRTLLM_ENABLE_PDL", True):
        actual = draft_routing.dspark_draft_routing(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("batch", "k"), [(1, 5), (65, 3)])
@torch.inference_mode()
def test_key_replay_without_next_token_preparation(batch: int, k: int) -> None:
    """A direct Markov return must leave the next draw ready and the key workspace empty."""
    rows = batch * (k + 1)
    target = torch.arange(rows, device="cuda")
    worker = _StubWorker(target, force=0.5)
    worker._win = 128
    worker._scratch_slot = batch
    worker._position_cap = None
    slots = torch.arange(batch, device="cuda")
    worker._batch_to_slot = slots
    worker._ctx_len = torch.zeros(batch + 1, device="cuda", dtype=torch.int64)
    worker._valid_len = torch.zeros_like(worker._ctx_len)
    worker._position_initialized = torch.zeros_like(worker._ctx_len, dtype=torch.bool)
    spec = SimpleNamespace(
        runtime_draft_len=k,
        real_draft_rows=slots.remainder(2) == 0,
        draft_tokens=target.view(batch, k + 1)[:, :k].contiguous().flatten(),
        is_ragged_verify=False,
        is_cuda_graph=True,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
    )
    attn = SimpleNamespace(num_seqs=batch, num_contexts=0, num_ctx_tokens=0)
    logits = torch.empty(rows, 0, device="cuda")
    keys = torch.zeros_like(target)
    packed = (0xFFFFFFFF - target) | (7 << 32)

    def step() -> tuple[torch.Tensor, ...]:
        keys.copy_(packed)
        worker._pending_argmax_keys = keys
        return worker._fused_accept(logits, attn, spec, prepare=(target, rows))

    # A failed warmup can retry with a smaller batch and reuse the same key buffer.
    with patch(
        "tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare.dspark_accept_prepare",
        side_effect=torch.cuda.OutOfMemoryError,
    ):
        with pytest.raises(torch.cuda.OutOfMemoryError):
            step()
    assert worker._pending_argmax_keys is keys
    DSv4DSparkWorker._clear_pending_argmax_keys(worker)
    assert not keys.any()
    assert (step()[1] == k + 1).all()
    assert worker._pending_argmax_keys is None
    counter = worker._force_accept_rng_counter
    pool = worker._force_accept_rng_pool
    assert counter is not None and pool is not None
    assert counter.item() == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, counts, bonus, *_ = step()
    for draw in (1, 2, 3):
        graph.replay()
        indices = (
            draw * _FORCE_ACCEPT_RNG_COUNTER_STRIDE + slots * _FORCE_ACCEPT_RNG_SLOT_STRIDE
        ) % _FORCE_ACCEPT_RNG_POOL_SIZE
        want = torch.where(spec.real_draft_rows, 1 + (pool[indices] < 0.5).int(), k + 1)
        assert counter.item() == draw
        assert not keys.any()
        assert torch.equal(tokens.flatten().long(), target)
        assert torch.equal(counts, want)
        assert torch.equal(bonus, slots * (k + 1) + want - 1)


@pytest.mark.parametrize(
    ("rows", "block"), [(3, 3), (5, 5), (48, 3), (384, 3), (768, 3), (1536, 3)]
)
def test_joint_bf16_projection(rows: int, block: int) -> None:
    """The fused projection must use the same reduction as each of the two GEMMs."""
    x = _bf16(rows // block, block, 5120)
    weight = _bf16(1792, 5120)
    q, kv = weight.split((1280, 512))
    actual_q, actual_kv = torch.nn.functional.linear(x, weight).split((1280, 512), dim=-1)
    for actual, w in ((actual_q, q), (actual_kv, kv)):
        expected = torch.nn.functional.linear(x, w)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("block", [3, 5])
@torch.inference_mode()
def test_keys_without_prepare(block: int) -> None:
    """Decoding without fused draft preparation must also release the key workspace."""
    target = torch.arange(block + 1, device="cuda")
    worker = _StubWorker(target, force=0.0)
    spec = SimpleNamespace(
        runtime_draft_len=block,
        real_draft_rows=None,
        draft_tokens=target[:block],
        is_ragged_verify=False,
        is_cuda_graph=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
    )
    attn = SimpleNamespace(num_seqs=1, num_contexts=0, num_ctx_tokens=0)
    logits = torch.empty(block + 1, 0, device="cuda")
    keys = (0xFFFFFFFF - target) | (7 << 32)
    worker._pending_argmax_keys = keys
    tokens, counts = worker._fused_accept(logits, attn, spec)[:2]
    assert worker._pending_argmax_keys is None
    assert not keys.any()
    assert torch.equal(tokens.flatten().long(), target)
    assert counts.item() == block + 1


def test_group_dispatch() -> None:
    head = object.__new__(group.GroupShardedDraftHead)
    mapping = SimpleNamespace(tp_size=4)
    with patch.object(group.Distributed, "get") as dist:
        vote = dist.return_value.tp_allgather
        vote.return_value = [True] * 4
        head._fused_w2_argmax_supported = head._group_supports_fused_w2_argmax(mapping, 129280)
        vote.assert_called_once_with(True)
        vote.return_value = [True, False, True, True]
        assert not head._group_supports_fused_w2_argmax(mapping, 129280)
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            assert not head._group_supports_fused_w2_argmax(mapping, 129280)
        vote.assert_called_with(False)
        with patch.object(group, "get_sm_version", return_value=100):
            assert not head._group_supports_fused_w2_argmax(mapping, 129280)
        vote.assert_called_with(False)
        assert not head._group_supports_fused_w2_argmax(mapping, 129288)
        mapping.tp_size = 8
        assert not head._group_supports_fused_w2_argmax(mapping, 129280)
        assert vote.call_count == 4
    for batch, block in ((16, 5), (25, 5), (32, 5), (48, 3), (64, 3)):
        assert head._use_fused_w2_argmax(batch, block, 256)
        assert not head._use_fused_w2_argmax(batch, block, 128)
    for batch, block in ((4, 5), (16, 1), (25, 3), (33, 5), (48, 5)):
        assert not head._use_fused_w2_argmax(batch, block, 256)
    head._fused_w2_argmax_supported = False
    assert not head._use_fused_w2_argmax(16, 5, 256)


@torch.inference_mode()
def test_group_tag_wrap() -> None:
    """Reusing tag zero must invalidate the idle parts of a former one-part exchange."""
    layout = group.GroupShardedDraftHead.buffer_layout(4, 16, 64, 8)
    buffers = torch.zeros((4, layout["end"] // 8), dtype=torch.int64, device="cuda")
    peers = torch.tensor([buf.data_ptr() for buf in buffers], device="cuda")
    tag = (1 << 31) - 1
    calls = torch.tensor([tag], device="cuda")
    consumed = buffers[0, layout["consumed"] // 8 :]
    consumed.fill_(tag)
    ticket = torch.zeros(1, dtype=torch.int32, device="cuda")
    data = torch.zeros(128, dtype=torch.int64, device="cuda")
    group._push_rows_kernel[(2,)](
        data,
        data,
        peers,
        ticket,
        calls,
        consumed,
        layout["rows"],
        layout["bonus"],
        layout["arrival"],
        layout["consumed"],
        128,
        1,
        0,
        NRANKS=4,
        BLOCK=64,
        COUNT_PAD=16,
        ENTRIES_OFFSET=layout["entries"],
    )
    assert calls.item() == tag + 1
    assert (buffers[0, layout["entries"] // 8 : layout["arrival"] // 8] == -1).all()
    assert (buffers[:, layout["arrival"] // 8] == 1).all()


@torch.inference_mode()
def test_mixed_group_exchange() -> None:
    """The eight-part exchange should only read part zero from the two narrow shards."""
    rows, parts, tag = 4, 8, 27
    calls = torch.tensor([tag], device="cuda")
    entries = torch.zeros(4, 4, rows, parts, 2, dtype=torch.int64, device="cuda")
    peers = torch.tensor([buf.data_ptr() for buf in entries], device="cuda")
    # Poison unowned entries with a fresh tag and an unbeatable NaN/ID=0. A stale
    # tag would make a broken reader hang instead of detecting the wrong winner.
    entries[..., 0] = (tag << 32) | 0x7FC00000
    entries[..., 1] = tag << 32
    for rank in (1, 3):
        entries[:, rank, ..., 0] = (tag << 32) | 0xFF800000
        entries[:, rank, ..., 1] = (tag << 32) | (rank * 32384)
    entries[:, 1, 0, 7, 0] = (tag << 32) | 0x40000000
    entries[:, 3, 2, 6, 0] = (tag << 32) | 0x7FC00000
    for rank, start in ((0, 0), (2, 64640)):
        tiles = 252
        packet = torch.full((rows, tiles, 2), -float("inf"), device="cuda")
        packet[..., 1] = start + torch.arange(tiles, device="cuda") * 128
        packet[0, 0, 0] = 1
        packet[1, 0, 0] = 2
        if rank == 2:
            packet[2, 0, 0] = float("nan")
        group._publish_tiles_kernel[(rows,)](
            packet, peers, calls, 0, rank, rows, TILES=tiles, NRANKS=4, PARTS=parts, num_warps=1
        )
        assert (entries[:, rank, :, 1:, 1] == tag << 32).all()
    expected = torch.tensor([32384, 0, 64640, 0], device="cuda")
    for rank in range(4):
        tokens = torch.full_like(expected, -1)
        group._select_kernel[(rows,)](
            peers,
            calls,
            0,
            tokens,
            None,
            None,
            rows,
            rank,
            129280,
            NRANKS=4,
            PARTS=parts,
            DIM=256,
            EMBED=False,
            MIXED=True,
            num_warps=2,
        )
        assert torch.equal(tokens, expected)


@torch.inference_mode()
@pytest.mark.parametrize(
    ("block", "tp_ready", "pack"), [(5, True, False), (1, False, False), (5, False, True)]
)
def test_qkv_packing_only_for_batched_bf16(block: int, tp_ready: bool, pack: bool) -> None:
    """Loading the TP attention path must not allocate a second, unused QKV weight."""
    from tensorrt_llm._torch.models.modeling_dspark import DSv4DSparkDraftModel

    scalar = _bf16(1)
    stage = SimpleNamespace(input_layernorm=SimpleNamespace(weight=scalar), _dspark_attn_mxfp8=None)
    model = SimpleNamespace(
        mtp_layers=[stage],
        block_size=block,
        _tp_attention_ready=tp_ready,
        checkpoint_fp8_block_size=128,
        _cache_mxfp8_weights=lambda weights: None,
        _block_dequant=lambda weight, scale, block: weight,
        _pack_backfill_wkv_weights=lambda: None,
        _cache_fp8_prep_weights=lambda weights: None,
    )
    weights = {}
    for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "q_norm", "kv_norm"):
        weights[f"mtp.0.attn.{name}.weight"] = scalar
        weights[f"mtp.0.attn.{name}.scale"] = scalar
    weights["mtp.0.attn.attn_sink"] = scalar
    query = weights["mtp.0.attn.wq_a.weight"] = _bf16(1280, 5120)
    kv = weights["mtp.0.attn.wkv.weight"] = _bf16(512, 5120)

    DSv4DSparkDraftModel._bind_bf16_attn_projections(model, weights)
    if pack:
        assert torch.equal(stage._dspark_wqkv[:1280], query)
        assert torch.equal(stage._dspark_wqkv[1280:], kv)
        assert stage._dspark_attn["wq_a"].data_ptr() == stage._dspark_wqkv.data_ptr()
    else:
        assert stage._dspark_wqkv is None
        assert stage._dspark_attn["wq_a"] is query
