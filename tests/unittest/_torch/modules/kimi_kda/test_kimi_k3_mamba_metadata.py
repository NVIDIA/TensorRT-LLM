# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Kimi K3-specific Mamba metadata."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.kda_prefill_schedule import KdaPrefillSchedule
from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import (
    KDAVerifyMode,
    KimiK3MambaMetadata,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_attention_metadata(context_lengths: list[int]) -> SimpleNamespace:
    seq_lens = torch.tensor(context_lengths or [1], dtype=torch.int)
    num_contexts = len(context_lengths)
    return SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens.cuda(),
        num_contexts=num_contexts,
        num_ctx_tokens=sum(context_lengths),
        kv_cache_manager=None,
        request_ids=None,
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=torch.zeros(num_contexts, dtype=torch.int),
        ),
    )


@pytest.mark.parametrize("lengths", [[128, 256], [1, 64, 65, 129], [17, 1, 17, 16], [300], []])
def test_prepare_packed_kda_metadata(lengths: list[int]) -> None:
    metadata = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    slots = torch.tensor([3, 1, 2, 0], dtype=torch.int32, device="cuda")
    metadata.state_indices.copy_(slots)
    metadata.prepare(_make_attention_metadata(lengths))
    assert metadata.kda_max_seqlen == max(lengths, default=0)
    torch.testing.assert_close(
        metadata.kda_seq_order,
        torch.tensor(
            sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)),
            device="cuda",
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(
        metadata.kda_cu_chunks,
        torch.tensor(
            list(accumulate(((length + 15) // 16 for length in lengths), initial=0)),
            device="cuda",
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(metadata.state_indices, slots)
    if lengths:
        expected = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64, device="cuda"
        )
        torch.testing.assert_close(metadata.query_start_loc_long, expected)
        torch.testing.assert_close(metadata.query_start_loc, expected.int())
        assert metadata.query_start_loc_long.is_contiguous()
        assert metadata.query_start_loc.is_contiguous()
        torch.testing.assert_close(metadata.kda_cu_seqlens, expected)
        torch.testing.assert_close(metadata.kda_cu_seqlens_cpu, expected.cpu())
    else:
        assert metadata.kda_cu_seqlens is None
        assert metadata.kda_cu_seqlens_cpu is None


def test_prepare_refreshes_offsets_without_changing_storage() -> None:
    metadata = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    metadata.prepare(_make_attention_metadata([17, 65]))
    ptrs = (
        metadata.query_start_loc.data_ptr(),
        metadata.query_start_loc_long.data_ptr(),
        metadata.state_indices.data_ptr(),
        metadata.kda_seq_order.data_ptr(),
        metadata.kda_cu_chunks.data_ptr(),
    )
    previous_offsets = metadata.kda_cu_seqlens_cpu
    metadata.prepare(_make_attention_metadata([64, 18]))
    assert metadata.kda_cu_seqlens_cpu is not previous_offsets
    assert metadata.kda_max_seqlen == 64
    assert metadata.kda_cu_seqlens_cpu.tolist() == [0, 64, 82]
    assert metadata.kda_seq_order.tolist() == [0, 1]
    assert metadata.kda_cu_chunks.tolist() == [0, 4, 6]
    expected = torch.tensor([0, 64, 82], dtype=torch.int64, device="cuda")
    torch.testing.assert_close(metadata.query_start_loc_long, expected)
    torch.testing.assert_close(metadata.query_start_loc, expected.int())
    assert ptrs == (
        metadata.query_start_loc.data_ptr(),
        metadata.query_start_loc_long.data_ptr(),
        metadata.state_indices.data_ptr(),
        metadata.kda_seq_order.data_ptr(),
        metadata.kda_cu_chunks.data_ptr(),
    )
    metadata.prepare(_make_attention_metadata([]))
    assert metadata.kda_max_seqlen == 0
    assert metadata.kda_cu_seqlens_cpu is None


def test_prefill_schedule_at_capacity() -> None:
    schedule = KdaPrefillSchedule(3)
    order, offsets = schedule.prepare([5, 40, 17])
    assert order.tolist() == [1, 2, 0]
    assert offsets.tolist() == [0, 1, 4, 6]
    with pytest.raises(ValueError, match="max_batch_size=4"):
        KdaPrefillSchedule(4).prepare([1] * 5)


def test_prepare_schedule_excludes_decode_requests() -> None:
    metadata = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    batch = _make_attention_metadata([17, 65])
    batch.seq_lens = torch.tensor([17, 65, 1, 1], dtype=torch.int)
    batch.seq_lens_cuda = batch.seq_lens.cuda()
    metadata.prepare(batch)
    torch.testing.assert_close(
        metadata.kda_seq_order, torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    )
    torch.testing.assert_close(
        metadata.kda_cu_chunks, torch.tensor([0, 2, 7], dtype=torch.int32, device="cuda")
    )


@pytest.mark.parametrize("heads", [6, 96])
@torch.inference_mode()
def test_module_with_prepared_schedule_matches_device_generation(heads: int) -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("FlashInfer KDA requires SM100/SM103/SM107")
    pytest.importorskip("fla")
    from kda_module_test_utils import clone_pool, make_attention, make_batch

    module = make_attention(heads, hidden_size=768, bf16_weights=True)
    lengths = [17, 65]
    batch = make_batch(heads, lengths, hidden_size=768, initial="mixed", padded=True)
    prepared = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    prepared.prepare(_make_attention_metadata(lengths))
    prepared.state_indices[: batch.n].copy_(batch.indices)
    prepared.has_initial_states[: batch.n].copy_(batch.metadata.has_initial_states)
    prepared.use_initial_states = batch.metadata.use_initial_states
    states = [clone_pool(batch.state), clone_pool(batch.state)]
    convs = [batch.conv.clone(), batch.conv.clone()]
    outputs = [
        module.forward_prefill(
            batch.hidden, batch.cu, metadata, batch.n, conv, state, batch.indices
        )
        for metadata, conv, state in zip((batch.metadata, prepared), convs, states)
    ]
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
    torch.testing.assert_close(convs[0], convs[1], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["engine", "decomp", "bt16", "auto", "small-bh"])
@pytest.mark.parametrize("heads", [6, 96])
@torch.inference_mode()
def test_prepared_metadata_matches_device_generation_across_layers_and_replays(
    mode: str, heads: int
) -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("FlashInfer KDA requires SM100/SM103/SM107")
    from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops import kda_prefill

    torch.manual_seed(1901)
    metadata = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    metadata.prepare(_make_attention_metadata([1, 15, 47, 65]))
    offsets = metadata.query_start_loc_long
    slots = torch.tensor([4, 1, 3, 2], dtype=torch.int32, device="cuda")
    q, k, v, g = [
        torch.randn(1, 128, heads, 128, dtype=torch.bfloat16, device="cuda") * 0.2 for _ in range(4)
    ]
    beta = torch.randn(1, 128, heads, dtype=torch.bfloat16, device="cuda")
    a_log = torch.linspace(-2, 1, heads, device="cuda")
    bias = torch.linspace(-1, 1, heads * 128, device="cuda")
    row_size = heads * 128 * 128
    initial = torch.randn(6, row_size + 128, dtype=torch.bfloat16, device="cuda") * 0.1
    initial[slots[::2].long(), :row_size] = 0
    # Two independent layer pools consume the same prepared scheduling buffers.
    backing = [initial.clone(), initial.clone()]
    states = [tensor[:, :row_size].view(6, heads, 128, 128) for tensor in backing]
    pointers = (
        offsets.data_ptr(),
        metadata.kda_seq_order.data_ptr(),
        metadata.kda_cu_chunks.data_ptr(),
    )

    def run(prepared: bool) -> list[torch.Tensor]:
        return [
            kda_prefill(
                q,
                k,
                v,
                g,
                beta,
                state,
                slots,
                offsets,
                a_log,
                bias,
                128**-0.5,
                -5.0,
                mode,
                128,
                metadata.kda_seq_order if prepared else None,
                metadata.kda_cu_chunks if prepared else None,
            )
            for state in states
        ]

    run(True)
    run(False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(True)
    # Fixed token/sequence capacity, but different ordering and chunk counts.
    for lengths in ([1, 15, 47, 65], [17, 15, 64, 32], [62, 1, 1, 64]):
        metadata.prepare(_make_attention_metadata(lengths))
        assert pointers == (
            metadata.query_start_loc_long.data_ptr(),
            metadata.kda_seq_order.data_ptr(),
            metadata.kda_cu_chunks.data_ptr(),
        )
        immutable = [
            q,
            k,
            v,
            g,
            beta,
            offsets,
            slots,
            a_log,
            bias,
            metadata.kda_seq_order,
            metadata.kda_cu_chunks,
        ]
        snapshots = [tensor.clone() for tensor in immutable]
        for tensor in backing:
            tensor.copy_(initial)
        expected = run(False)
        expected_states = [tensor.clone() for tensor in backing]
        for replay in (False, True):
            for tensor in backing:
                tensor.copy_(initial)
            if replay:
                graph.replay()
                actual = captured
            else:
                actual = run(True)
            for output, reference, tensor, reference_state in zip(
                actual, expected, backing, expected_states
            ):
                assert torch.isfinite(output).all()
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
                torch.testing.assert_close(tensor, reference_state, rtol=0, atol=0)
                torch.testing.assert_close(tensor[[0, 5]], initial[[0, 5]], rtol=0, atol=0)
                torch.testing.assert_close(
                    tensor[:, row_size:], initial[:, row_size:], rtol=0, atol=0
                )
            for tensor, snapshot in zip(immutable, snapshots):
                torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)


def test_k3_prepare_materializes_stable_aligned_generation_indices() -> None:
    class KdaCacheManager:
        kda_verify_mode = KDAVerifyMode.FUSED_REPLAY

        def __init__(self) -> None:
            self._state_indices_buffer = DeviceCopyBuffer(
                torch.tensor([9, 4, 7], dtype=torch.int32, device="cuda"),
                site=CopySite.RECURRENT_STATE_INDICES,
            )

        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
            return self._state_indices_buffer.tensor[: len(request_ids)]

    manager = KdaCacheManager()
    metadata = KimiK3MambaMetadata(max_batch_size=3, chunk_size=8, max_num_tokens=8)
    seq_lens = torch.tensor([2, 1, 1], dtype=torch.int)
    attn_metadata = SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens.cuda(),
        num_contexts=1,
        num_ctx_tokens=2,
        kv_cache_manager=manager,
        request_ids=[10, 11, 12],
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int),
        ),
    )

    metadata.prepare(attn_metadata)

    assert metadata.state_indices[1:].data_ptr() % 16 != 0
    assert metadata.generation_state_indices is not None
    assert metadata.generation_state_indices.data_ptr() % 16 == 0
    aligned_data_ptr = metadata.generation_state_indices.data_ptr()
    torch.testing.assert_close(
        metadata.generation_state_indices,
        torch.tensor([4, 7], dtype=torch.int32, device="cuda"),
    )

    metadata.prepare(attn_metadata)

    assert metadata.generation_state_indices is not None
    assert metadata.generation_state_indices.data_ptr() == aligned_data_ptr

    attn_metadata.num_contexts = 0
    attn_metadata.num_ctx_tokens = 0
    metadata.prepare(attn_metadata)

    assert metadata.generation_state_indices is None


def test_prepare_fills_static_replay_slots_for_private_replay() -> None:
    """A manager with replay slots of its own gets them copied into one static buffer, so CUDA
    graphs keep reading the same address; otherwise the replay slots alias the state slots."""

    class StateIndexCacheManager:
        def __init__(self, state_indices: list[int]) -> None:
            self.state_indices = state_indices

        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> list[int]:
            return self.state_indices[: len(request_ids)]

    class PrivateReplayCacheManager(StateIndexCacheManager):
        replay_layer_group_id: int | None = 1

        def __init__(self, state_indices: list[int], replay_indices: list[int]) -> None:
            super().__init__(state_indices)
            self.replay_indices = replay_indices

        def get_replay_state_indices(self, request_ids: list[int]) -> list[int]:
            return self.replay_indices[: len(request_ids)]

    def decode_step(manager: StateIndexCacheManager) -> SimpleNamespace:
        seq_lens = torch.tensor([1, 1], dtype=torch.int)
        return SimpleNamespace(
            seq_lens=seq_lens,
            seq_lens_cuda=seq_lens.cuda(),
            num_contexts=0,
            num_ctx_tokens=0,
            kv_cache_manager=manager,
            request_ids=[10, 11],
            kv_cache_params=None,
        )

    manager = PrivateReplayCacheManager([4, 1], [6, 0])
    metadata = KimiK3MambaMetadata(max_batch_size=2, chunk_size=8, max_num_tokens=8)
    metadata.prepare(decode_step(manager))
    address = metadata.replay_state_indices.data_ptr()
    assert address != metadata.state_indices.data_ptr()
    torch.cuda.synchronize()
    assert metadata.replay_state_indices.tolist() == [6, 0]
    manager.replay_indices = [3, 5]
    metadata.prepare(decode_step(manager))
    torch.cuda.synchronize()
    assert metadata.replay_state_indices.data_ptr() == address
    assert metadata.replay_state_indices.tolist() == [3, 5]

    class LiveHistoryCacheManager(PrivateReplayCacheManager):
        # The 2FP4 history table owns its rows outside the V2 pools.
        replay_layer_group_id = None
        uses_replay_slots = True

    metadata.prepare(decode_step(LiveHistoryCacheManager([4, 1], [1, 0])))
    assert metadata.replay_state_indices.data_ptr() == address
    assert metadata.replay_state_indices.tolist() == [1, 0]

    coupled = KimiK3MambaMetadata(max_batch_size=2, chunk_size=8, max_num_tokens=8)
    coupled.prepare(decode_step(StateIndexCacheManager([4, 1])))
    assert coupled.replay_state_indices is coupled.state_indices


def test_k3_prepare_materializes_stable_aligned_generation_replay_indices() -> None:
    """With replay slots of their own, the generation requests' replay slots get a stable,
    16-byte-aligned copy like their state slots; without them the replay slots are the state
    slots."""

    class KdaCacheManager:
        kda_verify_mode = KDAVerifyMode.FUSED_REPLAY
        replay_layer_group_id = 1

        def __init__(self) -> None:
            self._state_indices_buffer = DeviceCopyBuffer(
                torch.tensor([9, 4, 7], dtype=torch.int32, device="cuda"),
                site=CopySite.RECURRENT_STATE_INDICES,
            )
            self.replay_slots = {10: 3, 11: 0, 12: 5}

        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
            return self._state_indices_buffer.tensor[: len(request_ids)]

        def get_replay_state_indices(self, request_ids: list[int]) -> list[int]:
            return [self.replay_slots[request_id] for request_id in request_ids]

    manager = KdaCacheManager()
    metadata = KimiK3MambaMetadata(max_batch_size=3, chunk_size=8, max_num_tokens=8)
    seq_lens = torch.tensor([2, 1, 1], dtype=torch.int)
    attn_metadata = SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens.cuda(),
        num_contexts=1,
        num_ctx_tokens=2,
        kv_cache_manager=manager,
        request_ids=[10, 11, 12],
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int),
        ),
    )

    metadata.prepare(attn_metadata)

    assert metadata.replay_state_indices is not metadata.state_indices
    assert metadata.replay_state_indices[1:].data_ptr() % 16 != 0
    aligned = metadata.generation_replay_state_indices
    assert aligned is not None and aligned.data_ptr() % 16 == 0
    torch.testing.assert_close(aligned, torch.tensor([0, 5], dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(
        metadata.generation_state_indices,
        torch.tensor([4, 7], dtype=torch.int32, device="cuda"),
    )

    manager.replay_slots = {10: 1, 11: 2, 12: 6}
    metadata.prepare(attn_metadata)
    assert metadata.generation_replay_state_indices.data_ptr() == aligned.data_ptr()
    torch.testing.assert_close(aligned, torch.tensor([2, 6], dtype=torch.int32, device="cuda"))

    # A generation-only batch starts at an aligned row and needs no copy.
    attn_metadata.num_contexts = 0
    attn_metadata.num_ctx_tokens = 0
    attn_metadata.seq_lens = torch.tensor([1, 1, 1], dtype=torch.int)
    attn_metadata.seq_lens_cuda = attn_metadata.seq_lens.cuda()
    metadata.prepare(attn_metadata)
    assert metadata.generation_replay_state_indices is None
    torch.testing.assert_close(
        metadata.replay_state_indices[:3], torch.tensor([1, 2, 6], dtype=torch.int32, device="cuda")
    )

    # Without replay slots of their own, the replay slots alias the state slots.
    manager.replay_layer_group_id = None
    attn_metadata.num_contexts = 1
    attn_metadata.num_ctx_tokens = 1
    metadata.prepare(attn_metadata)
    assert metadata.replay_state_indices is metadata.state_indices
    assert metadata.generation_replay_state_indices is metadata.generation_state_indices


@pytest.mark.parametrize("packed", [False, True])
def test_prepare_encodes_packed_prefill_state_indices(packed: bool) -> None:
    metadata = KimiK3MambaMetadata(max_batch_size=4, chunk_size=128, max_num_tokens=512)
    metadata.state_indices.copy_(torch.tensor([3, 1, 2, 0], dtype=torch.int32, device="cuda"))
    attn_metadata = _make_attention_metadata([16, 32, 48])
    mode = KDAVerifyMode.REPLAY_2FP4 if packed else KDAVerifyMode.INTERMEDIATE
    attn_metadata.kv_cache_manager = SimpleNamespace(kda_verify_mode=mode)
    attn_metadata.kv_cache_params.num_cached_tokens_per_seq = torch.tensor(
        [5, 0, 7], dtype=torch.int
    )

    metadata.prepare(attn_metadata)

    if not packed:
        assert metadata.kda_packed_state_indices is None
        return
    # Contexts without an initial state are encoded as ~slot.
    torch.testing.assert_close(
        metadata.kda_packed_state_indices,
        torch.tensor([3, -2, 2], dtype=torch.int32, device="cuda"),
    )
    data_ptr = metadata.kda_packed_state_indices.data_ptr()

    attn_metadata.kv_cache_params.num_cached_tokens_per_seq = torch.zeros(3, dtype=torch.int)
    metadata.prepare(attn_metadata)
    assert metadata.kda_packed_state_indices.data_ptr() == data_ptr
    torch.testing.assert_close(
        metadata.kda_packed_state_indices,
        torch.tensor([-4, -2, -3], dtype=torch.int32, device="cuda"),
    )

    metadata.prepare(_make_attention_metadata([]))
    assert metadata.kda_packed_state_indices is None


@pytest.mark.parametrize("mtp_replay", [True, False])
def test_k3_prepare_interleaves_generation_slots_for_the_mtp_replay(mtp_replay: bool) -> None:
    """The KDA MTP replay reads each generation row's (state slot, replay slot) as one pair."""

    class KdaCacheManager:
        kda_verify_mode = KDAVerifyMode.MTP_REPLAY if mtp_replay else KDAVerifyMode.FUSED_REPLAY
        replay_layer_group_id = 1

        def __init__(self) -> None:
            self._state_indices_buffer = DeviceCopyBuffer(
                torch.tensor([9, 4, 7], dtype=torch.int32, device="cuda"),
                site=CopySite.RECURRENT_STATE_INDICES,
            )
            self.replay_slots = {10: 3, 11: 0, 12: 5}

        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
            return self._state_indices_buffer.tensor[: len(request_ids)]

        def get_replay_state_indices(self, request_ids: list[int]) -> list[int]:
            return [self.replay_slots[request_id] for request_id in request_ids]

    metadata = KimiK3MambaMetadata(max_batch_size=3, chunk_size=8, max_num_tokens=8)
    seq_lens = torch.tensor([2, 1, 1], dtype=torch.int)
    metadata.prepare(
        SimpleNamespace(
            seq_lens=seq_lens,
            seq_lens_cuda=seq_lens.cuda(),
            num_contexts=1,
            num_ctx_tokens=2,
            kv_cache_manager=KdaCacheManager(),
            request_ids=[10, 11, 12],
            kv_cache_params=SimpleNamespace(
                num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int),
            ),
        )
    )
    torch.cuda.synchronize()
    pairs = metadata.generation_slot_pairs
    if not mtp_replay:
        assert pairs is None
        # The fused verify takes 16-byte-aligned copies of the misaligned slices.
        assert metadata.generation_state_indices.tolist() == [4, 7]
        assert metadata.generation_replay_state_indices.tolist() == [0, 5]
        return
    # The replay reads only the pairs: no aligned copies are made.
    assert metadata.generation_state_indices is None
    assert metadata.generation_replay_state_indices is None
    assert pairs.tolist() == [[4, 0], [7, 5]]
    assert pairs[:, 1].data_ptr() == pairs[:, 0].data_ptr() + 4
