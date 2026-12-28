# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the Kimi K3.1 KDA metadata (``ops/ssm/kda_metadata.KdaMetadata``).

On random mixed batches, the fields the K3.1 targets read hold the values worked out from the batch, and the
generation state indices are 16-byte aligned.
"""

import random
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_metadata import KdaMetadata
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAVerifyMode
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _ReplayCacheManager:
    """The two members the metadata reads from the KDA cache manager: the replay switch and the state slots.

    One fixed slot buffer for the manager's lifetime, as the engine's manager keeps it: the metadata requires a stable
    slot pointer across prepares (CUDA graphs replay it). ``set_slots`` writes a batch's slots into it.
    """

    kda_verify_mode = KDAVerifyMode.FUSED_REPLAY

    def __init__(self, capacity: int) -> None:
        self._state_indices_buffer = DeviceCopyBuffer(
            torch.zeros(capacity, dtype=torch.int32, device="cuda"),
            site=CopySite.RECURRENT_STATE_INDICES,
        )

    def set_slots(self, slots: list[int]) -> None:
        self._state_indices_buffer.tensor[: len(slots)].copy_(
            torch.tensor(slots, dtype=torch.int32, device="cuda")
        )

    def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
        return self._state_indices_buffer.tensor[: len(request_ids)]


def _make_mixed_batch(
    context_lengths: list[int], cached_tokens: list[int], num_generation: int, manager
) -> SimpleNamespace:
    seq_lens = torch.tensor(context_lengths + [1] * num_generation, dtype=torch.int)
    num_contexts = len(context_lengths)
    return SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens.cuda(),
        num_contexts=num_contexts,
        num_ctx_tokens=sum(context_lengths),
        kv_cache_manager=manager,
        request_ids=list(range(100, 100 + num_contexts + num_generation)),
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=torch.tensor(cached_tokens, dtype=torch.int),
        ),
    )


def _expected_fields(
    lengths: list[int], cached_tokens: list[int], num_generation: int, slots: list[int] | None
) -> dict[str, torch.Tensor | int | None]:
    """The fields the family's targets read after ``prepare``, worked out from the batch.

    A field a target starts reading gets its rule here. ``slots`` is ``None`` without a cache manager, which leaves
    the state indices unset.
    """
    n = len(lengths)
    starts = list(accumulate(lengths + [1] * num_generation, initial=0))
    order = sorted(range(n), key=lambda i: (-lengths[i], i))
    chunks = list(accumulate((-(-length // 16) for length in lengths), initial=0))
    expected: dict[str, torch.Tensor | int | None] = {
        "has_initial_states": torch.tensor(
            [cached > 0 for cached in cached_tokens], dtype=torch.bool
        ),
        "query_start_loc": torch.tensor(starts, dtype=torch.int32) if n else None,
        "query_start_loc_long": torch.tensor(starts, dtype=torch.long),
        "kda_seq_order": torch.tensor(order, dtype=torch.int32),
        "kda_cu_chunks": torch.tensor(chunks, dtype=torch.int32),
        "kda_max_seqlen": max(lengths, default=0),
        "generation_state_indices": None,
    }
    if slots is not None:
        expected["state_indices"] = torch.tensor(slots, dtype=torch.int32)
        # The generation slots start n int32 entries into the slot buffer: off a 16-byte boundary they are an aligned
        # copy, on one the targets take them from ``state_indices``.
        if num_generation and n % 4:
            expected["generation_state_indices"] = torch.tensor(slots[n:], dtype=torch.int32)
    return expected


def _assert_fields(
    metadata: KdaMetadata, expected: dict[str, torch.Tensor | int | None], where: str
) -> None:
    for name, value in expected.items():
        got = getattr(metadata, name)
        label = f"{name} ({where})"
        if not isinstance(value, torch.Tensor):
            assert not isinstance(got, torch.Tensor) and got == value, label
            continue
        assert isinstance(got, torch.Tensor) and got.is_cuda, label
        if name == "has_initial_states":
            # One flag per context at the head of a buffer sized for the largest batch.
            got = got[: value.shape[0]]
        # The kernels index these vectors by pointer: contiguous storage is part of the value.
        assert (got.dtype, got.shape, got.stride()) == (value.dtype, value.shape, (1,)), label
        assert got.tolist() == value.tolist(), label
    if expected["generation_state_indices"] is not None:
        assert metadata.generation_state_indices.data_ptr() % 16 == 0, where


@pytest.mark.parametrize("seed", range(1))
def test_prepare_fills_the_fields_the_targets_read(seed: int) -> None:
    """``prepare`` gives the fields the targets read their expected values, aligned generation indices included."""
    assert KdaMetadata.prefill_chunk_alignment == 16
    rng = random.Random(seed)
    max_batch_size = rng.choice([3, 4, 8, 16])

    def draw_batch(num_contexts: int, num_generation: int) -> tuple[list[int], int, list[int]]:
        lengths = [rng.randint(1, 4096 // max_batch_size) for _ in range(num_contexts)]
        return (
            lengths,
            num_generation,
            rng.sample(range(4 * max_batch_size), num_contexts + num_generation),
        )

    random_batches = []
    for _ in range(4):
        num_contexts = rng.randint(0, max_batch_size)
        num_generation = rng.randint(0 if num_contexts else 1, max_batch_size - num_contexts)
        random_batches.append(draw_batch(num_contexts, num_generation))
    # Fixed shapes: generation only, and one context request that puts the generation slots 4 bytes off a 16-byte
    # boundary of the slot buffer.
    batches = [draw_batch(0, max_batch_size), draw_batch(1, max_batch_size - 1)] + random_batches
    # One manager (or none) for all of a pass's batches, as an engine keeps one: the slot pointer stays stable.
    for manager in (None, _ReplayCacheManager(max_batch_size)):
        if manager is not None:
            assert manager.get_state_indices([], []).data_ptr() % 16 == 0
        metadata = KdaMetadata(max_batch_size=max_batch_size, chunk_size=128, max_num_tokens=4096)
        for b, (lengths, num_generation, slots) in enumerate(batches):
            # Contexts alternate between 0 and 128 cached tokens: a batch with two or more contexts has both,
            # and a position's flag flips between batches.
            cached_tokens = [128 if (i + b) % 2 else 0 for i in range(len(lengths))]
            if manager is not None:
                manager.set_slots(slots)
            metadata.prepare(_make_mixed_batch(lengths, cached_tokens, num_generation, manager))
            torch.cuda.synchronize()
            where = f"manager={manager is not None} batch={b} contexts={len(lengths)} generation={num_generation}"
            expected = _expected_fields(
                lengths, cached_tokens, num_generation, slots if manager is not None else None
            )
            _assert_fields(metadata, expected, where)
