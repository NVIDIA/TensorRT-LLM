# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention context parallelism over CSA2 on two ranks.

Every rank runs one CSA2 layer twice over the same scheduled batches: once
alone (the reference, all rows on this rank) and once as a rank of an
attention-CP group (its slice of the rows, split by token or kept whole per
request). Each output row must match the reference unless its top-k selection
flipped on a near tie, and the group's cache replicas must hold identical bytes.
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

WORLD_SIZE = 2
HIDDEN = 32
PROMPTS = {41: 70, 97: 9, 113: 3}
# (request id, first position, rows) of each context in a scheduled batch.
BATCHES = (
    # Request 41 ends at an odd position: its half pair waits on the tail rank.
    ((41, 0, 37), (97, 0, 9)),
    # The odd start reads that half-pair state on the other rank.
    ((41, 37, 33),),
    # Too short to split: one rank computes it, the other only receives rows.
    ((113, 0, 3),),
)


def _manager(layout, mapping):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    return CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_gpu_total_bytes=256 << 20,
            enable_swa_scratch_reuse=False,
        ),
        CacheType.SELFKONLY,
        num_layers=1,
        tokens_per_block=128,
        max_seq_len=128,
        max_batch_size=len(PROMPTS),
        max_input_len=128,
        max_num_tokens=256,
        mapping=mapping,
        dtype=DataType.BF16,
        vocab_size=128,
        layout=layout,
    )


def _allocate(manager):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import SamplingConfig

    requests = {}
    for request_id, prompt_len in PROMPTS.items():
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=list(range(1, prompt_len + 1)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert manager.prepare_context(request)
        assert manager.resize_context(request, prompt_len)
        requests[request_id] = request
    manager._stream.synchronize()
    return requests


def _metadata(manager, batch, mapping=None):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata = CSA2TrtllmMetadata(
        max_num_requests=len(PROMPTS), max_num_tokens=256, kv_cache_manager=manager, mapping=mapping
    )
    metadata.request_ids = [request_id for request_id, _, _ in batch]
    metadata.num_contexts = len(batch)
    metadata.prompt_lens = [PROMPTS[request_id] for request_id, _, _ in batch]
    metadata.seq_lens = torch.tensor([rows for _, _, rows in batch], dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[start for _, start, _ in batch]
    )
    return metadata


def _rows(manager, request_id, layer, role, positions, page_rows, read):
    """Packed cache rows of ``positions`` read through ``manager``'s page tables."""
    pages = manager.get_cache_indices(request_id, layer, role)
    assert all(pages[position // page_rows] >= 0 for position in positions)
    slots = torch.tensor(
        [pages[position // page_rows] * page_rows + position % page_rows for position in positions],
        dtype=torch.int64,
        device="cuda",
    )
    return read(slots)


def _logical_cache(manager, layout, progress):
    """This rank's cache rows of every computed position, by kind, in ``(request, position)``
    order."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import read_index_rows

    block = manager.tokens_per_block
    ratio = layout.compress_ratios[0]
    swa = manager.get_swa_buffer(0)
    main = manager.get_main_buffer(0)
    index = manager.get_index_pages(0)
    parts = {}
    for request_id, end in sorted(progress.items()):
        groups = range(end // ratio)
        found = {
            "swa": _rows(
                manager, request_id, 0, CSA2CacheRole.SWA, range(end), block, lambda s: swa[s]
            ),
            "main": _rows(
                manager,
                request_id,
                0,
                CSA2CacheRole.GLOBAL,
                groups,
                block // ratio,
                lambda s: main[s],
            ),
            "index": _rows(
                manager,
                request_id,
                0,
                CSA2CacheRole.GLOBAL,
                groups,
                block // ratio,
                lambda s: read_index_rows(index, s),
            ),
        }
        if ratio == 2 and end % 2:
            for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
                state = manager.get_buffers(0, role)
                pages = manager.get_cache_indices(request_id, 0, role)
                tail = state[pages[(end - 1) // block], (end - 1) % block]
                found[f"tail {role.name.lower()}"] = tail.view(torch.uint8).reshape(1, -1)
        for kind, rows in found.items():
            parts.setdefault(kind, []).append(rows)
    return {kind: torch.cat(rows) for kind, rows in parts.items()}


@torch.inference_mode()
def _check_rank(ratio: int, min_split_tokens: int) -> None:
    import tensorrt_llm
    from tensorrt_llm._torch.attention.attention_cp_plan import build_attention_cp_plan
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.distributed.ops import allgather
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    os.environ["TLLM_ATTENTION_CP_CONSISTENCY_CHECK"] = "1"
    mapping = Mapping(
        world_size=WORLD_SIZE,
        rank=rank,
        tp_size=WORLD_SIZE,
        moe_ep_size=WORLD_SIZE,
        enable_attention_cp=True,
    )
    model_mapping = mapping.attention_cp_model_view()
    layout = CSA2Layout((ratio,), (0,), (0,), index_topk=4, window_size=8)
    reference_manager = _manager(layout, Mapping())
    group_manager = _manager(layout, mapping)
    reference_requests = _allocate(reference_manager)
    group_requests = _allocate(group_manager)

    torch.manual_seed(2026)
    with torch.device("cuda"):
        model = DeepseekV41Attention(
            layout,
            0,
            PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gptj,
                rope=RopeParams(dim=64, theta=160000, max_positions=128),
                is_neox=False,
            ),
            hidden_size=HIDDEN,
            num_heads=8,
            head_dim=512,
            q_lora_rank=32,
            o_lora_rank=16,
            num_groups=2,
            index_heads=2,
        )
        for name, parameter in model.named_parameters():
            parameter.fill_(1) if name.endswith("norm.weight") else parameter.normal_(std=0.1)
        for manager in (reference_manager, group_manager):
            for pool in (
                manager.get_swa_buffer(0),
                manager.get_main_buffer(0),
                manager.get_index_pages(0),
            ):
                pool.zero_()

    progress = {}
    for step, batch in enumerate(BATCHES):
        torch.manual_seed(100 + step)
        hidden = torch.randn(sum(rows for _, _, rows in batch), HIDDEN, device="cuda").bfloat16()

        reference = _metadata(reference_manager, batch)
        reference.prepare()
        reference.begin_model_forward()
        expected = model(hidden, reference.csa2_positions, reference)

        group = _metadata(group_manager, batch, model_mapping)
        plan = build_attention_cp_plan(
            [start for _, start, _ in batch],
            [rows for _, _, rows in batch],
            [request_id for request_id, _, _ in batch],
            [],
            [],
            [],
            cp_size=WORLD_SIZE,
            cp_rank=rank,
            min_split_tokens=min_split_tokens,
        )
        group.apply_attention_cp_plan(plan)
        group.prepare()
        # The runner exchanges these counts after preparation.
        group.all_rank_num_tokens = list(plan.rank_num_rows)
        group.begin_model_forward()
        rows = [
            row for begin, length in plan.group_row_ranges() for row in range(begin, begin + length)
        ]
        if rows:
            actual = model(hidden[rows], group.csa2_positions, group)
        else:
            assert plan.num_local_rows == 0 and max(plan.rank_num_rows) > 0
            model.participate_in_attention_cp(group)
        torch.cuda.synchronize()

        for request_id, start, length in batch:
            progress[request_id] = start + length
        local = _logical_cache(group_manager, layout, progress)
        reference_cache = _logical_cache(reference_manager, layout, progress)
        assert {kind: part.shape for kind, part in local.items()} == {
            kind: part.shape for kind, part in reference_cache.items()
        }
        # Quantized rows equal to the single-rank cache's; GEMM row counts differ
        # between the two runs, so a few rows may round differently.
        equal_rows = {
            kind: round((part == reference_cache[kind]).all(1).float().mean().item(), 3)
            for kind, part in local.items()
        }
        swa_keys = [(r, p) for r, end in sorted(progress.items()) for p in range(end)]
        swa_differs = torch.nonzero(~(local["swa"] == reference_cache["swa"]).all(1)).flatten()
        report = (
            f"step {step}, rank {rank}, cache rows equal to single-rank: {equal_rows}; "
            f"SWA rows differing at {[swa_keys[i] for i in swa_differs.tolist()[:8]]}"
        )
        failure = None
        if rows:
            reference_rows = expected[rows].float()
            finite = torch.isfinite(actual).all(1)
            mismatched = (
                (actual.float() - reference_rows).abs() > 0.03 + 0.03 * reference_rows.abs()
            ).any(1)
            # Row-count dependent GEMM rounding can flip a near-tie top-k
            # selection; a row may differ only where its selection changed.
            same_selection = (
                group.csa2_indices[0].sort(1).values
                == reference.csa2_indices[0][rows].sort(1).values
            ).all(1)
            unexplained = torch.nonzero(mismatched & same_selection).flatten().tolist()
            if not torch.isfinite(reference_rows).all():
                failure = f"{report}; reference is not finite"
            elif not finite.all():
                failure = (
                    f"{report}; local rows {torch.nonzero(~finite).flatten().tolist()} "
                    "are not finite"
                )
            elif unexplained:
                failure = f"{report}; local rows {unexplained} differ under the same selection"
            elif (~same_selection).float().mean().item() > 0.25:
                failure = (
                    f"{report}; {(~same_selection).sum().item()} of {len(rows)} local rows "
                    "selected other compressed rows"
                )
        packed = torch.cat([part.reshape(-1) for part in local.values()])
        replicas = allgather(packed.view(1, -1), model_mapping, dim=0)
        if failure is None:
            for other in range(WORLD_SIZE):
                if not torch.equal(replicas[other], packed):
                    failure = f"{report}; cache replica of rank {other} differs"
        # Every rank joins each collective before any of them raises.
        failed = allgather(
            torch.tensor([[failure is not None]], dtype=torch.int32, device="cuda"),
            model_mapping,
            dim=0,
        )
        assert failure is None, failure
        assert not failed.any(), f"step {step}: another rank of the group failed"

    for request in reference_requests.values():
        reference_manager.free_resources(request)
    for request in group_requests.values():
        group_manager.free_resources(request)
    reference_manager.shutdown()
    group_manager.shutdown()


def _run_rank(ratio: int, min_split_tokens: int) -> bool:
    try:
        _check_rank(ratio, min_split_tokens)
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < WORLD_SIZE, reason="needs 2 GPUs")
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="CSA2 native kernels require Blackwell or newer",
)
# Token-level splits every chunk of at least 8 rows; request-level keeps each chunk whole.
@pytest.mark.parametrize("min_split_tokens", [8, 1 << 30], ids=["token", "request"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_attention_cp_matches_single_rank(ratio, min_split_tokens):
    with MPIPoolExecutor(max_workers=WORLD_SIZE) as executor:
        assert all(executor.map(_run_rank, [ratio] * WORLD_SIZE, [min_split_tokens] * WORLD_SIZE))


def _reference_paged_slots(keys, pages, page_size, floors=None):
    requests, positions = keys[:, 0].long(), keys[:, 1].long()
    safe = requests.clamp(0, pages.shape[0] - 1)
    columns = positions.clamp_min(0) // page_size
    physical = pages[safe, columns.clamp(max=pages.shape[1] - 1)].long()
    valid = (
        (requests >= 0)
        & (requests < pages.shape[0])
        & (positions >= 0)
        & (columns < pages.shape[1])
        & (physical >= 0)
    )
    if floors is not None:
        valid &= positions >= floors[safe]
    return torch.where(valid, physical * page_size + positions % page_size, -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("with_floors", [False, True])
def test_paged_slots_match_reference(with_floors):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.attention_cp import (
        paged_slots,
        paged_slots_by_layer,
    )

    torch.manual_seed(1)
    device = "cuda"
    page_size, requests, rows = 128, 7, 5000
    widths = [9, 4, 12, 9]
    # Strided views of separate tables, as the metadata binds them; None is a layer
    # without a bound table, whose descriptor row is zeros.
    tables = [
        torch.randint(-1, 900, (requests, width + 2), dtype=torch.int32, device=device)[:, :width]
        for width in widths
    ]
    layers = [tables[0], None, tables[1], tables[2], tables[3]]
    descriptors = torch.tensor(
        [
            (0, 0, 0, 0)
            if pages is None
            else (pages.data_ptr(), pages.stride(0), pages.shape[0], pages.shape[1])
            for pages in layers
        ],
        dtype=torch.int64,
        device=device,
    )
    keys = torch.stack(
        [
            torch.randint(-1, requests + 1, (rows,), device=device),
            torch.randint(-5, page_size * (max(widths) + 1), (rows,), device=device),
        ],
        dim=1,
    ).int()
    floors = torch.randint(0, 3 * page_size, (requests,), device=device) if with_floors else None
    torch.testing.assert_close(
        paged_slots(keys, tables[0], page_size, floors),
        _reference_paged_slots(keys, tables[0], page_size, floors),
        rtol=0,
        atol=0,
    )
    slots = paged_slots_by_layer(keys, descriptors, page_size, floors)
    assert slots.shape == (len(layers), rows)
    for layer, pages in enumerate(layers):
        expected = (
            torch.full((rows,), -1, dtype=torch.int64, device=device)
            if pages is None
            else _reference_paged_slots(keys, pages, page_size, floors)
        )
        torch.testing.assert_close(slots[layer], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_query_keys_match_reference():
    from tensorrt_llm._torch.attention.backends.sparse.csa2.attention_cp import query_keys

    torch.manual_seed(0)
    device = "cuda"
    requests, rows, capacity = 6, 2500, 3100
    token_requests = torch.randint(0, requests, (rows,), device=device)
    positions = torch.randint(0, 10_000, (rows,), dtype=torch.int32, device=device)
    publishing = torch.rand(requests, device=device) < 0.5
    keep = publishing[token_requests]
    expected = torch.full((capacity, 2), -1, dtype=torch.int32, device=device)
    expected[:rows, 0] = torch.where(keep, token_requests, -1).int()
    expected[:rows, 1] = torch.where(keep, positions, -1)
    torch.testing.assert_close(
        query_keys(capacity, token_requests, positions, publishing), expected, rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# No local rows, and fewer than the capacity: the remaining rows stay zero.
@pytest.mark.parametrize("local_rows", [0, 37])
def test_layer_rows_gather_and_scatter_match_reference(local_rows):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.attention_cp import (
        gather_layer_rows,
        scatter_layer_rows,
    )

    torch.manual_seed(2)
    device = "cuda"
    width, pool_rows, capacity = 528, 2000, 300
    # Row views of separate byte pools with padded strides, as the cache binds them.
    pools = [
        torch.randint(0, 256, (pool_rows, width + pad), dtype=torch.uint8, device=device)[:, :width]
        for pad in (0, 16, 64)
    ]
    layers = len(pools)
    slots = torch.randint(-1, pool_rows, (layers, local_rows), dtype=torch.int64, device=device)

    rows = gather_layer_rows(pools, slots, capacity)

    assert rows.shape == (capacity, layers, width)
    expected = torch.zeros_like(rows)
    for layer, pool in enumerate(pools):
        valid = slots[layer] >= 0
        expected[:local_rows][valid, layer] = pool[slots[layer][valid]]
    torch.testing.assert_close(rows, expected, rtol=0, atol=0)

    # Distinct destination slots per layer, so the reference order does not matter.
    packed = torch.randint(0, 256, (capacity, layers, width), dtype=torch.uint8, device=device)
    targets = torch.stack(
        [torch.randperm(pool_rows, device=device)[:capacity] for _ in range(layers)]
    )
    targets[:, ::3] = -1
    expected_pools = [pool.clone() for pool in pools]
    for layer, pool in enumerate(expected_pools):
        valid = targets[layer] >= 0
        pool[targets[layer][valid]] = packed[valid, layer]

    scatter_layer_rows(pools, targets, packed)

    for pool, expected_pool in zip(pools, expected_pools):
        torch.testing.assert_close(pool, expected_pool, rtol=0, atol=0)


def _reference_owner_keys(
    capacity, rows, ratio, kv_lens, lengths, query_base, source_base, source_lengths, main, publish
):
    keys = torch.full((capacity, 2), -1, dtype=torch.int32, device=kv_lens.device)
    starts = kv_lens.int() - lengths
    source_starts = source_base + (starts - query_base)
    counts = (source_starts + source_lengths) // ratio - source_starts // ratio
    cumulative = counts.cumsum(0).int()
    offsets = torch.arange(rows, device=keys.device, dtype=torch.int32)
    owners = torch.searchsorted(cumulative, offsets, right=True)
    valid = owners < counts.numel()
    owners = owners.clamp(max=counts.numel() - 1)
    groups = source_starts[owners] // ratio + offsets - (cumulative - counts)[owners]
    valid &= (groups >= 0) & (main[:rows] >= 0)
    valid &= publish[owners]
    keys[:rows, 0] = torch.where(valid, owners.int(), -1)
    keys[:rows, 1] = torch.where(valid, groups, -1)
    return keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# A single request, and more requests than one scan chunk (64) but not a multiple of it.
@pytest.mark.parametrize("requests", [1, 150])
# Uncompressed and compressed sources.
@pytest.mark.parametrize("ratio", [1, 4])
def test_owner_keys_match_reference(requests, ratio):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.attention_cp import owner_keys

    torch.manual_seed(requests * 10 + ratio)
    device = "cuda"

    def ints(low, high):
        return torch.randint(low, high, (requests,), dtype=torch.int32, device=device)

    lengths = ints(0, 300)
    kv_lens = lengths + ints(0, 5000)
    query_base = ints(0, 5000)
    # Some sources start before position 0: their first groups are negative and never publish.
    source_base = ints(-400, 400)
    source_lengths = torch.where(ints(0, 4) == 0, 0, ints(1, 600))
    publishing = torch.rand(requests, device=device) < 0.8
    total = int(
        (
            (source_base + kv_lens - lengths - query_base + source_lengths).div(
                ratio, rounding_mode="floor"
            )
            - (source_base + kv_lens - lengths - query_base).div(ratio, rounding_mode="floor")
        ).sum()
    )
    for rows in sorted({0, total // 2, total, total + 37}):
        capacity = rows + 500
        main = torch.randint(-1, 1 << 20, (capacity,), dtype=torch.int64, device=device)
        args = (
            capacity,
            rows,
            ratio,
            kv_lens,
            lengths,
            query_base,
            source_base,
            source_lengths,
            main,
            publishing,
        )
        torch.testing.assert_close(owner_keys(*args), _reference_owner_keys(*args), rtol=0, atol=0)
