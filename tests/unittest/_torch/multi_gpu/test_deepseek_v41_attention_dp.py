# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention DP with sharded Engram and bounded encoder/decoder replay.

Run directly on one node, or under ``mpirun -n 8 pytest ... -k world8`` on two
four-GPU nodes. The external-MPI path uses node-local ranks for CUDA devices.
"""

import gc
import pickle
import sys
import weakref
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from _torch.moe.test_deepseek_v41_parallel_moe import _local_mpi_topology
from _torch.moe.test_deepseek_v41_parallel_moe import (
    parallel_moe_executor as _parallel_moe_executor,
)
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from utils.util import skip_pre_blackwell

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.distributed import AllReduceStrategy
from tensorrt_llm._torch.models.modeling_deepseekv41 import (
    DeepseekV41Engram,
    _ExchangedEngramLookup,
)
from tensorrt_llm._torch.modules.engram import EngramConfig, EngramHashProvider, adp_exchange
from tensorrt_llm._torch.modules.engram.functional import engram_gate
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)
parallel_moe_executor = _parallel_moe_executor

_HEAD_DIM = 128
_HIDDEN_DIM = 64
_HC_MULT = 4


def _buckets(num_heads: int) -> list[int]:
    return [32 + (head * 19) % 97 for head in range(num_heads)]


def _checkpoint(num_heads: int, mxfp4: bool = False) -> dict[str, torch.Tensor]:
    """An E4M3 table, or with ``mxfp4`` an MXFP4 one: uint8 E2M1 pairs, element ``2k`` in byte ``k``'s
    low nibble."""
    generator = torch.Generator().manual_seed(31)
    rows = sum(_buckets(num_heads))
    if mxfp4:
        weight = torch.randint(
            0, 256, (rows, _HEAD_DIM // 2), dtype=torch.uint8, generator=generator
        )
    else:
        weight = (torch.randn(rows, _HEAD_DIM, generator=generator) * 0.1).to(torch.float8_e4m3fn)
    return {
        "weight": weight,
        "scale": torch.randint(
            124, 129, (rows, _HEAD_DIM // 32), dtype=torch.uint8, generator=generator
        ).view(torch.float8_e8m0fnu),
    }


_E2M1_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _table_values(weight: torch.Tensor) -> torch.Tensor:
    """FP32 elements of an E4M3 or uint8 E2M1-pair (low nibble first) table."""
    if weight.dtype != torch.uint8:
        return weight.float()
    return _E2M1_VALUES[torch.stack([weight & 0xF, weight >> 4], dim=-1).flatten(-2).long()]


def _config(num_heads: int) -> EngramConfig:
    return EngramConfig(
        max_ngram_size=4,
        n_head_per_ngram=num_heads // 3,
        n_embed_per_ngram=num_heads // 3 * _HEAD_DIM,
        layer_ids=[0],
        hidden_size=_HIDDEN_DIM,
        hc_mult=_HC_MULT,
        dtype=torch.bfloat16,
    )


def _hash_provider(num_heads: int) -> EngramHashProvider:
    provider = EngramHashProvider.__new__(EngramHashProvider)
    provider._pending_history_seeds = {}
    provider.config = _config(num_heads)
    provider._lookup_table = torch.arange(1024)
    provider._pad_id = 0
    provider._multipliers = {0: torch.tensor([17, 31, 43, 59])}
    width = num_heads // 3
    buckets = _buckets(num_heads)
    provider._moduli_ints = {
        0: [buckets[start : start + width] for start in range(0, num_heads, width)]
    }
    provider._moduli_keys = {0: tuple(tuple(moduli) for moduli in provider._moduli_ints[0])}
    provider._modules = {0: [torch.tensor(sizes) for sizes in provider._moduli_ints[0]]}
    provider._device = None
    provider._cached_hashes = None
    provider._cached_hashes_store = {}
    provider._captured_shapes = set()
    provider._cached_hash_stacks = {}
    provider._multiplier_stack = None
    provider._moduli_stack = (provider._moduli_keys[0],)
    provider._history = None
    provider._history_row_of = {}
    provider._history_free_rows = []
    provider._history_host_staging = {}
    provider._decode_row_map = None
    return provider


def _module(world_size: int, rank: int, num_heads: int, mxfp4: bool = False) -> DeepseekV41Engram:
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        tp_size=world_size,
        enable_attention_dp=True,
        gpus_per_node=torch.cuda.device_count(),
    )
    with pytest.MonkeyPatch.context() as settings:
        settings.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "trtllm")
        with torch.device("cuda"):
            module = DeepseekV41Engram(
                layer_id=0,
                config=_config(num_heads),
                vocab_sizes_flat=_buckets(num_heads),
                stream=torch.cuda.Stream(),
                mapping=mapping,
                allreduce_strategy=AllReduceStrategy.NCCL,
                table_mxfp4=mxfp4,
            )
        module.multi_head_embedding.load_weights(_checkpoint(num_heads, mxfp4))
    generator = torch.Generator().manual_seed(47)
    out_features, in_features = module.kv_proj.weight.shape
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.01).to(
        torch.float8_e4m3fn
    )
    scale = torch.randint(
        124, 129, (out_features // 32, in_features // 32), dtype=torch.uint8, generator=generator
    ).view(torch.float8_e8m0fnu)
    module.kv_proj.load_weights([{"weight": weight, "scale": scale}])
    module.post_load_weights()
    assert module.kv_proj.quant_method.use_cutlass, "dequantized WKV is not native FP8 execution"
    assert module.kv_proj.weight.dtype == torch.float8_e4m3fn
    assert module.kv_proj.weight_scale.dtype == torch.uint8
    assert module.multi_head_embedding.weight.is_pinned()
    assert module.multi_head_embedding.scale.is_pinned()
    group = _head_group_size(world_size, num_heads)
    assert module.multi_head_embedding.shard_heads == (group is not None)
    assert module.exchange_size == (group or world_size)
    assert module.exchange_start == rank - rank % module.exchange_size
    assert module.multi_head_embedding.weight.shape[0] < sum(_buckets(num_heads))
    return module


def _head_group_size(world_size: int, num_heads: int) -> int | None:
    """Ranks that hold one copy of every head, or None for row shards."""
    sizes = [d for d in range(2, world_size + 1) if world_size % d == 0 and num_heads % d == 0]
    return max(sizes, default=None)


def _dense_lookup(
    indices: torch.Tensor,
    num_heads: int,
    checkpoint: dict[str, torch.Tensor] | None = None,
    mxfp4: bool = False,
) -> torch.Tensor:
    checkpoint = _checkpoint(num_heads, mxfp4) if checkpoint is None else checkpoint
    scales = torch.exp2(checkpoint["scale"].view(torch.uint8).float() - 127)
    table = (_table_values(checkpoint["weight"]) * scales.repeat_interleave(32, dim=-1)).to(
        device="cuda", dtype=torch.bfloat16
    )
    offsets = torch.tensor([0, *_buckets(num_heads)[:-1]], device="cuda").cumsum(0)
    return table[indices + offsets].flatten(1)


def _indices(rank: int, num_tokens: int, num_heads: int) -> torch.Tensor:
    tokens = torch.arange(num_tokens, device="cuda")[:, None]
    heads = torch.arange(num_heads, device="cuda")[None, :]
    buckets = torch.tensor(_buckets(num_heads), device="cuda")
    return (tokens * 7 + heads * 13 + rank * 17 + 3) % buckets


def _hidden(rank: int, num_tokens: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(53 + rank)
    return torch.randn(num_tokens, _HC_MULT, _HIDDEN_DIM, generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )


def _expected(
    module: DeepseekV41Engram, hidden: torch.Tensor, embeddings: torch.Tensor
) -> torch.Tensor:
    if hidden.shape[0] == 0:
        return hidden
    # Compare collectives against an independent lookup with the same FP8 arithmetic.
    return engram_gate(
        hidden,
        module.kv_proj(embeddings),
        module.query_norm_weight,
        module.key_norm_weight,
        module.norm_eps,
        add_residual=True,
    )


def _check_forward(module: DeepseekV41Engram, rank: int, counts: list[int], num_heads: int) -> None:
    indices = _indices(rank, counts[rank], num_heads)
    hidden = _hidden(rank, counts[rank])
    prefetched = module.precompute(indices, all_rank_num_tokens=counts)
    torch.cuda.current_stream().wait_event(module.sync_event)
    start = module.exchange_start
    assert prefetched.embeddings.shape[0] == sum(counts[start : start + module.exchange_size])
    projection_inputs = []
    hook = module.kv_proj.register_forward_pre_hook(
        lambda _, args: projection_inputs.append(args[0])
    )
    try:
        actual = module(hidden, prefetched, add_residual=True)
    finally:
        hook.remove()
    reference = _dense_lookup(indices, num_heads, mxfp4=module.table_mxfp4)
    if counts[rank]:
        assert len(projection_inputs) == 1
        torch.testing.assert_close(projection_inputs[0], reference, rtol=0, atol=0)
        assert reference.count_nonzero() > 0
    else:
        assert not projection_inputs
    torch.testing.assert_close(actual, _expected(module, hidden, reference), rtol=0, atol=0)


def _check_graph(module: DeepseekV41Engram, rank: int, world_size: int, num_heads: int) -> None:
    provider = _hash_provider(num_heads)
    capacity = 4
    counts = [capacity] * world_size
    tokens = torch.tensor([11 + rank, 23 + rank], device="cuda")
    full_tokens = tokens.clone()
    hashes = provider.compute_hashes(
        tokens,
        position_ids=torch.arange(2, device="cuda"),
        request_ids=[rank + 1],
        seq_lens_host=torch.tensor([2]),
        max_seq_len=32,
        padded_num_tokens=capacity,
    )[0]
    pointer = hashes.data_ptr()
    hidden = _hidden(rank, capacity)

    def forward() -> torch.Tensor:
        cached = provider.compute_hashes(tokens, padded_num_tokens=capacity)[0]
        prefetched = module.precompute(cached, all_rank_num_tokens=counts)
        torch.cuda.current_stream().wait_event(module.sync_event)
        return module(hidden, prefetched, add_residual=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    graph = torch.cuda.CUDAGraph()
    projection_inputs = []
    hook = module.kv_proj.register_forward_pre_hook(
        lambda _, args: projection_inputs.append(args[0])
    )
    try:
        with torch.cuda.graph(graph):
            captured = forward()
    finally:
        hook.remove()
    assert len(projection_inputs) == 1

    for step in range(3):
        real_count = 1 + (rank + step) % 3
        next_tokens = torch.arange(real_count, device="cuda") + 37 + rank * 7 + step * 13
        positions = torch.arange(real_count, device="cuda") + full_tokens.numel()
        full_tokens = torch.cat((full_tokens, next_tokens))
        refreshed = provider.refresh_captured_hashes(
            next_tokens,
            position_ids=positions,
            request_ids=[rank + 1],
            seq_lens_host=torch.tensor([real_count]),
            max_seq_len=32,
            padded_num_tokens=capacity,
        )[0]
        assert refreshed.data_ptr() == pointer
        whole_prompt = _hash_provider(num_heads).compute_hashes(full_tokens)[0]
        torch.testing.assert_close(
            refreshed[:real_count], whole_prompt[-real_count:], rtol=0, atol=0
        )
        assert not refreshed[real_count:].count_nonzero()
        hidden.add_(0.0625)
        graph.replay()
        torch.cuda.synchronize()
        reference = _dense_lookup(refreshed, num_heads, mxfp4=module.table_mxfp4)
        torch.testing.assert_close(projection_inputs[0], reference, rtol=0, atol=0)
        torch.testing.assert_close(captured, _expected(module, hidden, reference), rtol=0, atol=0)


@torch.inference_mode()
def _run_rank(world_size: int, num_heads: int, mxfp4: bool = False) -> bool:
    rank = tensorrt_llm.mpi_rank()
    local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = local_comm.Get_rank()
    local_comm.Free()
    torch.cuda.set_device(local_rank)
    module = _module(world_size, rank, num_heads, mxfp4)
    patterns = [
        [3] * world_size,
        [2, 5] + [1] * (world_size - 2),
        [0, 5] + [0] * (world_size - 2),
        [0] * world_size,
    ]
    if world_size > 2:
        # Head groups: the first group idle, the rest busy.
        patterns.append([0, 0, 2] + [3] * (world_size - 3))
    for counts in patterns:
        _check_forward(module, rank, counts, num_heads)
    _check_graph(module, rank, world_size, num_heads)
    if (
        world_size in (2, 4)
        and module.exchanges_token_rows
        and module.kv_proj.supports_packed_input()
    ):
        # The context overlap path, with idle ranks, matches the standard path.
        counts = [0, 300, 7, 0][:world_size]
        indices, hidden = _indices(rank, counts[rank], num_heads), _hidden(rank, counts[rank])
        prefetched = module.precompute(indices, all_rank_num_tokens=counts)
        torch.cuda.current_stream().wait_event(module.sync_event)
        expected = module(hidden, prefetched, add_residual=True)
        projected = module.project_lookup(module.precompute_lookup(indices, counts))
        torch.cuda.current_stream().wait_event(module.sync_event)
        actual = module(hidden, projected, add_residual=True)
        torch.testing.assert_close(actual, expected, rtol=2**-7, atol=1e-5)
    if world_size >= 4:
        # The peer-memory hash exchange and owner push against the same dense lookup.
        exchange = adp_exchange.EngramAdpExchange.create(
            module.mapping,
            module.exchange_start,
            module.exchange_size,
            capacity=8,
            heads=num_heads,
            dim=_HEAD_DIM,
            num_layers=2,
        )
        graph = _check_exchange(module, exchange, rank, world_size, num_heads)
        # Free the graph and the IPC peer buffers on every rank before any pool worker can exit.
        graph.reset()
        released = weakref.ref(exchange)
        del graph, exchange
        gc.collect()
        assert released() is None, "the exchange's peer buffers outlived the test"
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
    torch.cuda.synchronize()
    return True


@skip_pre_blackwell
@pytest.mark.parametrize(
    "world_size,num_heads,mxfp4",
    [
        pytest.param(8, 24, False, id="world8-head-sharded"),
        pytest.param(4, 24, False, id="world4-head-sharded"),
        pytest.param(2, 24, False, id="world2-head-sharded"),
        pytest.param(2, 3, False, id="world2-row-sharded"),
        # MXFP4 tables: lookups, packed rows and the owner push widen E2M1 to E4M3.
        pytest.param(4, 24, True, id="world4-head-sharded-mxfp4"),
        # Heads not divisible by the world: one copy of every head per rank group.
        pytest.param(4, 6, False, id="world4-head-groups"),
        pytest.param(8, 12, False, id="world8-head-groups"),
    ],
)
def test_attention_dp_engram(world_size: int, num_heads: int, mxfp4: bool) -> None:
    external_world = tensorrt_llm.mpi_world_size()
    if external_world > 1:
        if external_world != world_size:
            pytest.skip(f"MPI launch has {external_world} ranks, test requires {world_size}")
        assert _run_rank(world_size, num_heads, mxfp4)
        return
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"need {world_size} local GPUs or an external MPI launch")
    with MPIPoolExecutor(max_workers=world_size) as executor:
        assert all(
            executor.map(
                _run_rank, [world_size] * world_size, [num_heads] * world_size, [mxfp4] * world_size
            )
        )


def _exchange_checkpoint(num_heads: int, mxfp4: bool = False) -> dict[str, torch.Tensor]:
    """``_checkpoint`` with negative zeros and UE8M0 code 0 (FP32-subnormal products)."""
    checkpoint = _checkpoint(num_heads, mxfp4)
    weight = checkpoint["weight"].view(torch.uint8).clone()
    scale = checkpoint["scale"].view(torch.uint8).clone()
    weight[::7, ::5] = 0x88 if mxfp4 else 0x80
    scale[::13, 0] = 0
    if not mxfp4:
        weight = weight.view(torch.float8_e4m3fn)
    return {"weight": weight, "scale": scale.view(torch.float8_e8m0fnu)}


def _check_exchange(
    module: DeepseekV41Engram,
    exchange: adp_exchange.EngramAdpExchange,
    rank: int,
    world_size: int,
    num_heads: int,
) -> torch.cuda.CUDAGraph:
    """The peer-memory exchange of two layers' lookups equals the dense lookup bit for bit (and so
    the NCCL path): counts with idle ranks and idle groups, forwards issued back to back with NCCL
    forwards between them, and CUDA graph replays of the whole exchange with fresh hash rows."""
    checkpoint = _exchange_checkpoint(num_heads, module.table_mxfp4)
    module.multi_head_embedding.load_weights(checkpoint)
    capacity = exchange.capacity
    start, size = module.exchange_start, module.exchange_size
    table = module.multi_head_embedding

    def forward(indices, counts):
        main = torch.cuda.current_stream()
        round_ = exchange.exchange_hashes(indices, counts[start : start + size])
        module.stream.wait_stream(main)
        with torch.cuda.stream(module.stream):
            for layer in range(2):
                exchange.push(round_, layer, table)
            module.sync_event.record()
        main.wait_event(module.sync_event)
        return [_ExchangedEngramLookup(exchange, round_, layer) for layer in range(2)]

    def inputs(counts, seed):
        return [_indices(rank + 101 * layer + seed, counts[rank], num_heads) for layer in range(2)]

    def check(indices, rows, counts, label):
        for layer in range(2):
            expected = _dense_lookup(indices[layer], num_heads, checkpoint)
            assert torch.equal(rows[layer].view(torch.int16), expected.view(torch.int16)), (
                f"{label}: layer {layer} rows differ (counts {counts})"
            )

    patterns = [
        [3] * world_size,
        [2, 5] + [1] * (world_size - 2),
        [0, 5] + [0] * (world_size - 2),
        [0, 0, 2] + [3] * (world_size - 3),
        [capacity] * world_size,
    ]
    for step, counts in enumerate(patterns):
        indices = inputs(counts, step)
        lookups = forward(indices, counts)
        hidden = _hidden(rank, counts[rank])
        actual = module(hidden, lookups[0], add_residual=True)
        rows = [lookups[0].receive(), lookups[1].receive()]
        check(indices, rows, counts, f"pattern {step}")
        expected = _expected(module, hidden, _dense_lookup(indices[0], num_heads, checkpoint))
        # Rows of subnormal blocks quantize to NaN in the projection, the same on both paths.
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert not exchange.takes([0] * world_size)
    assert not exchange.takes([capacity + 1] + [1] * (world_size - 1))

    # Back to back, without host synchronization; NCCL forwards in between leave the epochs alone.
    generator = torch.Generator().manual_seed(9)
    issued = []
    for step in range(40):
        counts = torch.randint(0, capacity + 1, (world_size,), generator=generator).tolist()
        counts[step % world_size] = max(counts[step % world_size], 1)
        indices = inputs(counts, 1000 + step)
        lookups = forward(indices, counts)
        issued.append((indices, [lookup.receive() for lookup in lookups], counts))
        if step % 7 == 3:
            module.precompute(indices[0], all_rank_num_tokens=counts)
            torch.cuda.current_stream().wait_event(module.sync_event)
    torch.cuda.synchronize()
    for step, (indices, rows, counts) in enumerate(issued):
        check(indices, rows, counts, f"back-to-back {step}")

    # CUDA graphs of the whole exchange; eager forwards between replays.
    counts = [capacity - rank % 3 for rank in range(world_size)]
    static = inputs(counts, 5000)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(static, counts)[0].receive()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [lookup.receive() for lookup in forward(static, counts)]
    for step in range(30):
        fresh = inputs(counts, 6000 + step)
        for buffer, values in zip(static, fresh):
            buffer.copy_(values)
        graph.replay()
        torch.cuda.synchronize()
        check(fresh, captured, counts, f"replay {step}")
        if step % 5 == 0:
            eager = inputs(counts, 7000 + step)
            check(eager, [lookup.receive() for lookup in forward(eager, counts)], counts, "eager")
    torch.cuda.synchronize()
    # Peers keep writing into this rank's buffer until they finish too.
    MPI.COMM_WORLD.Barrier()
    return graph


_REPLAY_HIDDEN_SIZE = 128
_REPLAY_SWA_WINDOW = 4
_REPLAY_WINDOW = 5
_ENCODER_REPLAY_WINDOW = 128
# Both ADP ranks can recover a full cache block plus their uncached suffixes.
_REPLAY_MAX_TOKENS = 512
# The replay cache managers and attention modules share one KV dtype, so their SWA formats agree.
_REPLAY_KV_CACHE_DTYPE = "fp8"


def _replay_attention(layout: CSA2Layout, mapping: Mapping, layer_idx: int = 0) -> torch.nn.Module:
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm.functional import PositionEmbeddingType

    module = DeepseekV41Attention(
        layout,
        layer_idx,
        PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gptj,
            rope=RopeParams(dim=64, theta=160000, max_positions=512),
            is_neox=False,
        ),
        hidden_size=_REPLAY_HIDDEN_SIZE,
        num_heads=8,
        q_lora_rank=32,
        o_lora_rank=16,
        num_groups=2,
        index_heads=8,
        mapping=mapping,
        compute_backend="trtllm",
        kv_cache_dtype=_REPLAY_KV_CACHE_DTYPE,
    )
    for name, parameter in module.named_parameters():
        if name.endswith("norm.weight"):
            parameter.fill_(1)
        else:
            parameter.normal_(std=0.03)
    return module


@contextmanager
def _replay_metadata(
    mapping: Mapping, layout: CSA2Layout, length: int, cached: int, *, scratch: bool = False
) -> Iterator[CSA2TrtllmMetadata]:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_gpu_total_bytes=128 << 20,
            enable_swa_scratch_reuse=scratch,
            dtype=_REPLAY_KV_CACHE_DTYPE,
        ),
        CacheType.SELFKONLY,
        num_layers=1,
        tokens_per_block=128,
        max_seq_len=512,
        max_batch_size=1,
        max_input_len=_REPLAY_MAX_TOKENS,
        max_num_tokens=_REPLAY_MAX_TOKENS,
        mapping=mapping,
        dtype=DataType.BF16,
        vocab_size=128,
        layout=layout,
    )
    request = None
    try:
        if length:
            request = LlmRequest(
                request_id=1703,
                max_new_tokens=4,
                input_tokens=list(range(cached or length)),
                sampling_config=SamplingConfig(),
                is_streaming=False,
            )
            assert manager.prepare_context(request)
            assert manager.resize_context(request, request.context_chunk_size)
            manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1,
            max_num_tokens=_REPLAY_MAX_TOKENS,
            kv_cache_manager=manager,
            mapping=mapping,
        )
        metadata.request_ids = [request.py_request_id] if request is not None else []
        metadata.num_contexts = int(bool(length))
        metadata.prompt_lens = [cached or length] if length else []
        metadata.seq_lens = torch.tensor(
            [cached or length] if length else [], dtype=torch.int32, device="cpu"
        )
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[0] if length else []
        )
        if length:
            metadata.prepare()
        else:
            # A zero-row MoE peer has no attention request to prepare.
            metadata.csa2_positions = torch.empty(0, dtype=torch.int32, device="cuda")
            metadata.reset_routing()
        yield metadata
    finally:
        if request is not None:
            manager.free_resources(request)
        manager.shutdown()


def _replay_boundary(attention: torch.nn.Module) -> torch.nn.Module:
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    norm = RMSNorm(hidden_size=_REPLAY_HIDDEN_SIZE, eps=1e-6, dtype=torch.bfloat16)
    norm.weight.fill_(1)
    model.layers = [
        SimpleNamespace(
            layer_idx=0,
            engram=None,
            input_layernorm=norm,
            self_attn=attention,
            _decoder_global_input=lambda state: norm(state.residual[:, 0]),
        )
    ]
    model.disagg_remote_tail_replay = False
    model.decoder_replay_split = 0
    model.decoder_replay_window = _REPLAY_WINDOW
    model.ced_kv_precompute = True
    model._decoder_replay_observed = False
    model._decoder_replay_reuse_warning_emitted = False
    return model


def _prepare_replay(model, metadata, all_token_states_required, requests=None):
    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor.engine.runners.common import get_all_rank_num_tokens

    model.prepare_adp_inputs(
        metadata, all_token_states_required=all_token_states_required, requests=requests
    )
    metadata.all_rank_num_tokens = get_all_rank_num_tokens(
        metadata,
        enable_attention_dp=True,
        mapping=metadata.mapping,
        dist=Distributed.get(metadata.mapping),
    )


def _check_dp_replay_case(
    mapping: Mapping,
    layout: CSA2Layout,
    model: torch.nn.Module,
    reference_attention: torch.nn.Module,
    moe: torch.nn.Module,
    reference_moe: torch.nn.Module,
    counts: list[int],
    cached_counts: list[int],
    required_states: list[bool],
    prompt_ends: list[int] | None = None,
    *,
    scratch: bool = False,
) -> None:
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState

    rank = mapping.tp_rank
    count, cached = counts[rank], cached_counts[rank]
    generator = torch.Generator(device="cuda").manual_seed(1711 + rank)
    full_hidden = torch.randn(
        cached + count,
        _REPLAY_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    norm = model.layers[0].input_layernorm
    with ExitStack() as stack:
        metadata = stack.enter_context(
            _replay_metadata(mapping, layout, count, cached, scratch=scratch)
        )
        reference_metadata = stack.enter_context(_replay_metadata(Mapping(), layout, count, cached))
        metadata.all_rank_num_tokens = counts
        if prompt_ends is not None and metadata.num_contexts:
            metadata.decoder_context_ends = (prompt_ends[rank],)
        if cached:
            for attention, step_metadata in (
                (model.layers[0].self_attn, metadata),
                (reference_attention, reference_metadata),
            ):
                attention(norm(full_hidden[:cached]), step_metadata.csa2_positions, step_metadata)
                step_metadata.num_contexts = 0
                step_metadata.seq_lens = torch.tensor([count], dtype=torch.int32, device="cpu")
                step_metadata.kv_cache_params = KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=[cached]
                )
                step_metadata.prepare()
        hidden = full_hidden[cached:]
        positions = metadata.csa2_positions
        input_ids = torch.arange(count, device="cuda") + rank * 17
        state = HCState.resolved(hidden[:, None, :], pre_mix=torch.ones(count, 1, 1, device="cuda"))
        original_seq_lens = metadata.seq_lens.clone()
        original_prompt_lens = list(metadata.prompt_lens)
        _prepare_replay(model, metadata, required_states[rank])
        _, plan = model._plan_bounded_replay(metadata, required_states[rank])
        expected_counts = [
            min(length, _REPLAY_WINDOW) if not cache and not required else length
            for length, cache, required in zip(counts, cached_counts, required_states)
        ]
        if prompt_ends is not None:
            expected_counts = [
                len(set(range(length)) & set(range(max(0, end - _REPLAY_WINDOW), end)))
                if not cache and not required
                else length
                for length, end, cache, required in zip(
                    counts, prompt_ends, cached_counts, required_states
                )
            ]
        assert plan is not None
        kept = expected_counts[rank]
        start = count - kept
        new_positions, new_ids, replay_state = model._enter_bounded_replay(
            plan, metadata, positions, input_ids, state
        )
        assert metadata.all_rank_num_tokens == expected_counts
        torch.testing.assert_close(new_positions, positions[start:], rtol=0, atol=0)
        torch.testing.assert_close(new_ids, input_ids[start:], rtol=0, atol=0)
        if start == 0:
            assert new_positions is positions
            assert replay_state.residual is state.residual
        if not plan.updates_local_metadata:
            assert replay_state is state
            assert metadata.csa2_replay_query_rows is None
        else:
            assert metadata.csa2_replay_query_rows is plan.rows

        # Full-prefill parity is invalid for this approximation. Build the same
        # bounded replay independently of the DP planner, retaining all GLOBAL KV.
        if start and kept:
            reference_attention.prepare_global_cache(norm(hidden), reference_metadata)
            reference_metadata.seq_lens = torch.tensor([kept], dtype=torch.int32, device="cpu")
            reference_metadata.prompt_lens = [kept]
            reference_metadata.kv_cache_params.num_cached_tokens_per_seq = [start]
            reference_metadata.set_swa_bounded_replay([count], decoder=True)
            reference_metadata.prepare()
            reference_metadata.csa2_precomputed_kv_layers = {0}
        if kept:
            actual_attention = model.layers[0].self_attn(
                norm(replay_state.residual[:, 0]), new_positions, metadata
            )
            expected_attention = reference_attention(
                norm(hidden[start:]), reference_metadata.csa2_positions, reference_metadata
            )
            torch.testing.assert_close(actual_attention, expected_attention, rtol=0, atol=0)
        else:
            actual_attention = expected_attention = hidden[:0]
        logits = torch.arange(8, device="cuda", dtype=torch.float32)[None, :].expand(kept, -1)
        logits = torch.sin(logits + new_positions[:, None].float() + rank)
        if any(expected_counts):
            actual = moe(actual_attention, logits, all_rank_num_tokens=metadata.all_rank_num_tokens)
            expected = reference_moe(expected_attention, logits)
        else:
            actual = expected = hidden[:0]
        torch.cuda.synchronize()
        assert MPI.COMM_WORLD.allgather(actual.shape[0]) == expected_counts
        if kept:
            assert torch.isfinite(actual).all()
            reference_moe.check_accuracy(actual, expected)
        restored = model._exit_bounded_replay(plan, metadata, actual)
        assert restored.shape == hidden.shape
        assert not restored[:start].count_nonzero()
        torch.testing.assert_close(restored[start:], actual, rtol=0, atol=0)
        assert metadata.all_rank_num_tokens == counts
        torch.testing.assert_close(metadata.seq_lens, original_seq_lens, rtol=0, atol=0)
        assert metadata.prompt_lens == original_prompt_lens
        assert metadata.kv_cache_params.num_cached_tokens_per_seq == ([cached] if count else [])
        assert metadata.csa2_replay_query_rows is None


def _check_dp_encoder_replay_case(
    mapping: Mapping,
    moe: torch.nn.Module,
    reference_moe: torch.nn.Module,
    reused_peer: bool,
    *,
    scratch: bool = False,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
        CSA2CacheManager,
        CSA2CacheRole,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.ced import complete_encoder_replay
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import read_index_rows
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState
    from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay, encoder_replay_tokens
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection

    layout = CSA2Layout((1, 1), (0, 1), (0, 1), index_topk=256, window_size=_REPLAY_SWA_WINDOW)
    rank = mapping.tp_rank
    prefix = 128 if rank == 0 or reused_peer else 0
    suffix = 5 if rank == 0 else 1 if reused_peer else 3
    generator = torch.Generator(device="cuda").manual_seed(1733 + rank)
    inputs = torch.randn(
        133, _REPLAY_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16, generator=generator
    )

    @contextmanager
    def cache(local_mapping: Mapping) -> Iterator[tuple]:
        manager = CSA2CacheManager(
            KvCacheConfig(
                enable_block_reuse=True,
                enable_swa_scratch_reuse=scratch,
                max_gpu_total_bytes=128 << 20,
                dtype=_REPLAY_KV_CACHE_DTYPE,
            ),
            CacheType.SELFKONLY,
            num_layers=2,
            tokens_per_block=128,
            max_seq_len=512,
            max_batch_size=1,
            max_input_len=_REPLAY_MAX_TOKENS,
            max_num_tokens=_REPLAY_MAX_TOKENS,
            mapping=local_mapping,
            dtype=DataType.BF16,
            vocab_size=4096,
            layout=layout,
        )
        requests = []
        try:
            assert manager._decoder_replay_window == _ENCODER_REPLAY_WINDOW
            assert manager._encoder_optional_groups
            metadata = CSA2TrtllmMetadata(
                max_num_requests=1,
                max_num_tokens=_REPLAY_MAX_TOKENS,
                kv_cache_manager=manager,
                mapping=local_mapping,
            )
            yield manager, metadata, requests
        finally:
            for request in requests:
                manager.free_resources(request)
            manager.shutdown()

    def admit(case: tuple, request_id: int, tokens: list[int]) -> LlmRequest:
        manager, _, requests = case
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=tokens,
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert manager.prepare_context(request)
        requests.append(request)
        request.py_seq_slot = 0
        request.context_chunk_size = len(tokens) - request.context_current_position
        assert manager.resize_context(request, request.context_chunk_size)
        scheduled = ScheduledRequests()
        scheduled.context_requests_last_chunk = [request]
        manager.prepare_resources(scheduled)
        return request

    def global_bytes(metadata: CSA2TrtllmMetadata, end: int) -> dict:
        manager = metadata.kv_cache_manager
        assert isinstance(manager, CSA2CacheManager)
        result = {}
        logical = torch.arange(end, device="cuda")
        for layer in layout.kv_source_layer_ids:
            for role in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX):
                pages = torch.tensor(
                    manager.get_cache_indices(metadata.request_ids[0], layer, role),
                    device="cuda",
                )
                slots = pages[logical // 128] * 128 + logical % 128
                values = (
                    manager.get_main_buffer(layer)[slots]
                    if role == CSA2CacheRole.GLOBAL
                    else read_index_rows(manager.get_index_pages(layer), slots)
                )
                result[layer, role] = values.view(torch.uint8).clone()
        return result

    def check_floor(metadata: CSA2TrtllmMetadata, layer: int, floor: int) -> None:
        metadata._ensure_swa_slots()
        logical = metadata.csa2_positions[:, None] - _REPLAY_SWA_WINDOW + 1
        logical = logical + torch.arange(_REPLAY_SWA_WINDOW, device="cuda")
        assert (metadata.csa2_swa_indices[layer][logical < floor] == -1).all()

    with pytest.MonkeyPatch.context() as settings, ExitStack() as stack:
        settings.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "1")
        settings.setenv("TRTLLM_V41_ENCODER_REPLAY", "1")
        settings.setenv("TRTLLM_V41_BOUNDED_REPLAY_TOKENS", str(_ENCODER_REPLAY_WINDOW))
        actual_case = stack.enter_context(cache(mapping))
        reference_case = stack.enter_context(cache(Mapping()))
        with torch.device("cuda"):
            attention = [_replay_attention(layout, mapping, i) for i in range(2)]
            reference_attention = [_replay_attention(layout, Mapping(), i) for i in range(2)]
            for actual, expected in zip(attention, reference_attention):
                expected.load_state_dict(actual.state_dict())
            model = _replay_boundary(attention[1])
            model.decoder_replay_window = _ENCODER_REPLAY_WINDOW
            model.layers[0].layer_idx = 1
            model.layers = [None, model.layers[0]]
            model.decoder_replay_split = 1
        norm = model.layers[1].input_layernorm

        def run(requests: list[LlmRequest], frozen: list[dict] | None = None) -> None:
            request = requests[0]
            start = request.context_current_position - encoder_replay_tokens(request)
            length = request.context_chunk_size + encoder_replay_tokens(request)
            counts = MPI.COMM_WORLD.allgather(length)
            metadata, reference_metadata = actual_case[1], reference_case[1]
            for step_metadata, step_request in zip((metadata, reference_metadata), requests):
                step_metadata.request_ids = [step_request.py_request_id]
                step_metadata.num_contexts = 1
                step_metadata.seq_lens = torch.tensor([length], dtype=torch.int32, device="cpu")
                step_metadata.prompt_lens = [length]
                step_metadata.kv_cache_params = KVCacheParams(
                    use_cache=True, num_cached_tokens_per_seq=[start]
                )
                if step_metadata is metadata:
                    step_metadata.prepare_context_replay([step_request])
                elif encoder_replay_tokens(step_request):
                    step_metadata.set_swa_bounded_replay([step_request.context_current_position])
                step_metadata.prepare()
                step_metadata.begin_model_forward()
                check_floor(step_metadata, 0, start)
            metadata.all_rank_num_tokens = counts
            assert MPI.COMM_WORLD.allgather(metadata.num_tokens) == counts
            hidden = inputs[start : start + length]
            positions = metadata.csa2_positions
            ids = torch.arange(start, start + length, device="cuda")
            _prepare_replay(model, metadata, False, [request])
            _, plan = model._plan_bounded_replay(metadata, False, [request])
            assert plan is not None

            def layer_output(
                layer: int, actual_hidden: torch.Tensor, expected_hidden: torch.Tensor
            ) -> torch.Tensor:
                actual = attention[layer](norm(actual_hidden), metadata.csa2_positions, metadata)
                expected = reference_attention[layer](
                    norm(expected_hidden), reference_metadata.csa2_positions, reference_metadata
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                logits = torch.arange(8, device="cuda", dtype=torch.float32)[None, :]
                logits = torch.sin(logits + metadata.csa2_positions[:, None].float() + rank)
                output = moe(actual, logits, all_rank_num_tokens=metadata.all_rank_num_tokens)
                reference = reference_moe(expected, logits)
                assert torch.isfinite(output).all()
                reference_moe.check_accuracy(output, reference)
                return output

            encoder = layer_output(0, hidden, hidden)
            state = HCState.resolved(
                encoder[:, None, :], pre_mix=torch.ones(length, 1, 1, device="cuda")
            )
            kept = min(length, _ENCODER_REPLAY_WINDOW)
            decoder_start = start + length - kept
            reference_attention[1].prepare_global_cache(norm(encoder), reference_metadata)
            reference_metadata.seq_lens = torch.tensor([kept], dtype=torch.int32, device="cpu")
            reference_metadata.prompt_lens = [kept]
            reference_metadata.kv_cache_params.num_cached_tokens_per_seq = [decoder_start]
            reference_metadata.set_decoder_query_boundary(1)
            reference_metadata.prepare()
            reference_metadata.csa2_precomputed_kv_layers = {1}
            reference_metadata._ensure_swa_slots()
            logical = reference_metadata.csa2_positions[:, None] - _REPLAY_SWA_WINDOW + 1
            logical = logical + torch.arange(_REPLAY_SWA_WINDOW, device="cuda")
            reference_metadata.csa2_swa_indices[1].masked_fill_(logical < decoder_start, -1)
            new_positions, new_ids, replay_state = model._enter_bounded_replay(
                plan, metadata, positions, ids, state
            )
            expected_counts = [min(count, _ENCODER_REPLAY_WINDOW) for count in counts]
            assert metadata.all_rank_num_tokens == expected_counts
            assert MPI.COMM_WORLD.allgather(replay_state.residual.shape[0]) == expected_counts
            torch.testing.assert_close(new_positions, positions[-kept:], rtol=0, atol=0)
            torch.testing.assert_close(new_ids, ids[-kept:], rtol=0, atol=0)
            check_floor(metadata, 1, decoder_start)
            # Match encoder quantization so this comparison isolates the decoder cache and rows.
            output = layer_output(1, replay_state.residual[:, 0], encoder[-kept:])
            restored = model._exit_bounded_replay(plan, metadata, output)
            assert restored.shape == hidden.shape
            assert not restored[:-kept].count_nonzero()
            torch.testing.assert_close(restored[-kept:], output, rtol=0, atol=0)
            assert metadata.all_rank_num_tokens == counts
            assert metadata.seq_lens.tolist() == [length]
            assert metadata.prompt_lens == [length]
            assert metadata.kv_cache_params.num_cached_tokens_per_seq == [start]
            assert metadata.csa2_replay_query_rows is None
            if frozen:
                for step_metadata, snapshot in zip((metadata, reference_metadata), frozen):
                    for key, value in global_bytes(step_metadata, prefix).items():
                        torch.testing.assert_close(value, snapshot[key], rtol=0, atol=0)
                if prefix:
                    assert isinstance(request.py_ced_replay, EncoderReplay)
                    assert not request.py_ced_replay.consumed
                else:
                    assert request.py_ced_replay is None
                complete_encoder_replay([request])
                if prefix:
                    assert request.py_ced_replay.consumed
                    assert encoder_replay_tokens(request) == 0

        warm = [admit(case, 1741, list(range(129))) for case in (actual_case, reference_case)]
        run(warm)
        frozen = []
        for case, request in zip((actual_case, reference_case), warm):
            manager, metadata, active_requests = case
            kv = manager.kv_cache_map[request.py_request_id]
            kv.commit(list(range(128)))
            kv.stop_committing()
            _introspection.drop_optional_pages(kv, 128)
            assert kv.num_committed_tokens == 128
            frozen.append(global_bytes(metadata, prefix))
            manager.free_resources(request)
            active_requests.remove(request)
        tokens = list(range(prefix + suffix)) if prefix else list(range(2000, 2000 + suffix))
        requests = [admit(case, 1742, tokens) for case in (actual_case, reference_case)]
        for request in requests:
            assert request.context_current_position == prefix
            assert encoder_replay_tokens(request) == (_ENCODER_REPLAY_WINDOW if prefix else 0)
        expected_counts = [
            _ENCODER_REPLAY_WINDOW + 5,
            _ENCODER_REPLAY_WINDOW + 1 if reused_peer else 3,
        ]
        assert (
            MPI.COMM_WORLD.allgather(
                requests[0].context_chunk_size + encoder_replay_tokens(requests[0])
            )
            == expected_counts
        )
        run(requests, frozen)


@torch.inference_mode()
def _run_dp_decoder_replay(scratch: bool = False) -> None:
    from _torch.moe.quantize_utils import MXFP4MXFP8QuantizeUtil
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import DefaultMoeRoutingMethod, create_moe
    from tensorrt_llm._torch.moe.fused_moe.communication.allgather_reducescatter import (
        AllGatherReduceScatter,
    )
    from tensorrt_llm._torch.utils import (
        get_per_request_prefill_cuda_graph_flag,
        set_per_request_prefill_cuda_graph_flag,
    )
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    local_rank, local_size = _local_mpi_topology()
    torch.cuda.set_device(local_rank)
    world_size = tensorrt_llm.mpi_world_size()
    mapping = Mapping(
        world_size=world_size,
        rank=tensorrt_llm.mpi_rank(),
        gpus_per_node=local_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            hidden_size=_REPLAY_HIDDEN_SIZE,
            intermediate_size=256,
            num_experts=8,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="CUTLASS",
        max_num_tokens=_REPLAY_MAX_TOKENS,
    )
    previous_graph_flag = get_per_request_prefill_cuda_graph_flag()
    set_per_request_prefill_cuda_graph_flag(False)
    try:
        with torch.device("cuda"):
            torch.manual_seed(1707)
            layout = CSA2Layout((1,), (0,), (0,), index_topk=16, window_size=_REPLAY_SWA_WINDOW)
            attention = _replay_attention(layout, mapping)
            reference_attention = _replay_attention(layout, Mapping())
            reference_attention.load_state_dict(attention.state_dict())
            model = _replay_boundary(attention)
            routing = DefaultMoeRoutingMethod(top_k=2)
            quantizer = MXFP4MXFP8QuantizeUtil(
                num_experts=8,
                dtype=torch.bfloat16,
                intermediate_size=256,
                hidden_size=_REPLAY_HIDDEN_SIZE,
                quant_config=quant_config,
            )
            weights = quantizer.create_weights(input_hidden_alignment=128)
            reference = quantizer.create_ref_module(routing)
            reference.load_weights([weights])
            moe = create_moe(routing_method=routing, model_config=config, reduce_results=True)
        with moe, pytest.MonkeyPatch.context() as settings:
            settings.setenv("TRTLLM_V41_BOUNDED_REPLAY_TOKENS", str(_REPLAY_WINDOW))
            moe.load_weights([weights])
            moe.post_load_weights()
            assert isinstance(moe.comm, AllGatherReduceScatter)
            for counts, cached, required in (
                ([9, 7], [0, 0], [False, False]),
                ([9, 3], [0, 0], [False, False]),
                ([9, 1], [0, 3], [False, False]),
                ([9, 0], [0, 0], [False, False]),
                ([9, 7], [0, 0], [False, True]),
            ):
                _check_dp_replay_case(
                    mapping,
                    layout,
                    model,
                    reference_attention,
                    moe,
                    reference,
                    counts,
                    cached,
                    required,
                    scratch=scratch,
                )
            for reused_peer in (False, True):
                _check_dp_encoder_replay_case(mapping, moe, reference, reused_peer, scratch=scratch)
            for ends in ([50, 7], [50, 50]):
                _check_dp_replay_case(
                    mapping,
                    layout,
                    model,
                    reference_attention,
                    moe,
                    reference,
                    [9, 7],
                    [0, 0],
                    [False, False],
                    prompt_ends=ends,
                    scratch=scratch,
                )
    finally:
        set_per_request_prefill_cuda_graph_flag(previous_graph_flag)


@skip_pre_blackwell
@pytest.mark.parametrize("parallel_moe_executor", [pytest.param(2, id="world2")], indirect=True)
def test_attention_dp_decoder_bounded_replay(
    parallel_moe_executor: tuple[MPIPoolExecutor, int] | None,
) -> None:
    """Encoder recovery and decoder compaction preserve CSA2 and sharded MoE results."""
    if parallel_moe_executor is None:
        _run_dp_decoder_replay(scratch=True)
        return
    executor, world_size = parallel_moe_executor
    results = [executor.submit(_run_dp_decoder_replay, True) for _ in range(world_size)]
    assert all(result.result() is None for result in results)


def _decoder_pass_case(
    model,
    config,
    sparse,
    mapping,
    case,
    use_graph,
    image=False,
    graph_name="_decoder_pass_graph",
    spec_metadata=None,
):
    """One DEP2 bounded-replay forward of this rank's batch; returns its last-token logits.

    ``case`` is ``(lengths, cached, prompt lengths, contexts)``; a context chunk ending
    before its prompt's final window has no decoder rows. ``image`` marks every other token
    as an image token, which routes experts with the vision bias. ``use_graph`` engages the
    pass graph ``graph_name``.
    """
    import weakref

    from _torch.modeling._deepseek_v41_test_utils import cache_case, canonical_routing, request

    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor.engine.runners.common import get_all_rank_num_tokens
    from tensorrt_llm._torch.utils import model_extra_attrs

    lengths, past, prompts, num_contexts = case
    body = model.model
    graph = getattr(body, graph_name)
    with cache_case(config, sparse, "fp8", lengths, past, num_contexts) as (metadata, ids, _, _):
        reqs = [request(i, prompt) for i, prompt in enumerate(prompts)]
        metadata.request_ids = [r.py_request_id for r in reqs]
        metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
        metadata.prompt_lens = lengths[:num_contexts] + [
            p + n for p, n in zip(past[num_contexts:], lengths[num_contexts:])
        ]
        metadata.kv_cache_params.num_cached_tokens_per_seq = list(past)
        metadata.prepare_context_replay(reqs[:num_contexts])
        metadata.prepare()
        model.prepare_adp_inputs(
            metadata, all_token_states_required=False, requests=reqs[:num_contexts]
        )
        metadata.all_rank_num_tokens = get_all_rank_num_tokens(
            metadata, enable_attention_dp=True, mapping=mapping, dist=Distributed.get(mapping)
        )
        positions = torch.cat(
            [
                torch.arange(p, p + n, device="cuda", dtype=torch.int32)
                for p, n in zip(past, lengths)
            ]
        ).view(1, -1)
        setattr(body, graph_name, graph if use_graph else None)
        try:
            with (
                canonical_routing(),
                model_extra_attrs(
                    {**model.model_config.extra_attrs, "attention_metadata": weakref.ref(metadata)}
                ),
            ):
                logits = model(
                    attn_metadata=metadata,
                    input_ids=ids,
                    position_ids=positions,
                    spec_metadata=spec_metadata,
                    context_requests=reqs[:num_contexts] or None,
                    **(
                        {
                            "orig_input_ids": ids,
                            "image_mask": torch.arange(ids.numel(), device="cuda") % 2 == 0,
                        }
                        if image
                        else {}
                    ),
                )
        finally:
            setattr(body, graph_name, graph)
        return logits.float()


@torch.inference_mode()
def _run_decoder_pass_graph(provider: str) -> None:
    import os
    from pathlib import Path

    # The shared V4.1 model helpers import their siblings as top-level modules.
    sys.path.append(str(Path(__file__).resolve().parents[1] / "modeling"))
    from _torch.modeling._deepseek_v41_test_utils import _init_random_weights
    from _torch.modeling.test_modeling_deepseekv41 import _tiny_v41_model_config

    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm._torch.utils import (
        get_per_request_prefill_cuda_graph_flag,
        set_per_request_prefill_cuda_graph_flag,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    local_rank, local_size = _local_mpi_topology()
    torch.cuda.set_device(local_rank)
    world_size, rank = tensorrt_llm.mpi_world_size(), tensorrt_llm.mpi_rank()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=local_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    saved_env = {
        name: os.environ.get(name)
        for name in (
            "TRTLLM_V41_DECODER_BOUNDED_REPLAY",
            "TRTLLM_FORCE_COMM_METHOD",
            "TRTLLM_CSA2_COMPUTE_BACKEND",
        )
    }
    saved_graph_flag = get_per_request_prefill_cuda_graph_flag()
    os.environ["TRTLLM_V41_DECODER_BOUNDED_REPLAY"] = "1"
    os.environ["TRTLLM_CSA2_COMPUTE_BACKEND"] = provider
    # The platform's own MoE communication, as served (EP all-to-all where supported).
    os.environ.pop("TRTLLM_FORCE_COMM_METHOD", None)
    set_per_request_prefill_cuda_graph_flag(False)
    try:
        major, minor = torch.cuda.get_device_capability()
        if provider == "prims_ts" and major * 10 + minor not in (100, 103, 107):
            pytest.skip("CSA2 PrimTS sparse MLA requires SM100, SM103 or SM107")
        # The CED test model of _deepseek_v41_test_utils.cache_config with FP8 KV.
        config, sparse = _tiny_v41_model_config()
        text = config.pretrained_config.text_config
        text.candidate_source_layer_id = 5
        text.candidate_topk_blocks = 72
        text.candidate_block_size = 8
        text.index_n_heads = 32
        # Served checkpoints carry a vision tower, whose wrapper gives every gate a vision bias.
        text.use_vision_bias = True
        config.extra_attrs["kv_cache_dtype"] = "fp8"
        config.extra_attrs["breakable_prefill_cuda_graph"] = True
        config.quant_config = QuantConfig(kv_cache_quant_algo="FP8")
        config.pretrained_config.mapping = text.mapping = mapping
        config._frozen = False
        config.mapping = mapping
        config._frozen = True
        model = DeepseekV41ForCausalLM(config).cuda()
        _init_random_weights(model)
        assert isinstance(model.model.layers[5].mlp.experts.comm, NVLinkOneSided)
        # Separated expert biases fix every routing choice, so that a rounding difference
        # cannot flip an expert; three experts on each EP rank keep the all-to-all busy.
        for layer in model.model.layers:
            gate = layer.mlp.gate
            for bias, experts in (
                (gate.e_score_correction_bias, [0, 1, 2, -3, -2, -1]),
                (gate.e_score_correction_bias_vl, [3, 4, 5, -6, -5, -4]),
            ):
                bias.zero_()
                bias[experts] = 100.0
        # This target-only fixture declares the capture layer without loading a drafter.
        model.model._pass_capture_layer_ids = frozenset({5})
        graph = model.model._decoder_pass_graph
        assert graph is not None and model.model.decoder_replay_split == 5
        window = model.model.decoder_replay_window
        # Per rank (lengths, cached, prompt lengths, contexts); buckets of one and two replay
        # windows. Rank 0 compacts final windows or keeps a final-window chunk. Its peer fills
        # the bucket, prefills a chunk before its final window (no decoder rows) or runs a dummy
        # generation step padded into the bucket.
        full = ([window, window], [0, 0], [window, window], 2)
        cases = {
            0: [([300, 300], [0, 0], [300, 300], 2), ([window], [0], [window], 1), full],
            1: [full, ([window], [0], [1000], 1), ([1], [7], [7], 0)],
        }
        from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
        from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

        def capture_metadata():
            result = DSparkSpecMetadata(
                max_num_requests=2,
                max_draft_len=5,
                max_total_draft_tokens=5,
                spec_dec_mode=SpeculativeDecodingMode.DSPARK,
                layers_to_capture=[5],
                hidden_size=text.hidden_size,
                max_num_tokens=600,
                dtype=torch.bfloat16,
            )
            result.captured_hidden_states.fill_(-777)
            return result

        first_capture = first_values = None
        row_maps = []
        # The last step routes image tokens with the vision bias on both ranks.
        for step, case in enumerate([*cases[rank], full]):
            image = step == len(cases[rank])
            eager_spec, graph_spec = capture_metadata(), capture_metadata()
            eager = _decoder_pass_case(
                model, config, sparse, mapping, case, False, image, spec_metadata=eager_spec
            )
            with patch.object(graph, "run", wraps=graph.run) as run:
                graphed = _decoder_pass_case(
                    model, config, sparse, mapping, case, True, image, spec_metadata=graph_spec
                )
            assert run.call_count == 1
            # Padding rows change the GEMM tactics serving the live rows: bf16 rounding only. Both
            # passes attend the dummy step's row with the same kernel.
            tolerance = 2**-4 if (rank, step) == (1, 2) else 0
            error = None
            try:
                torch.testing.assert_close(graphed, eager, atol=tolerance, rtol=0)
            except AssertionError as exc:
                error = f"rank {rank}, case {case}: {exc}"
            errors = [e for e in MPI.COMM_WORLD.allgather(error) if e is not None]
            assert not errors, errors
            lengths, past, prompts, contexts = case
            rows, offset = [], 0
            for index, (length, cached, prompt) in enumerate(zip(lengths, past, prompts)):
                begin = min(length, max(0, prompt - window - cached)) if index < contexts else 0
                rows.extend(range(offset + begin, offset + length))
                offset += length
            row_maps.append(tuple(rows))
            mapped = torch.tensor(rows, dtype=torch.long, device="cuda")
            actual = graph_spec.captured_hidden_states
            capture_error = None
            try:
                assert (eager_spec.captured_hidden_states[mapped] != -777).all()
                torch.testing.assert_close(
                    actual[mapped],
                    eager_spec.captured_hidden_states[mapped],
                    atol=tolerance,
                    rtol=0,
                )
                untouched = torch.ones(600, dtype=torch.bool, device="cuda")
                untouched[mapped] = False
                assert (actual[untouched] == -777).all()
                if first_capture is None:
                    first_capture, first_values = actual, actual.clone()
                else:
                    torch.testing.assert_close(first_capture, first_values, atol=0, rtol=0)
            except AssertionError as exc:
                capture_error = f"rank {rank}, case {case}, speculative capture: {exc}"
            errors = [
                error for error in MPI.COMM_WORLD.allgather(capture_error) if error is not None
            ]
            assert not errors, errors
        assert len(set(row_maps)) > 1
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        set_per_request_prefill_cuda_graph_flag(saved_graph_flag)


@skip_pre_blackwell
@pytest.mark.parametrize("parallel_moe_executor", [pytest.param(2, id="world2")], indirect=True)
@pytest.mark.parametrize("provider", ["trtllm", "prims_ts"])
def test_attention_dp_decoder_pass_graph(
    parallel_moe_executor: tuple[MPIPoolExecutor, int] | None, provider: str
) -> None:
    """The decoder-pass CUDA graph of each CSA2 attention provider reproduces the eager decoder
    pass on every DEP2 rank."""
    if parallel_moe_executor is None:
        _run_decoder_pass_graph(provider)
        return
    executor, world_size = parallel_moe_executor
    results = [executor.submit(_run_decoder_pass_graph, provider) for _ in range(world_size)]
    assert all(result.result() is None for result in results)


def _dep2_engram_config(mapping: Mapping):
    """An 18-layer V4.1 with Engram on the released layers 1 and 14 and small tables, whose
    bounded replay starts at layer 15; None without the release tokenizer Engram hashes with."""
    from _torch.modeling.test_modeling_deepseekv41 import RELEASE_CHECKPOINT, V41_TINY_TEXT_CONFIG

    from tensorrt_llm._torch.configs.deepseek_v41 import DeepseekV41Config
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig

    if not (RELEASE_CHECKPOINT / "tokenizer.json").is_file():
        return None
    ratios = [0, 0] + [2] * 13 + [1, 1, 1]
    pretrained = DeepseekV41Config(
        text_config={
            **V41_TINY_TEXT_CONFIG,
            "num_hidden_layers": len(ratios),
            "compress_ratios": ratios,
            "kv_source_layer_ids": [2, 15],
            "index_source_layer_ids": [2, 15, 17],
            "engram_layer_ids": [1, 14],
            "engram_vocab_size": 1000,
            "use_vision_bias": True,
        }
    )
    # Engram hashes token ids compressed by the checkpoint's own tokenizer.
    pretrained._name_or_path = str(RELEASE_CHECKPOINT)
    pretrained.dtype = torch.bfloat16
    pretrained.tie_word_embeddings = False
    pretrained.mapping = mapping
    sparse = CSA2SparseAttentionConfig()
    pretrained.sparse_attention_config = sparse
    config = ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        sparse_attention_config=sparse,
        attn_backend="TRTLLM",
        quant_config=QuantConfig(kv_cache_quant_algo="FP8"),
    )
    return config, sparse


@torch.inference_mode()
def _run_encoder_pass_graph() -> None:
    import os
    from pathlib import Path

    # The shared V4.1 model helpers import their siblings as top-level modules.
    sys.path.append(str(Path(__file__).resolve().parents[1] / "modeling"))
    from _torch.modeling._deepseek_v41_test_utils import _init_random_weights

    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM
    from tensorrt_llm._torch.utils import (
        get_per_request_prefill_cuda_graph_flag,
        set_per_request_prefill_cuda_graph_flag,
    )

    local_rank, local_size = _local_mpi_topology()
    torch.cuda.set_device(local_rank)
    world_size, rank = tensorrt_llm.mpi_world_size(), tensorrt_llm.mpi_rank()
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=local_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    saved_env = {
        name: os.environ.get(name)
        for name in (
            "TRTLLM_V41_DECODER_BOUNDED_REPLAY",
            "TRTLLM_FORCE_COMM_METHOD",
            "TRTLLM_CSA2_COMPUTE_BACKEND",
        )
    }
    saved_graph_flag = get_per_request_prefill_cuda_graph_flag()
    os.environ["TRTLLM_V41_DECODER_BOUNDED_REPLAY"] = "1"
    # These cases check the native trtllm-gen provider's encoder pass graph ("auto" selects
    # PrimTS on SM100, SM103 and SM107).
    os.environ["TRTLLM_CSA2_COMPUTE_BACKEND"] = "trtllm"
    # The platform's own MoE communication, as served (EP all-to-all where supported).
    os.environ.pop("TRTLLM_FORCE_COMM_METHOD", None)
    set_per_request_prefill_cuda_graph_flag(False)
    try:
        if torch.cuda.get_device_capability() != (10, 3):
            pytest.skip("Engram's packed context overlap runs on SM103 only")
        built = _dep2_engram_config(mapping)
        if built is None:
            pytest.skip("Engram hashing needs the release tokenizer")
        config, sparse = built
        config.extra_attrs["kv_cache_dtype"] = "fp8"
        config.extra_attrs["breakable_prefill_cuda_graph"] = True
        model = DeepseekV41ForCausalLM(config).cuda()
        _init_random_weights(model)
        body = model.model
        assert body._engram_context_overlap
        generator = torch.Generator().manual_seed(29)
        for layer_id in body.engram_layer_ids:
            module = body.layers[layer_id].engram
            table = module.multi_head_embedding
            rows, dim = table.num_embeddings, table.embedding_dim
            scale = torch.randint(
                124, 129, (rows, dim // 32), dtype=torch.uint8, generator=generator
            )
            table.load_weights(
                {
                    "weight": torch.randn(rows, dim, generator=generator).to(torch.float8_e4m3fn),
                    "scale": scale.view(torch.float8_e8m0fnu),
                }
            )
            table.post_load_weights()
            module.post_load_weights()
        # Separated expert biases fix every routing choice, so that a rounding difference
        # cannot flip an expert.
        for layer in body.layers:
            gate = layer.mlp.gate
            for bias, experts in (
                (gate.e_score_correction_bias, [0, 1, 2, -3, -2, -1]),
                (gate.e_score_correction_bias_vl, [3, 4, 5, -6, -5, -4]),
            ):
                bias.zero_()
                bias[experts] = 100.0
        graph = body._encoder_pass_graph
        split = 15
        assert graph is not None and body.decoder_replay_split == split
        # The MoE routes padding rows to no expert, so a replay may pad a rank by any amount.
        assert graph.max_pad is None
        graph.buckets = (384, 512)
        # The ranks prepare different request counts, which size the decoder-pass buckets a
        # served model takes from its shared batch size: share them here.
        body._decoder_pass_graph.buckets = (128, 256)
        # Per rank (lengths, cached, prompt lengths, contexts). Both ranks fill bucket 512, then
        # pad into bucket 384 (with a chunk before its final window, then a step below Engram's
        # context-overlap threshold) and route image tokens with the vision bias.
        full = ([256, 256], [0, 0], [256, 256], 2)
        third = (([200], [0], [200], 1), ([256], [0], [256], 1))
        cases = {
            0: [full, ([384], [0], [384], 1), third[0], full],
            1: [([512], [0], [512], 1), ([300], [0], [1000], 1), third[1], full],
        }
        first = None
        for step, case in enumerate(cases[rank]):
            image = step == len(cases[rank]) - 1
            # Graphed first: the first forward's decoder pass captures while the encoder pass's
            # outputs live in the graph pool the two passes share.
            with patch.object(graph, "run", wraps=graph.run) as run:
                graphed = _decoder_pass_case(
                    model, config, sparse, mapping, case, True, image, "_encoder_pass_graph"
                )
            assert run.call_count == 1
            eager = _decoder_pass_case(
                model, config, sparse, mapping, case, False, image, "_encoder_pass_graph"
            )
            error = None
            try:
                if step in (0, 3):
                    # The rows fill the bucket on every rank.
                    torch.testing.assert_close(graphed, eager, atol=0, rtol=0)
                elif not torch.equal(graphed, eager):
                    # Padding rows change some kernels' tactics for the live rows. (A chunk that
                    # ends before its final window has zero logits on both paths.)
                    cosine = torch.nn.functional.cosine_similarity(
                        graphed.flatten(), eager.flatten(), dim=0
                    )
                    assert graphed.isfinite().all() and cosine > 0.9999, f"cosine {cosine}"
            except AssertionError as exc:
                error = f"rank {rank}, step {step}, case {case}: {exc}"
            errors = [e for e in MPI.COMM_WORLD.allgather(error) if e is not None]
            assert not errors, errors
            if step == 0:
                first = graphed
        # Autotuning drops both pass graphs during warmup; they capture again into a shared pool.
        graph.reset()
        body._decoder_pass_graph.reset()
        again = _decoder_pass_case(
            model, config, sparse, mapping, cases[rank][0], True, False, "_encoder_pass_graph"
        )
        error = None if torch.equal(again, first) else f"rank {rank}: recaptured graphs differ"
        errors = [e for e in MPI.COMM_WORLD.allgather(error) if e is not None]
        assert not errors, errors
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        set_per_request_prefill_cuda_graph_flag(saved_graph_flag)


@skip_pre_blackwell
@pytest.mark.parametrize("parallel_moe_executor", [pytest.param(2, id="world2")], indirect=True)
def test_attention_dp_encoder_pass_graph(
    parallel_moe_executor: tuple[MPIPoolExecutor, int] | None,
) -> None:
    """The encoder-pass CUDA graph reproduces the eager encoder layers on every DEP2 rank,
    with Engram's overlapped context path in its eager breaks."""
    if parallel_moe_executor is None:
        _run_encoder_pass_graph()
        return
    executor, world_size = parallel_moe_executor
    results = [executor.submit(_run_encoder_pass_graph) for _ in range(world_size)]
    assert all(result.result() is None for result in results)


def _run_ep2_p2p_and_adp_v256_rank_impl(_worker: int = 0) -> str | None:
    import os

    from tensorrt_llm._torch.distributed import allgather, ep2_ctx_p2p
    from tensorrt_llm._torch.modules.engram import ShardedFp8MultiHeadEmbedding

    rank = tensorrt_llm.mpi_rank()
    local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = local_comm.Get_rank()
    local_comm.Free()

    # Check device availability collectively before any rank calls set_device or probes P2P.
    device_count = torch.cuda.device_count()
    local_skip = (
        None
        if device_count > local_rank
        else f"rank {rank} needs local device {local_rank}, only {device_count} visible"
    )
    skip_reasons = [r for r in MPI.COMM_WORLD.allgather(local_skip) if r is not None]
    if skip_reasons:
        return skip_reasons[0]

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    mapping = Mapping(
        world_size=2,
        rank=rank,
        tp_size=2,
        enable_attention_dp=True,
        gpus_per_node=max(2, device_count),
    )
    tp_group = list(getattr(mapping, "tp_group"))

    saved_env = os.environ.get("TRTLLM_ENGRAM_EP2_P2P")
    try:
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 1. Cross-rank config inconsistency assertion must raise RuntimeError at startup.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1" if rank == 0 else "0"
        with pytest.raises(RuntimeError, match="Inconsistent TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 2. Explicit disable via TRTLLM_ENGRAM_EP2_P2P=0 cleanly falls back to NCCL.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "0"
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is False
        sample = torch.arange(16, dtype=torch.int64, device=device).view(4, 4)
        assert (
            ep2_ctx_p2p.ep2_allgather_dim0_p2p(
                sample, mapping, [4, 4], "disabled_test", 1024 * 1024
            )
            is None
        )
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 3. Simulated single-rank hardware/SM103 unavailability fails closed on BOTH ranks.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1"
        with patch.object(ep2_ctx_p2p, "_local_nvlink_p2p_capable", return_value=(rank == 0)):
            assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is False
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 3b. Single-rank peer-access RuntimeError must still join tp_allgather and fall back cleanly.
        from unittest.mock import Mock

        from tensorrt_llm import _ipc_utils
        from tensorrt_llm._torch.modules.engram import functional as engram_functional

        injected_calls = [0]

        def _fail_on_rank0(m):
            injected_calls[0] += 1
            if rank == 0:
                raise RuntimeError("simulated cudaDeviceCanAccessPeer failure")
            return True

        with (
            patch.object(engram_functional, "engram_sm103_supported", return_value=True),
            patch.object(mapping, "is_multi_node", return_value=False),
            patch.object(_ipc_utils, "can_access_peer", side_effect=_fail_on_rank0),
        ):
            probe_res = ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        # Gather both probe verdict and injection call count across ranks before asserting.
        inj_state = MPI.COMM_WORLD.allgather((probe_res, injected_calls[0]))
        assert all(res is False and calls == 1 for res, calls in inj_state), inj_state
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 4. Determine SM103 + P2P hardware prerequisites independently of probe_ep2_p2p_capability
        #    so a probe regression on a supported GB300 target fails instead of passing silently.
        sm103_built = bool(getattr(torch.ops.trtllm, "engram_sm103_supported", lambda: False)())
        local_prereq_ok = sm103_built and ep2_ctx_p2p._local_nvlink_p2p_capable(mapping)
        all_prereqs_ok = all(MPI.COMM_WORLD.allgather(local_prereq_ok))
        capable = ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        if not all_prereqs_ok:
            assert capable is False
            return "EP=2 SM103 NVLink P2P prerequisites unavailable on this cluster"
        assert capable is True, (
            "probe_ep2_p2p_capability returned False on supported SM103 NVLink GPUs"
        )

        # 4b. Verify DeepseekV41Model._precompute_engram deferred collective KV-quota latch.
        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model

        recorded_allow: list[bool] = []
        stub_model = DeepseekV41Model.__new__(DeepseekV41Model)
        stub_model.model_config = SimpleNamespace(mapping=mapping)
        stub_model._engram_ep2_p2p_ready = True
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        stub_model._engram_lookup_ctas = {1: 32}
        stub_model._use_engram_context_overlap = lambda _meta: True
        stub_engram = SimpleNamespace(
            precompute_lookup=lambda _h,
            _counts,
            max_ctas=None,
            allow_p2p=False,
            **_kw: recorded_allow.append(bool(allow_p2p))
        )
        stub_model.layers = {1: SimpleNamespace(engram=stub_engram)}
        dummy_h = torch.zeros((4, 24), dtype=torch.int64, device=device)

        def _meta_with_quota(quota_bytes: int | None):
            impl = (
                SimpleNamespace(get_quota=lambda _lvl: quota_bytes)
                if quota_bytes is not None
                else SimpleNamespace()
            )
            return SimpleNamespace(
                all_rank_num_tokens=[4, 4],
                kv_cache_manager=SimpleNamespace(impl=impl),
            )

        def _assert_quota_case(
            case_name: str,
            expected_active: bool | None,
            expected_allow: bool,
            prev_len: int,
        ) -> None:
            local_ok = (
                stub_model._engram_ep2_p2p_active is expected_active
                and len(recorded_allow) == prev_len + 1
                and recorded_allow[-1] is expected_allow
            )
            local_err = (
                None
                if local_ok
                else (
                    f"rank {rank} {case_name}: active={stub_model._engram_ep2_p2p_active}, "
                    f"len_delta={len(recorded_allow) - prev_len}, "
                    f"allow={recorded_allow[-1] if recorded_allow else None}"
                )
            )
            errs = [e for e in MPI.COMM_WORLD.allgather(local_err) if e is not None]
            assert not errs, errs

        # Case 0: missing get_quota on any rank immediately latches False on call 1.
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota(None if rank == 0 else (20 << 30))
        )
        _assert_quota_case("missing_get_quota", False, False, prev_len)

        # Case A: rank 0 still in KV profiling (quota=0), rank 1 > 16 GiB -> stays undecided (None).
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota(0 if rank == 0 else (20 << 30))
        )
        _assert_quota_case("profiling_zero_quota", None, False, prev_len)

        # Case B: rank 0 at exact 16 GiB threshold (not strictly >) -> both ranks latch False.
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota((16 << 30) if rank == 0 else (20 << 30))
        )
        _assert_quota_case("exact_16g_threshold", False, False, prev_len)

        # Case C: both ranks strictly above 16 GiB -> both ranks latch True and cache decision.
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, _meta_with_quota((16 << 30) + 1))
        _assert_quota_case("above_16g_latch_true", True, True, prev_len)

        # Case D: cached latch stays True and must NOT call get_quota again.
        prev_len = len(recorded_allow)
        mock_get_quota = Mock(return_value=0)
        cached_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=mock_get_quota)),
        )
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, cached_meta)
        _assert_quota_case("cached_latch_true", True, True, prev_len)
        quota_calls = MPI.COMM_WORLD.allgather(mock_get_quota.call_count)
        assert quota_calls == [0, 0], f"cached path unexpectedly called get_quota: {quota_calls}"

        # Case E: terminal zero-quota transition on the same kv_cache_manager.impl (1st call stays
        # None, 2nd latches False, 3rd on the same impl does not call get_quota again).
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_checked_kv_impl = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        mock_zero_quota = Mock(return_value=(0 if rank == 0 else (20 << 30)))
        zero_impl = SimpleNamespace(get_quota=mock_zero_quota)
        zero_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=zero_impl),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_1st", None, False, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_2nd_latches_false", False, False, prev_len)
        prev_len = len(recorded_allow)
        mock_zero_quota.reset_mock()
        mock_zero_quota.return_value = 20 << 30
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_3rd_same_impl_cached_false", False, False, prev_len)
        post_zero_calls = MPI.COMM_WORLD.allgather(mock_zero_quota.call_count)
        assert post_zero_calls == [0, 0], (
            f"latched-False path unexpectedly called get_quota on same impl: {post_zero_calls}"
        )

        # Case F: PyExecutor memory-profiling (~4 GiB impl) -> final serving (>16 GiB new impl)
        # transition re-evaluates once when kv_cache_manager.impl changes and then caches True.
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_checked_kv_impl = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prof_quota = Mock(return_value=(4 << 30))
        prof_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=prof_quota)),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, prof_meta)
        _assert_quota_case("profiling_4g_latches_false", False, False, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, prof_meta)
        _assert_quota_case("profiling_4g_cached_no_reprobe", False, False, prev_len)
        prof_calls = MPI.COMM_WORLD.allgather(prof_quota.call_count)
        assert prof_calls == [1, 1], f"expected 1 probe on profiling impl, got {prof_calls}"

        serve_quota = Mock(return_value=(150 << 30))
        serve_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=serve_quota)),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, serve_meta)
        _assert_quota_case("serving_150g_transitions_true", True, True, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, serve_meta)
        _assert_quota_case("serving_150g_cached_true", True, True, prev_len)
        serve_calls = MPI.COMM_WORLD.allgather(serve_quota.call_count)
        assert serve_calls == [1, 1], f"expected 1 probe on serving impl, got {serve_calls}"

        # 5. EP=2 NVLink-5 P2P AllGather vs NCCL allgather: 100% bitwise exact across shapes.
        ag_cases = [
            ([3000, 3000], 24),
            ([2500, 4100], 24),
            ([0, 3000], 24),
            ([3000, 0], 24),
        ]
        for step, (sizes, cols) in enumerate(ag_cases):
            gen = torch.Generator(device="cpu").manual_seed(100 + step * 10 + rank)
            local_t = torch.randint(
                0, 100000, (sizes[rank], cols), dtype=torch.int64, generator=gen
            ).to(device)
            expected = allgather(local_t, mapping, dim=0, sizes=sizes)
            actual = ep2_ctx_p2p.ep2_allgather_dim0_p2p(
                local_t, mapping, sizes, "engram_hash_ag_test", 16 * 1024 * 1024
            )
            if actual is None:
                ag_err = f"rank {rank}: EP2 P2P AllGather returned None for sizes={sizes}"
            elif not torch.equal(actual, expected):
                ag_err = f"rank {rank}: EP2 P2P AllGather mismatch for sizes={sizes}"
            else:
                ag_err = None
            ag_errs = [e for e in MPI.COMM_WORLD.allgather(ag_err) if e is not None]
            assert not ag_errs, ag_errs

        # 6. Fused EngramLookupDirectP2P vs packed lookup + NCCL alltoallv_tokens (MXFP4 & MXFP8)
        #    plus M476 multi-stream decoupled-epoch stress with distinct payloads per step.
        num_heads = 24
        dim = 256
        buckets = [64 + (h * 17) % 61 for h in range(num_heads)]
        total_tbl_rows = sum(buckets)
        for mxfp4 in (True, False):
            gen = torch.Generator().manual_seed(777 if mxfp4 else 778)
            if mxfp4:
                w = torch.randint(
                    0, 256, (total_tbl_rows, dim // 2), dtype=torch.uint8, generator=gen
                )
            else:
                w = (torch.randn(total_tbl_rows, dim, generator=gen) * 0.25).to(torch.float8_e4m3fn)
            sc = torch.randint(
                120, 134, (total_tbl_rows, dim // 32), dtype=torch.uint8, generator=gen
            )
            with torch.device(device):
                table = ShardedFp8MultiHeadEmbedding(
                    list_of_N=buckets,
                    D=dim,
                    block_size=32,
                    dtype=torch.bfloat16,
                    tp_size=2,
                    tp_rank=rank,
                    mxfp4=mxfp4,
                )
            table.load_weights([{"weight": w, "scale": sc.view(torch.float8_e8m0fnu)}])

            side_stream = torch.cuda.Stream(device=device)
            done_ev = torch.cuda.Event()
            patterns = [(2500, 3100), (0, 2600), (2600, 0), (2049, 2049)]
            for idx_step, (r0, r1) in enumerate(patterns):
                g_ids = torch.Generator().manual_seed(900 + idx_step)
                full_ids = torch.cat(
                    [
                        torch.randint(0, n, (r0 + r1, 1), dtype=torch.int64, generator=g_ids)
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                # Reference: forward_packed + NCCL alltoallv_tokens
                packed_ref = table.empty_packed(r0 + r1, device)
                table.forward_packed(full_ids, None, out=packed_ref)
                expected_rows = torch.ops.trtllm.alltoallv_tokens(
                    packed_ref, [r0, r1], tp_group, rank
                )

                # Under test: fused direct P2P on side stream + decoupled wait/release
                main_stream = torch.cuda.current_stream()
                side_stream.wait_stream(main_stream)
                with torch.cuda.stream(side_stream):
                    info = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
                        table,
                        full_ids,
                        (r0, r1),
                        mapping,
                        max_ctas=32,
                        min_tokens=2048,
                        max_tokens=4096,
                    )
                    assert info is not None
                    done_ev.record()
                main_stream.wait_event(done_ev)
                actual_rows = ep2_ctx_p2p.ep2_engram_direct_wait(info, device, auto_ack=False)
                actual_copy = actual_rows.clone()
                ep2_ctx_p2p.ep2_engram_direct_release(info, device)
                torch.cuda.synchronize()
                dir_err: str | None = (
                    None
                    if torch.equal(actual_copy, expected_rows)
                    else f"rank {rank}: Direct P2P mismatch mxfp4={mxfp4} sizes={(r0, r1)}"
                )
                dir_errs = [e for e in MPI.COMM_WORLD.allgather(dir_err) if e is not None]
                assert not dir_errs, dir_errs

            # 64 rapid back-to-back steps using 5 distinct precomputed payloads
            # (coprime to both 2-slot buffer and 16-slot ready ring so stale reads cannot pass).
            if mxfp4:
                num_payloads = 5
                stress_ids_list: list[torch.Tensor] = []
                expected_stress_list: list[torch.Tensor] = []
                for p_idx in range(num_payloads):
                    g_ids = torch.Generator().manual_seed(1234 + p_idx * 97)
                    s_ids = torch.cat(
                        [
                            torch.randint(0, n, (4200, 1), dtype=torch.int64, generator=g_ids)
                            for n in buckets
                        ],
                        dim=1,
                    ).to(device)
                    packed_ref = table.empty_packed(4200, device)
                    table.forward_packed(s_ids, None, out=packed_ref)
                    exp_s = torch.ops.trtllm.alltoallv_tokens(
                        packed_ref, [2100, 2100], tp_group, rank
                    )
                    stress_ids_list.append(s_ids)
                    expected_stress_list.append(exp_s)
                torch.cuda.synchronize()

                for step in range(64):
                    p_idx = step % num_payloads
                    main_stream = torch.cuda.current_stream()
                    side_stream.wait_stream(main_stream)
                    with torch.cuda.stream(side_stream):
                        info = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
                            table,
                            stress_ids_list[p_idx],
                            (2100, 2100),
                            mapping,
                            max_ctas=32,
                            min_tokens=2048,
                            max_tokens=4096,
                        )
                        assert info is not None
                        done_ev.record()
                    main_stream.wait_event(done_ev)
                    got = ep2_ctx_p2p.ep2_engram_direct_wait(info, device, auto_ack=False)
                    if step in (0, 2, 15, 16, 17, 31, 32, 63):
                        snap = got.clone()
                    else:
                        snap = None
                    # Consume on side stream and release on side stream (exact production order).
                    side_stream.wait_stream(main_stream)
                    with torch.cuda.stream(side_stream):
                        ep2_ctx_p2p.ep2_engram_direct_release(info, device)
                    if snap is not None:
                        torch.cuda.synchronize()
                        st_err: str | None = (
                            None
                            if torch.equal(snap, expected_stress_list[p_idx])
                            else (
                                f"rank {rank}: direct-P2P slot-reuse stress mismatch "
                                f"step={step} payload={p_idx}"
                            )
                        )
                        st_errs = [e for e in MPI.COMM_WORLD.allgather(st_err) if e is not None]
                        assert not st_errs, st_errs
                torch.cuda.synchronize()

        # 6b. End-to-end DeepseekV41Engram.precompute_lookup() + project_lookup() with [0, 2049]
        #     across three distinct rounds verifying direct P2P staging, WKV parity, and slot reuse.
        engram_cfg = EngramConfig(
            max_ngram_size=4,
            n_head_per_ngram=num_heads // 3,
            n_embed_per_ngram=(num_heads // 3) * dim,
            layer_ids=[1],
            hidden_size=128,
            hc_mult=4,
            dtype=torch.bfloat16,
        )
        with torch.device(device):
            staged_engram = DeepseekV41Engram(
                1,
                engram_cfg,
                mapping=mapping,
                vocab_sizes_flat=buckets,
                stream=torch.cuda.Stream(device=device),
                table_mxfp4=True,
            )
        gen_w = torch.Generator().manual_seed(2028)
        w_tbl = torch.randint(
            0, 256, (total_tbl_rows, dim // 2), dtype=torch.uint8, generator=gen_w
        )
        s_tbl = torch.randint(
            120, 134, (total_tbl_rows, dim // 32), dtype=torch.uint8, generator=gen_w
        )
        staged_engram.multi_head_embedding.load_weights(
            [{"weight": w_tbl, "scale": s_tbl.view(torch.float8_e8m0fnu)}]
        )
        in_f = num_heads * dim
        out_f = (engram_cfg.hc_mult + 1) * engram_cfg.hidden_size
        w_kv = (torch.randn((out_f, in_f), generator=gen_w) * 0.1).to(torch.float8_e4m3fn)
        s_kv = torch.randint(
            122, 128, (out_f // 32, in_f // 32), dtype=torch.uint8, generator=gen_w
        )
        staged_engram.kv_proj.load_weights([{"weight": w_kv, "scale": s_kv}])
        staged_engram.post_load_weights()

        staged_counts = [0, 2049]
        prev_kv_r1: torch.Tensor | None = None
        used_slots: list[int] = []
        for round_idx in range(3):
            g_st = torch.Generator().manual_seed(3000 + round_idx * 17 + rank)
            local_h = torch.cat(
                [
                    torch.randint(0, n, (staged_counts[rank], 1), dtype=torch.int64, generator=g_st)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            p2p_lookup = staged_engram.precompute_lookup(
                local_h, staged_counts, max_ctas=32, allow_p2p=True
            )
            assert p2p_lookup.direct_p2p_info is not None
            used_slots.append(int(p2p_lookup.direct_p2p_info.slot))
            p2p_kv = staged_engram.project_lookup(p2p_lookup).kv
            torch.cuda.current_stream().wait_event(staged_engram.sync_event)

            nccl_lookup = staged_engram.precompute_lookup(
                local_h, staged_counts, max_ctas=32, allow_p2p=False
            )
            assert nccl_lookup.direct_p2p_info is None
            nccl_kv = staged_engram.project_lookup(nccl_lookup).kv
            torch.cuda.current_stream().wait_event(staged_engram.sync_event)
            torch.cuda.synchronize()

            # Exchange local parity & distinct-payload status across ranks before next transfer.
            local_err: str | None = None
            if not torch.equal(p2p_kv, nccl_kv):
                local_err = f"rank {rank}: staged WKV mismatch on round={round_idx}"
            elif rank == 1 and prev_kv_r1 is not None and torch.equal(p2p_kv, prev_kv_r1):
                local_err = f"rank {rank}: staged WKV repeated stale payload on round={round_idx}"
            if rank == 1:
                prev_kv_r1 = p2p_kv.clone()
            round_errs = [e for e in MPI.COMM_WORLD.allgather(local_err) if e is not None]
            assert not round_errs, round_errs
        slot_seq_err = (
            None
            if (used_slots[1] != used_slots[0] and used_slots[2] == used_slots[0])
            else f"rank {rank}: unexpected staged slot sequence {used_slots}"
        )
        slot_seq_errs = [e for e in MPI.COMM_WORLD.allgather(slot_seq_err) if e is not None]
        assert not slot_seq_errs, slot_seq_errs

        # 6c. 32-bit epoch wraparound regression (0xFFFFFFFE -> 0xFFFFFFFF -> 0 -> 1) verifying
        #     kOffCreditArmed keeps 2-slot back-pressure active on both direct lookup and V256 P2P.
        import time

        from tensorrt_llm._torch.kernels.blackwell.engram.lookup import packed_row_bytes

        wrap_t = 2049
        wrap_row_bytes = packed_row_bytes(
            int(staged_engram.multi_head_embedding.num_local_heads), dim, 32
        )
        wrap_slot_bytes = 2 * wrap_t * wrap_row_bytes
        ch_w = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "wrap_direct_test", wrap_slot_bytes)
        assert ch_w is not None
        wrap_ctrl = ep2_ctx_p2p._cuda_view(
            ch_w.local_ptr + 2 * ch_w.slot_bytes, (64,), torch.int32, device
        )
        wrap_ctrl.zero_()
        wrap_ctrl[:16].fill_(-2)  # ready_flags = 0xFFFFFFFE
        wrap_ctrl[16] = -2  # wait_epoch = 0xFFFFFFFE
        wrap_ctrl[17] = -2  # rel_epoch = 0xFFFFFFFE
        wrap_ctrl[22] = 1  # kOffCreditArmed = 1
        wrap_ctrl[23] = -2  # kOffCreditCleared = 0xFFFFFFFE
        wrap_ctrl[32] = -2  # ack_epoch = 0xFFFFFFFE
        ch_w.state[0] = -2
        ch_w.state[1] = 0
        ch_w.host_epoch = 0xFFFFFFFE
        ch_w.wait_host_epoch = 0xFFFFFFFE
        ch_w.rel_host_epoch = 0xFFFFFFFE

        wrap_tbl = staged_engram.multi_head_embedding
        wrap_w, wrap_sc = wrap_tbl.storage()
        wrap_ids_list: list[torch.Tensor] = []
        wrap_refs: list[torch.Tensor] = []
        for idx_w in range(3):
            gw = torch.Generator().manual_seed(4100 + idx_w * 31)
            w_ids = torch.cat(
                [
                    torch.randint(0, n, (2 * wrap_t, 1), dtype=torch.int64, generator=gw)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            p_ref = wrap_tbl.empty_packed(2 * wrap_t, device)
            wrap_tbl.forward_packed(w_ids, None, out=p_ref)
            r_ref = torch.ops.trtllm.alltoallv_tokens(p_ref, [wrap_t, wrap_t], tp_group, rank)
            wrap_ids_list.append(w_ids)
            wrap_refs.append(r_ref)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        wrap_side = torch.cuda.Stream(device=device)
        wrap_ev0, wrap_ev1, wrap_ev2 = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        started_ev = torch.cuda.Event()
        main_s = torch.cuda.current_stream()

        def _launch_wrap_direct(
            ids_t: torch.Tensor, ev: torch.cuda.Event, mark_start: bool = False
        ) -> None:
            assert ch_w is not None
            with torch.cuda.stream(wrap_side):
                if mark_start:
                    started_ev.record()
                torch.ops.trtllm.ep2_engram_lookup_direct_p2p(
                    wrap_w.view(torch.uint8),
                    wrap_sc.view(torch.uint8),
                    ids_t,
                    wrap_tbl.offsets,
                    ch_w.local_ptr,
                    ch_w.peer_ptr,
                    ch_w.slot_bytes,
                    ch_w.state,
                    2 * wrap_t,
                    wrap_t,
                    rank,
                    num_heads,
                    int(wrap_tbl.head_start),
                    int(wrap_tbl.num_local_heads),
                    wrap_row_bytes,
                    32,
                    ch_w.spin_ns,
                    True,
                )
                ev.record()

        # Launch epoch 0xFFFFFFFF (slot 1 -> payload 0) and 0x00000000 (slot 0 -> payload 1),
        # holding both consumers' releases so slot 1 credit is NOT yet returned.
        info_ep_ff = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 0xFFFFFFFF)
        info_ep_0 = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 0)
        info_ep_1 = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 1)
        _launch_wrap_direct(wrap_ids_list[0], wrap_ev0)
        main_s.wait_event(wrap_ev0)
        slot1_view = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_ff, device, auto_ack=False)
        _launch_wrap_direct(wrap_ids_list[1], wrap_ev1)
        main_s.wait_event(wrap_ev1)
        slot0_view = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_0, device, auto_ack=False)
        main_s.synchronize()
        # Enqueue wrapping epoch 0x00000001 (slot 1 -> payload 2): MUST wait on slot 1 credit!
        _launch_wrap_direct(wrap_ids_list[2], wrap_ev2, mark_start=True)
        started_ev.synchronize()
        credit_cleared_before = int(wrap_ctrl[23].item())
        wrap_direct_blocked = not wrap_ev2.query()
        slot1_before = slot1_view.clone()
        slot0_before = slot0_view.clone()
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        # Release ONLY slot 1 (epoch 0xFFFFFFFF) first and confirm epoch 1 unblocks without
        # needing slot 0 (epoch 0x00000000) to be released yet.
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_ff, device)
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        deadline = time.monotonic() + 5.0
        while not wrap_ev2.query() and time.monotonic() < deadline:
            time.sleep(0.0005)
        unblocked_by_slot1_only = wrap_ev2.query()
        # Now release slot 0 (epoch 0), consume epoch 1, and release epoch 1.
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_0, device)
        main_s.wait_event(wrap_ev2)
        slot1_after = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_1, device, auto_ack=False).clone()
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_1, device)
        dup_rel_caught = False
        try:
            ep2_ctx_p2p.ep2_engram_direct_release(info_ep_1, device)
        except RuntimeError as exc:
            dup_rel_caught = "release epoch mismatch" in str(exc)
        torch.cuda.synchronize()

        wrap_err: str | None = None
        if not wrap_direct_blocked or credit_cleared_before == 1:
            wrap_err = (
                f"rank {rank}: wrapping direct lookup did not wait for held slot 1 credit "
                f"(blocked={wrap_direct_blocked}, cleared={credit_cleared_before})"
            )
        elif not unblocked_by_slot1_only:
            wrap_err = f"rank {rank}: releasing slot 1 credit alone did not unblock epoch 1"
        elif not dup_rel_caught:
            wrap_err = f"rank {rank}: duplicate release on epoch 1 was not rejected"
        elif not torch.equal(slot1_before, wrap_refs[0]):
            wrap_err = f"rank {rank}: wrapping direct lookup overwrote slot 1 before release"
        elif not torch.equal(slot0_before, wrap_refs[1]):
            wrap_err = f"rank {rank}: epoch 0 direct lookup payload mismatch"
        elif not torch.equal(slot1_after, wrap_refs[2]):
            wrap_err = f"rank {rank}: epoch 1 direct lookup payload mismatch after release"
        wrap_errs = [e for e in MPI.COMM_WORLD.allgather(wrap_err) if e is not None]
        assert not wrap_errs, wrap_errs

        # Also verify ep2_p2p_exchange_v256 credit wait across 32-bit epoch wrap (epoch = 1).
        ch_v = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "wrap_v256_test", 1024 * 1024)
        assert ch_v is not None
        v_ctrl = ep2_ctx_p2p._cuda_view(
            ch_v.local_ptr + 2 * ch_v.slot_bytes, (64,), torch.int32, device
        )
        v_ctrl.zero_()
        v_ctrl[17] = -2  # rel_epoch = 0xFFFFFFFE
        v_ctrl[22] = 1  # kOffCreditArmed = 1
        v_ctrl[23] = -2  # kOffCreditCleared = 0xFFFFFFFE
        v_ctrl[32] = -2  # ack_epoch = 0xFFFFFFFE (one behind need = 0xFFFFFFFF for epoch = 1)
        ch_v.state[0] = 0  # next epoch = 1 (wraps across 0)
        ch_v.state[1] = 0
        v_slot1 = ep2_ctx_p2p._cuda_view(
            ch_v.local_ptr + ch_v.slot_bytes, (4096,), torch.uint8, device
        )
        v_slot1.fill_(0x5A)
        v_src = torch.full((4096,), 0xA1 if rank == 0 else 0xB2, dtype=torch.uint8, device=device)
        v_dst = torch.zeros((4096,), dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        v_done_ev = torch.cuda.Event()
        with torch.cuda.stream(wrap_side):
            started_ev.record()
            torch.ops.trtllm.ep2_p2p_exchange_v256(
                int(v_src.data_ptr()),
                4096,
                0,
                0,
                0,
                int(v_dst.data_ptr()),
                4096,
                ch_v.local_ptr,
                ch_v.peer_ptr,
                ch_v.slot_bytes,
                ch_v.state,
                16,
                ch_v.spin_ns,
                False,
            )
            v_done_ev.record()
        started_ev.synchronize()
        v_cleared_before = int(v_ctrl[23].item())
        v256_blocked = not v_done_ev.query()
        v_slot1_before = v_slot1.clone()
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        # Release 0xFFFFFFFF -> sets peer's ack_epoch = 0xFFFFFFFF, unblocking epoch = 1 push.
        torch.ops.trtllm.ep2_p2p_release(ch_v.local_ptr, ch_v.peer_ptr, ch_v.slot_bytes, local_rank)
        deadline = time.monotonic() + 5.0
        while not v_done_ev.query() and time.monotonic() < deadline:
            time.sleep(0.0005)
        v_unblocked = v_done_ev.query()
        torch.cuda.synchronize()

        expected_v_byte = 0xB2 if rank == 0 else 0xA1
        v_err: str | None = None
        if not v256_blocked or v_cleared_before == 1:
            v_err = (
                f"rank {rank}: wrapping V256 exchange did not wait for held ack credit "
                f"(blocked={v256_blocked}, cleared={v_cleared_before})"
            )
        elif not v_unblocked:
            v_err = f"rank {rank}: wrapping V256 exchange did not unblock after credit release"
        elif not bool(torch.all(v_slot1_before == 0x5A)):
            v_err = f"rank {rank}: wrapping V256 exchange overwrote slot 1 before credit release"
        elif not bool(torch.all(v_dst == expected_v_byte)):
            v_err = f"rank {rank}: wrapping V256 exchange delivered unexpected payload"
        v_errs = [e for e in MPI.COMM_WORLD.allgather(v_err) if e is not None]
        assert not v_errs, v_errs

        # 6d. Dropped staged lookup regression: launching epoch N and skipping its wait causes
        #     waiting on epoch N+1 to raise RuntimeError loudly rather than reading stale rows.
        ep2_ctx_p2p.reset_ep2_p2p_state()
        MPI.COMM_WORLD.Barrier()
        dropped_info_1 = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
            wrap_tbl,
            wrap_ids_list[0],
            (wrap_t, wrap_t),
            mapping,
            max_ctas=32,
            min_tokens=2048,
            max_tokens=4096,
        )
        assert dropped_info_1 is not None
        # Deliberately drop dropped_info_1 without calling wait/release, then launch epoch 2.
        dropped_info_2 = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
            wrap_tbl,
            wrap_ids_list[1],
            (wrap_t, wrap_t),
            mapping,
            max_ctas=32,
            min_tokens=2048,
            max_tokens=4096,
        )
        assert dropped_info_2 is not None
        torch.cuda.synchronize()
        drop_caught = False
        try:
            ep2_ctx_p2p.ep2_engram_direct_wait(dropped_info_2, device, auto_ack=False)
        except RuntimeError as exc:
            drop_caught = "epoch mismatch" in str(exc)
        drop_errs = [
            f"rank {r}: dropped staged lookup did not raise epoch mismatch"
            for r, ok in enumerate(MPI.COMM_WORLD.allgather(drop_caught))
            if not ok
        ]
        ep2_ctx_p2p.reset_ep2_p2p_state()
        assert not drop_errs, drop_errs

        # 6d2. Bounds-check guard on ep2_engram_lookup_direct_p2p: oversized remote write, invalid
        #      r0_tokens, and short ids tensor must fail fast on host before writing past slot_bytes.
        bounds_ch = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "bounds_direct_test", wrap_slot_bytes)
        assert bounds_ch is not None
        bounds_checks = [
            (
                "short_aligned_stride",
                2 * wrap_t,
                wrap_t,
                wrap_ids_list[0],
                wrap_row_bytes - 16,
                "packed_row_bytes must be >=",
            ),
            (
                "r0_gt_total",
                2 * wrap_t,
                2 * wrap_t + 1,
                wrap_ids_list[0],
                wrap_row_bytes,
                "0 <= r0_tokens <= total_tokens",
            ),
            (
                "slot_overflow",
                2 * (wrap_t + 1),
                wrap_t + 1,
                torch.zeros((2 * (wrap_t + 1), num_heads), dtype=torch.int64, device=device),
                wrap_row_bytes,
                "exceeds channel slot capacity",
            ),
            (
                "short_ids",
                2 * wrap_t,
                wrap_t,
                wrap_ids_list[0][:1],
                wrap_row_bytes,
                "ids must be 2D",
            ),
        ]
        bounds_err: str | None = None
        for b_name, b_total, b_r0, b_ids, b_stride, b_msg in bounds_checks:
            try:
                torch.ops.trtllm.ep2_engram_lookup_direct_p2p(
                    wrap_w.view(torch.uint8),
                    wrap_sc.view(torch.uint8),
                    b_ids,
                    wrap_tbl.offsets,
                    bounds_ch.local_ptr,
                    bounds_ch.peer_ptr,
                    bounds_ch.slot_bytes,
                    bounds_ch.state,
                    b_total,
                    b_r0,
                    rank,
                    num_heads,
                    int(wrap_tbl.head_start),
                    int(wrap_tbl.num_local_heads),
                    b_stride,
                    32,
                    bounds_ch.spin_ns,
                    True,
                )
                bounds_err = f"rank {rank}: bounds check '{b_name}' did not raise RuntimeError"
                break
            except RuntimeError as exc:
                if b_msg not in str(exc):
                    bounds_err = f"rank {rank}: bounds check '{b_name}' unexpected error: {exc}"
                    break
        bounds_errs = [e for e in MPI.COMM_WORLD.allgather(bounds_err) if e is not None]
        ep2_ctx_p2p.reset_ep2_p2p_state()
        assert not bounds_errs, bounds_errs

        # 6e. Aborted-forward recovery regression exercising real DeepseekV41Model.forward()
        #     finally: hook — parent forward stages a real direct-P2P lookup and raises a sentinel
        #     exception before projection, verifying propagation and seamless next-forward recovery.
        from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4Model

        class _AbortForwardSentinel(RuntimeError):
            pass

        MPI.COMM_WORLD.Barrier()
        abort_model = DeepseekV41Model.__new__(DeepseekV41Model)
        abort_model.model_config = SimpleNamespace(mapping=mapping)
        abort_model.use_engram = True
        abort_model.engram_layer_ids = [1]
        abort_model.disagg_context_only = False
        abort_model.encoder_replay_enabled = False
        abort_model._prologue_event = None
        abort_model._prologue_pending = False
        abort_model._prologue_start = None
        abort_model._engram_context_overlap = True
        abort_model._engram_ep2_p2p_ready = True
        abort_model._engram_ep2_p2p_active = True
        abort_model._engram_ep2_p2p_zero_quota_probes = 0
        abort_model._engram_lookup_ctas = {1: 32}
        abort_model._use_engram_context_overlap = lambda _meta: True
        abort_model.layers = {1: SimpleNamespace(engram=staged_engram)}
        abort_meta = SimpleNamespace(
            all_rank_num_tokens=[0, 2049],
            begin_model_forward=lambda: None,
            kv_cache_manager=None,
            join_swa_refresh_fork=None,
        )

        # Forward 1: real DeepseekV41Model.forward() stages direct lookup then raises sentinel;
        # finally: must retire epoch 1 on both ranks while propagating the sentinel exception.
        g_ab0 = torch.Generator().manual_seed(5100)
        ab_h0 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_ab0)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 1
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        staged_ok = False

        def _fake_parent_forward(self_m, meta, *_args, **_kwargs):
            nonlocal staged_ok
            staged_aborted = self_m._precompute_engram(1, ab_h0, torch.bfloat16, meta)
            staged_ok = (
                getattr(staged_aborted, "direct_p2p_info", None) is not None
                and self_m._pending_direct_p2p_lookups is not None
                and len(self_m._pending_direct_p2p_lookups) == 1
            )
            raise _AbortForwardSentinel("simulated layer failure before projection")

        sentinel_caught = False
        with patch.object(DeepseekV4Model, "forward", _fake_parent_forward):
            try:
                abort_model.forward(abort_meta)
            except _AbortForwardSentinel:
                sentinel_caught = True
        pending_cleared = abort_model._pending_direct_p2p_lookups is None

        # Forward 2 (NO reset_ep2_p2p_state): must succeed and match NCCL WKV 100% bitwise.
        abort_model._pending_direct_p2p_lookups = []
        g_ab1 = torch.Generator().manual_seed(5101)
        ab_h1 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_ab1)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 1
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        assert staged_engram.sync_event is not None
        staged_ref = staged_engram.precompute_lookup(ab_h1, [0, 2049], max_ctas=32, allow_p2p=False)
        ref_kv_ab = staged_engram.project_lookup(staged_ref).kv
        staged_engram.sync_event.synchronize()
        staged_rec = abort_model._precompute_engram(1, ab_h1, torch.bfloat16, abort_meta)
        rec_kv_ab = staged_engram.project_lookup(staged_rec).kv
        staged_engram.sync_event.synchronize()
        abort_model._pending_direct_p2p_lookups = None
        torch.cuda.synchronize()

        ab_err: str | None = None
        if not staged_ok:
            ab_err = f"rank {rank}: aborted forward did not track staged direct-P2P lookup"
        elif not sentinel_caught:
            ab_err = f"rank {rank}: aborted DeepseekV41Model.forward did not propagate sentinel"
        elif not pending_cleared:
            ab_err = f"rank {rank}: DeepseekV41Model.forward finally did not clear pending list"
        elif getattr(staged_rec, "direct_p2p_info", None) is None:
            ab_err = f"rank {rank}: post-abort forward did not use direct P2P"
        elif not torch.equal(rec_kv_ab, ref_kv_ab):
            ab_err = f"rank {rank}: post-abort direct P2P WKV mismatch"
        ab_errs = [e for e in MPI.COMM_WORLD.allgather(ab_err) if e is not None]
        assert not ab_errs, ab_errs

        # 6f. Asymmetric DEP2 c=1/c=4 dummy & empty-rank stress ([4096,0], [0,4096], [4096,1],
        #     [1,4096], [8192,1], [1,8192] x2 rounds = 12 steps) covering both P2P hash gather
        #     and direct lookup + WKV projection with zero deadlocks and 100% bitwise parity.
        asym_shapes = [
            [4096, 0],
            [0, 4096],
            [4096, 1],
            [1, 4096],
            [8192, 1],
            [1, 8192],
        ] * 2
        for asym_idx, asym_counts in enumerate(asym_shapes):
            my_asym_t = asym_counts[rank]
            g_as = torch.Generator().manual_seed(6200 + asym_idx * 17 + rank)
            local_as_h = (
                torch.cat(
                    [
                        torch.randint(0, n, (my_asym_t, 1), dtype=torch.int64, generator=g_as)
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                if my_asym_t > 0
                else torch.empty((0, num_heads), dtype=torch.int64, device=device)
            )
            st_ref = staged_engram.precompute_lookup(
                local_as_h, asym_counts, max_ctas=32, allow_p2p=False
            )
            kv_ref = staged_engram.project_lookup(st_ref).kv
            staged_engram.sync_event.synchronize()
            st_p2p = staged_engram.precompute_lookup(
                local_as_h, asym_counts, max_ctas=32, allow_p2p=True
            )
            kv_p2p = staged_engram.project_lookup(st_p2p).kv
            staged_engram.sync_event.synchronize()
            as_err: str | None = None
            if st_p2p.direct_p2p_info is None:
                as_err = f"rank {rank}: asymmetric shape {asym_counts} did not engage direct P2P"
            elif not torch.equal(kv_p2p, kv_ref):
                as_err = f"rank {rank}: asymmetric shape {asym_counts} WKV mismatch"
            as_errs = [e for e in MPI.COMM_WORLD.allgather(as_err) if e is not None]
            assert not as_errs, as_errs

        # 6g. EncoderPassGraph asymmetric empty-rank deadlock regression (live.rows=2049 on rank 0,
        #     live.rows=0 on rank 1): exercises REAL DeepseekV41Model._run_encoder_pass() project()
        #     closures (layers 0 & 6) and REAL DeepseekV41DecoderLayer._engram_live_rows() (layer 1)
        #     so rank 1 participates in every collective even when live.rows == 0.
        from tensorrt_llm._torch.models.deepseekv41_decoder_graph import PassRows
        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41DecoderLayer

        epg_counts = [2049, 0]
        g_epg0 = torch.Generator().manual_seed(7301)
        g_epg14 = torch.Generator().manual_seed(7314)
        epg_h1 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_epg0)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 0
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        epg_h14 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_epg14)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 0
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        ref_epg1 = staged_engram.project_lookup(
            staged_engram.precompute_lookup(epg_h1, epg_counts, max_ctas=32, allow_p2p=False)
        ).kv
        staged_engram.sync_event.synchronize()
        ref_epg14 = staged_engram.project_lookup(
            staged_engram.precompute_lookup(epg_h14, epg_counts, max_ctas=32, allow_p2p=False)
        ).kv
        staged_engram.sync_event.synchronize()

        epg_model = DeepseekV41Model.__new__(DeepseekV41Model)
        epg_model.model_config = SimpleNamespace(mapping=mapping)
        epg_model.hc_mult = 4
        epg_model.decoder_replay_split = 7
        epg_model._engram_ep2_p2p_ready = True
        epg_model._engram_ep2_p2p_active = True
        epg_model._engram_ep2_p2p_checked_kv_impl = None
        epg_model._engram_ep2_p2p_zero_quota_probes = 0
        epg_model._engram_context_overlap = True
        epg_model._engram_overlap_decision = True
        epg_model._engram_lookup_ctas = {1: 32, 14: 32}
        epg_model._engram_projection_layers = {0: 1, 6: 14}
        epg_model._pending_direct_p2p_lookups = []
        epg_model._use_engram_context_overlap = lambda _meta: True
        epg_model._init_hc_state = lambda x: x
        epg_model._resolve_hc_state = lambda x: x

        epg_layer1 = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
        torch.nn.Module.__init__(epg_layer1)
        epg_layer1.layer_idx = 1
        epg_layer1.engram = staged_engram
        epg_kv_seen: dict[int, torch.Tensor | None] = {}

        def _make_stub_layer(layer_i: int):
            def _call(
                *,
                hc_state,
                live_rows=None,
                after_live_rows=None,
                **_kw,
            ):
                if after_live_rows is not None:
                    after_live_rows()
                if layer_i == 1 and live_rows is not None:
                    # Invoke the REAL DeepseekV41DecoderLayer._engram_live_rows eager break
                    # (with engram.__call__ stubbed to record the resolved WKV without running gate).
                    with patch.object(
                        staged_engram,
                        "forward",
                        side_effect=lambda tgt, emb, **_fk: (
                            epg_kv_seen.__setitem__(1, staged_engram.resolve_kv(tgt.shape[0], emb))
                            or tgt
                        ),
                    ):
                        epg_layer1._engram_live_rows(hc_state, live_rows, None)
                return hc_state

            stub = SimpleNamespace(engram=(staged_engram if layer_i in (1, 14) else None))
            return type(
                "_EpgStubLayer",
                (),
                {"engram": stub.engram, "__call__": staticmethod(_call)},
            )()

        epg_layers = [_make_stub_layer(i) for i in range(15)]
        epg_model.layers = epg_layers  # type: ignore[assignment]
        epg_meta = SimpleNamespace(all_rank_num_tokens=list(epg_counts))
        epg_cache: dict[int, object] = {
            1: epg_model._precompute_engram(1, epg_h1, torch.bfloat16, epg_meta)
        }
        epg_events = {1: staged_engram.sync_event}

        def _epg_launch(start_layer: int) -> None:
            if start_layer == 1:
                epg_cache[14] = epg_model._precompute_engram(14, epg_h14, torch.bfloat16, epg_meta)
                epg_events[14] = staged_engram.sync_event

        epg_live = PassRows(
            rows=2049 if rank == 0 else 0,
            attn_metadata=epg_meta,
            all_rank_num_tokens=list(epg_counts),
            engram=epg_cache,
            engram_events=epg_events,
            launch_engram=_epg_launch,
        )
        epg_dummy_in = torch.zeros((2049, 16), dtype=torch.bfloat16, device=device)
        epg_dummy_pos = torch.zeros((2049,), dtype=torch.int32, device=device)
        epg_model._run_encoder_pass(epg_dummy_in, epg_dummy_pos, epg_dummy_pos, epg_meta, epg_live)
        assert epg_live.engram_events is not None
        ev14 = epg_live.engram_events.get(14)
        if ev14 is not None:
            ev14.wait(torch.cuda.current_stream())
        epg_kv1 = epg_kv_seen.get(1)
        epg_kv14 = staged_engram.resolve_kv(epg_live.rows, epg_cache[14])
        epg_model._pending_direct_p2p_lookups = None
        torch.cuda.synchronize()

        epg_err: str | None = None
        if rank == 0:
            if epg_kv1 is None or not torch.equal(epg_kv1, ref_epg1):
                epg_err = "rank 0: EncoderPassGraph asymmetric L1 WKV mismatch"
            elif epg_kv14 is None or not torch.equal(epg_kv14, ref_epg14):
                epg_err = "rank 0: EncoderPassGraph asymmetric L14 WKV mismatch"
        else:
            if epg_kv1 is not None or epg_kv14 is not None:
                epg_err = "rank 1: EncoderPassGraph empty rank expected None WKV"
        epg_errs = [e for e in MPI.COMM_WORLD.allgather(epg_err) if e is not None]
        assert not epg_errs, epg_errs

        # 6h. Direct-P2P external-memory record_stream guard regression (cudaMallocAsync raises
        #     "ptr not found in ptr_info" on PeerBuffers views): project_lookup must skip
        #     record_stream on externally owned direct-P2P rows while still recording kv and
        #     PyTorch-owned fallback alltoallv rows.
        rs_counts = [2049, 2049]
        g_rs = torch.Generator().manual_seed(7400 + rank)
        rs_h = torch.cat(
            [torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_rs) for n in buckets],
            dim=1,
        ).to(device)
        st_rs_p2p = staged_engram.precompute_lookup(rs_h, rs_counts, max_ctas=32, allow_p2p=True)
        assert isinstance(st_rs_p2p.direct_p2p_info, ep2_ctx_p2p.Ep2EngramDirectHandle)
        rs_chan = st_rs_p2p.direct_p2p_info.channel
        assert isinstance(rs_chan, ep2_ctx_p2p.Ep2CtxP2pChannel)
        peer_lo = rs_chan.local_ptr
        peer_hi = peer_lo + 2 * rs_chan.slot_bytes + 256
        orig_record_stream = torch.Tensor.record_stream
        recorded_ptrs: list[int] = []

        def _guarded_record_stream(self_t: torch.Tensor, s: torch.cuda.Stream) -> None:
            ptr = int(self_t.data_ptr())
            if peer_lo <= ptr < peer_hi:
                raise RuntimeError("ptr not found in ptr_info")
            recorded_ptrs.append(ptr)
            orig_record_stream(self_t, s)

        with patch.object(torch.Tensor, "record_stream", _guarded_record_stream):
            kv_rs_p2p = staged_engram.project_lookup(st_rs_p2p).kv
            staged_engram.sync_event.synchronize()
            p2p_recorded = list(recorded_ptrs)
            recorded_ptrs.clear()
            st_rs_ref = staged_engram.precompute_lookup(
                rs_h, rs_counts, max_ctas=32, allow_p2p=False
            )
            recorded_ptrs.clear()
            kv_rs_ref = staged_engram.project_lookup(st_rs_ref).kv
            staged_engram.sync_event.synchronize()
            ref_recorded = list(recorded_ptrs)
        rs_err: str | None = None
        if not torch.equal(kv_rs_p2p, kv_rs_ref):
            rs_err = f"rank {rank}: guarded record_stream direct-P2P WKV mismatch"
        elif int(kv_rs_p2p.data_ptr()) not in p2p_recorded:
            rs_err = f"rank {rank}: direct-P2P kv output was not recorded on Engram stream"
        elif len(ref_recorded) < 2 or int(kv_rs_ref.data_ptr()) not in ref_recorded:
            rs_err = f"rank {rank}: fallback alltoallv rows/kv were not recorded on Engram stream"
        rs_errs = [e for e in MPI.COMM_WORLD.allgather(rs_err) if e is not None]
        assert not rs_errs, rs_errs

        # 6i. Engine-owned EP2 channel lifecycle, one-rank counter OOM agreement, reused-worker
        #     config mismatch detection (without reset_ep2_p2p_state), and max_num_tokens sizing.
        engine_store_1: dict[tuple, object] = {}
        ch_4k = ep2_ctx_p2p.prepare_ep2_engram_direct_channel(
            staged_engram.multi_head_embedding,
            (2049, 2049),
            mapping,
            max_tokens=4096,
            channel_store=engine_store_1,
            capability_verified=True,
        )
        assert ch_4k is not None
        # At max_tokens=4096, slot_bytes is 2 * 4096 * row_bytes (~50 MiB), not 32K (~400 MiB).
        expected_4k_slot = (
            (2 * 4096 * packed_row_bytes(num_heads // 2, dim, 32) + 255) // 256
        ) * 256
        assert ch_4k.slot_bytes == expected_4k_slot
        buf_ref = weakref.ref(ch_4k.buffers)
        del ch_4k
        ep2_ctx_p2p.release_ep2_p2p_channels(engine_store_1)  # type: ignore[arg-type]
        gc.collect()
        assert buf_ref() is None, "releasing engine channel_store must free PeerBuffers"

        # One-rank counter allocation OOM during channel creation must abort on BOTH ranks.
        oom_store: dict[tuple, object] = {}
        orig_zeros = torch.zeros

        def _oom_on_rank1(*z_args, **z_kwargs):
            if rank == 1:
                raise RuntimeError("simulated rank-1 counter OOM")
            return orig_zeros(*z_args, **z_kwargs)

        with patch.object(torch, "zeros", side_effect=_oom_on_rank1):
            ch_oom = ep2_ctx_p2p.get_ep2_ctx_channel(
                mapping,
                "engram_oom_test",
                4096,
                channel_store=oom_store,  # type: ignore[arg-type]
                capability_verified=True,
            )
        assert ch_oom is None
        # Reused-worker probe without reset_ep2_p2p_state: rank-1 env change must raise, not hang.
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is True
        if rank == 1:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "0"
        with pytest.raises(RuntimeError, match="Inconsistent TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        # Invalid env value on one rank must raise ValueError collectively on both ranks.
        if rank == 1:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "maybe"
        with pytest.raises(ValueError, match="Invalid TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1"
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is True

        # 7. SM103 256-bit EngramAdpExchange at dim=256, capacity=2048 (row 2047 boundary),
        #    owned hash snapshot (gather_hashes=True/False), rollover (0xFFFFFFFE->1->2),
        #    MXFP8 rpt=4 grid sizing, width-64 cap, and mixed-probe agreement.
        assert adp_exchange.engine_capacity(257, nranks=2, dim=64, block_size=32) is None
        assert adp_exchange.engine_capacity(256, nranks=2, dim=64, block_size=32) == 256
        with patch.object(adp_exchange, "_supports_sm103_fast_exchange", return_value=(rank == 0)):
            assert (
                adp_exchange.EngramAdpExchange.create(
                    mapping, 0, 2, 256, num_heads, 256, 2, block_size=32
                )
                is None
            )
            assert (
                adp_exchange.EngramAdpExchange.create(
                    mapping, 0, 2, 512, num_heads, 256, 2, block_size=32
                )
                is None
            )

        exchange = adp_exchange.EngramAdpExchange.create(
            mapping,
            group_start=0,
            group_size=2,
            capacity=2048,
            heads=num_heads,
            dim=256,
            num_layers=2,
            block_size=32,
        )
        assert exchange is not None and exchange._use_sm103_cuda
        assert exchange.takes([2048, 2048])
        assert not exchange.takes([2049, 1])

        gen = torch.Generator().manual_seed(555)
        w4 = torch.randint(0, 256, (total_tbl_rows, 128), dtype=torch.uint8, generator=gen)
        sc4 = torch.randint(120, 134, (total_tbl_rows, 8), dtype=torch.uint8, generator=gen)
        with torch.device(device):
            tbl_adp = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=2,
                tp_rank=rank,
                mxfp4=True,
            )
            tbl_full = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=1,
                tp_rank=0,
                mxfp4=True,
            )
        ckpt4 = {"weight": w4, "scale": sc4.view(torch.float8_e8m0fnu)}
        tbl_adp.load_weights([ckpt4])
        tbl_full.load_weights([ckpt4])

        # Verify default gather_hashes=True populates owned [nranks, layers, max_count, heads]
        # snapshot, and gather_hashes=False skips copying while still matching lookup bitwise.
        adp_counts = [2048, 1024]
        g_adp = torch.Generator().manual_seed(800 + rank)
        h_layers = [
            torch.cat(
                [
                    torch.randint(0, n, (adp_counts[rank], 1), dtype=torch.int64, generator=g_adp)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            for _ in range(2)
        ]
        all_h_cpu = MPI.COMM_WORLD.allgather([h.cpu() for h in h_layers])
        for gather_flag in (True, False):
            rnd = exchange.exchange_hashes(h_layers, adp_counts, gather_hashes=gather_flag)
            for li in range(2):
                exchange.push(rnd, li, tbl_adp)
            for li in range(2):
                got_owned = exchange.receive(rnd, li, zero_copy=False)
                got_zc = exchange.receive(rnd, li, zero_copy=True)
                ref_dense = tbl_full(h_layers[li]).flatten(start_dim=-2)
                torch.cuda.synchronize()
                adp_err: str | None = None
                if gather_flag:
                    if rnd.gathered.shape != (2, 2, 2048, num_heads):
                        adp_err = f"rank {rank}: wrong gathered shape {rnd.gathered.shape}"
                    else:
                        for src_r in range(2):
                            want_h = all_h_cpu[src_r][li].to(device)
                            if not torch.equal(
                                rnd.gathered[src_r, li, : adp_counts[src_r]], want_h
                            ):
                                adp_err = f"rank {rank}: gathered hash mismatch for src {src_r} layer {li}"
                                break
                if adp_err is None and (
                    not torch.equal(got_owned.view(torch.int16), ref_dense.view(torch.int16))
                    or not torch.equal(got_zc.view(torch.int16), ref_dense.view(torch.int16))
                ):
                    adp_err = f"rank {rank}: ADP receive mismatch gather={gather_flag} layer={li}"
                adp_errs = [e for e in MPI.COMM_WORLD.allgather(adp_err) if e is not None]
                assert not adp_errs, adp_errs

        # 7b. Native ADP 32-bit epoch rollover (0xFFFFFFFD -> 0xFFFFFFFE -> 1 -> 2) with small
        #     asymmetric [3, 4] MXFP4 batches so both hash slots hold 0xFFFFFFFD / 0xFFFFFFFE
        #     before wrapping to 1 and 2, exercising delayed rank-1 reader across the wrap.
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        exchange._state[0] = -3  # uint32 0xFFFFFFFD -> 0xFFFFFFFE -> 1 -> 2
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        wrap_counts = [3, 4]
        for wrap_step in range(4):
            g_w = torch.Generator().manual_seed(9100 + wrap_step * 17 + rank)
            hw_layers = [
                torch.cat(
                    [
                        torch.randint(
                            0, n, (wrap_counts[rank], 1), dtype=torch.int64, generator=g_w
                        )
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                for _ in range(2)
            ]
            if rank == 1 and wrap_step in (1, 2):
                torch.cuda._sleep(5_000_000)
            rnd_w = exchange.exchange_hashes(hw_layers, wrap_counts, gather_hashes=True)
            for li in range(2):
                exchange.push(rnd_w, li, tbl_adp)
            for li in range(2):
                got_w = exchange.receive(rnd_w, li, zero_copy=False)
                ref_w = tbl_full(hw_layers[li]).flatten(start_dim=-2)
                torch.cuda.synchronize()
                w_err = (
                    None
                    if torch.equal(got_w.view(torch.int16), ref_w.view(torch.int16))
                    else f"rank {rank}: ADP rollover mismatch step={wrap_step} layer={li}"
                )
                w_errs = [e for e in MPI.COMM_WORLD.allgather(w_err) if e is not None]
                assert not w_errs, w_errs

        # 7c. Verify MXFP8 small batch uses rpt=4 grid (not rpt=2 idle CTAs).
        with torch.device(device):
            tbl_adp_fp8 = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=2,
                tp_rank=rank,
                mxfp4=False,
            )
        tbl_adp_fp8.load_weights(
            [
                {
                    "weight": torch.zeros((total_tbl_rows, 256), dtype=torch.uint8).view(
                        torch.float8_e4m3fn
                    ),
                    "scale": torch.full((total_tbl_rows, 8), 127, dtype=torch.uint8).view(
                        torch.float8_e8m0fnu
                    ),
                }
            ]
        )
        orig_push_op = torch.ops.trtllm.engram_adp_owner_push
        push_grid_rpt: list[tuple[int, int]] = []

        def _spy_push_op(*p_args, **p_kwargs):
            # args[11] = grid, args[21] = rpt
            push_grid_rpt.append((int(p_args[11]), int(p_args[21])))
            return orig_push_op(*p_args, **p_kwargs)

        h_small = [torch.zeros((64, num_heads), dtype=torch.int64, device=device) for _ in range(2)]
        rnd_s = exchange.exchange_hashes(h_small, [64, 64], gather_hashes=False)
        with patch.object(torch.ops.trtllm, "engram_adp_owner_push", side_effect=_spy_push_op):
            exchange.push(rnd_s, 0, tbl_adp_fp8)
            exchange.push(rnd_s, 1, tbl_adp_fp8)
        for li in range(2):
            _ = exchange.receive(rnd_s, li, zero_copy=False)
        torch.cuda.synchronize()
        # 2 ranks * 64 tokens * 12 local_heads = 1536 rows; rows_per_iter = 64 * 4 = 256 -> 6 CTAs.
        assert push_grid_rpt == [(6, 4), (6, 4)], f"expected [(6, 4), (6, 4)], got {push_grid_rpt}"

        del exchange
        ep2_ctx_p2p.reset_ep2_p2p_state()
        gc.collect()
        torch.cuda.synchronize()
        return None
    finally:
        ep2_ctx_p2p.reset_ep2_p2p_state()
        if saved_env is None:
            os.environ.pop("TRTLLM_ENGRAM_EP2_P2P", None)
        else:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = saved_env
        gc.collect()
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()


def _run_ep2_p2p_and_adp_v256_rank(_worker: int = 0) -> str | None:
    with torch.inference_mode():
        return _run_ep2_p2p_and_adp_v256_rank_impl(_worker)


@skip_pre_blackwell
def test_ep2_engram_p2p_and_adp_v256() -> None:
    """Verify EP=2 NVLink-5 P2P bitwise exactness vs NCCL, M476 deadlock freedom,
    startup cross-rank consistency, NCCL fallback, and SM103 256-bit ADP exchange at cap=2048."""
    external_world = tensorrt_llm.mpi_world_size()
    if external_world > 1:
        if external_world != 2:
            pytest.skip(f"MPI launch has {external_world} ranks, test requires 2")
        skip_reason = _run_ep2_p2p_and_adp_v256_rank()
        if skip_reason is not None:
            pytest.skip(skip_reason)
        return
    if torch.cuda.device_count() < 2:
        pytest.skip("need 2 local GPUs or an external 2-rank MPI launch")
    with MPIPoolExecutor(max_workers=2) as executor:
        skip_reasons = [r for r in executor.map(_run_ep2_p2p_and_adp_v256_rank, range(2)) if r]
        if skip_reasons:
            pytest.skip(skip_reasons[0])
