# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix under CUDA graphs: a graph captured before a block moved reads the right bytes after the move.

The executor's own graph object (``pyexecutor/cuda_graph_runner.py::CUDAGraphRunner``: ``pad_batch``,
``maybe_get_cuda_graph``, ``capture``, ``replay``, the padding dummy) drives the level-mix read path of a real
``DSACacheManagerV2`` (GLM-5.2's manager class) and a real ``DeepseekV4CacheManager``, with a low GPU level on
and off:

- the graphs are captured as the engine captures them: on dummy rows, before any block is in gpu.lo;
- every later generation step is one replay of such a graph (counted) or an eager step (counted);
- between steps the manager's own generation update runs the method (first N / last N), which moves blocks
  gpu.hi -> gpu.lo, and the metadata's ``prepare()`` refreshes the page tables;
- after every step the bytes of every row "attention" was handed are compared with what was written (a block
  in gpu.hi) or with its dequantized record (a block in gpu.lo), and the first key bytes the "indexer" saw with
  the key bytes written;
- a batch smaller than the captured sizes is padded with the runner's own padding dummy;
- a request is suspended and resumed between replays;
- negative control: the same graph replayed WITHOUT the refresh after a move reads the wrong bytes;
- the read state's own step counters (``read_counts()``: ``steps_replayed_from_graph``, ``steps_captured``,
  ``steps_eager``, what a real run writes into its level-mix trace) equal the replays, captures and eager steps
  the test counted.

What stands in for the model: the top-k selection is scripted (a static input tensor, as the indexer's output is
inside a real graph), the "logits kernel" is a gather of key bytes through the view and page table the read path
hands it, and "attention" is a gather of the rows the read path's indices name from its base pointer.
"""

import collections
from types import SimpleNamespace

import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    INDEX_BYTES,
    LATENT,
    LAYERS,
    _dsa_manager,
    _finish_context_step,
    _generation_batch,
    _prefill_chunk,
    _random_fp8,
    _request,
    _start_generation,
)
from test_level_mix_config import _kv, needs_gpu

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
    LEVEL_MIX_READ_ENV,
    MAX_INDEX,
    span_view,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.mapping import Mapping

FIRST_N = LAST_N = 64
TOPK = 256
SUMMARY = {}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    names = ("LEVEL_MIX_ENV", "LOW_FRACTION_ENV", "TRACE_ENV", "SHORT_SEQ_MHA_ENV", "CHECK_ENV")
    for name in (getattr(wiring, name) for name in names):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(LEVEL_MIX_READ_ENV, raising=False)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _graph_runner(batch_sizes, max_batch_size):
    """The executor's graph runner, padding on, as DecoderRunner builds it for a decoder without speculation."""
    return CUDAGraphRunner(
        CUDAGraphRunnerConfig(
            use_cuda_graph=True,
            cuda_graph_padding_enabled=True,
            cuda_graph_batch_sizes=list(batch_sizes),
            max_cuda_graph_batch_size=max(batch_sizes),
            batch_size=max_batch_size,
            max_beam_width=1,
            max_num_tokens=max_batch_size,
            use_mrope=False,
            spec_config=None,
            enable_attention_dp=False,
            original_max_total_draft_tokens=0,
            is_encoder_decoder=False,
            mapping=Mapping(),
            dist=None,
            private_metadata_buffers=True,
        )
    )


class _Counted:
    """Replays against eager steps of one scenario; the graph objects that were replayed."""

    def __init__(self):
        self.replays = 0
        self.eager = 0
        self.captures = 0
        self.padded_steps = 0
        self.replays_by_batch = {}
        self.graph_ids = {}


# ---------------------------------------------------------------------------------------------------------------
# GLM-5.2's manager class: DSACacheManagerV2
# ---------------------------------------------------------------------------------------------------------------


class _DsaPages:
    """Known bytes in the level-0 pages of requests (latent rows and indexer keys), with or without levels."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.reader = getattr(manager, "level_mix_reader", None)
        self.group = self.reader.layout.layer_group_id if self.reader is not None else 0
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale
        self.tables = codec._Tables(torch.device("cuda"))
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # (request id, block) -> [(latent, index) per layer]

    def write_new_blocks(self, request_id):
        cache = self.manager.kv_cache_map[request_id]
        slots = list(cache.get_base_page_indices(self.group))
        blocks = -(-int(cache.capacity) // BLOCK)
        for block in range(blocks):
            if (request_id, block) in self.written:
                continue
            slot = slots[block]
            assert slot >= 0, f"request {request_id} block {block} is new and has no level-0 page"
            layers = []
            for layer in range(LAYERS):
                latent = _random_fp8((BLOCK, LATENT), self.generator)
                index = _random_fp8((BLOCK, INDEX_BYTES), self.generator)
                self.latent[slot, layer, 0].view(BLOCK, LATENT).copy_(latent)
                self.index[layer][slot * self.index_scale].view(BLOCK, INDEX_BYTES).copy_(index)
                layers.append((latent, index))
            self.written[request_id, block] = layers

    def levels(self, request_id):
        """Per block of the request: True when it is in gpu.lo (read from the manager now)."""
        cache = self.manager.kv_cache_map[request_id]
        blocks = int(cache.num_blocks)
        if self.reader is None:
            return [False] * blocks
        table0, table1 = self.reader.page_tables([request_id], blocks)
        for block in range(blocks):
            assert (table0[0, block] >= 0) != (table1[0, block] >= 0), (request_id, block)
        return [bool(table1[0, block] >= 0) for block in range(blocks)]

    def expected_rows(self, request_id, layer, in_low):
        """``[blocks * BLOCK, 576]``: what a reader must see of the request's blocks at the levels given."""
        rows = []
        for block, low in enumerate(in_low):
            latent = self.written[request_id, block][layer][0]
            if low:
                latent = codec.decode_records(codec.encode_records(latent, self.tables), self.tables)
            rows.append(latent)
        return torch.cat(rows)

    def expected_keys(self, request_id, layer, blocks):
        """``[blocks * BLOCK]`` float32: the stand-in logit of every KV position (keys pass every level unchanged)."""
        keys = torch.cat([self.written[request_id, block][layer][1] for block in range(blocks)])
        return keys[:, :4].to(torch.float32).sum(-1)


CALLS = collections.Counter()  # what the read path ran while a graph was being captured ("@capture") or eagerly


def _note(name):
    CALLS[name + ("@capture" if torch.cuda.is_current_stream_capturing() else "@eager")] += 1


def _stand_in_logits(key_view, page_table):
    """Stands in for the paged MQA logits kernel: the "logit" of a KV position is the sum of its first four key
    bytes, read through the key view and the page table the caller was handed."""
    _note("logits_pass")
    rows, blocks = page_table.shape
    pages = key_view[page_table.long()]
    keys = pages.reshape(rows, blocks, -1).view(torch.uint8).view(rows, blocks, BLOCK, INDEX_BYTES)
    return keys[..., :4].to(torch.float32).sum(-1).reshape(rows, blocks * BLOCK)


def _run_dsa(levels_on, read_mode, monkeypatch, max_tokens=8192):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
        transform_local_topk_and_prepare_pool_view,
    )
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

    if read_mode is not None:
        monkeypatch.setenv(LEVEL_MIX_READ_ENV, read_mode)
    CALLS.clear()
    # Which kernels the read path launches (so: which ones a capture records).
    real_direct = lm_dsa.read_two_levels
    real_convert = lm_dsa.LevelMixBatch._gather_rows_convert

    def counted_direct(*args, **kwargs):
        _note("attention_direct_kernel")
        return real_direct(*args, **kwargs)

    def counted_convert(self, *args, **kwargs):
        _note("attention_convert_gather")
        return real_convert(self, *args, **kwargs)

    monkeypatch.setattr(lm_dsa, "read_two_levels", counted_direct)
    monkeypatch.setattr(lm_dsa.LevelMixBatch, "_gather_rows_convert", counted_convert)
    level_mix = None
    overrides = {}
    if levels_on:
        level_mix = {
            "mode": "first_last_n",
            "gpu_lo_fraction": 0.5,
            "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
        }
        overrides["cold_page_codec_provider"] = codec.LevelMixRecordCodecProvider()
    manager = _dsa_manager(
        kv_cache_config=_kv(level_mix, max_tokens=max_tokens, host_bytes=0), max_batch_size=4, **overrides
    )
    counted = _Counted()
    runner = _graph_runner([2, 4], 4)
    try:
        mover = manager._level_mix_mover
        assert (mover is not None) == levels_on
        if levels_on:
            assert manager.impl.read_in_place_level == 1 and mover.pages_moved == 0
        resources = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
        pages = _DsaPages(manager, 20261202)

        def pool_bases():
            """The addresses a capture records as constants: the level-0 pool and the read-in-place pool."""
            bases = [manager.get_unique_primary_pool().data_ptr()]
            if levels_on:
                bases.append(mover.reader.pool_bytes().data_ptr())
            return bases

        bases_at_capture = pool_bases()
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        generator = torch.Generator().manual_seed(11)

        # Static inputs and outputs of the "model": the selection (the indexer's top-k in a real graph), and what
        # attention and the indexer were handed.
        max_rows = 4
        selection = torch.full((max_rows, TOPK), -1, dtype=torch.int32, device="cuda")
        read_indices = [torch.empty((max_rows, TOPK), dtype=torch.int32, device="cuda") for _ in range(LAYERS)]
        read_rows = [torch.empty((max_rows, TOPK, LATENT), dtype=torch.uint8, device="cuda") for _ in range(LAYERS)]
        key_width = manager.max_blocks_per_seq * BLOCK
        read_keys = [torch.zeros((max_rows, key_width), dtype=torch.float32, device="cuda") for _ in range(LAYERS)]
        attentions = [
            SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)
            for layer in range(LAYERS)
        ]
        indexers = [SimpleNamespace(layer_idx=layer, use_cute_dsl_paged_mqa_logits=True) for layer in range(LAYERS)]
        forward_args = [
            SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)) for _ in range(LAYERS)
        ]

        def forward(inputs):
            """One generation forward of the read path of every layer: the indexer's keys, then attention's rows."""
            metadata = inputs["attn_metadata"]
            rows = metadata.num_seqs
            state = lm_dsa.level_mix_of(metadata)
            chosen = selection[:rows]
            for layer in range(LAYERS):
                k_cache = manager.get_indexer_k_cache_buffers(layer)
                key_table = metadata.indexer_k_cache_block_offsets[:rows]
                if state is None:
                    logits = _stand_in_logits(k_cache, key_table)
                    indices, pool = transform_local_topk_and_prepare_pool_view(chosen, metadata, layer, True)
                    source = pool.view(torch.uint8).view(-1, LATENT)
                else:
                    logits = state.decode_logits(indexers[layer], metadata, _stand_in_logits, k_cache, key_table)
                    indices = state.gather_rows(attentions[layer], metadata, chosen, forward_args[layer], True)
                    base = forward_args[layer].sparse_runtime_params.aux_kv_cache_pool_ptr
                    source = span_view(base, MAX_INDEX * LATENT).view(-1, LATENT)
                read_keys[layer][:rows, : logits.shape[1]].copy_(logits)
                read_indices[layer][:rows].copy_(indices)
                # Taken before the next layer reuses the scratch.
                read_rows[layer][:rows].copy_(source[indices.long().clamp(min=0)])
            return read_indices[0]

        # ---- the engine's warm-up: the padding dummy, an eager metadata, one graph per batch size ------------------
        dummy = runner._get_or_create_padding_dummy(resources, 0)
        assert dummy is not None and dummy.is_cuda_graph_dummy
        eager = DSAtrtllmAttentionMetadata(
            max_num_requests=max_rows,
            max_num_tokens=max_rows,
            kv_cache_manager=manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([1], dtype=torch.int),
            num_contexts=0,
            request_ids=[dummy.py_request_id],
            prompt_lens=[1],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
        )
        assert (lm_dsa.level_mix_of(eager) is not None) == levels_on

        def bind(metadata, requests):
            """What the input preparation does for a generation batch, then the metadata's own prepare()."""
            metadata.request_ids = [request.py_request_id for request in requests]
            metadata.prompt_lens = [request.prompt_len for request in requests]
            if not metadata.is_cuda_graph:
                metadata.seq_lens = torch.ones(len(requests), dtype=torch.int)
            metadata.kv_cache_params = KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[request.max_beam_num_tokens - 1 for request in requests],
            )
            metadata.prepare()

        def graph_inputs(metadata, rows):
            static = runner.shared_static_tensors
            return {
                "attn_metadata": metadata,
                "input_ids": static["input_ids"][:rows],
                "position_ids": static["position_ids"][:, :rows],
            }

        with runner.allow_capture():
            for batch_size in (4, 2):
                batch = _generation_batch([dummy] * batch_size)
                metadata, _, key = runner.maybe_get_cuda_graph(batch, False, eager)
                assert key is not None and metadata.is_cuda_graph and metadata is not eager
                assert runner.needs_capture(key)
                bind(metadata, [dummy] * batch_size)
                selection.fill_(-1)
                runner.capture(key, forward, graph_inputs(metadata, batch_size))
                counted.captures += 1
                counted.graph_ids[batch_size] = id(runner.graphs[key])
        torch.cuda.synchronize()
        captured_keys = set(runner.graphs)
        assert len(captured_keys) == 2
        if levels_on:
            # Captured before anything is in gpu.lo, and every graph has a read state of its own.
            assert mover.pages_moved == 0
            states = {id(lm_dsa.level_mix_of(entry["attn_metadata"])) for entry in runner.graph_metadata.values()}
            assert len(states) == 2 and id(lm_dsa.level_mix_of(eager)) not in states

        # ---- three requests: prefill (bytes written by the test), the context step end moves blocks ---------------
        prompt_lens = {1: 12 * BLOCK - 4, 2: 10 * BLOCK - 10, 3: 9 * BLOCK}
        requests = {}
        for request_id, prompt_len in prompt_lens.items():
            request = _request(request_id, list(range(1000 * request_id, 1000 * request_id + prompt_len)), 200)
            _prefill_chunk(manager, request, prompt_len)
            pages.write_new_blocks(request_id)
            _finish_context_step(manager, [request])
            _start_generation(request)
            assert manager.try_allocate_generation(request)
            pages.write_new_blocks(request_id)
            request.py_draft_tokens = []
            requests[request_id] = request
        torch.cuda.synchronize()
        if levels_on:
            assert mover.pages_moved > 0, "the context step end moved nothing into gpu.lo"
        moved_after_prefill = mover.pages_moved if levels_on else 0

        history = {request_id: [] for request_id in requests}  # per replayed step: (graph batch size, levels)
        level1_rows_checked = 0
        stale_checked = 0

        def fill_selection(rows):
            """Each real row selects the first token of every block of its request, plus random cached tokens."""
            selection.fill_(-1)
            chosen = {}
            for row, request in enumerate(rows):
                if request.is_cuda_graph_dummy:
                    continue
                cache = manager.kv_cache_map[request.py_request_id]
                kv_len = min(request.max_beam_num_tokens - 1, int(cache.num_blocks) * BLOCK)
                firsts = torch.arange(0, kv_len, BLOCK)
                others = torch.randperm(kv_len, generator=generator)[: TOPK - 16 - firsts.numel()]
                picked = torch.unique(torch.cat([firsts, others]))
                picked = picked[torch.randperm(picked.numel(), generator=generator)].to(torch.int32)
                selection[row, : picked.numel()] = picked.cuda()
                chosen[row] = picked
            return chosen

        def check(rows, chosen, levels_by_request, where):
            """Every row the forward handed out, byte for byte, and the keys the indexer scored."""
            nonlocal level1_rows_checked
            for row, request in enumerate(rows):
                for layer in range(LAYERS):
                    if request.is_cuda_graph_dummy:
                        assert bool((read_indices[layer][row] < 0).all()), (where, row, layer)
                        continue
                    request_id = request.py_request_id
                    in_low = levels_by_request[request_id]
                    picked = chosen[row].cuda().long()
                    count = picked.numel()
                    assert bool((read_indices[layer][row, :count] >= 0).all()), (where, row, layer)
                    assert bool((read_indices[layer][row, count:] < 0).all()), (where, row, layer)
                    expected = pages.expected_rows(request_id, layer, in_low)[picked]
                    assert torch.equal(read_rows[layer][row, :count], expected), (where, row, layer)
                    cached = request.max_beam_num_tokens - 1
                    keys = pages.expected_keys(request_id, layer, len(in_low))[:cached]
                    assert torch.equal(read_keys[layer][row, :cached], keys), (where, row, layer)
                    low = torch.tensor(in_low, device="cuda")[picked // BLOCK]
                    level1_rows_checked += int(low.sum())

        def advance(active):
            """The engine after a step: the next step's allocation, the sampled token, the manager's update
            (commit, the method's step end: blocks may move here and only here)."""
            for request in active:
                assert manager.try_allocate_generation(request)
                request.add_new_token(9, 0)
                pages.write_new_blocks(request.py_request_id)
            manager.update_resources(_generation_batch(active), SimpleNamespace())
            torch.cuda.synchronize()

        def step(active, where, padding=True):
            """One generation step as DecoderRunner runs it: pad, pick the graph, prepare, replay or run eagerly."""
            nonlocal stale_checked
            batch = _generation_batch(active)
            runner.padding_enabled = padding
            with runner.pad_batch(batch, resources, 0) as padded:
                rows = list(padded.generation_requests)
                metadata, _, key = runner.maybe_get_cuda_graph(padded, False, eager)
                levels_by_request = {request.py_request_id: pages.levels(request.py_request_id) for request in active}
                if key is None:
                    metadata = eager
                    bind(metadata, rows)
                    chosen = fill_selection(rows)
                    forward({"attn_metadata": metadata})
                    counted.eager += 1
                else:
                    assert key in captured_keys and not runner.needs_capture(key)
                    assert id(runner.graphs[key]) == counted.graph_ids[key.batch_size]
                    bind(metadata, rows)
                    chosen = fill_selection(rows)
                    runner.replay(key, graph_inputs(metadata, len(rows)))
                    counted.replays += 1
                    counted.replays_by_batch[key.batch_size] = counted.replays_by_batch.get(key.batch_size, 0) + 1
                    counted.padded_steps += int(len(rows) > len(active))
                    for request in active:
                        history[request.py_request_id].append((key.batch_size, levels_by_request[request.py_request_id]))
                torch.cuda.synchronize()
                check(rows, chosen, levels_by_request, where)
                if key is not None and levels_on:
                    # The page tables the graph read are this metadata's buffers, refreshed by prepare().
                    state = lm_dsa.level_mix_of(metadata)
                    for row, request in enumerate(active):
                        in_low = levels_by_request[request.py_request_id]
                        table1 = state.block_table[row, : len(in_low)].cpu() >= 0
                        assert table1.tolist() == in_low, (where, row)
            runner.padding_enabled = True
            before = {request.py_request_id: pages.levels(request.py_request_id) for request in active}
            advance(active)
            if key is None or not levels_on:
                return
            # Negative control: a block moved in this step's update. The SAME graph replayed again WITHOUT the
            # metadata's prepare() (stale page tables, same selection) does not hand out that block's bytes as
            # they are now: the page tables are inputs the graph reads, not part of it.
            for row, request in enumerate(active):
                request_id = request.py_request_id
                after = pages.levels(request_id)
                moved = [block for block, low in enumerate(before[request_id]) if not low and after[block]]
                if not moved:
                    continue
                runner.replay(key, graph_inputs(metadata, len(rows)))
                torch.cuda.synchronize()
                picked = chosen[row].cuda().long()
                in_moved = torch.isin(picked // BLOCK, torch.tensor(moved, device="cuda"))
                assert bool(in_moved.any())
                for layer in range(LAYERS):
                    now = pages.expected_rows(request_id, layer, after)[picked]
                    stale = read_rows[layer][row, : picked.numel()]
                    assert not torch.equal(stale[in_moved], now[in_moved]), (where, row, layer)
                stale_checked += 1
                break

        a, b, c = requests[1], requests[2], requests[3]
        for index in range(16):
            step([a, b], f"A+B {index}")  # the graph of batch size 2
        for index in range(2):
            step([a, b, c], f"A+B+C {index}")  # padded to 4 with the runner's dummy
        for index in range(2):
            step([a], f"A alone {index}")  # padded to 2
        # A is suspended (its pages stay where they are), B runs padded, A resumes.
        manager.suspend_request(a)
        assert not manager.is_request_active(1)
        for index in range(2):
            step([b], f"B while A is suspended {index}")
        assert manager.try_allocate_generation(a) and manager.is_request_active(1)
        pages.write_new_blocks(1)
        for index in range(2):
            step([a, b], f"A resumed {index}")
        # A shape no graph was captured for (3 rows, padding off for this step): the eager path, same read.
        step([a, b, c], "A+B+C eager", padding=False)

        # ---- what the scenario showed ---------------------------------------------------------------------------
        witnesses = []
        if levels_on:
            for request_id, steps in history.items():
                for block in range(len(steps[0][1])):
                    seen_high = [index for index, (size, low) in enumerate(steps) if size == 2 and not low[block]]
                    seen_low = [index for index, (size, low) in enumerate(steps) if size == 2 and low[block]]
                    if seen_high and seen_low and min(seen_high) < max(seen_low):
                        witnesses.append((request_id, block))
            assert witnesses, "no block was read by the same graph first in gpu.hi and later in gpu.lo"
            assert mover.pages_moved > moved_after_prefill and level1_rows_checked > 0 and stale_checked > 0
            counts = mover.reader.read_counts()
            assert counts["generation_level1_rows"] > 0 and counts["generation_level0_rows"] > 0
            summary = mover.state()
            assert summary["level0_restored_pages"] == 0  # nothing came back to gpu.hi in order to be read
        else:
            counts = {}
        assert pool_bases() == bases_at_capture  # what the graphs hold as constants did not move
        replays_expected = 16 + 2 + 2 + 2 + 2
        assert counted.captures == 2 and counted.eager == 1
        assert counted.replays == replays_expected, counted.replays
        assert counted.replays_by_batch == {2: 22, 4: 2} and counted.padded_steps == 6
        if levels_on:
            # The step counters of the read states (one per graph and one for the eager metadata, summed by the
            # reader; a real run writes them into its trace) say what the test counted. The extra replays of the
            # negative control had no prepare() and are no steps.
            assert counts["steps_replayed_from_graph"] == counted.replays, counts
            assert counts["steps_captured"] == counted.captures, counts
            assert counts["steps_eager"] == counted.eager, counts
            assert counts["steps_eager_generation_only"] == counted.eager, counts
        result = {
            "captures": counted.captures,
            "replays": counted.replays,
            "replays_by_graph_batch_size": dict(counted.replays_by_batch),
            "padded_replays": counted.padded_steps,
            "eager_steps": counted.eager,
            "extra_stale_replays": stale_checked,
            "pages_moved_after_capture": mover.pages_moved if levels_on else 0,
            "pages_moved_between_replays": (mover.pages_moved - moved_after_prefill) if levels_on else 0,
            "selected_rows_checked_in_gpu_lo": level1_rows_checked,
            "blocks_read_by_one_graph_in_gpu_hi_then_gpu_lo": witnesses,
            "read_counts": counts,
            "read_mode_taken": lm_dsa.level_mix_of(eager).mode if levels_on else None,
            "read_path_calls": dict(sorted(CALLS.items())),
        }
        if levels_on:
            graph_states = [lm_dsa.level_mix_of(entry["attn_metadata"]) for entry in runner.graph_metadata.values()]
            result["graph_states"] = [
                {
                    "one_pass_keys": bool(state.key_views),
                    "scratch_is_level0_slots": state._slot_table is not None,
                    "scratch_slots_taken": bool(state._slots_ready),
                    "block_table_ptr": state.block_table.data_ptr(),
                }
                for state in graph_states
            ]
            layers_per_capture = 2 * LAYERS  # two graphs
            if read_mode == "direct":
                # The graphs recorded the direct kernel for attention; no convert gather was captured.
                assert CALLS["attention_direct_kernel@capture"] == layers_per_capture, CALLS
                assert CALLS["attention_convert_gather@capture"] == 0, CALLS
            else:
                assert CALLS["attention_convert_gather@capture"] == layers_per_capture, CALLS
                assert CALLS["attention_direct_kernel@capture"] == 0, CALLS
        print(f"DSA levels {'on' if levels_on else 'off'} read {read_mode} max_tokens {max_tokens}: {result}")
        for request in requests.values():
            manager.free_resources(request)
        return result
    finally:
        runner.clear()
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize(
    "levels_on,read_mode,max_tokens",
    [(False, None, 8192), (True, "convert", 8192), (True, "direct", 8192), (True, "direct", 131072)],
    ids=["off", "on-convert", "on-direct", "on-direct-scratch-in-level0-slots"],
)
def test_dsa_graph_replays_with_and_without_a_low_gpu_level(monkeypatch, levels_on, read_mode, max_tokens):
    result = _run_dsa(levels_on, read_mode, monkeypatch, max_tokens)
    if max_tokens > 8192:
        # GLM-5.2's real layout: level 0 is large enough to lend the direct read its scratch (slots of the
        # level-0 pool). The graphs were captured before the slots existed; they read the slot numbers from a
        # table that prepare() filled at the first step with a block in gpu.lo.
        states = result["graph_states"]
        assert all(state["scratch_is_level0_slots"] for state in states), states
        assert all(state["scratch_slots_taken"] for state in states), states
    SUMMARY["dsa", levels_on, read_mode, max_tokens] = result
    if max_tokens > 8192:
        return
    off = SUMMARY.get(("dsa", False, None, 8192))
    if levels_on and off is not None:
        # The same steps take the same path with a low GPU level as without one.
        for name in ("captures", "replays", "replays_by_graph_batch_size", "padded_replays", "eager_steps"):
            assert result[name] == off[name], name


# ---------------------------------------------------------------------------------------------------------------
# DeepSeek-V4's manager class: DeepseekV4CacheManager
# ---------------------------------------------------------------------------------------------------------------


def _run_dsv4(levels_on, monkeypatch):
    from test_level_mix_modes import RATIOS, ROW, TOKENS, _dsv4_request

    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A
    from tensorrt_llm._torch.kv_cache_compression import level_mix_dsv4_record_codec as dsv4_codec
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig

    max_seq_len = 4096
    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=TOKENS,
        compress_ratios=RATIOS,
        index_topk=512,
        skip_indexer_for_short_seqs=False,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    level_mix = None
    if levels_on:
        level_mix = {
            "mode": "first_last_n",
            "gpu_lo_fraction": 0.5,
            "policy": {"name": "first_last_n", "first_n": TOKENS, "last_n": TOKENS},
        }
    manager = DeepseekV4CacheManager(
        kv_cache_config=_kv(level_mix, max_tokens=8192, host_bytes=0, event_buffer_max_size=0),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=max_seq_len,
        max_batch_size=2,
        max_input_len=max_seq_len,
        mapping=mapping,
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=max_seq_len + 2,
        sparse_attn_config=sparse_config,
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider() if levels_on else None,
        enable_stats=True,
    )
    counted = _Counted()
    runner = _graph_runner([2], 2)
    try:
        mover = manager._level_mix_mover
        assert (mover is not None) == levels_on
        if levels_on:
            assert isinstance(mover.reader, lm.Dsv4LevelMixRead) and mover.pages_moved == 0
        resources = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
        tables = codec._Tables(torch.device("cuda"))
        layers = (1, 2)

        def pool_bases():
            bases = [manager.get_buffers(layer, A.COMPRESS).data_ptr() for layer in layers]
            if levels_on:
                bases.append(mover.reader.pool_bytes().data_ptr())
            return bases

        bases_at_capture = pool_bases()
        widths = {1: 512, 2: 32}
        max_rows = 2
        local = {layer: torch.full((max_rows, widths[layer]), -1, dtype=torch.int32, device="cuda") for layer in layers}
        global_indices = {
            layer: torch.zeros((max_rows, TOKENS + widths[layer]), dtype=torch.int32, device="cuda") for layer in layers
        }
        batch_rows = torch.arange(max_rows, dtype=torch.int32, device="cuda")
        read_indices = {layer: torch.empty((max_rows, widths[layer]), dtype=torch.int32, device="cuda") for layer in layers}
        read_rows = {
            layer: torch.empty((max_rows, widths[layer], ROW), dtype=torch.uint8, device="cuda") for layer in layers
        }
        attentions = {layer: SimpleNamespace(layer_idx=layer, compress_ratio=RATIOS[layer]) for layer in layers}
        forward_args = {
            layer: SimpleNamespace(
                attention_input_type=AttentionInputType.generation_only,
                sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None),
            )
            for layer in layers
        }
        level0_rows = {
            layer: manager.get_buffers(layer, A.COMPRESS).view(torch.uint8).view(-1, ROW) for layer in layers
        }

        def forward(inputs):
            """One generation forward of the read path of the two compressed layers (ratio 4 and ratio 128)."""
            metadata = inputs["attn_metadata"]
            rows = metadata.num_seqs
            state = getattr(metadata, "level_mix", None)
            for layer in layers:
                ratio = RATIOS[layer]
                chosen = local[layer][:rows]
                width = chosen.shape[1]
                if state is None:
                    # Main's read: the row of the compressed pool the metadata's page table names.
                    per_block = TOKENS // ratio
                    table = metadata.compress_block_tables[ratio][:rows]
                    position = chosen.long().clamp(min=0)
                    page = torch.gather(table.long(), 1, position // per_block)
                    source_row = page * per_block + position % per_block
                    compact = torch.where(chosen >= 0, source_row, -1).to(torch.int32)
                    source = level0_rows[layer]
                else:
                    out = global_indices[layer][:rows]
                    state.gather_rows(attentions[layer], metadata, chosen, batch_rows[:rows], out, forward_args[layer])
                    compact = out[:, -width:]
                    source = metadata.nvfp4_compress_fp8_scratch.view(torch.uint8).view(-1, ROW)
                read_indices[layer][:rows].copy_(compact)
                read_rows[layer][:rows].copy_(source[compact.long().clamp(min=0)])
            return read_indices[layers[0]]

        def new_metadata(request_ids, prompt_lens, cached):
            metadata = DeepseekV4TrtllmAttentionMetadata(
                seq_lens=torch.ones(len(request_ids), dtype=torch.int),
                request_ids=list(request_ids),
                max_num_requests=max_rows,
                num_contexts=0,
                prompt_lens=list(prompt_lens),
                max_num_tokens=12,
                kv_cache_manager=manager,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached)),
                mapping=mapping,
                sparse_attention_config=sparse_config,
            )
            finish_metadata(metadata)
            return metadata

        def finish_metadata(metadata):
            metadata.max_draft_tokens = 5
            metadata.runtime_tokens_per_gen_step = 1
            metadata._create_kv_lens_2d_buffer()
            metadata.create_expanded_buffers()

        def bind(metadata, requests):
            metadata.request_ids = [request.py_request_id for request in requests]
            metadata.prompt_lens = [request.prompt_len for request in requests]
            if not metadata.is_cuda_graph:
                metadata.seq_lens = torch.ones(len(requests), dtype=torch.int)
            metadata.kv_cache_params = KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[request.max_beam_num_tokens - 1 for request in requests],
            )
            metadata.prepare()

        def graph_inputs(metadata, rows):
            static = runner.shared_static_tensors
            return {
                "attn_metadata": metadata,
                "input_ids": static["input_ids"][:rows],
                "position_ids": static["position_ids"][:, :rows],
            }

        # ---- warm-up: the padding dummy, the eager metadata, the graph of batch size 2 -----------------------------
        dummy = runner._get_or_create_padding_dummy(resources, 0)
        assert dummy is not None
        eager = new_metadata([dummy.py_request_id], [1], [0])
        assert (getattr(eager, "level_mix", None) is not None) == levels_on
        with runner.allow_capture():
            batch = _generation_batch([dummy, dummy])
            metadata, _, key = runner.maybe_get_cuda_graph(batch, False, eager)
            assert key is not None and metadata.is_cuda_graph and metadata is not eager
            finish_metadata(metadata)
            bind(metadata, [dummy, dummy])
            for layer in layers:
                local[layer].fill_(-1)
            runner.capture(key, forward, graph_inputs(metadata, 2))
            counted.captures += 1
        torch.cuda.synchronize()
        graph_id = id(runner.graphs[key])
        if levels_on:
            assert mover.pages_moved == 0

        # ---- one request: prefill with known compressed rows, the context step end moves blocks -------------------
        prompt_blocks = 12
        prompt_len = prompt_blocks * TOKENS - 4
        request = _dsv4_request(1, [1000 + token for token in range(prompt_len)])
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        torch.cuda.synchronize()
        generator = torch.Generator().manual_seed(20261203)
        written = {}
        for layer in layers:
            ratio = RATIOS[layer]
            per_block = TOKENS // ratio
            buffer = manager.get_buffers(layer, A.COMPRESS).view(torch.uint8)
            slots = manager.get_cache_indices(1, layer, A.COMPRESS)
            data = _random_fp8((prompt_blocks * per_block, ROW), generator)
            for block in range(prompt_blocks):
                buffer[slots[block]].view(per_block, ROW).copy_(data[block * per_block : (block + 1) * per_block])
            written[layer] = data
        torch.cuda.synchronize()
        scheduled = ScheduledRequests()
        scheduled.append_context_request(request)
        request.context_current_position = prompt_len
        request.add_new_token(prompt_len, 0)
        manager.update_context_resources(scheduled)
        torch.cuda.synchronize()
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.py_num_accepted_draft_tokens = 0
        request.py_rewind_len = 0
        request.py_draft_tokens = []
        if levels_on:
            assert mover.pages_moved > 0
        moved_after_prefill = mover.pages_moved if levels_on else 0
        round_trip = {
            layer: dsv4_codec.decode_dsv4_records(dsv4_codec.encode_dsv4_records(written[layer], tables), tables)
            for layer in layers
        }

        def block_levels():
            if not levels_on:
                return [False] * prompt_blocks
            group = mover.reader.layout.layer_group_id
            level0 = list(manager.kv_cache_map[1].get_base_page_indices(group))
            return [slot < 0 for slot in level0[:prompt_blocks]]

        history = []
        level1_rows_checked = 0
        stale_checked = 0
        picker = torch.Generator().manual_seed(5)

        def fill_selection():
            chosen = {}
            for layer in layers:
                ratio = RATIOS[layer]
                per_block = TOKENS // ratio
                rows_known = prompt_len // ratio  # complete compressed rows of the prompt
                local[layer].fill_(-1)
                if ratio == 4:
                    firsts = torch.arange(0, rows_known, per_block)
                    others = torch.randperm(rows_known, generator=picker)[: widths[layer] - 64]
                    picked = torch.unique(torch.cat([firsts, others]))
                    picked = picked[torch.randperm(picked.numel(), generator=picker)]
                else:
                    picked = torch.arange(rows_known)  # a ratio-128 layer attends to every compressed row
                picked = picked.to(torch.int32)
                local[layer][0, : picked.numel()] = picked.cuda()
                chosen[layer] = picked
            return chosen

        def check(chosen, in_low, where, expect_equal=True):
            nonlocal level1_rows_checked
            mismatched = False
            for layer in layers:
                per_block = TOKENS // RATIOS[layer]
                picked = chosen[layer].cuda().long()
                count = picked.numel()
                low = torch.tensor(in_low, device="cuda")[picked // per_block]
                expected = torch.where(low.unsqueeze(-1), round_trip[layer][picked], written[layer][picked])
                if expect_equal:
                    assert bool((read_indices[layer][0, :count] >= 0).all()), (where, layer)
                    assert bool((read_indices[layer][0, count:] < 0).all()), (where, layer)
                    assert bool((read_indices[layer][1] < 0).all()), (where, layer)  # the padding row
                    assert torch.equal(read_rows[layer][0, :count], expected), (where, layer)
                    level1_rows_checked += int(low.sum())
                else:
                    mismatched |= not torch.equal(read_rows[layer][0, :count], expected)
            return mismatched

        def step(where, padding=True):
            nonlocal stale_checked
            assert manager.try_allocate_generation(request)
            batch = _generation_batch([request])
            runner.padding_enabled = padding
            with runner.pad_batch(batch, resources, 0) as padded:
                rows = list(padded.generation_requests)
                metadata, _, step_key = runner.maybe_get_cuda_graph(padded, False, eager)
                in_low = block_levels()
                if step_key is None:
                    metadata = eager
                    bind(metadata, rows)
                    chosen = fill_selection()
                    forward({"attn_metadata": metadata})
                    counted.eager += 1
                    torch.cuda.synchronize()
                    # the eager step has one row: compare it without the padding row
                    for layer in layers:
                        read_indices[layer][1].fill_(-1)
                else:
                    assert step_key == key and id(runner.graphs[step_key]) == graph_id and len(rows) == 2
                    assert rows[1].is_cuda_graph_dummy
                    bind(metadata, rows)
                    chosen = fill_selection()
                    runner.replay(step_key, graph_inputs(metadata, 2))
                    counted.replays += 1
                    counted.padded_steps += 1
                    history.append(in_low)
                    torch.cuda.synchronize()
                check(chosen, in_low, where)
            runner.padding_enabled = True
            request.add_new_token(9, 0)
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
            torch.cuda.synchronize()
            after = block_levels()
            if step_key is not None and levels_on and after != in_low:
                # Negative control: the same graph, no prepare() after the move, same selection.
                runner.replay(step_key, graph_inputs(metadata, 2))
                torch.cuda.synchronize()
                assert check(chosen, after, where, expect_equal=False), where
                stale_checked += 1

        for index in range(12):
            step(f"padded {index}")
        manager.suspend_request(request)
        assert not manager.is_request_active(1)
        for index in range(3):
            step(f"resumed {index}")  # try_allocate_generation resumes the request
            assert manager.is_request_active(1)
        step("eager", padding=False)

        witnesses = []
        if levels_on:
            for block in range(prompt_blocks):
                seen_high = [index for index, low in enumerate(history) if not low[block]]
                seen_low = [index for index, low in enumerate(history) if low[block]]
                if seen_high and seen_low and min(seen_high) < max(seen_low):
                    witnesses.append(block)
            assert witnesses, "no block was read by the same graph first in gpu.hi and later in gpu.lo"
            assert mover.pages_moved > moved_after_prefill and level1_rows_checked > 0 and stale_checked > 0
            counts = mover.reader.read_counts()
            assert counts["level1_rows"] > 0 and counts["level0_rows"] > 0
            assert mover.state()["level0_restored_pages"] == 0
        else:
            counts = {}
        assert pool_bases() == bases_at_capture
        assert counted.captures == 1 and counted.replays == 15 and counted.eager == 1
        if levels_on:
            assert counts["steps_replayed_from_graph"] == counted.replays, counts
            assert counts["steps_captured"] == counted.captures, counts
            assert counts["steps_eager"] == counted.eager, counts
            assert counts["steps_eager_generation_only"] == counted.eager, counts
        result = {
            "captures": counted.captures,
            "replays": counted.replays,
            "padded_replays": counted.padded_steps,
            "eager_steps": counted.eager,
            "extra_stale_replays": stale_checked,
            "pages_moved_after_capture": mover.pages_moved if levels_on else 0,
            "pages_moved_between_replays": (mover.pages_moved - moved_after_prefill) if levels_on else 0,
            "selected_rows_checked_in_gpu_lo": level1_rows_checked,
            "blocks_read_by_one_graph_in_gpu_hi_then_gpu_lo": witnesses,
            "read_counts": counts,
        }
        print(f"DeepSeek-V4 levels {'on' if levels_on else 'off'}: {result}")
        manager.free_resources(request)
        return result
    finally:
        runner.clear()
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("levels_on", [False, True], ids=["off", "on"])
def test_deepseek_v4_graph_replays_with_and_without_a_low_gpu_level(monkeypatch, levels_on):
    result = _run_dsv4(levels_on, monkeypatch)
    SUMMARY["dsv4", levels_on] = result
    off = SUMMARY.get(("dsv4", False))
    if levels_on and off is not None:
        for name in ("captures", "replays", "padded_replays", "eager_steps"):
            assert result[name] == off[name], name


# ---------------------------------------------------------------------------------------------------------------
# Ragged verification (DSpark confidence scheduling): one kernel row per query token, a different number per request
# ---------------------------------------------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("read_mode", ["convert", "direct"])
def test_dsa_ragged_verification_rows_follow_the_row_buffer_of_a_captured_graph(monkeypatch, read_mode):
    """Ragged verification with blocks in gpu.lo, on a real ``DSACacheManagerV2`` and a real metadata.

    Three requests verify 4, 2 and 3 query rows in one step (the windows a confidence scheduler picked). The
    read path scores the indexer keys once per level, one kernel row per query token, and gathers attention's
    rows; the request of every row comes from the metadata's own row buffers. The step runs eagerly, is
    captured into a CUDA graph and replayed, and then ``apply_device_ragged_layout`` installs other windows
    (2, 4, 3: what the device-side selection does at the head of a captured graph) and the SAME graph is
    replayed without a new ``prepare()``. Every time each row must see the keys and the rows of ITS request,
    each block from the level it is in.
    """
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, MTPDecodingConfig

    monkeypatch.setenv(LEVEL_MIX_READ_ENV, read_mode)
    draft_len = 3
    level_mix = {
        "mode": "first_last_n",
        "gpu_lo_fraction": 0.5,
        "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
    }
    manager = _dsa_manager(
        kv_cache_config=_kv(level_mix, max_tokens=8192, host_bytes=0),
        max_batch_size=4,
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        spec_config=MTPDecodingConfig(max_draft_len=draft_len),
    )
    graph = None
    try:
        mover = manager._level_mix_mover
        assert mover is not None and manager.impl.read_in_place_level == 1
        pages = _DsaPages(manager, 20261204)
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        generator = torch.Generator().manual_seed(13)

        # ---- three requests: prefill (the context step end moves blocks), then the allocation of a verifying step
        requests = []
        for request_id, prompt_len in ((1, 12 * BLOCK - 4), (2, 10 * BLOCK - 10), (3, 9 * BLOCK)):
            request = _request(request_id, list(range(1000 * request_id, 1000 * request_id + prompt_len)), 200)
            _prefill_chunk(manager, request, prompt_len)
            pages.write_new_blocks(request_id)
            _finish_context_step(manager, [request])
            _start_generation(request)
            request.py_draft_tokens = [0] * draft_len
            assert manager.try_allocate_generation(request)
            pages.write_new_blocks(request_id)
            requests.append(request)
        torch.cuda.synchronize()
        assert mover.pages_moved > 0
        levels = [pages.levels(request.py_request_id) for request in requests]
        assert all(any(in_low) for in_low in levels), levels  # every request has blocks in gpu.lo
        past = [request.max_beam_num_tokens - 1 for request in requests]

        windows = [4, 2, 3]
        num_rows = sum(windows)
        metadata = DSAtrtllmAttentionMetadata(
            max_num_requests=len(requests),
            max_num_tokens=len(requests) * (1 + draft_len),
            kv_cache_manager=manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor(windows, dtype=torch.int),
            num_contexts=0,
            request_ids=[request.py_request_id for request in requests],
            prompt_lens=[request.prompt_len for request in requests],
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[cached + window for cached, window in zip(past, windows)],
            ),
            enable_ragged_verification=True,
        )
        metadata.update_spec_dec_param(
            batch_size=len(requests),
            is_spec_decoding_enabled=False,
            is_spec_dec_tree=False,
            is_spec_dec_dynamic_tree=False,
            max_draft_len=draft_len,
            max_total_draft_tokens=draft_len,
        )
        metadata.ragged_verify_lens = list(windows)
        metadata.prepare()
        torch.cuda.synchronize()
        state = lm_dsa.level_mix_of(metadata)
        assert state is not None and state.gen_has_level1 and metadata.is_ragged_verify
        assert metadata._ragged_num_rows == num_rows

        selection = torch.full((num_rows, TOPK), -1, dtype=torch.int32, device="cuda")
        read_indices = [torch.empty((num_rows, TOPK), dtype=torch.int32, device="cuda") for _ in range(LAYERS)]
        read_rows = [torch.empty((num_rows, TOPK, LATENT), dtype=torch.uint8, device="cuda") for _ in range(LAYERS)]
        key_width = manager.max_blocks_per_seq * BLOCK
        read_keys = [torch.zeros((num_rows, key_width), dtype=torch.float32, device="cuda") for _ in range(LAYERS)]
        attentions = [
            SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)
            for layer in range(LAYERS)
        ]
        indexers = [SimpleNamespace(layer_idx=layer, use_cute_dsl_paged_mqa_logits=True) for layer in range(LAYERS)]
        forward_args = [
            SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)) for _ in range(LAYERS)
        ]
        passes = []

        def counted_logits(key_view, page_table):
            passes.append(int(page_table.shape[0]))
            return _stand_in_logits(key_view, page_table)

        def forward():
            """The read path of every layer for the ragged rows: the indexer's keys, then attention's rows."""
            # The forward's prologue refreshes the step's cached views (on_update_kv_lens): inside a graph the
            # request of every row is then read from the row buffer at every replay.
            metadata._invalidate_pool_view_cache()
            for layer in range(LAYERS):
                logits = state.decode_logits(
                    indexers[layer],
                    metadata,
                    counted_logits,
                    manager.get_indexer_k_cache_buffers(layer),
                    metadata.block_table_expanded[:num_rows],  # main's expanded level-0 table of the ragged rows
                )
                indices = state.gather_rows(attentions[layer], metadata, selection, forward_args[layer], True)
                base = forward_args[layer].sparse_runtime_params.aux_kv_cache_pool_ptr
                source = span_view(base, MAX_INDEX * LATENT).view(-1, LATENT)
                read_keys[layer][:, : logits.shape[1]].copy_(logits)
                read_indices[layer].copy_(indices)
                read_rows[layer].copy_(source[indices.long().clamp(min=0)])

        def fill_selection(row_requests):
            """Each row selects the first token of every block of its request's history, plus random tokens."""
            selection.fill_(-1)
            chosen = []
            for row, index in enumerate(row_requests):
                firsts = torch.arange(0, past[index], BLOCK)
                others = torch.randperm(past[index], generator=generator)[: TOPK - 16 - firsts.numel()]
                picked = torch.unique(torch.cat([firsts, others]))
                picked = picked[torch.randperm(picked.numel(), generator=generator)].to(torch.int32)
                selection[row, : picked.numel()] = picked.cuda()
                chosen.append(picked)
            return chosen

        level1_rows_checked = 0

        def check(row_requests, chosen, where):
            nonlocal level1_rows_checked
            torch.cuda.synchronize()
            assert metadata.row_req_idx_cuda[:num_rows].tolist() == row_requests, where
            for row, index in enumerate(row_requests):
                request_id = requests[index].py_request_id
                in_low = levels[index]
                picked = chosen[row].cuda().long()
                count = picked.numel()
                for layer in range(LAYERS):
                    assert bool((read_indices[layer][row, :count] >= 0).all()), (where, row, layer)
                    assert bool((read_indices[layer][row, count:] < 0).all()), (where, row, layer)
                    expected = pages.expected_rows(request_id, layer, in_low)[picked]
                    assert torch.equal(read_rows[layer][row, :count], expected), (where, row, layer)
                    keys = pages.expected_keys(request_id, layer, len(in_low))[: past[index]]
                    assert torch.equal(read_keys[layer][row, : past[index]], keys), (where, row, layer)
                level1_rows_checked += int(torch.tensor(in_low, device="cuda")[picked // BLOCK].sum())

        def rows_of(lens):
            return [index for index, count in enumerate(lens) for _ in range(count)]

        # ---- eager: the windows the host published -------------------------------------------------------------
        host_rows = rows_of(windows)
        chosen = fill_selection(host_rows)
        forward()
        check(host_rows, chosen, "eager")
        # One pass per level and layer, each over one kernel row per query token.
        assert passes == [num_rows] * (2 * LAYERS), passes

        # ---- the same step captured into a graph, replayed ------------------------------------------------------
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        torch.cuda.synchronize()
        captured_passes = len(passes)
        chosen = fill_selection(host_rows)
        for buffer in read_rows + read_keys:
            buffer.zero_()
        graph.replay()
        check(host_rows, chosen, "replay, the host's windows")

        # ---- other windows installed in the metadata's buffers, the same graph, no prepare() --------------------
        device_windows = [2, 4, 3]
        device_rows = rows_of(device_windows)
        assert len(device_rows) == num_rows and device_rows != host_rows
        metadata.apply_device_ragged_layout(
            torch.tensor(device_windows, dtype=torch.int32, device="cuda"),
            torch.tensor(device_rows, dtype=torch.long, device="cuda"),
            torch.tensor(
                [offset - count + 1 for count in device_windows for offset in range(count)],
                dtype=torch.int32,
                device="cuda",
            ),
        )
        stale = [buffer.clone() for buffer in read_keys]
        chosen = fill_selection(device_rows)
        graph.replay()
        check(device_rows, chosen, "replay, the windows installed on the device")
        # Negative control: the rows whose request changed scored other keys than before.
        moved_rows = [row for row in range(num_rows) if device_rows[row] != host_rows[row]]
        assert moved_rows
        for row in moved_rows:
            assert not torch.equal(read_keys[0][row, : min(past)], stale[0][row, : min(past)]), row
        assert len(passes) == captured_passes  # the replays ran no Python of the read path
        counts = mover.reader.read_counts()
        assert counts["generation_level1_rows"] > 0 and mover.state()["level0_restored_pages"] == 0
        print(
            f"DSA ragged verification, read {read_mode} (taken: {state.mode}): windows {windows} eager and "
            f"replayed, then {device_windows} replayed from the same graph; {level1_rows_checked} selected rows "
            f"checked in gpu.lo; read counts {counts}"
        )
        for request in requests:
            manager.free_resources(request)
    finally:
        del graph
        manager.shutdown()


# ---------------------------------------------------------------------------------------------------------------
# Speculative verification: 1 + draft tokens query rows per request, replayed from a graph
# ---------------------------------------------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("read_mode", ["convert", "direct"])
def test_dsa_verifying_rows_with_draft_tokens_replay_from_a_graph(monkeypatch, read_mode):
    """One-model speculative decoding under the executor's graph runner, with a low GPU level.

    A real ``DSACacheManagerV2`` (first N / last N, ``MTPDecodingConfig(max_draft_len=3)``). The graph of batch
    size 2 and draft length 3 (4 query rows per request) is captured on two short requests, before any block
    is in gpu.lo. Two long requests then run 40 verifying steps as replays of that graph: every step allocates
    1 + 3 tokens, accepts 0 to 3 draft tokens and gives the rest back (the rewind), and the manager's update
    moves blocks to gpu.lo. After every replay the attention rows of every query row and the key scores of
    every request are compared with what was written (gpu.hi) or with the dequantized record (gpu.lo).
    """
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, MTPDecodingConfig

    monkeypatch.setenv(LEVEL_MIX_READ_ENV, read_mode)
    draft_len = 3
    step_tokens = 1 + draft_len
    spec_config = MTPDecodingConfig(max_draft_len=draft_len)
    level_mix = {
        "mode": "first_last_n",
        "gpu_lo_fraction": 0.5,
        "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
    }
    manager = _dsa_manager(
        kv_cache_config=_kv(level_mix, max_tokens=8192, host_bytes=0),
        max_batch_size=4,
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        spec_config=spec_config,
    )
    runner = CUDAGraphRunner(
        CUDAGraphRunnerConfig(
            use_cuda_graph=True,
            cuda_graph_padding_enabled=False,
            cuda_graph_batch_sizes=[2],
            max_cuda_graph_batch_size=2,
            batch_size=2,
            max_beam_width=1,
            max_num_tokens=2 * step_tokens,
            use_mrope=False,
            spec_config=spec_config,
            enable_attention_dp=False,
            original_max_total_draft_tokens=draft_len,
            is_encoder_decoder=False,
            mapping=Mapping(),
            dist=None,
            private_metadata_buffers=True,
        )
    )
    try:
        mover = manager._level_mix_mover
        assert mover is not None and manager.impl.read_in_place_level == 1 and manager.max_draft_len == draft_len
        pages = _DsaPages(manager, 20261205)
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        generator = torch.Generator().manual_seed(17)
        num_rows = 2 * step_tokens
        selection = torch.full((num_rows, TOPK), -1, dtype=torch.int32, device="cuda")
        read_indices = [torch.empty((num_rows, TOPK), dtype=torch.int32, device="cuda") for _ in range(LAYERS)]
        read_rows = [torch.empty((num_rows, TOPK, LATENT), dtype=torch.uint8, device="cuda") for _ in range(LAYERS)]
        key_width = manager.max_blocks_per_seq * BLOCK
        read_keys = [torch.zeros((2, key_width), dtype=torch.float32, device="cuda") for _ in range(LAYERS)]
        attentions = [
            SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)
            for layer in range(LAYERS)
        ]
        indexers = [SimpleNamespace(layer_idx=layer, use_cute_dsl_paged_mqa_logits=True) for layer in range(LAYERS)]
        forward_args = [
            SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)) for _ in range(LAYERS)
        ]

        def forward(inputs):
            """The read path of every layer for a verifying batch: the indexer's keys, then attention's rows."""
            metadata = inputs["attn_metadata"]
            state = lm_dsa.level_mix_of(metadata)
            # The forward's prologue refreshes the step's cached views (on_update_kv_lens).
            metadata._invalidate_pool_view_cache()
            for layer in range(LAYERS):
                logits = state.decode_logits(
                    indexers[layer],
                    metadata,
                    _stand_in_logits,
                    manager.get_indexer_k_cache_buffers(layer),
                    metadata.indexer_k_cache_block_offsets[: metadata.num_seqs],
                )
                indices = state.gather_rows(attentions[layer], metadata, selection, forward_args[layer], True)
                base = forward_args[layer].sparse_runtime_params.aux_kv_cache_pool_ptr
                source = span_view(base, MAX_INDEX * LATENT).view(-1, LATENT)
                read_keys[layer][:, : logits.shape[1]].copy_(logits)
                read_indices[layer].copy_(indices)
                read_rows[layer].copy_(source[indices.long().clamp(min=0)])
            return read_indices[0]

        def start(request_id, prompt_len):
            request = _request(request_id, list(range(1000 * request_id, 1000 * request_id + prompt_len)), 400)
            _prefill_chunk(manager, request, prompt_len)
            pages.write_new_blocks(request_id)
            _finish_context_step(manager, [request])
            _start_generation(request)
            return request

        def allocate(requests):
            for request in requests:
                request.py_draft_tokens = [0] * draft_len
                assert manager.try_allocate_generation(request)
                pages.write_new_blocks(request.py_request_id)
            torch.cuda.synchronize()

        def bind(metadata, requests):
            """The input preparation of a verifying batch (the step's tokens are staged in the cached count and
            in the sequence length), then the metadata's own prepare()."""
            metadata.request_ids = [request.py_request_id for request in requests]
            metadata.prompt_lens = [request.prompt_len for request in requests]
            metadata.kv_cache_params = KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[request.max_beam_num_tokens - 1 + step_tokens for request in requests],
            )
            metadata.prepare()

        def graph_inputs(metadata):
            static = runner.shared_static_tensors
            return {
                "attn_metadata": metadata,
                "input_ids": static["input_ids"][:num_rows],
                "position_ids": static["position_ids"][:, :num_rows],
            }

        # ---- capture, as the engine does it: before anything is in gpu.lo -----------------------------------------
        short = [start(8, BLOCK), start(9, BLOCK)]  # one block each: inside the kept head, nothing moves
        allocate(short)
        assert mover.pages_moved == 0
        eager = DSAtrtllmAttentionMetadata(
            max_num_requests=2,
            max_num_tokens=num_rows,
            kv_cache_manager=manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([step_tokens, step_tokens], dtype=torch.int),
            num_contexts=0,
            request_ids=[8, 9],
            prompt_lens=[BLOCK, BLOCK],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[BLOCK + step_tokens] * 2),
        )
        eager.update_spec_dec_param(
            batch_size=2,
            is_spec_decoding_enabled=False,
            is_spec_dec_tree=False,
            is_spec_dec_dynamic_tree=False,
            max_draft_len=draft_len,
            max_total_draft_tokens=draft_len,
        )
        with runner.allow_capture():
            metadata, _, key = runner.maybe_get_cuda_graph(_generation_batch(short), False, eager)
            assert key is not None and key.draft_len == draft_len and metadata.is_cuda_graph
            assert runner.needs_capture(key)
            bind(metadata, short)
            selection.fill_(-1)
            runner.capture(key, forward, graph_inputs(metadata))
        torch.cuda.synchronize()
        state = lm_dsa.level_mix_of(metadata)
        assert state is not None and mover.pages_moved == 0
        for request in short:
            manager.free_resources(request)

        # ---- two long requests: 40 verifying steps, every one a replay ----------------------------------------------
        requests = [start(1, 12 * BLOCK - 5), start(2, 10 * BLOCK - 10)]
        assert mover.pages_moved > 0
        moved_after_prefill = mover.pages_moved
        accepted_per_step = [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 4
        level1_rows_checked = 0
        freed_blocks = 0
        for step_index, accepted in enumerate(accepted_per_step):
            allocate(requests)
            step_metadata, _, step_key = runner.maybe_get_cuda_graph(_generation_batch(requests), False, eager)
            assert step_key == key and step_metadata is metadata and not runner.needs_capture(key)
            levels = [pages.levels(request.py_request_id) for request in requests]
            past = [request.max_beam_num_tokens - 1 for request in requests]
            bind(metadata, requests)
            selection.fill_(-1)
            chosen = []
            for row in range(num_rows):
                history = past[row // step_tokens]
                firsts = torch.arange(0, history, BLOCK)
                others = torch.randperm(history, generator=generator)[: TOPK - 16 - firsts.numel()]
                picked = torch.unique(torch.cat([firsts, others]))
                picked = picked[torch.randperm(picked.numel(), generator=generator)].to(torch.int32)
                selection[row, : picked.numel()] = picked.cuda()
                chosen.append(picked)
            runner.replay(key, graph_inputs(metadata))
            torch.cuda.synchronize()
            for row in range(num_rows):
                index = row // step_tokens
                request_id = requests[index].py_request_id
                in_low = levels[index]
                picked = chosen[row].cuda().long()
                count = picked.numel()
                for layer in range(LAYERS):
                    assert bool((read_indices[layer][row, :count] >= 0).all()), (step_index, row, layer)
                    assert bool((read_indices[layer][row, count:] < 0).all()), (step_index, row, layer)
                    expected = pages.expected_rows(request_id, layer, in_low)[picked]
                    assert torch.equal(read_rows[layer][row, :count], expected), (step_index, row, layer)
                level1_rows_checked += int(torch.tensor(in_low, device="cuda")[picked // BLOCK].sum())
            for index, request in enumerate(requests):
                for layer in range(LAYERS):
                    keys = pages.expected_keys(request.py_request_id, layer, len(levels[index]))[: past[index]]
                    assert torch.equal(read_keys[layer][index, : past[index]], keys), (step_index, index, layer)
            # The step's result: 1 + accepted tokens stay, the rest is rewound; the update moves blocks.
            for request in requests:
                for _ in range(1 + accepted):
                    request.add_new_token(5, 0)
                request.py_num_accepted_draft_tokens = accepted
                request.py_rewind_len = draft_len - accepted
            manager.update_resources(_generation_batch(requests), SimpleNamespace())
            torch.cuda.synchronize()
            for request in requests:
                cache = manager.kv_cache_map[request.py_request_id]
                assert int(cache.num_committed_tokens) == request.max_beam_num_tokens - 1
                blocks = -(-int(cache.capacity) // BLOCK)
                stale = [name for name in pages.written if name[0] == request.py_request_id and name[1] >= blocks]
                freed_blocks += len(stale)
                for name in stale:
                    del pages.written[name]  # a block the rewind gave back: its next page is written again

        counts = mover.reader.read_counts()
        summary = mover.state()
        assert mover.pages_moved > moved_after_prefill and level1_rows_checked > 0
        assert summary["level0_restored_pages"] == 0
        # Every verifying step was a replay of the graph captured before the first move.
        assert counts["steps_replayed_from_graph"] == len(accepted_per_step), counts
        assert counts["steps_captured"] == 1 and counts["steps_eager"] == 0, counts
        print(
            f"DSA verifying rows under a graph, read {read_mode} (taken: {state.mode}): {len(accepted_per_step)} "
            f"replays of the batch-2 / draft-{draft_len} graph, {mover.pages_moved - moved_after_prefill} pages moved "
            f"between replays, {freed_blocks} blocks given back by rewinds, {level1_rows_checked} selected rows "
            f"checked in gpu.lo; read counts {counts}"
        )
        for request in requests:
            manager.free_resources(request)
    finally:
        runner.clear()
        manager.shutdown()
