# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A level list of high-precision levels behaves as no level list.

Two native managers are built from one configuration, one without ``cache_tier_precisions`` and one
whose every level is HIGH, and driven by the same requests. After every step the result of the call and
what a caller observes must be equal (requests, slot statistics per level, KV cache events, conversions,
reusable prefixes), and every page a request wrote must hold its bytes whenever it is on the GPU. Slot
numbers are not compared: which free slot a page gets depends on CUDA timing.
"""

import gc
import zlib
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection as intro

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOK, K, MIB = 4, 1024, 1 << 20  # tokens per block
BLOCKS, FILL = 3, 26  # blocks of a filler prompt, filler prompts
API_ERRORS = (kv.LogicError, kv.OutOfPagesError, kv.OutOfMemoryError, ValueError, RuntimeError)
FULL = [("attn", 0, [("key", 256 * K)], {})]
WINDOW = dict(sliding_window_size=2 * TOK)
# layout -> layers (kind, layer, [(buffer role, bytes)], layer options), manager options, pool groups
LAYOUTS = {
    "full": ([("attn", n, [("key", 64 * K), ("value", 64 * K)], {}) for n in (0, 1)], {}, 1),
    "window": (FULL + [("attn", 1, [("key", 512 * K)], WINDOW)], {}, 2),
    "sinks": (FULL + [("attn", 1, [("key", 512 * K)], dict(WINDOW, num_sink_tokens=TOK))], {}, 2),
    "ssm": (FULL + [("ssm", 1, [("state", 256 * K)], {})], dict(commit_min_snapshot=True), 1),
}
ASYNC_DISK = dict(keep_copy_after_restore=True, num_io_threads=2, write_through=True)
FLOOR = dict(cold_tier_offload_min_priority=50)
# case -> layout, levels, options of the disk tier, more manager options
CASES = {
    "full/host": ("full", "gpu+host", {}, {}),
    "full/disk": ("full", "gpu+disk", {}, {}),
    "window/host+disk": ("window", "gpu+host+disk", {}, {}),
    "window/host+disk/window-skips-level-1": ("window", "gpu+host+disk", {}, dict(skip=True)),
    "window/host/offload-floor": ("window", "gpu+host", {}, FLOOR),
    "sinks/host": ("sinks", "gpu+host", {}, {}),
    "ssm/host": ("ssm", "gpu+host", {}, {}),
    # Last: the disk I/O pool is process-wide once it is started.
    "window/host+disk/write-through-kept-copies-async": ("window", "gpu+host+disk", ASYNC_DISK, {}),
}
# Calls that need the request suspended (None: in any state); every other call needs it running.
NEEDS = {"resume": "SUSPENDED", "prefetch": "SUSPENDED", "close": None}


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context():
    torch.empty(1, device="cuda")


def _content(key, nbytes):
    seeded = torch.Generator().manual_seed(zlib.crc32(repr(key).encode()))
    words = torch.randint(-(2**62), 2**62, (nbytes // 8,), generator=seeded, dtype=torch.int64)
    return words.cuda()


def _view(address, nbytes):
    return convert_to_torch_tensor(TensorWrapper(int(address), torch.int64, [nbytes // 8]))


def _event(event):
    data, kind = event.data, type(event.data).__name__
    if kind == "KVCacheCreatedData":
        body = [int(count) for count in data.num_blocks_per_cache_level]
    elif kind == "KVCacheStoredData":
        body = [(b.block_hash, int(b.cache_level), int(b.priority)) for b in data.blocks]
        body.append(data.parent_hash)
    elif kind == "KVCacheRemovedData":
        body = list(data.block_hashes)
    else:
        changes = [data.cache_level, data.priority]
        body = [None if c is None else (c.old_value, c.new_value) for c in changes]
        body.append(data.block_hash)
    return [kind, int(event.event_id), event.layer_group_id, int(event.window_size), body]


class World:
    """One native manager, the requests of the script and the record of every step."""

    def __init__(self, case, with_list, disk_path):
        layout, tiers_used, disk_options, options = CASES[case]
        layers, layout_options, scale = LAYOUTS[layout]
        options = dict(layout_options, **options)
        self.buffers, configs = [], []
        for kind, layer, buffers, layer_options in layers:
            self.buffers += [(kind, layer, role, size) for role, size in buffers]
            buffers = [kv.BufferConfig(role=role, size=size) for role, size in buffers]
            config = kv.AttentionLayerConfig if kind == "attn" else kv.SsmLayerConfig
            configs.append(config(layer_id=layer, buffers=buffers, **layer_options))
        tiers = [kv.GpuCacheTierConfig(quota=4 * MIB * scale)]
        if "host" in tiers_used:
            tiers.append(kv.HostCacheTierConfig(quota=2 * MIB * scale))
        if "disk" in tiers_used:
            disk = dict(quota=2 * MIB * scale, path=disk_path, **disk_options)
            tiers.append(kv.DiskCacheTierConfig(**disk))
        # The window-skip case: layer group 1, the sliding window, holds no pages at level 1.
        if options.pop("skip", False):
            options["cache_tier_skipped_layer_groups"] = [[], [1]] + [[] for _ in tiers[2:]]
        if with_list:
            options["cache_tier_precisions"] = [kv.CachePrecision.HIGH] * len(tiers)
        typical = kv.KVCacheDesc(capacity=(BLOCKS + 1) * TOK, history_length=0)
        options.update(tokens_per_block=TOK, cache_tiers=tiers, layers=configs)
        options.update(constraints=[kv.BatchDesc(kv_caches=[typical])])
        self.events = kv.KVCacheEventManager(max_kv_event_entries=1 << 16)
        self.manager = kv.KVCacheManager(kv.KVCacheManagerConfig(**options), self.events)
        self.levels, self.scope = len(tiers), kv.ReuseScope(lora_id=None)
        self.group_of = [int(self.manager.get_buffer_group_id(b[1], b[2])) for b in self.buffers]
        self.requests, self.prompts, self.trace = {}, {}, []

    def _pages(self, request):
        """Return (buffer index, block or "state", beam) -> address of every page on the GPU."""
        cache, manager, pages = request.cache, self.manager, {}
        for index, (kind, layer, role, _) in enumerate(self.buffers):
            group = self.group_of[index]
            shared = cache.supports_index_mode(kv.PageIndexMode.SHARED, group)
            mode = kv.PageIndexMode.SHARED if shared else kv.PageIndexMode.PER_LAYER
            base = int(manager.get_mem_pool_base_address(layer, role, mode))
            stride = int(manager.get_page_stride(layer, role))
            convert = manager.get_page_index_converter(layer, role)
            scratch = (cache.get_swa_scratch_range(group) or None, cache.get_scratch_slots(group))
            for beam in range(int(cache.beam_width)):
                if kind == "ssm":
                    slots = {"state": int(cache.get_ssm_block_base_index(group, beam))}
                else:
                    slots = dict(enumerate(map(int, cache.get_base_page_indices(group, beam))))
                converted = convert(list(slots.values()), mode, *scratch)
                for (block, slot), page in zip(slots.items(), converted):
                    if slot >= 0:
                        pages[(index, block, beam)] = base + stride * int(page)
        return pages

    def _write(self, request, kind, key_of):
        with torch.cuda.stream(request.stream):
            for (index, block, beam), address in self._pages(request).items():
                size = self.buffers[index][3]
                if self.buffers[index][0] == kind and key_of(block) is not None:
                    request.content[(index, block, beam)] = key = (key_of(block), index, beam)
                    _view(address, size).copy_(_content(key, size))
        request.stream.synchronize()

    def observe(self):
        torch.cuda.synchronize()
        manager, requests, held = self.manager, {}, {}
        for name, request in self.requests.items():
            cache = request.cache
            if cache is None:
                continue
            at = [(g, beam) for g in sorted(set(self.group_of)) for beam in range(cache.beam_width)]
            requests[name] = [
                cache.status.name,
                [int(cache.capacity), int(cache.history_length), int(cache.num_committed_tokens)],
                [int(tokens) for tokens in cache.cached_tokens_by_level],
                [int(pages) for pages in intro.active_page_stats(cache)[0]],
                [[int(slot) >= 0 for slot in cache.get_base_page_indices(*a)] for a in at],
                [[int(slot) >= 0 for slot in cache.get_aggregated_page_indices(*a)] for a in at],
                [[int(priority) for priority in cache.get_page_priorities(*a)] for a in at],
            ]
            if cache.is_active:
                pages, held[name] = self._pages(request), []
                for where, key in request.content.items():
                    size = self.buffers[where[0]][3]
                    if where in pages:
                        held[name].append(
                            torch.equal(_view(pages[where], size), _content(key, size))
                        )
        fields = ("total", "free", "evictable", "evicted_blocks", "restored_blocks")
        fields += ("capacity_dropped_blocks", "priority_dropped_blocks", "retained_copies")
        levels = [manager.get_storage_statistics(level) for level in range(self.levels)]
        self.events.flush_iteration_events()
        prompts, conversions = self.prompts.items(), manager.migration_op_pages().items()
        return dict(
            requests=requests,
            bytes_as_written=held,
            levels=[[[int(getattr(s, f)) for f in fields] for s in level] for level in levels],
            events=[_event(event) for event in self.events.get_latest_events(0)],
            conversions={str(name): int(pages) for name, pages in conversions},
            reusable={name: int(manager.probe_reuse(self.scope, t)) for name, t in prompts},
        )

    def step(self, label, action):
        try:
            result = action()
        except API_ERRORS as error:
            result = type(error).__name__
        self.trace.append((label, result, self.observe()))

    def create(self, name, tokens, input_tokens=None):
        request = SimpleNamespace(tokens=list(tokens), id=len(self.requests) + 1, cache=None)
        request.content = {}  # (buffer index, block or "state", beam) -> key of the bytes written
        self.requests[name] = request

        def action():
            given = request.tokens if input_tokens is None else input_tokens
            request.cache = self.manager.create_kv_cache(self.scope, given, id=request.id)
            request.stream = torch.cuda.Stream()
            reused = int(request.cache.num_committed_tokens)
            # What the request reuses is what an earlier request with the same tokens wrote.
            for index, (kind, _, _, _) in enumerate(self.buffers):
                if kind == "attn":
                    for block in range(-(-reused // TOK)):
                        key = (("block", request.tokens[block * TOK]), index, 0)
                        request.content[(index, block, 0)] = key
                elif reused:
                    key = (("state", request.tokens[reused - 1]), index, 0)
                    request.content[(index, "state", 0)] = key
            return reused

        self.step(f"create {name}", action)

    def act(self, name, *calls):
        """Run calls of one request: "resume", "suspend", "close", or (call, value)."""
        request = self.requests[name]
        for call in calls:
            verb, value = (call, None) if isinstance(call, str) else call
            cache, needs = request.cache, NEEDS.get(verb, "ACTIVE")
            label = " ".join(str(part) for part in (verb, value, name) if part is not None)
            if cache is None or needs not in (None, cache.status.name):
                self.step(label, lambda: "skipped")
            else:
                self.step(label, lambda: getattr(self, "_" + verb)(request, cache, value))

    def _resume(self, request, cache, _):
        done = bool(cache.resume(request.stream.cuda_stream))
        request.stream.synchronize()
        return done

    def _suspend(self, request, cache, _):
        cache.suspend()

    def _close(self, request, cache, _):
        request.cache = None
        cache.close()

    def _prefetch(self, request, cache, level):
        return bool(cache.prefetch(level))

    def _grow(self, request, cache, blocks):
        done = bool(cache.resize(blocks * TOK))
        request.stream.synchronize()
        first = int(cache.num_committed_tokens) // TOK

        def key_of(block):
            return ("block", request.tokens[block * TOK]) if block >= first else None

        if done:  # the forward writes the blocks that are not committed
            self._write(request, "attn", key_of)
        return done

    def _grow_until_refused(self, request, cache, limit):
        blocks = int(cache.num_blocks)
        while blocks < limit and cache.resize((blocks + 1) * TOK):
            blocks += 1
        request.stream.synchronize()
        return blocks

    def _commit(self, request, cache, upto):
        done = int(cache.num_committed_tokens)
        if upto <= done:
            return "nothing to commit"
        # The model is at the commit point: the recurrent state after the last committed token.
        self._write(request, "ssm", lambda block: ("state", request.tokens[upto - 1]))
        self.prompts.setdefault(request.id, request.tokens)
        cache.commit(request.tokens[done:upto])
        request.stream.synchronize()
        return int(cache.num_committed_tokens)

    def run(self, name, tokens):
        self.create(name, tokens)
        self.act(name, "resume", ("grow", len(tokens) // TOK), ("commit", len(tokens)), "close")

    def shutdown(self):
        for request in self.requests.values():
            if request.cache is not None:
                request.cache.close()
                request.cache = None
        manager, self.manager = self.manager, None
        try:
            manager.clear_reusable_blocks()
        finally:
            manager.shutdown()
            del manager
            gc.collect()


def drive(w):
    def doc(index, blocks):
        return [1000 * (index + 1) + token for token in range(blocks * TOK)]

    first = doc(0, 6)  # a partial block is committed; the request is suspended and resumed
    w.create("r0", first, input_tokens=first[: 3 * TOK])
    w.act("r0", "resume", ("grow", 3), ("commit", 2 * TOK + 2), ("commit", 3 * TOK), "suspend")
    w.act("r0", "resume", ("grow", 5), ("commit", 5 * TOK), "close")
    # A prefix that ends inside a block of r0; the request stays suspended while the levels fill.
    w.create("r1", first[: 2 * TOK + 2] + doc(1, 3)[: 3 * TOK - 2])
    w.act("r1", "resume", ("grow", 4), ("commit", 4 * TOK), "suspend")
    for k in range(FILL):  # level 0 fills, pages fall to the next levels, the last level drops
        w.run(f"f{k}", doc(10 + k, BLOCKS))
    w.act("r1", *([("prefetch", w.levels - 2)] if w.levels > 2 else []), "resume")
    w.act("r1", ("grow", 5), ("commit", 5 * TOK), "close")
    for k in (0, FILL // 2, FILL - 1):  # three filler prompts come back from wherever they are
        w.run(f"again{k}", doc(10 + k, BLOCKS) + doc(40 + k, 1))
    w.create("big", doc(71, 80), input_tokens=[])  # grows until level 0 is full of its pages
    w.act("big", "resume", ("grow_until_refused", 64), "close")
    last = doc(10 + FILL - 1, BLOCKS)
    for level in (w.levels - 1, 0):
        prefetch = w.manager.prefetch_reuse
        w.step(f"prefetch_reuse to level {level}", lambda: bool(prefetch(w.scope, last, level)))
    w.step("clear_reusable_blocks", lambda: w.manager.clear_reusable_blocks())


@pytest.mark.parametrize("case", list(CASES))
def test_a_level_list_of_high_levels_behaves_as_no_level_list(case, tmp_path):
    traces = []
    for with_list in (False, True):
        disk = tmp_path / ("with-list" if with_list else "without-list")
        disk.mkdir()
        world = World(case, with_list, str(disk))
        try:
            assert bool(world.manager.has_level_table) is with_list
            drive(world)
        finally:
            world.shutdown()
        assert kv.take_poison() is None
        traces.append(world.trace)
    without, with_high_levels = traces
    assert [step[0] for step in without] == [step[0] for step in with_high_levels]
    for (label, *a), (_, *b) in zip(without, with_high_levels):
        assert a == b, f"{label}: without a level list {a!r:.2000}\nwith HIGH levels {b!r:.2000}"
    held = [ok for _, _, seen in without for oks in seen["bytes_as_written"].values() for ok in oks]
    assert held and all(held), "a page did not hold the bytes its request wrote"
