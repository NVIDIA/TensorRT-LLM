# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A level table with only high-precision levels against no level table: a differential test.

Two native managers are built from one configuration:

  A  no ``cache_tier_precisions``        (the manager as it is without a level table)
  B  ``cache_tier_precisions`` all HIGH   (the level table with only gpu.hi / host.hi / disk.hi), no codec

Both are driven by the same scripted sequence of requests. After every step everything the bindings let a caller
observe is recorded, and the two records are compared entry by entry:

  - every request: state, capacity, history, committed tokens, tokens per cache level, pages per cache level,
    and per layer group and beam the page table (slot at level 0, slot wherever the page is), the priorities,
    the SSM / region slot, the scratch slots, the reuse status;
  - a checksum of every page a running request has locked whose bytes the script wrote (also compared with what
    was written: ``ok``);
  - the radix tree: for every prompt committed so far, the reusable tokens and the slot of every block's page
    per layer group;
  - every level: quota, eviction successor, pool groups (slots, slot bytes), slot statistics per pool group
    (total, free, evictable, kept disk copies, evicted, restored, dropped), utilisation;
  - the counters: per-request and iteration statistics, pages per conversion, kept disk copies, peak slot use;
  - the KV cache events (stored / updated with the level a page moved to / removed), in order;
  - the result of every call, and for a refused call the exception type and the first line of its message.

The level of a page is observed through the events (``updated`` carries old and new level), the per-level slot
statistics, the request's pages-per-level and tokens-per-level counts; its slot through the page tables and the
tree. Host and disk bytes cannot be read from Python: a page's bytes are checked when it is back at level 0.

A difference is a finding. The test passes when the differences of a scenario are exactly the known ones
(``_known_differences``, each with its reason); a new difference, or a known one that no longer shows, fails it.

One thing is not the same from run to run of ONE manager: which free slot a new page gets depends on whether the
CUDA work of the slot's previous page has finished (``SLOT_NUMBERS_VARY`` below), so in a few scenarios two runs of
the same manager can number the slots differently, and a later resize of a level can then move one page more or
less. When the first run of A and the first run of B differ in anything that is not known, each manager is
therefore run again (up to ``MAX_RUNS`` times) until one run of A and one run of B agree in every entry; the
result names the pair and lists what the first runs differed in. Without such a pair the test fails.

Every run writes one JSON file per scenario and ``summary.json`` under the base temporary directory of pytest
(``level_table_equivalence/``); with ``--basetemp=<dir>`` the full record of every step of both managers is
written there too (otherwise only for scenarios whose differences are not the known ones).
"""

import dataclasses
import gc
import gzip
import json
import re
import shutil
import tempfile
import zlib

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection as intro

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

HIGH = kv.CachePrecision.HIGH
SHARED, PER_LAYER = kv.PageIndexMode.SHARED, kv.PageIndexMode.PER_LAYER
REQUIRED, OPTIONAL, PRIVATE = (
    kv.ReusePolicy.REQUIRED,
    kv.ReusePolicy.OPTIONAL,
    kv.ReusePolicy.PRIVATE,
)
SINK_REQUIRED_ONLY = kv.ReusePolicy.SINK_REQUIRED_ONLY
TOK = 4  # tokens per block
K = 1024
MIB = 1 << 20
BLOCKS = 3  # blocks of an ordinary prompt
# What a refused call may raise. Anything else (TypeError, AttributeError, ...) is an error of this test.
API_ERRORS = (
    kv.LogicError,
    kv.OutOfPagesError,
    kv.OutOfMemoryError,
    kv.CorruptedError,
    kv.CuError,
    kv.RemoteMemError,
    ValueError,
    RuntimeError,
    AssertionError,
    IndexError,
)


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def say(*parts) -> None:
    print(*parts, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Layouts
# ----------------------------------------------------------------------------------------------------------------
def _attn(layer, buffers, **options):
    return ("attn", layer, buffers, options)


def _ssm(layer, buffers, **options):
    return ("ssm", layer, buffers, options)


WINDOW = dict(sliding_window_size=2 * TOK)
# name -> layers, regions (name, [(layer, role, bytes)], fixed slot count), configuration options, and the number
# of pool groups at level 0 (it scales the quotas so that every pool group has few slots).
LAYOUTS = {
    # one full-history attention life cycle, one pool
    "full": dict(
        layers=[
            _attn(0, [("key", 64 * K), ("value", 64 * K)]),
            _attn(1, [("key", 64 * K), ("value", 64 * K)]),
        ],
        pool_groups=1,
    ),
    # one full-history life cycle whose page spans three pools
    "pools": dict(
        layers=[_attn(0, [("key", 128 * K), ("index_key", 96 * K), ("scale", 32 * K)])],
        pool_groups=1,
    ),
    # full history + sliding window, different slot sizes: two pool groups
    "window": dict(
        layers=[_attn(0, [("key", 256 * K)]), _attn(1, [("key", 512 * K)], **WINDOW)], pool_groups=2
    ),
    # full history + sliding window, equal slot sizes: two layer groups in one pool group
    "window_same_size": dict(
        layers=[_attn(0, [("key", 256 * K)]), _attn(1, [("key", 256 * K)], **WINDOW)], pool_groups=1
    ),
    # sliding window with one sink block
    "sinks": dict(
        layers=[
            _attn(0, [("key", 256 * K)]),
            _attn(1, [("key", 512 * K)], num_sink_tokens=TOK, **WINDOW),
        ],
        pool_groups=2,
    ),
    "optional": dict(
        layers=[
            _attn(0, [("key", 256 * K)]),
            _attn(1, [("key", 512 * K)], reuse_policy=OPTIONAL, **WINDOW),
        ],
        options=dict(commit_min_snapshot=True),
        pool_groups=2,
    ),
    "private_window": dict(
        layers=[
            _attn(0, [("key", 256 * K)]),
            _attn(1, [("key", 512 * K)], reuse_policy=PRIVATE, **WINDOW),
        ],
        pool_groups=2,
    ),
    "private_full": dict(
        layers=[_attn(0, [("key", 256 * K)]), _attn(1, [("key", 512 * K)], reuse_policy=PRIVATE)],
        pool_groups=2,
    ),
    "sink_required_only": dict(
        layers=[
            _attn(0, [("key", 256 * K)]),
            _attn(
                1,
                [("key", 512 * K)],
                num_sink_tokens=TOK,
                reuse_policy=SINK_REQUIRED_ONLY,
                **WINDOW,
            ),
        ],
        pool_groups=2,
    ),
    # one layer whose buffers have different reuse policies: the layer spans two layer groups
    "buffer_policy": dict(
        layers=[_attn(0, [("key", 256 * K), ("aux", 128 * K, dict(reuse_policy=PRIVATE))])],
        pool_groups=2,
    ),
    # an SSM life cycle with snapshot commits
    "ssm": dict(
        layers=[_attn(0, [("key", 256 * K)]), _ssm(1, [("state", 256 * K)])],
        options=dict(commit_min_snapshot=True),
        pool_groups=1,
    ),
    # an SSM life cycle and a per-request region sized by ratio
    "ssm_region": dict(
        layers=[_attn(0, [("key", 256 * K)]), _ssm(1, [("state", 128 * K), ("conv", 128 * K)])],
        regions=[("replay", [(1, "old_x", 64 * K)], None)],
        options=dict(commit_min_snapshot=True),
        pool_groups=3,
    ),
    # the same with a region of a fixed slot count
    "ssm_region_fixed": dict(
        layers=[_attn(0, [("key", 256 * K)]), _ssm(1, [("state", 128 * K), ("conv", 128 * K)])],
        regions=[("replay", [(1, "old_x", 64 * K)], 6)],
        options=dict(commit_min_snapshot=True),
        pool_groups=3,
    ),
    # a sparse (host-backed) pool next to a dense one; no fetch path
    "sparse": dict(
        layers=[_attn(0, [("key", 128 * K), ("value", 128 * K, dict(is_sparse=True))])],
        pool_groups=1,
    ),
    # beams need partial commit off
    "beams": dict(
        layers=[_attn(0, [("key", 128 * K), ("value", 128 * K)])],
        options=dict(enable_partial_commit=False),
        pool_groups=1,
        beams=True,
    ),
    "beams_window": dict(
        layers=[_attn(0, [("key", 256 * K)]), _attn(1, [("key", 512 * K)], **WINDOW)],
        options=dict(enable_partial_commit=False),
        pool_groups=2,
        beams=True,
    ),
}


@dataclasses.dataclass(frozen=True)
class Buf:
    layer: int
    role: str
    size: int
    # "attn": a page per block; "ssm": one page per request, snapshots in the tree; "region": one page per request
    kind: str
    policy: object
    sparse: bool


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    layout: str
    tiers: str  # "gpu", "gpu+host", "gpu+host+disk", "gpu+disk"
    disk: tuple = ()  # options of the disk tier, as sorted items
    gpu: tuple = ()  # options of the GPU tier
    host: tuple = ()  # options of the host tier
    options: tuple = ()  # more KVCacheManagerConfig options, as sorted items
    priorities: tuple = ()  # retention priorities of the filling requests, cycled; empty = the default priority
    skip_window_at_level_1: bool = False
    constraints: bool = True


def _build_config(sc: Scenario, variant: str, disk_path: str):
    layout = LAYOUTS[sc.layout]
    n = layout["pool_groups"]
    tiers = [kv.GpuCacheTierConfig(quota=4 * MIB * n, **dict(sc.gpu))]
    if "host" in sc.tiers:
        tiers.append(kv.HostCacheTierConfig(quota=2 * MIB * n, **dict(sc.host)))
    if "disk" in sc.tiers:
        tiers.append(kv.DiskCacheTierConfig(quota=2 * MIB * n, path=disk_path, **dict(sc.disk)))
    layers, bufs = [], []
    for kind, layer, buffers, options in layout["layers"]:
        configs = []
        for buffer in buffers:
            role, size = buffer[0], buffer[1]
            buffer_options = buffer[2] if len(buffer) > 2 else {}
            configs.append(kv.BufferConfig(role=role, size=size, **buffer_options))
            policy = buffer_options.get("reuse_policy", options.get("reuse_policy", REQUIRED))
            bufs.append(
                Buf(layer, role, size, kind, policy, bool(buffer_options.get("is_sparse", False)))
            )
        if kind == "attn":
            layers.append(kv.AttentionLayerConfig(layer_id=layer, buffers=configs, **options))
        else:
            layers.append(kv.SsmLayerConfig(layer_id=layer, buffers=configs, **options))
    kwargs = dict(layout.get("options", {}))
    kwargs.update(dict(sc.options))
    regions = []
    for name, region_buffers, fixed in layout.get("regions", []):
        regions.append(
            kv.RegionConfig(
                name=name,
                buffers=[
                    kv.RegionBuffer(layer_id=layer, buffer=kv.BufferConfig(role=role, size=size))
                    for layer, role, size in region_buffers
                ],
                fixed_slot_count=fixed,
            )
        )
        bufs.extend(
            Buf(layer, role, size, "region", PRIVATE, False) for layer, role, size in region_buffers
        )
    if regions:
        kwargs["regions"] = regions
    if sc.constraints:
        kwargs["constraints"] = [
            kv.BatchDesc(kv_caches=[kv.KVCacheDesc(capacity=(BLOCKS + 1) * TOK, history_length=0)])
        ]
    if sc.skip_window_at_level_1:
        # layer group 1 is the sliding-window one of the layouts this is used with
        kwargs["cache_tier_skipped_layer_groups"] = [[]] + [[1]] + [[] for _ in tiers[2:]]
    if variant == "B":
        kwargs["cache_tier_precisions"] = [HIGH] * len(tiers)
    config = kv.KVCacheManagerConfig(
        tokens_per_block=TOK, cache_tiers=tiers, layers=layers, **kwargs
    )
    return config, bufs


# ----------------------------------------------------------------------------------------------------------------
# Page contents: a pseudo-random page per (first token of the block, buffer, beam); checksums are computed on the GPU
# ----------------------------------------------------------------------------------------------------------------
_MAX_WORDS = 512 * K // 8
_WEIGHTS_NP = (
    np.random.default_rng(20261202).integers(1, 1 << 62, size=_MAX_WORDS, dtype=np.int64) | 1
)
_WEIGHTS = None
_CONTENT = {}


def _weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = torch.from_numpy(_WEIGHTS_NP).cuda()
    return _WEIGHTS


def _content(key, nbytes):
    """(the page as int64 words on the GPU, its checksum)."""
    entry = _CONTENT.get((key, nbytes))
    if entry is None:
        words = nbytes // 8
        array = np.random.default_rng(zlib.crc32(repr(key).encode())).integers(
            -(1 << 62), 1 << 62, size=words, dtype=np.int64
        )
        with np.errstate(over="ignore"):
            checksum = int((array * _WEIGHTS_NP[:words]).sum(dtype=np.int64))
        entry = (torch.from_numpy(array).cuda(), checksum)
        _CONTENT[(key, nbytes)] = entry
    return entry


def _view(address, nbytes):
    return convert_to_torch_tensor(TensorWrapper(int(address), torch.int64, [nbytes // 8]))


def _plain(value):
    """Tuples to lists, enums to names, numpy scalars to Python ones."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value) if isinstance(value, (set, frozenset)) else value
        return [_plain(item) for item in items]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"cannot record {type(value).__name__}: {value!r}")


def _stats4(stats):
    return [
        int(stats.alloc_total_blocks),
        int(stats.alloc_new_blocks),
        int(stats.reused_blocks),
        int(stats.missed_blocks),
    ]


def _event(event):
    data = event.data
    kind = type(data).__name__
    if kind == "KVCacheCreatedData":
        body = ["created", [int(v) for v in data.num_blocks_per_cache_level]]
    elif kind == "KVCacheStoredData":
        body = [
            "stored",
            data.parent_hash,
            [
                [b.block_hash, int(b.cache_level), int(b.priority), len(b.tokens), b.cache_salt]
                for b in data.blocks
            ],
        ]
    elif kind == "KVCacheRemovedData":
        body = ["removed", list(data.block_hashes)]
    elif kind == "KVCacheUpdatedData":
        level = (
            None
            if data.cache_level is None
            else [data.cache_level.old_value, data.cache_level.new_value]
        )
        priority = (
            None if data.priority is None else [data.priority.old_value, data.priority.new_value]
        )
        body = ["updated", data.block_hash, level, priority]
    else:
        raise TypeError(kind)
    return [int(event.event_id), event.layer_group_id, int(event.window_size), body]


class Request:
    def __init__(self, name, tokens, request_id):
        self.name, self.tokens, self.id = name, list(tokens), request_id
        self.cache = None
        self.stream = None
        self.prompt_len = None
        # (buffer index, block ordinal or "slot", beam) -> content key: the pages whose bytes the script defined
        self.content = {}


class World:
    """One native manager, the requests of the script, and the record of every step."""

    def __init__(self, sc: Scenario, variant: str, disk_path: str):
        self.sc, self.variant = sc, variant
        self.layout = LAYOUTS[sc.layout]
        self.trace = []
        self.requests = {}
        self.docs = {}  # name -> tokens of every prompt some request committed
        self.manager = None
        self.events = None
        self.next_id = 1
        self.scope = kv.ReuseScope(lora_id=None)
        self.construct_error = None
        self.facts = {}
        try:
            self.config, self.bufs = _build_config(sc, variant, disk_path)
            self.events = kv.KVCacheEventManager(max_kv_event_entries=1 << 16)
            self.manager = kv.KVCacheManager(self.config, self.events)
        except API_ERRORS as exc:
            self.construct_error = _error(exc)
            self.trace.append({"step": "construct", "result": self.construct_error, "obs": {}})
            return
        m = self.manager
        self.nlevels = len(self.config.cache_tiers)
        self.lc_of = [int(m.get_buffer_group_id(buf.layer, buf.role)) for buf in self.bufs]
        self.lcs = sorted(set(self.lc_of))
        self.kind_of_lc = {lc: self.bufs[self.lc_of.index(lc)].kind for lc in self.lcs}
        self.policy_of_lc = {lc: self.bufs[self.lc_of.index(lc)].policy for lc in self.lcs}
        self.facts = {
            "has_level_table": bool(m.has_level_table),
            "async_disk_io": bool(intro.async_disk_io_enabled()),
            "layer_group_of_buffer": {
                f"{buf.layer}/{buf.role}": self.lc_of[index] for index, buf in enumerate(self.bufs)
            },
        }
        self.trace.append({"step": "construct", "result": "ok", "obs": self.observe()})

    # ------------------------------------------------------------------------------------------------ addresses
    def _pages(self, request, index, slots):
        """Addresses of the pages of buffer ``index`` for the request's slots (BAD_PAGE_INDEX stays None)."""
        buf, lc, m, c = self.bufs[index], self.lc_of[index], self.manager, request.cache
        mode = SHARED if c.supports_index_mode(SHARED, lc) else PER_LAYER
        pool = int(m.get_mem_pool_base_address(buf.layer, buf.role, mode))
        stride = int(m.get_page_stride(buf.layer, buf.role))
        converter = m.get_page_index_converter(buf.layer, buf.role)
        pages = list(
            converter(
                [int(slot) for slot in slots],
                mode,
                c.get_swa_scratch_range(lc) or None,
                c.get_scratch_slots(lc),
            )
        )
        return [
            None if int(slot) < 0 else pool + stride * int(page) for slot, page in zip(slots, pages)
        ]

    def _write_blocks(self, request, blocks):
        c = request.cache
        with torch.cuda.stream(request.stream):
            for index, buf in enumerate(self.bufs):
                if buf.kind != "attn" or buf.sparse:
                    continue
                for beam in range(int(c.beam_width)):
                    base = [int(v) for v in c.get_base_page_indices(self.lc_of[index], beam)]
                    addresses = self._pages(request, index, base)
                    for block in blocks:
                        if block >= len(base) or addresses[block] is None:
                            continue
                        key = ("block", request.tokens[block * TOK], index, beam)
                        _view(addresses[block], buf.size).copy_(_content(key, buf.size)[0])
                        request.content[(index, block, beam)] = key
        request.stream.synchronize()

    def _write_slots(self, request, kinds, key_of, slot=None):
        """Write the one-page-per-request buffers (SSM state, regions) of the request."""
        c = request.cache
        with torch.cuda.stream(request.stream):
            for index, buf in enumerate(self.bufs):
                if buf.kind not in kinds:
                    continue
                for beam in range(int(c.beam_width)):
                    target = (
                        int(c.get_ssm_block_base_index(self.lc_of[index], beam))
                        if slot is None
                        else slot
                    )
                    if target < 0:
                        continue
                    key = key_of(index, beam)
                    _view(self._pages(request, index, [target])[0], buf.size).copy_(
                        _content(key, buf.size)[0]
                    )
                    if slot is None:
                        request.content[(index, "slot", beam)] = key
        request.stream.synchronize()

    def _bytes(self, request):
        """Checksum of every locked page whose bytes the script defined: {buffer/block/beam: [checksum, ok]}."""
        c = request.cache
        base, sums, labels, expected = {}, [], [], []
        for (index, block, beam), key in request.content.items():
            buf, lc = self.bufs[index], self.lc_of[index]
            if beam >= int(c.beam_width):
                continue
            if block == "slot":
                slot = int(c.get_ssm_block_base_index(lc, beam))
                address = None if slot < 0 else self._pages(request, index, [slot])[0]
            else:
                if (index, beam) not in base:
                    slots = [int(v) for v in c.get_base_page_indices(lc, beam)]
                    base[(index, beam)] = self._pages(request, index, slots)
                addresses = base[(index, beam)]
                address = addresses[block] if block < len(addresses) else None
            if address is None:
                continue
            words = buf.size // 8
            sums.append((_view(address, buf.size) * _weights()[:words]).sum())
            labels.append(f"{buf.layer}/{buf.role}/{block}/{beam}")
            expected.append(_content(key, buf.size)[1])
        if not sums:
            return {}
        values = torch.stack(sums).cpu().tolist()
        return {
            label: [value, value == want] for label, value, want in zip(labels, values, expected)
        }

    # ------------------------------------------------------------------------------------------------ observation
    def _request(self, request):
        c = request.cache
        active = bool(c.is_active)
        pages_by_level, unscheduled = intro.active_page_stats(c)
        out = {
            "status": c.status.name,
            "capacity": int(c.capacity),
            "history_length": int(c.history_length),
            "num_blocks": int(c.num_blocks),
            "num_committed_tokens": int(c.num_committed_tokens),
            "num_committed_blocks": int(c.num_committed_blocks),
            "beam_width": int(c.beam_width),
            "cached_tokens_by_level": [int(v) for v in c.cached_tokens_by_level],
            "last_cached_token_level": c._get_last_cached_token_level(),
            "page_storage_version": int(c.page_storage_version),
            "has_scratch_slots": bool(c.has_scratch_slots),
            "pending_ssm_snapshot_slot": c.pending_ssm_snapshot_slot,
            "commit_allowed": bool(intro.is_commit_allowed(c)),
            "pending_stats": _stats4(c.commit_pending_stats()),
            "pages_by_level": [int(v) for v in pages_by_level],
            "unscheduled_evictable_pages_by_level": [int(v) for v in unscheduled],
            "reuse_status": [
                [
                    int(s.group_id),
                    s.policy.name,
                    int(s.endpoint),
                    bool(s.complete),
                    [list(r) for r in s.coverage],
                    [list(r) for r in s.endpoint_ranges],
                ]
                for s in c.reuse_status
            ],
            "layer_groups": {},
        }
        for lc in self.lcs:
            group = {"supports_shared_index": c.supports_index_mode(SHARED, lc)}
            for beam in range(int(c.beam_width)):
                base = [int(v) for v in c.get_base_page_indices(lc, beam)]
                aggregated = [int(v) for v in c.get_aggregated_page_indices(lc, beam)]
                # the slot numbers, and apart from them which blocks have a page at all
                group[f"base_beam{beam}"] = base
                group[f"aggregated_beam{beam}"] = aggregated
                group[f"locked_at_level_0_beam{beam}"] = [v >= 0 for v in base]
                group[f"has_page_beam{beam}"] = [v >= 0 for v in aggregated]
                group[f"priorities_beam{beam}"] = [int(v) for v in c.get_page_priorities(lc, beam)]
                group[f"in_place_beam{beam}"] = [
                    int(v) for v in c.get_in_place_page_indices(lc, beam)
                ]
                if active:
                    group[f"slot_beam{beam}"] = int(c.get_ssm_block_base_index(lc, beam))
            if active:
                scratch = c.get_swa_scratch_range(lc)
                group["scratch_range"] = [int(scratch.beg), int(scratch.end)]
            group["scratch_slots"] = [int(v) for v in c.get_scratch_slots(lc)]
            out["layer_groups"][str(lc)] = group
        if active:
            out["bytes"] = self._bytes(request)
        return out

    def _level(self, level):
        m = self.manager
        return {
            "quota": int(m.get_quota(level)),
            "tier": m.cache_tier_list[level].name,
            "precision": m.cache_precision(level).name,
            "device": bool(m.is_device_level(level)),
            "successor": m.eviction_successor(level),
            "migration_op_from": [m.migration_op(dst, level).name for dst in range(self.nlevels)],
            "can_migrate_from": [bool(m.can_migrate(dst, level)) for dst in range(self.nlevels)],
            "holds": [bool(m.holds_layer_group(level, lc)) for lc in self.lcs],
            "pool_groups": [list(group) for group in intro.level_pool_groups(m, level)],
            "pool_group_of_layer_group": [
                int(v) for v in m.get_life_cycle_pool_group_indices(level)
            ],
            "utilization": [float(v) for v in intro.storage_utilization(m, level)],
            "bytes_by_medium": {
                tier.name: int(m.get_num_bytes(level, tier))
                for tier in (kv.CacheTier.GPU_MEM, kv.CacheTier.HOST_MEM, kv.CacheTier.DISK)
            },
            "stats": [
                {
                    "slot_sizes": [int(v) for v in s.slot_sizes],
                    "total": int(s.total),
                    "free": int(s.free),
                    "evictable": int(s.evictable),
                    "retained_copies": int(s.retained_copies),
                    "available": int(s.available),
                    "unavailable": int(s.unavailable),
                    "restored_blocks": int(s.restored_blocks),
                    "evicted_blocks": int(s.evicted_blocks),
                    "capacity_dropped_blocks": int(s.capacity_dropped_blocks),
                    "priority_dropped_blocks": int(s.priority_dropped_blocks),
                }
                for s in m.get_storage_statistics(level)
            ],
        }

    def _manager_facts(self):
        m = self.manager
        return {
            "tiers": [tier.name for tier in m.cache_tier_list],
            "read_in_place_level": m.read_in_place_level,
            "read_in_place_layer_groups": [
                bool(m.is_read_in_place_layer_group(lc)) for lc in self.lcs
            ],
            "buffer_grouping": [
                [[int(b.layer_id), str(b.role)] for b in group] for group in m.buffer_grouping
            ],
            "pool_groups_of_level_0": [
                [
                    int(d.pool_group_index),
                    int(d.num_slots),
                    [int(v) for v in d.slot_desc.slot_size_list],
                    [
                        [
                            int(p.pool_index),
                            int(p.slot_bytes),
                            p.storage_medium.name,
                            len(p.mapped_ranges),
                        ]
                        for p in d.pools
                    ],
                ]
                for d in m.pool_group_descs
            ],
            "longest_sequence_1": int(m.clamp_max_seq_len_for_mem(1, 1 << 20)),
            "longest_sequence_2": int(m.clamp_max_seq_len_for_mem(2, 1 << 20)),
            "supports_shared_index": [m.supports_index_mode(SHARED, lc) for lc in self.lcs],
            "max_scratch_slots": int(m.max_scratch_slots(16)),
            "sparse_backing_medium": None
            if m.sparse_backing_medium() is None
            else m.sparse_backing_medium().name,
            "gpu_ratio": [float(v) for v in intro.current_gpu_ratio(m)],
            "need_adjustment": bool(m.need_adjustment),
            "any_remote_level_failed": bool(m.any_remote_level_failed),
            "num_locality_domains": int(m.num_locality_domains),
            "flags": [
                bool(m.allow_seq_rebasing),
                bool(m.enable_partial_match),
                bool(m.enable_partial_commit),
                bool(m.commit_min_snapshot),
                int(m.num_layers),
                int(m.tokens_per_block),
            ],
        }

    def _counters(self):
        m = self.manager
        fields = kv._KV_CACHE_ITERATION_STATS_DELTA_FIELDS
        snapshot_fields = (
            "iter_snapshot_lookups",
            "iter_snapshot_hits",
            "iter_snapshot_misses",
            "iter_reused_tokens",
            "iter_unreused_tokens",
            "iter_aligned_snapshot_hits",
            "iter_unaligned_snapshot_hits",
        )
        return {
            "committed_stats": _stats4(m.get_committed_stats()),
            "iteration_stats": {
                str(int(lc)): {name: getattr(delta, name) for name in fields}
                for lc, delta in m.get_and_reset_iteration_stats().items()
            },
            "ssm_snapshot_iteration_stats": {
                str(int(lc)): {name: getattr(delta, name) for name in snapshot_fields}
                for lc, delta in m.get_and_reset_ssm_snapshot_iteration_stats().items()
            },
            "suspended_resumed": list(m.get_and_reset_iteration_suspend_resume_stats()),
            "disk_prefetch_blocks": int(m.get_and_reset_iteration_disk_prefetch_blocks()),
            "cached_tokens_by_level": [
                int(v) for v in m.get_and_reset_iteration_cached_tokens_by_level()
            ],
            "connector_cached_tokens": int(m.get_and_reset_iteration_connector_cached_tokens()),
            "reused_blocks_by_level": {
                str(int(lc)): [[int(v) for v in value.full], [int(v) for v in value.partial]]
                for lc, value in m.get_and_reset_iteration_reused_blocks_by_level().items()
            },
            "connector_reused_blocks": {
                str(int(lc)): int(v)
                for lc, v in m.get_and_reset_iteration_connector_reused_blocks().items()
            },
            "peak_slots_by_level": [
                [[int(p.available), int(p.unavailable), int(p.evictable)] for p in level]
                for level in m.get_and_reset_iteration_peak_block_stats_by_level()
            ],
            "pages_by_conversion": {name: int(v) for name, v in m.migration_op_pages().items()},
            "pages_by_conversion_of_layer_group": {
                str(lc): {name: int(v) for name, v in m.migration_op_pages(lc).items()}
                for lc in self.lcs
            },
            "device_level_moves": list(m.device_level_moves()),
            "disk_copies": {name: int(v) for name, v in intro.disk_copy_counters(m).items()},
            "all_tree_pages_droppable": bool(intro.all_tree_pages_droppable(m)),
            "dirty_stats_ids": sorted(int(v) for v in m.get_dirty_stats_kv_cache_ids()),
            "poison": kv.poison_reason(),
        }

    def _tree(self):
        m = self.manager
        out = {}
        for name, tokens in self.docs.items():
            entry = {"reusable_tokens": int(m.probe_reuse(self.scope, tokens))}
            for lc in self.lcs:
                matched, pages = intro.reuse_match_pages(
                    m, self.scope, tokens, lc, bool(m.enable_partial_match)
                )
                entry[f"layer_group_{lc}"] = {
                    "matched_tokens": int(matched),
                    "tokens_in_page": ["no page" if page is None else page[1] for page in pages],
                    "slots": [None if page is None else int(page[0]) for page in pages],
                }
            out[name] = entry
        return out

    def observe(self):
        torch.cuda.synchronize()
        requests = {
            name: self._request(request)
            for name, request in self.requests.items()
            if request.cache is not None
        }
        self.events.flush_iteration_events()
        return _plain(
            {
                "requests": requests,
                "levels": [self._level(level) for level in range(self.nlevels)],
                "manager": self._manager_facts(),
                "counters": self._counters(),
                "tree": self._tree(),
                "events": [_event(event) for event in self.events.get_latest_events(0)],
            }
        )

    def step(self, label, action):
        try:
            result = _plain(action())
        except API_ERRORS as exc:
            result = _error(exc)
        self.trace.append({"step": label, "result": result, "obs": self.observe()})
        return result

    # ------------------------------------------------------------------------------------------------ the calls
    @staticmethod
    def doc(index, blocks):
        return [1000 * (index + 1) + i for i in range(blocks * TOK)]

    def _active(self, name):
        request = self.requests[name]
        return request if request.cache is not None and bool(request.cache.is_active) else None

    def _suspended(self, name):
        request = self.requests[name]
        if request.cache is not None and request.cache.status.name == "SUSPENDED":
            return request
        return None

    def create(
        self, name, tokens, input_tokens=None, priority=None, prompt_len=None, backtrack=None
    ):
        request = Request(name, tokens, self.next_id)
        self.next_id += 1
        self.requests[name] = request
        request.prompt_len = prompt_len

        def action():
            kwargs = {}
            if priority is not None:
                kwargs["kv_cache_retention_config"] = KvCacheRetentionConfig(
                    [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, priority, None)]
                )
            if prompt_len is not None:
                kwargs["expected_prompt_length"] = prompt_len
            if backtrack is not None:
                kwargs["optional_reuse_max_backtrack"] = backtrack
            domains = int(self.manager.num_locality_domains)
            if domains > 1:
                kwargs["locality_domain_id"] = request.id % domains
            given = request.tokens if input_tokens is None else input_tokens
            request.cache = self.manager.create_kv_cache(self.scope, given, id=request.id, **kwargs)
            request.stream = torch.cuda.Stream()
            reused = int(request.cache.num_committed_tokens)
            # What the request reuses is what an earlier request with this prefix wrote.
            for index, buf in enumerate(self.bufs):
                if buf.sparse or buf.policy != REQUIRED:
                    continue
                if buf.kind == "attn":
                    for block in range((reused + TOK - 1) // TOK):
                        request.content[(index, block, 0)] = (
                            "block",
                            request.tokens[block * TOK],
                            index,
                            0,
                        )
                elif buf.kind == "ssm" and reused > 0:
                    request.content[(index, "slot", 0)] = (
                        "state",
                        request.tokens[reused - 1],
                        index,
                        0,
                    )
            return reused

        return self.step(f"create {name}", action)

    def resume(self, name, optional=False):
        def action():
            request = self._suspended(name)
            if request is None:
                return "skipped: not suspended"
            kwargs = {}
            if optional:
                groups = [lc for lc in self.lcs if self.policy_of_lc[lc] == OPTIONAL]
                if groups:
                    kwargs["optional_reuse_groups"] = groups
            ok = bool(request.cache.resume(request.stream.cuda_stream, **kwargs))
            request.stream.synchronize()
            return ok

        return self.step(
            f"resume {name}" + (" (with the OPTIONAL layer groups)" if optional else ""), action
        )

    def grow(self, name, blocks=None, more=None, write=True):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            c = request.cache
            target = int(c.num_blocks) + more if blocks is None else blocks
            ok = bool(c.resize(target * TOK))
            request.stream.synchronize()
            if ok and write:
                first = int(c.num_committed_tokens) // TOK
                self._write_blocks(request, range(first, target))
                if not any(
                    key[1] == "slot" and self.bufs[key[0]].kind == "region"
                    for key in request.content
                ):
                    self._write_slots(
                        request, ("region",), lambda index, beam: ("region", name, index, beam)
                    )
            return ok

        label = (
            f"grow {name} to {blocks} blocks"
            if blocks is not None
            else f"grow {name} by {more} blocks"
        )
        return self.step(label, action)

    def grow_until_refused(self, name, limit):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            c = request.cache
            blocks = int(c.num_blocks)
            # With SWA scratch reuse the capacity only grows from history == capacity: commit every block.
            commit_each = bool(self.manager.enable_swa_scratch_reuse)
            while blocks < limit and bool(c.resize((blocks + 1) * TOK)):
                blocks += 1
                request.stream.synchronize()
                self._write_blocks(request, [blocks - 1])
                if commit_each:
                    self.docs.setdefault(name, request.tokens)
                    c.commit(request.tokens[int(c.num_committed_tokens) : blocks * TOK])
            return blocks

        return self.step(f"grow {name} block by block until refused", action)

    def commit(self, name, upto=None, is_end=False, ssm_from_pending=False):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            c = request.cache
            done = int(c.num_committed_tokens)
            end = int(c.capacity) if upto is None else min(upto, int(c.capacity))
            if end <= done:
                return "skipped: nothing to commit"
            # the model is at the commit point: the SSM state is the one after the last committed token
            self._write_slots(
                request,
                ("ssm",),
                lambda index, beam: ("state", request.tokens[end - 1], index, beam),
            )
            self.docs.setdefault(name, request.tokens)
            c.commit(request.tokens[done:end], is_end=is_end, ssm_from_pending=ssm_from_pending)
            request.stream.synchronize()
            return int(c.num_committed_tokens)

        flags = (", is_end" if is_end else "") + (
            ", SSM snapshot from the pending page" if ssm_from_pending else ""
        )
        return self.step(
            f"commit {name} up to {'its capacity' if upto is None else upto} tokens{flags}", action
        )

    def suspend(self, name):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            request.cache.suspend()
            return None

        return self.step(f"suspend {name}", action)

    def close(self, name):
        def action():
            request = self.requests[name]
            if request.cache is None:
                return "skipped: closed"
            try:
                request.cache.close()
            finally:
                # the last reference: the native object goes away here (resize / adjust refuse a closed cache)
                request.cache = None
                request.stream = None
            return None

        return self.step(f"close {name}", action)

    def stop_committing(self, name):
        def action():
            request = self.requests[name]
            if request.cache is None:
                return "skipped: closed"
            request.cache.stop_committing()
            return None

        return self.step(f"stop committing {name}", action)

    def planned_drop(self, name):
        def action():
            request = self.requests[name]
            if request.cache is None:
                return "skipped: closed"
            handle = request.cache.plan_committed_block_drop()
            if handle is None:
                return "no plan"
            handle.drop()
            del handle
            return "dropped"

        return self.step(f"plan and apply the drop of the committed blocks of {name}", action)

    def set_history(self, name, tokens):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            request.cache.history_length = tokens
            return int(request.cache.history_length)

        return self.step(f"set the history of {name} to {tokens} tokens", action)

    def beams(self, name, width):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            c = request.cache
            before = int(c.beam_width)
            c.beam_width = width
            request.stream.synchronize()
            # a new beam starts as a copy of beam 0
            for (index, block, beam), key in list(request.content.items()):
                if beam == 0:
                    for new in range(before, width):
                        request.content[(index, block, new)] = key
            return int(c.beam_width)

        return self.step(f"set the beam width of {name} to {width}", action)

    def acquire_snapshot(self, name, point):
        def action():
            request = self._active(name)
            if request is None:
                return "skipped: not running"
            slot = request.cache.acquire_ssm_snapshot_slot()
            if slot is None:
                return None
            # the step writes the state at the snapshot point into the pending page
            self._write_slots(
                request,
                ("ssm",),
                lambda index, beam: ("state", request.tokens[point - 1], index, beam),
                slot=int(slot),
            )
            return int(slot)

        return self.step(f"reserve an SSM snapshot page for {name} at {point} tokens", action)

    def prefetch(self, name, target):
        def action():
            request = self._suspended(name)
            if request is None:
                return "skipped: not suspended"
            return bool(request.cache.prefetch(target))

        return self.step(f"prefetch {name} to level {target}", action)

    def prefetch_reuse(self, label, tokens, target):
        return self.step(
            f"prefetch_reuse {label} to level {target}",
            lambda: bool(self.manager.prefetch_reuse(self.scope, tokens, target)),
        )

    def quota(self, level):
        return int(self.manager.get_quota(level))

    def resize_level(self, level, quota, best_efforts=False, why=""):
        label = (
            f"resize level {level} to {quota} bytes"
            + (" (best efforts)" if best_efforts else "")
            + why
        )
        return self.step(label, lambda: bool(self.manager.resize(level, quota, best_efforts)))

    def call(self, label, action):
        return self.step(label, action)

    def fill_count(self):
        """Requests of BLOCKS blocks that overflow every level (counted in the first buffer's pool group)."""
        m = self.manager
        slots = 0
        for level in range(self.nlevels):
            pool_group = int(m.get_life_cycle_pool_group_indices(level)[self.lc_of[0]])
            slots += intro.level_pool_groups(m, level)[pool_group][0]
        return min(slots // BLOCKS + 4, 26)

    def shutdown(self):
        if self.manager is None:
            return
        for request in self.requests.values():
            if request.cache is not None:
                try:
                    request.cache.close()
                except API_ERRORS:
                    pass
                request.cache = None
        manager, self.manager = self.manager, None
        try:
            manager.clear_reusable_blocks()
        except API_ERRORS:
            pass
        try:
            manager.shutdown()
        finally:
            del manager
            if kv.num_live_managers() != 0:
                gc.collect()


def _error(exc):
    return {
        "raises": type(exc).__name__,
        "message": str(exc).splitlines()[0][:400] if str(exc) else "",
    }


# ----------------------------------------------------------------------------------------------------------------
# The script: one sequence for every layout
# ----------------------------------------------------------------------------------------------------------------
def run_script(w: World):
    if w.manager is None:
        return
    doc = w.doc
    has_ssm = any(buf.kind == "ssm" for buf in w.bufs)
    has_optional = any(buf.policy == OPTIONAL for buf in w.bufs)
    last = w.nlevels - 1

    # -- beams (layouts with partial commit off): a prompt of two blocks, three beams, one generated block
    if w.layout.get("beams"):
        t = doc(60, 4)
        w.create("beam", t, input_tokens=t[: 2 * TOK], prompt_len=2 * TOK)
        w.resume("beam")
        w.grow("beam", 2)
        w.commit("beam", 2 * TOK)
        w.grow("beam", 3)
        w.beams("beam", 3)
        w.grow("beam", 3)  # writes the generated block of every beam
        w.suspend("beam")
        w.resume("beam")
        w.commit("beam", 3 * TOK)
        w.beams("beam", 1)
        w.grow("beam", 4)
        w.commit("beam", 4 * TOK)
        w.close("beam")
        w.create("beam-reuse", t)
        w.resume("beam-reuse")
        w.close("beam-reuse")

    # -- allocate / write / commit (block by block, a partial block), suspend and resume, close
    d0 = doc(0, 6)
    w.create("r0", d0, input_tokens=d0[: 3 * TOK])
    w.resume("r0")
    w.grow("r0", 1)
    w.commit("r0", TOK)
    w.grow("r0", 3)
    w.commit("r0", 2 * TOK + 2)
    w.commit("r0", 3 * TOK)
    w.suspend("r0")
    w.resume("r0")
    w.grow("r0", 5)
    w.commit("r0", 5 * TOK)
    w.close("r0")

    # -- reuse of a prefix: a partial block; then the whole prompt
    t1 = d0[: 2 * TOK + 2] + doc(1, 3)[: 3 * TOK - 2]  # 5 blocks, the first 10 tokens are r0's
    w.create("r1", t1)
    w.resume("r1")
    w.grow("r1", 4)
    w.commit("r1", 4 * TOK)
    w.suspend("r1")  # stays suspended while the levels fill: its pages are held
    t2 = d0[: 5 * TOK] + doc(2, 1)
    w.create("r2", t2, backtrack=5 * TOK if has_optional else None)
    w.resume("r2", optional=has_optional)
    w.grow("r2", 6)
    w.commit("r2", 6 * TOK)
    w.close("r2")

    # -- two running requests compute the same prompt: the second commit finds the blocks in the tree
    t3 = doc(3, 2)
    w.create("x0", t3, input_tokens=[])
    w.create("x1", t3, input_tokens=[])
    w.resume("x0")
    w.resume("x1")
    w.grow("x0", 2)
    w.grow("x1", 2)
    w.commit("x0", 2 * TOK)
    w.commit("x1", 2 * TOK)
    w.close("x0")
    w.close("x1")

    # -- a finished request drops what it committed (the planned drop), then the prompt is asked for again
    t6 = doc(6, BLOCKS)
    w.create("pd", t6)
    w.resume("pd")
    w.grow("pd", BLOCKS)
    w.commit("pd", BLOCKS * TOK)
    w.stop_committing("pd")
    w.planned_drop("pd")
    w.close("pd")
    w.create("pd-again", t6)
    w.resume("pd-again")
    w.close("pd-again")

    # -- an SSM snapshot taken from a pending page, and its reuse
    if has_ssm:
        t4 = doc(4, 4)
        w.create("s0", t4, input_tokens=[])
        w.resume("s0")
        w.grow("s0", 4)
        w.acquire_snapshot("s0", 2 * TOK)
        w.set_history("s0", 2 * TOK)
        w.commit("s0", 2 * TOK, ssm_from_pending=True)
        w.commit("s0", 4 * TOK, is_end=True)
        w.close("s0")
        w.create("s1", t4[: 2 * TOK] + doc(5, 2))
        w.resume("s1")
        w.grow("s1", 4)
        w.commit("s1", 4 * TOK)
        w.close("s1")

    # -- many requests: level 0 fills, pages fall to the next levels, the last level drops
    fill = w.fill_count()
    priorities = w.sc.priorities
    for k in range(fill):
        name = f"f{k}"
        w.create(
            name,
            doc(10 + k, BLOCKS),
            priority=priorities[k % len(priorities)] if priorities else None,
        )
        w.resume(name)
        w.grow(name, BLOCKS)
        w.commit(name, BLOCKS * TOK)
        w.close(name)

    # -- what was pushed down comes back: the suspended request, then three of the prompts
    if w.nlevels > 2:
        w.prefetch("r1", w.nlevels - 2)
    w.resume("r1")
    w.grow("r1", 5)
    w.commit("r1", 5 * TOK)
    w.close("r1")
    for k in (0, fill // 2, fill - 1):
        name = f"again{k}"
        w.create(name, doc(10 + k, BLOCKS) + doc(40 + k, 1))
        w.resume(name)
        w.grow(name, BLOCKS + 1)
        w.commit(name, (BLOCKS + 1) * TOK)
        w.close(name)

    # -- goals that cannot be met
    w.create("held", doc(70, BLOCKS), input_tokens=[])
    w.resume("held")
    w.grow("held", BLOCKS)
    w.suspend("held")  # uncommitted pages of a suspended request
    w.create("big", doc(71, 80), input_tokens=[])
    w.resume("big")
    w.grow_until_refused("big", 64)
    w.grow("big", more=1)  # refused
    w.create("late", doc(72, BLOCKS), input_tokens=[])
    w.resume("late")  # level 0 is full of locked pages
    w.grow("late", 2)
    w.resume("held")  # its pages cannot come back
    w.resize_level(0, w.quota(0), why=" while requests are running")
    w.call("adjust() while requests are running", lambda: w.manager.adjust())
    w.call(
        "prefetch_reuse to a level that does not exist",
        lambda: bool(w.manager.prefetch_reuse(w.scope, doc(10, BLOCKS), w.nlevels)),
    )
    w.commit("big")
    w.suspend("big")
    w.resume("held")
    w.commit("held", BLOCKS * TOK)
    w.close("held")
    w.resume("late")
    w.grow("late", 2)
    w.commit("late", 2 * TOK)
    w.close("late")
    w.resume("big")
    w.close("big")

    # -- resize of every level: larger, smaller, back; a quota that cannot hold the minimum; best efforts
    for level in range(w.nlevels):
        quota = w.quota(level)
        w.resize_level(level, 2 * quota)
        w.resize_level(level, quota // 2)
        w.resize_level(level, quota)
    w.resize_level(0, 1)
    w.resize_level(0, w.quota(0), best_efforts=True)
    name = "after-resize"
    w.create(name, doc(10 + fill - 1, BLOCKS))
    w.resume(name)
    w.close(name)

    # -- prefetch of a prompt nobody runs: down to the last level, up to level 0
    w.prefetch_reuse("the last filling prompt", doc(10 + fill - 1, BLOCKS), last)
    w.prefetch_reuse("the last filling prompt", doc(10 + fill - 1, BLOCKS), 0)
    w.prefetch_reuse("the first filling prompt", doc(10, BLOCKS), 0)

    # -- the pool auto-tuner: force its precondition (two pool groups or more; the observation carries
    #    need_adjustment), then adjust() itself, called whatever the flag says
    if len(intro.current_gpu_ratio(w.manager)) >= 2:
        w.call(
            "force the rebalance precondition",
            lambda: intro.force_rebalance_precondition(w.manager),
        )
        w.call("adjust()", lambda: w.manager.adjust())
        name = "after-adjust"
        w.create(name, doc(10 + fill - 1, BLOCKS))
        w.resume(name)
        w.close(name)

    w.call("clear_reusable_blocks()", lambda: w.manager.clear_reusable_blocks())


# ----------------------------------------------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------------------------------------------
def _diff(a, b, path, out, limit=2000):
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append((f"{path}.{key}", "<absent>", b[key]))
            elif key not in b:
                out.append((f"{path}.{key}", a[key], "<absent>"))
            else:
                _diff(a[key], b[key], f"{path}.{key}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}.length", len(a), len(b)))
        for index, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{index}]", out, limit)
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))


def compare(trace_a, trace_b):
    """[(step index, step label, path, A, B)] for every entry that differs."""
    out = []
    for index, (a, b) in enumerate(zip(trace_a, trace_b)):
        if a["step"] != b["step"]:
            out.append((index, a["step"], "step", a["step"], b["step"]))
            break
        found = []
        _diff(a["result"], b["result"], "result", found)
        _diff(a["obs"], b["obs"], "obs", found)
        out.extend((index, a["step"], path, x, y) for path, x, y in found)
    if len(trace_a) != len(trace_b):
        out.append(
            (min(len(trace_a), len(trace_b)), "end", "number of steps", len(trace_a), len(trace_b))
        )
    return out


def kind_of(path):
    """A difference without the names and positions: 'obs.requests.*.layer_groups.*.base_beam*[*]'."""
    path = re.sub(r"\[\d+\]", "[*]", path)
    path = re.sub(r"^(obs\.(requests|tree))\.[^.]+", r"\1.*", path)
    path = re.sub(
        r"\.(layer_groups|iteration_stats|pages_by_conversion_of_layer_group|ssm_snapshot_iteration_stats"
        r"|reused_blocks_by_level|connector_reused_blocks)\.\d+",
        r".\1.*",
        path,
    )
    path = re.sub(r"(beam|layer_group_)\d+", r"\1*", path)
    path = re.sub(r"^(obs\.requests\.\*\.bytes)\..*$", r"\1.*", path)
    return path


def coverage(trace):
    """What a run exercised, from its own record."""
    out = {
        "steps": len(trace),
        "refused": [],  # calls that returned False or raised
        "skipped": 0,
        "reused_tokens_at_create": {},
        "pages_checked": 0,
        "pages_not_as_written": 0,
        "events": {"stored": 0, "updated": 0, "removed": 0, "created": 0},
        "moved_to_level": {},
        "poisoned": False,
    }
    final = None
    for entry in trace:
        result, obs = entry["result"], entry["obs"]
        if isinstance(result, dict) and "raises" in result:
            out["refused"].append(f"{entry['step']}: {result['raises']}: {result['message']}")
        elif result is False:
            out["refused"].append(f"{entry['step']}: False")
        elif isinstance(result, str) and result.startswith("skipped"):
            out["skipped"] += 1
        if entry["step"].startswith("create ") and isinstance(result, int):
            out["reused_tokens_at_create"][entry["step"][7:]] = result
        if not obs:
            continue
        final = obs
        for request in obs["requests"].values():
            for checksum, ok in request.get("bytes", {}).values():
                out["pages_checked"] += 1
                out["pages_not_as_written"] += 0 if ok else 1
        for _, _, _, body in obs["events"]:
            out["events"][body[0]] += 1
            if body[0] == "updated" and body[2] is not None:
                key = f"{body[2][0]}->{body[2][1]}"
                out["moved_to_level"][key] = out["moved_to_level"].get(key, 0) + 1
        out["poisoned"] = out["poisoned"] or obs["counters"]["poison"] is not None
    if final is not None:
        out["pages_by_conversion"] = final["counters"]["pages_by_conversion"]
        out["disk_copies"] = final["counters"]["disk_copies"]
        out["level_totals"] = [
            {
                name: sum(group[name] for group in level["stats"])
                for name in (
                    "total",
                    "evicted_blocks",
                    "restored_blocks",
                    "capacity_dropped_blocks",
                    "priority_dropped_blocks",
                )
            }
            for level in final["levels"]
        ]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------------------------------------------
ASYNC = (("num_io_threads", 2),)
WRITE_THROUGH = (("num_io_threads", 2), ("write_through", True))
KEEP_COPY = (("keep_copy_after_restore", True), ("num_io_threads", 2))
BOTH = (("keep_copy_after_restore", True), ("num_io_threads", 2), ("write_through", True))


def _scenarios():
    sync, later = [], []
    for layout in LAYOUTS:
        sync.append(Scenario(f"{layout}/gpu", layout, "gpu"))
        sync.append(Scenario(f"{layout}/gpu+host", layout, "gpu+host"))
        sync.append(Scenario(f"{layout}/gpu+host+disk", layout, "gpu+host+disk"))
        later.append(
            Scenario(
                f"{layout}/gpu+host+disk/write-through+kept-copies",
                layout,
                "gpu+host+disk",
                disk=BOTH,
            )
        )
    for layout in ("full", "window"):
        sync.append(Scenario(f"{layout}/gpu+disk", layout, "gpu+disk"))
        later.append(Scenario(f"{layout}/gpu+host+disk/async", layout, "gpu+host+disk", disk=ASYNC))
        later.append(
            Scenario(
                f"{layout}/gpu+host+disk/write-through", layout, "gpu+host+disk", disk=WRITE_THROUGH
            )
        )
        later.append(
            Scenario(f"{layout}/gpu+host+disk/kept-copies", layout, "gpu+host+disk", disk=KEEP_COPY)
        )
        later.append(
            Scenario(f"{layout}/gpu+disk/write-through+kept-copies", layout, "gpu+disk", disk=BOTH)
        )
    # pages below the offload priority are dropped when they leave the GPU instead of being offloaded
    threshold = (("cold_tier_offload_min_priority", 50),)
    for tiers in ("gpu+host", "gpu+host+disk"):
        sync.append(
            Scenario(
                f"window/{tiers}/offload-priority-50",
                "window",
                tiers,
                options=threshold,
                priorities=(10, 90, 60),
            )
        )
    sync.append(
        Scenario("window/gpu+host/priorities", "window", "gpu+host", priorities=(10, 90, 60))
    )
    # the sliding-window layer group holds no pages at level 1
    sync.append(
        Scenario(
            "window/gpu+host+disk/window-skips-level-1",
            "window",
            "gpu+host+disk",
            skip_window_at_level_1=True,
        )
    )
    # other configuration switches
    sync.append(Scenario("window/gpu+host/no-constraints", "window", "gpu+host", constraints=False))
    sync.append(
        Scenario(
            "full/gpu+host/no-partial-reuse",
            "full",
            "gpu+host",
            options=(("enable_partial_reuse", False),),
        )
    )
    sync.append(
        Scenario(
            "window/gpu+host/min-snapshot",
            "window",
            "gpu+host",
            options=(("commit_min_snapshot", True),),
        )
    )
    sync.append(
        Scenario(
            "window/gpu+host/resume-at-any-utilisation",
            "window",
            "gpu+host",
            options=(("max_util_for_resume", 1.0),),
        )
    )
    sync.append(
        Scenario(
            "window/gpu+host/no-stats", "window", "gpu+host", options=(("enable_stats", False),)
        )
    )
    sync.append(
        Scenario(
            "full/gpu+host/match-backoff", "full", "gpu+host", options=(("reuse_match_backoff", 2),)
        )
    )
    sync.append(
        Scenario("full/gpu+host/text-only", "full", "gpu+host", options=(("text_only", True),))
    )
    scratch = (("swa_scratch_reuse", kv.SwaScratchReuseConfig(max_rewind_len=0)),)
    sync.append(Scenario("window/gpu+host/scratch-reuse", "window", "gpu+host", options=scratch))
    sync.append(
        Scenario("sinks/gpu+host+disk/scratch-reuse", "sinks", "gpu+host+disk", options=scratch)
    )
    ratio = (("initial_pool_ratio", [0.75, 0.25]),)
    sync.append(Scenario("window/gpu+host/initial-pool-ratio", "window", "gpu+host", options=ratio))
    typical = kv.BatchDesc(kv_caches=[kv.KVCacheDesc(capacity=3 * TOK, history_length=0)] * 2)
    cold = kv.BatchDesc(kv_caches=[kv.KVCacheDesc(capacity=6 * TOK, history_length=5 * TOK)] * 2)
    sync.append(
        Scenario(
            "window/gpu+host/typical-step",
            "window",
            "gpu+host",
            options=(("typical_step", typical),),
        )
    )
    sync.append(
        Scenario(
            "window/gpu+host+disk/cold-typical-step",
            "window",
            "gpu+host+disk",
            options=(("cold_typical_step", cold), ("typical_step", typical)),
        )
    )
    sync.append(
        Scenario(
            "full/gpu+host/locality-domains",
            "full",
            "gpu+host",
            gpu=(("enable_locality_domains", True),),
        )
    )
    sync.append(
        Scenario("full/gpu+host/host-max-quota", "full", "gpu+host", host=(("max_quota", 8 * MIB),))
    )
    sync.append(
        Scenario(
            "sparse/gpu+host/host-sparse-quota",
            "sparse",
            "gpu+host",
            options=(("host_sparse_pool_quota", 4 * MIB),),
        )
    )
    # Scenarios with synchronous disk I/O first: the async disk I/O pool is process-wide once it is started.
    return sync + later


SCENARIOS = _scenarios()
RESULTS = []
AUTO_TUNER = (
    "need_adjustment is always False with a level table (kvCacheManager.cpp, KvCacheManager::needAdjustment: "
    "'no automatic rebalance with a level table'), so a caller that follows it never rebalances the pool groups"
)


# SLOT_NUMBERS_VARY: which free slot a new page gets depends on whether the CUDA work of the slot's previous page
# has finished (storage/core.cpp, SlotAllocator::allocate / takeFreeSlot / scrubEvents: a recycled slot is taken
# before a never-used one only when its ready event has completed). When one call evicts a page and takes a slot
# right away, that is a matter of timing, so slot numbers can differ between two runs of the same manager; and
# when a level is made smaller, the pages that have to leave are the ones in the slots that go away, so the
# number of pages moved or dropped by that resize can follow. Which blocks have a page, and the bytes, are
# recorded apart from the slot numbers.
MAX_RUNS = 10  # of each manager, when the first runs differ


def _known_differences(sc):
    """{difference kind: reason} for one scenario."""
    known = {}
    if LAYOUTS[sc.layout]["pool_groups"] >= 2:
        # the script forces the tuner's precondition only when level 0 has two pool groups or more
        known["obs.manager.need_adjustment"] = AUTO_TUNER
    return known


def _run(sc, variant):
    disk_path = tempfile.mkdtemp(prefix="level-table-equivalence-disk-")
    world = World(sc, variant, disk_path)
    try:
        run_script(world)
    finally:
        world.shutdown()
        shutil.rmtree(disk_path, ignore_errors=True)
    poison = kv.take_poison()
    return world, poison


@pytest.mark.parametrize("sc", SCENARIOS, ids=[sc.name for sc in SCENARIOS])
def test_all_high_level_table_equals_no_level_table(sc, tmp_path_factory, request):
    _CONTENT.clear()
    write_all_traces = request.config.option.basetemp is not None
    out_dir = tmp_path_factory.getbasetemp() / "level_table_equivalence"
    out_dir.mkdir(exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.+-]", "_", sc.name)
    known = _known_differences(sc)

    def unexpected_in(found):
        return [difference for difference in found if kind_of(difference[2]) not in known]

    worlds = {}
    for variant in ("A", "B"):
        worlds[variant], poison = _run(sc, variant)
        assert poison is None, f"{sc.name} {variant}: the manager was poisoned: {poison}"
    a, b = worlds["A"], worlds["B"]
    assert a.facts.get("has_level_table") is False or a.construct_error is not None
    assert b.facts.get("has_level_table") is True or b.construct_error is not None
    traces = {"A": [a.trace], "B": [b.trace]}
    first = compare(a.trace, b.trace)
    pair, differences = (0, 0), first
    if unexpected_in(first):
        # The first run of A and the first run of B differ in something that is not known. Slot numbers depend on
        # timing (SLOT_NUMBERS_VARY), so each manager is run again, alternating, until one run of A and one run
        # of B agree in EVERY entry apart from the known differences. Without such a pair the differences of
        # the first runs stand.
        pair = None
        while pair is None and len(traces["A"]) < MAX_RUNS:
            # B first in every other round, so that the two managers do not keep the same place in the sequence
            for variant in ("B", "A") if len(traces["A"]) % 2 else ("A", "B"):
                again, poison = _run(sc, variant)
                assert poison is None, f"{sc.name} {variant}: the manager was poisoned: {poison}"
                traces[variant].append(again.trace)
            last = len(traces["A"]) - 1
            candidates = [(i, last) for i in range(last + 1)] + [(last, j) for j in range(last)]
            for i, j in candidates:
                found = compare(traces["A"][i], traces["B"][j])
                if not unexpected_in(found):
                    pair, differences = (i, j), found
                    break
    varies = {
        variant: sum(1 for trace in traces[variant][1:] if compare(traces[variant][0], trace))
        for variant in ("A", "B")
    }
    kinds = {}
    for index, label, path, x, y in differences:
        kinds.setdefault(kind_of(path), []).append((index, label, path, x, y))
    timing = {}
    if pair != (0, 0):
        for index, label, path, x, y in unexpected_in(first):
            timing.setdefault(kind_of(path), []).append((index, label, path, x, y))
    result = {
        "scenario": sc.name,
        "facts": {"A": a.facts, "B": b.facts},
        "coverage": coverage(a.trace),
        # the differences between the run of A and the run of B named in "identical_runs" (the first runs when
        # no such pair was found)
        "differences": {
            kind: {"count": len(items), "first": [list(item) for item in items[:5]]}
            for kind, items in kinds.items()
        },
        "runs_of_each_manager": len(traces["A"]),
        # [run of A, run of B] that agree in every entry apart from the known differences; None: no such pair
        "identical_runs": None if pair is None else list(pair),
        # later runs of the same manager whose record is not identical to its first run
        "later_runs_that_differ_from_the_first": varies,
        # what the FIRST runs of A and B differed in, when a later pair of runs agreed: these entries differ from
        # run to run of one manager
        "entries_that_vary_from_run_to_run": {
            kind: {"count": len(items), "first": [list(item) for item in items[:3]]}
            for kind, items in timing.items()
        },
    }
    RESULTS.append(result)
    cover = result["coverage"]
    say(
        f"\n[{sc.name}] steps {cover['steps']}, refused {len(cover['refused'])}, skipped {cover['skipped']}, "
        f"pages checked {cover['pages_checked']} (not as written: {cover['pages_not_as_written']}), "
        f"events {cover['events']}, moves {cover['moved_to_level']}, conversions {cover.get('pages_by_conversion')}; "
        f"differences {sum(len(v) for v in kinds.values())} in {len(kinds)} kinds; runs of each manager "
        f"{len(traces['A'])}, identical runs (A, B) {pair}, later runs that differ from the first {varies}"
    )
    for kind, items in kinds.items():
        index, label, path, x, y = items[0]
        say(
            f"    DIFFERENCE {kind} x{len(items)}; first at step {index} '{label}': {path}: A={x!r} B={y!r}"[
                :700
            ]
        )
    for kind, items in timing.items():
        index, label, path, x, y = items[0]
        say(
            f"    varies from run to run: {kind} x{len(items)}; first at step {index} '{label}': {path}: "
            f"first run of A {x!r}, first run of B {y!r}"[:700]
        )
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1))
    if write_all_traces or set(kinds) != set(known):
        chosen = {"A": [0], "B": [0]}
        if pair not in (None, (0, 0)):
            chosen["A"].append(pair[0])
            chosen["B"].append(pair[1])
        for variant in ("A", "B"):
            for run in sorted(set(chosen[variant])):
                suffix = "" if run == 0 else f"-run{run}"
                with gzip.open(out_dir / f"{tag}.trace-{variant}{suffix}.json.gz", "wt") as stream:
                    json.dump(traces[variant][run], stream)
    unexpected = sorted(set(kinds) - set(known))
    gone = sorted(set(known) - set(kinds))
    assert not unexpected, (
        f"{sc.name}: A and B differ in {unexpected} (no run of A agreed with a run of B in "
        f"{len(traces['A'])} runs of each)"
    )
    assert not gone, f"{sc.name}: a known difference no longer shows, A and B agree: {gone}"
    assert cover["poisoned"] is False
    assert cover["pages_not_as_written"] == 0


def test_pool_auto_tuner_follows_need_adjustment_only_without_a_level_table():
    """The one behaviour that differs: the caller's rule "adjust() when need_adjustment".

    Without a level table the flag rises and the pool groups of level 0 are resized; with a level table of HIGH
    levels the flag never rises and the pool groups keep their sizes. adjust() itself works in both. The
    executor follows the flag only with ``kv_cache_config.enable_kv_pool_rebalance`` (off by default), so this
    is what such a deployment would lose.
    """
    tuner = kv.PoolRebalanceConfig(
        min_sampled_kv_caches=1,
        cooldown_secs=0.0,
        target_ratio_update_interval=1,
        ratio_tolerance=0.05,
        moving_average_decay=0.5,
    )
    sc = Scenario("auto-tuner", "window", "gpu+host", options=(("pool_rebalance", tuner),))
    outcome = {}
    for variant in ("A", "B"):
        disk_path = tempfile.mkdtemp(prefix="level-table-equivalence-disk-")
        world = World(sc, variant, disk_path)
        try:

            def slots():
                return [group[0] for group in intro.level_pool_groups(world.manager, 0)]

            start, natural = slots(), 0
            # Requests much longer than the sliding window, computed block by block; after each one the caller's
            # rule. The full-history pool group fills, the window one stays nearly empty.
            for k in range(8):
                name, blocks = f"q{k}", 6
                world.create(name, world.doc(10 + k, blocks))
                world.resume(name)
                for block in range(1, blocks + 1):
                    world.grow(name, block)
                    world.commit(name, block * TOK)
                world.close(name)
                if world.manager.need_adjustment:
                    natural += 1
                    world.call(
                        "adjust() because need_adjustment is set", lambda: world.manager.adjust()
                    )
            after_requests = slots()
            intro.force_rebalance_precondition(world.manager)
            flag = bool(world.manager.need_adjustment)
            if flag:
                world.call(
                    "adjust() because need_adjustment is set", lambda: world.manager.adjust()
                )
            after_forcing = slots()
            world.call("adjust()", lambda: world.manager.adjust())
            outcome[variant] = {
                "slots_of_level_0_at_start": start,
                "times_need_adjustment_rose_by_itself": natural,
                "slots_after_the_requests": after_requests,
                "need_adjustment_after_forcing_the_precondition": flag,
                "slots_after_the_callers_rule": after_forcing,
                "slots_after_an_explicit_adjust": slots(),
            }
        finally:
            world.shutdown()
            shutil.rmtree(disk_path, ignore_errors=True)
        assert kv.take_poison() is None
    say("\nAUTO-TUNER (layout window, gpu+host): " + json.dumps(outcome, indent=1))
    RESULTS.append({"scenario": "auto-tuner", "outcome": outcome})
    a, b = outcome["A"], outcome["B"]
    # (in run uni-eq5 the flag also rose by itself in A, after the first long request, and never in B)
    assert a["need_adjustment_after_forcing_the_precondition"] is True
    assert b["need_adjustment_after_forcing_the_precondition"] is False
    assert a["slots_after_the_callers_rule"] != a["slots_of_level_0_at_start"], (
        "A: the caller's rule resized nothing"
    )
    assert b["slots_after_the_callers_rule"] == b["slots_of_level_0_at_start"], (
        "B: the pool groups were resized"
    )
    assert b["times_need_adjustment_rose_by_itself"] == 0
    # adjust() itself is not switched off by the level table
    assert b["slots_after_an_explicit_adjust"] != b["slots_of_level_0_at_start"]
    if a["times_need_adjustment_rose_by_itself"] == 0:
        assert b["slots_after_an_explicit_adjust"] == a["slots_after_the_callers_rule"]


# ----------------------------------------------------------------------------------------------------------------
# What a precision list refuses
# ----------------------------------------------------------------------------------------------------------------
def test_configurations_an_all_high_list_refuses(tmp_path_factory):
    """Configurations the manager builds without a list and refuses with a list of HIGH levels: the messages."""
    layers = [
        kv.AttentionLayerConfig(layer_id=0, buffers=[kv.BufferConfig(role="key", size=256 * K)])
    ]
    disk_path = str(tmp_path_factory.mktemp("disk"))
    rendezvous = str(tmp_path_factory.mktemp("rendezvous"))

    def gpu():
        return kv.GpuCacheTierConfig(quota=2 * MIB)

    def host():
        return kv.HostCacheTierConfig(quota=2 * MIB)

    def disk():
        return kv.DiskCacheTierConfig(quota=2 * MIB, path=disk_path)

    def remote():
        return kv.RemoteCacheTierConfig(quota=2 * MIB, path=rendezvous)

    def attempt(tiers, with_list, codec=False, build=True, **kwargs):
        """'built', or the error."""
        try:
            if with_list:
                kwargs["cache_tier_precisions"] = [HIGH] * len(tiers)
            config = kv.KVCacheManagerConfig(
                tokens_per_block=TOK, cache_tiers=tiers, layers=layers, **kwargs
            )
            if not build:
                return "configuration accepted (manager not built)"
            manager = kv.KVCacheManager(
                config, None, kv.create_default_kv_cache_cold_page_codec() if codec else None
            )
            manager.shutdown()
            return "built"
        except API_ERRORS as exc:
            return f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

    cases = {
        "gpu, host, host": lambda with_list: attempt([gpu(), host(), host()], with_list),
        "gpu, gpu": lambda with_list: attempt([gpu(), gpu()], with_list),
        "gpu, gpu, host": lambda with_list: attempt([gpu(), gpu(), host()], with_list),
        "gpu, disk, host": lambda with_list: attempt([gpu(), disk(), host()], with_list),
        "gpu, disk, disk": lambda with_list: attempt([gpu(), disk(), disk()], with_list),
        "gpu, host, disk, disk": lambda with_list: attempt(
            [gpu(), host(), disk(), disk()], with_list
        ),
        "gpu, remote (configuration only: no donor here)": lambda with_list: attempt(
            [gpu(), remote()], with_list, build=False
        ),
        "gpu, host, remote (configuration only)": lambda with_list: attempt(
            [gpu(), host(), remote()], with_list, build=False
        ),
        "gpu, host with the default lossless codec passed explicitly": lambda with_list: attempt(
            [gpu(), host()], with_list, codec=True
        ),
        "gpu only with the default lossless codec passed explicitly": lambda with_list: attempt(
            [gpu()], with_list, codec=True
        ),
        "gpu, host (the reference: both build)": lambda with_list: attempt(
            [gpu(), host()], with_list
        ),
        "gpu, disk (the reference: both build)": lambda with_list: attempt(
            [gpu(), disk()], with_list
        ),
    }
    table = {name: {"A": case(False), "B": case(True)} for name, case in cases.items()}
    say("\nCONFIGURATIONS: without a list (A) / with a list of HIGH levels (B)")
    for name, row in table.items():
        say(f"    {name}\n        A: {row['A']}\n        B: {row['B']}")
    out_dir = tmp_path_factory.getbasetemp() / "level_table_equivalence"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "refusals.json").write_text(json.dumps(table, indent=1))
    assert kv.take_poison() is None
    refused = {name for name, row in table.items() if row["A"] != row["B"]}
    assert refused == {
        "gpu, host, host",
        "gpu, gpu",
        "gpu, gpu, host",
        "gpu, disk, host",
        "gpu, disk, disk",
        "gpu, host, disk, disk",
        "gpu, remote (configuration only: no donor here)",
        "gpu, host, remote (configuration only)",
        "gpu, host with the default lossless codec passed explicitly",
        "gpu only with the default lossless codec passed explicitly",
    }
    for name in refused:
        assert table[name]["A"] in ("built", "configuration accepted (manager not built)"), (
            name,
            table[name],
        )
        assert table[name]["B"].startswith("ValueError: "), (name, table[name])


def test_zz_summary(tmp_path_factory):
    """Writes the summary of the scenarios that ran before it (run the whole file)."""
    out_dir = tmp_path_factory.getbasetemp() / "level_table_equivalence"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(RESULTS, indent=1))
    say(f"\nSUMMARY of {len(RESULTS)} scenarios (files in {out_dir})")
    for result in RESULTS:
        if "coverage" not in result:
            continue
        cover = result["coverage"]
        totals = cover.get("level_totals", [])
        say(
            f"  {result['scenario']:58s} steps {cover['steps']:4d} differences {len(result['differences']):2d} "
            f"runs {result['runs_of_each_manager']} identical runs {result['identical_runs']} "
            f"| evicted/restored/dropped per level "
            + " ".join(
                f"{t['evicted_blocks']}/{t['restored_blocks']}/{t['capacity_dropped_blocks']}+{t['priority_dropped_blocks']}"
                for t in totals
            )
        )
