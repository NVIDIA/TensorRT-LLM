# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES costs per load, at a ctx load's real size (a benchmark, not a test).

A page-wait run spent ~9 ms more per load in the executor's resources phase, where the load is handed
over; this times each part of that hand-over on one GPU, uncontended: the page-storage snapshots of the request's
layer groups (C++, under the manager lock), the Python grouping of the load's pages and the coverage check, and, on
the loader side, queuing the snapshot's waits on a stream. Sizes: a ~120k-token request (3,750 blocks of
32 tokens) in a full-attention and a sliding-window group, a load listing ~4,500 pages. Writes BENCH_OUT (JSON).
"""

import json
import os
import statistics
import sys
import time

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
TPB = 32
BLOCKS = 3750
REPEATS = 60


def main(out_path):
    sys.path.insert(0, _TEST_DIR)
    import torch
    from cuda_test_utils import CachedCudaStream, init_cuda_once

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
        PageTransfer,
        RequestTransfers,
    )
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

    init_cuda_once()
    buf = 16 * 1024  # small pages: only the metadata is timed
    mgr = kv.KVCacheManager(
        kv.KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[kv.GpuCacheTierConfig(quota=4 * (BLOCKS + 64) * 4 * buf)],
            layers=[
                kv.AttentionLayerConfig(
                    layer_id=0,
                    buffers=[
                        kv.BufferConfig(role="key", size=buf),
                        kv.BufferConfig(role="value", size=buf),
                    ],
                    sliding_window_size=None,
                ),
                kv.AttentionLayerConfig(
                    layer_id=1,
                    buffers=[
                        kv.BufferConfig(role="key", size=buf),
                        kv.BufferConfig(role="value", size=buf),
                    ],
                    sliding_window_size=1024,
                ),
            ],
            enable_partial_reuse=False,
        )
    )
    groups = sorted({mgr.get_layer_group_id(0), mgr.get_layer_group_id(1)})
    holder = CachedCudaStream()
    stream = int(holder.handle)
    tokens = BLOCKS * TPB - 8
    cache = mgr.create_kv_cache(kv.ReuseScope(), None, expected_prompt_length=tokens)
    cache.cuda_stream = stream
    cache.stop_committing()
    assert cache.resume(stream)
    assert cache.resize(tokens + 8, tokens)
    pages = []
    for group in groups:
        for index in cache.get_aggregated_page_indices(group, valid_only=True):
            pages.append(PageTransfer(b"\x01" * 16, int(group), int(index)))
    transfers = RequestTransfers(7, pages)
    loader = torch.cuda.Stream()

    worker = W.MooncakeStoreConnectorWorker.__new__(W.MooncakeStoreConnectorWorker)
    worker._async_load_stagings = [object()]
    worker._rank = 0
    worker._load_lock = __import__("threading").Lock()
    worker._page_wait_fallbacks = __import__("collections").defaultdict(int)
    worker._page_ready_source = lambda request_id, layer_group_ids: {
        g: cache.get_page_storage_snapshot(g) for g in layer_group_ids
    }

    def timed(fn):
        samples = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            fn()
            samples.append(1e3 * (time.perf_counter() - t))
        return {"median_ms": statistics.median(samples), "max_ms": max(samples)}

    snaps = {}
    out = {
        "blocks_per_group": BLOCKS,
        "groups": len(groups),
        "pages_in_load": len(pages),
        "valid_per_group": {
            int(g): len(list(cache.get_aggregated_page_indices(g, valid_only=True))) for g in groups
        },
    }
    out["snapshots (C++)"] = timed(
        lambda: snaps.update({g: cache.get_page_storage_snapshot(g) for g in groups})
    )

    def group_pages():
        targets = {}
        for page in transfers.pages:
            targets.setdefault(page.layer_group_id, set()).add(page.page_index)
        return targets

    out["group the load's pages (Python)"] = timed(group_pages)
    targets = group_pages()
    out["base_page_indices + issubset (Python)"] = timed(
        lambda: all(targets[g].issubset(snaps[g].base_page_indices) for g in targets)
    )
    out["_page_waits end to end (executor thread)"] = timed(lambda: worker._page_waits(transfers))
    waits = worker._page_waits(transfers)
    assert isinstance(waits, W._PageWaits), worker._page_wait_fallbacks
    out["queue_on (loader thread, C++)"] = timed(lambda: waits.queue_on(int(loader.cuda_stream)))
    loader.synchronize()
    cache.close()
    holder.synchronize()
    mgr.shutdown()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def test_bench_page_waits_cost():
    out = main(os.environ.get("BENCH_OUT", "/out/page_waits_cost.json"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "page_waits_cost.json"), indent=1))
