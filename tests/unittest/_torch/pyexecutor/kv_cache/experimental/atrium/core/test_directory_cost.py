"""Per-request directory cost is O(runs + copies touched), not O(blocks): a turn on a 64k-block chain costs about
the same as a turn on a 256-block chain."""
import time

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import small_cfg, small_locs


def turn_cost(prefix_blocks, turns=200):
    cfg = small_cfg(gen_finish="spill")
    big = 10 ** 7
    d = Directory(cfg, small_locs(ctx_mib=big, gen_mib=big, host_mib=big))
    locs = d.states
    ctx, gen = locs[0].loc, locs[2].loc
    keys = list(range(prefix_blocks))
    nxt = 10 ** 9
    t = 0.0
    times = []
    for i in range(turns + 1):
        t0 = time.perf_counter()
        p = d.lookup(keys, t)
        lease = d.acquire(p, ctx, i, t)
        d.release(lease)
        d.publish_fa(keys, p.resume_blocks, len(keys), ctx, req=i, now=t)
        d.publish_snapshot(keys, len(keys), ctx, now=t)
        d.transfer_main(i, gen, t)
        for o in d.finish(i, t):
            if hasattr(o, "dst"):
                d.complete(o, t)
        if i:
            times.append(time.perf_counter() - t0)
        keys = keys + list(range(nxt, nxt + 4))  # 4 new blocks per turn
        nxt += 4
        t += 1.0
    times.sort()
    return times[len(times) // 2]


def test_turn_cost_independent_of_prefix_length():
    small = turn_cost(256)
    large = turn_cost(65536)
    assert large < 3 * small + 50e-6, (small, large)
    assert large < 1e-3  # well under a millisecond per request on any CPU
