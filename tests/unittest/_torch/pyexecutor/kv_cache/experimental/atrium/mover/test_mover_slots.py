"""Copy ranges between slot stores (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots.extents): stores without a stride take one broadcast per array,
and its rows and their order are those of the per-pool loop."""
import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots import SlotStore, extents, merge_runs


def test_extents_rows_are_pool_by_pool_one_range_per_run():
    dst = SlotStore("host", 0, {0: ((1 << 30, 16), (1 << 31, 48), (1 << 32, 8))}, {0: 1000}, "h")
    src = SlotStore("gpu", 0, {0: ((1 << 40, 16), (1 << 41, 48), (1 << 42, 8))}, {0: 1000}, "g")
    ds, ss = [9, 8, 7, 100, 3, 4], [22, 21, 20, 5, 50, 51]
    d0, s0, n = merge_runs(ds, ss)
    assert n.tolist() == [3, 1, 2]
    da, sa, nb = extents(dst, {0: ds}, src, {0: ss})
    want = [(db + b * int(x), sb + b * int(y), b * int(k))
            for (db, b), (sb, _) in zip(dst.groups[0], src.groups[0]) for x, y, k in zip(d0, s0, n)]
    assert list(zip(da.tolist(), sa.tolist(), nb.tolist())) == want and da.dtype == sa.dtype == nb.dtype == np.int64


def test_extents_with_a_stride_keep_one_range_per_block():
    """A side with a stride (a unified arena) is not on the fast path: one range per block, as before."""
    dst = SlotStore("host", 0, {0: ((1 << 30, 16), (1 << 31, 48))}, {0: 1000}, "h", stride={0: 64})
    src = SlotStore("gpu", 0, {0: ((1 << 40, 16), (1 << 41, 48))}, {0: 1000}, "g")
    da, sa, nb = extents(dst, {0: [1, 2]}, src, {0: [5, 6]})
    assert nb.tolist() == [16, 16, 48, 48]
    assert da.tolist() == [(1 << 30) + 64, (1 << 30) + 128, (1 << 31) + 64, (1 << 31) + 128]
