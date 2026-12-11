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
"""GPU loopback of the KV round trip return path copy path in one process.

The CTX rank on device 0 (destination pool), GEN ranks on the other devices (copy-engine batches straight
into the destination pages), the CUDA build of the engines, bitwise check.
"""

import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from return_path_fakes import (  # noqa: E402
    ROUND_TRIP_PKG,
    FakeCtxCore,
    FakeGenCore,
    cfg,
    make_request,
    pp4_tep4_layout,
    records,
    transport_return_path,
    wait_poll,
)

return_path_verify = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".return_path_verify")

# The engine is the prebuilt library of the installed package: on a GPU host a missing one fails loudly.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

FRAG = 8192
LPS = 4


@pytest.mark.parametrize(
    "kw",
    [dict(), dict(ce_batch=8), dict(ce_batch=4096)],
    ids=["batch256", "batch8", "batch4096"],
)
def test_gpu_loopback_bitwise(kw):
    ndev = torch.cuda.device_count()
    n_gen = 4
    n_blocks = 512
    gen_devs = [(1 + g) % ndev if ndev > 1 else 0 for g in range(n_gen)]
    ctx_dev = torch.device("cuda", 0)
    _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(
        1, 0, 0, 0, 0, frag=FRAG, layers_per_stage=LPS
    )
    gen_slots, ctx_slots = 2 * n_blocks, 2 * n_blocks
    ctx_pool = torch.zeros(ctx_slots * ctx_slot, dtype=torch.uint8, device=ctx_dev)
    g = torch.Generator(device="cpu").manual_seed(5)
    gen_pools = [
        torch.randint(0, 256, (gen_slots * gen_slot,), dtype=torch.uint8, generator=g).to(
            f"cuda:{d}"
        )
        for d in gen_devs
    ]
    torch.cuda.synchronize()
    ctx_core = FakeCtxCore(0)
    ctx = transport_return_path.ReturnPathTransport(
        "ctx",
        instance_name="ctx",
        instance_rank=0,
        device_id=0,
        config=cfg(**kw),
        pool_ranges=[(ctx_pool.data_ptr(), ctx_pool.numel())],
        identity=True,
    )
    ctx.bind(ctx_core, None)
    info = ctx.local_info()
    rng = np.random.default_rng(6)
    cp = rng.permutation(ctx_slots)[:n_blocks]
    gens, cores, ref = [], [], torch.zeros_like(ctx_pool)
    ctx_core.add_return(7, n_gen, n_blocks)
    for r in range(n_gen):
        gp = rng.permutation(gen_slots)[:n_blocks]
        src, dst, sizes, _o, _gs, _cs = pp4_tep4_layout(
            n_blocks,
            r,
            1,
            gen_pools[r].data_ptr(),
            ctx_pool.data_ptr(),
            frag=FRAG,
            layers_per_stage=LPS,
            gen_perm=gp,
            ctx_perm=cp,
        )
        ctx_core.metas[(7, r)] = (src, dst, sizes)
        si = torch.as_tensor((src - gen_pools[r].data_ptr()) // FRAG, dtype=torch.long)
        di = torch.as_tensor((dst - ctx_pool.data_ptr()) // FRAG, dtype=torch.long)
        ref.view(-1, FRAG)[di.to(ctx_dev)] = (
            gen_pools[r].view(-1, FRAG)[si.to(gen_pools[r].device)].to(ctx_dev)
        )
        core = FakeGenCore(r)
        t = transport_return_path.ReturnPathTransport(
            "gen",
            instance_name="gen",
            instance_rank=r,
            device_id=gen_devs[r],
            config=cfg(**kw),
            source_ranges=[(gen_pools[r].data_ptr(), gen_pools[r].numel())],
        )
        t.bind(None, core)
        t.connect_peer("ctx", 0, info)
        gens.append(t)
        cores.append(core)
    try:
        for r, t in enumerate(gens):
            t.gen_submit(make_request(7, r, n_blocks))
        res = wait_poll(ctx, 1, timeout=30)
        assert [(x[0], x[1]) for x in res] == [(7, records.CtxStatus.DONE)]
        torch.cuda.synchronize()
        assert torch.equal(ctx_pool, ref)
        for core in cores:
            assert core.wait(1)
            assert core.answers == [(7, 0, int(records.Answer.DONE))]
        st = gens[0].stats()
        assert st["gen_copy_failures"] == 0 and st["gen_in_doubt"] == 0
        assert ctx.stats()["ctx_plans"] == n_gen
    finally:
        for t in gens:
            t.shutdown()
        ctx.shutdown()


def test_gpu_content_hash_matches_the_host_hash():
    """The device hash (torch) gives the bits of the host reference (numpy) for the same bytes and keys."""
    dev = torch.cuda.device_count() - 1
    g = torch.Generator(device="cpu").manual_seed(8)
    host = torch.randint(0, 256, (1 << 20,), dtype=torch.uint8, generator=g)
    buf = host.to(f"cuda:{dev}")
    torch.cuda.synchronize(dev)
    rng = np.random.default_rng(8)
    starts = np.sort(rng.choice(np.arange(host.numel() // 64), size=64, replace=False)) * 64
    sizes = np.full(starts.size, 64, np.int64)
    sizes[::7] = 8
    groups = rng.integers(0, 5, size=starts.size)
    keys = buf.data_ptr() + starts
    want = return_path_verify.hash_pieces(host.data_ptr() + starts, keys, sizes, groups, 5, None)
    got = return_path_verify.hash_pieces(buf.data_ptr() + starts, keys, sizes, groups, 5, dev)
    assert np.array_equal(got, want)
    assert return_path_verify.device_has_room(dev)


def test_gpu_content_hash_without_device_room_is_hashed_on_the_host(monkeypatch):
    """A batch whose device temporaries do not fit is hashed from host copies, with the same bits.

    After an OutOfMemoryError, later batches of that device go to the host without trying the device again.
    """
    dev = torch.cuda.device_count() - 1
    g = torch.Generator(device="cpu").manual_seed(9)
    host = torch.randint(0, 256, (1 << 20,), dtype=torch.uint8, generator=g)
    buf = host.to(f"cuda:{dev}")
    torch.cuda.synchronize(dev)
    rng = np.random.default_rng(9)
    starts = np.sort(rng.choice(np.arange(host.numel() // 64), size=64, replace=False)) * 64
    sizes = np.full(starts.size, 64, np.int64)
    sizes[::5] = 16
    groups = rng.integers(0, 4, size=starts.size)
    keys = buf.data_ptr() + starts
    want = return_path_verify.hash_pieces(host.data_ptr() + starts, keys, sizes, groups, 4, None)
    calls = []

    def no_room(*args, **kwargs):
        calls.append(1)
        raise torch.cuda.OutOfMemoryError("no room for the hash temporaries")

    monkeypatch.setattr(return_path_verify, "_no_device_room", set())
    monkeypatch.setattr(return_path_verify, "_device_batch", no_room)
    assert return_path_verify.device_has_room(dev)
    got = return_path_verify.hash_pieces(buf.data_ptr() + starts, keys, sizes, groups, 4, dev)
    assert calls == [1] and np.array_equal(got, want)
    assert not return_path_verify.device_has_room(dev)
    again = return_path_verify.hash_pieces(buf.data_ptr() + starts, keys, sizes, groups, 4, dev)
    assert calls == [1] and np.array_equal(again, want)


@pytest.mark.parametrize("corrupt", [None, "first", "last"])
def test_gpu_content_check_catches_a_corrupted_landed_byte(corrupt):
    """VERIFY on the CUDA engines: a corrupted landed byte fails the return.

    One byte flipped in a landed CTX page after the engines reported the return (before the CTX hashes it)
    fails the return with ``verify_content``; an intact return is DONE. The first and the last prompt block
    are sampled (the READY is not early).
    """
    verify_blocks = 4  # TRTLLM_KV_ROUND_TRIP_VERIFY=sample
    ndev = torch.cuda.device_count()
    n_gen, n_blocks = 2, 64
    gen_devs = [(1 + g) % ndev if ndev > 1 else 0 for g in range(n_gen)]
    ctx_dev = torch.device("cuda", 0)
    _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(
        1, 0, 0, 0, 0, frag=FRAG, layers_per_stage=LPS, n_gen=n_gen
    )
    slots = 2 * n_blocks
    ctx_pool = torch.zeros(slots * ctx_slot, dtype=torch.uint8, device=ctx_dev)
    g = torch.Generator(device="cpu").manual_seed(11)
    gen_pools = [
        torch.randint(0, 256, (slots * gen_slot,), dtype=torch.uint8, generator=g).to(f"cuda:{d}")
        for d in gen_devs
    ]
    torch.cuda.synchronize()
    ctx_core = FakeCtxCore(0)
    ctx = transport_return_path.ReturnPathTransport(
        "ctx",
        instance_name="ctx",
        instance_rank=0,
        device_id=0,
        config=cfg(),
        pool_ranges=[(ctx_pool.data_ptr(), ctx_pool.numel())],
        identity=True,
        verify_blocks=verify_blocks,
    )
    ctx.bind(ctx_core, None)
    info = ctx.local_info()
    rng = np.random.default_rng(12)
    cp = rng.permutation(slots)[:n_blocks]
    ctx_core.add_return(9, n_gen, n_blocks)
    gens, cores, gps = [], [], []
    held = [(i * FRAG, (i + 1) * FRAG) for i in range(gen_slot // FRAG)]
    for r in range(n_gen):
        gp = rng.permutation(slots)[:n_blocks]
        gps.append(gp)
        src, dst, sizes, _o, _gs, _cs = pp4_tep4_layout(
            n_blocks,
            r,
            1,
            gen_pools[r].data_ptr(),
            ctx_pool.data_ptr(),
            frag=FRAG,
            layers_per_stage=LPS,
            n_gen=n_gen,
            gen_perm=gp,
            ctx_perm=cp,
        )
        ctx_core.metas[(9, r)] = (src, dst, sizes)
        core = FakeGenCore(r)
        t = transport_return_path.ReturnPathTransport(
            "gen",
            instance_name="gen",
            instance_rank=r,
            device_id=gen_devs[r],
            config=cfg(),
            source_ranges=[(gen_pools[r].data_ptr(), gen_pools[r].numel())],
            verify_blocks=verify_blocks,
        )
        base = gen_pools[r].data_ptr()
        t.set_content_layout(lambda base=base: [(base, gen_slot, gen_slot, held)])
        t.bind(None, core)
        t.connect_peer("ctx", 0, info)
        gens.append(t)
        cores.append(core)
    if corrupt:
        # Block 0 or the last block of GEN rank 1: its CTX page, head slice 1 of the stage's first layer K.
        page = cp[0] if corrupt == "first" else cp[n_blocks - 1]
        at = int(page) * ctx_slot + 1 * FRAG + 3
        orig = ctx.native_ctx.poll

        def poll():
            out = orig()
            if out:
                torch.cuda.synchronize(ctx_dev)
                ctx_pool[at] ^= 0x01
                torch.cuda.synchronize(ctx_dev)
            return out

        ctx.native_ctx.poll = poll
    try:
        for r, t in enumerate(gens):
            req = make_request(9, r, n_blocks)
            req.fa_page_indices = np.asarray(gps[r], np.int64)
            t.gen_submit(req)
        res = wait_poll(ctx, 1, timeout=30)
        st = ctx.stats()
        if corrupt:
            assert [(x[0], x[1], x[3]) for x in res] == [
                (9, records.CtxStatus.FAILED, "verify_content")
            ]
            assert st["verify_content_mismatch"] == 1
        else:
            assert [(x[0], x[1]) for x in res] == [(9, records.CtxStatus.DONE)]
            assert st.get("verify_content_mismatch", 0) == 0
        assert st["verify_content_flows"] == n_gen
        assert st.get("verify_content_errors", 0) == 0
        assert all(t.stats()["verify_content_sent"] == 1 for t in gens)
        for core in cores:
            assert core.wait(1)
    finally:
        for t in gens:
            t.shutdown()
        ctx.shutdown()
