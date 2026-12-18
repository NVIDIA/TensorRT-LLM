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
"""kv_pool/mover.py's per-GPU arena slices (`engine_slices`: a context-free allocation is forwarded
over NVLink by its NUMA node's first GPU only) on CPU, with engines as threads that each hold a CUDA driver stand-in
of their own (as separate processes would): the split of each node's planned share over the engines on it, the
`where` / `slice` round trips before the answer, every slice made in its engine's GPU context and assembled into one
arena whose segments name the GPU that made them, the nodes no engine is on made by the mover, the mover's page-cache
reclaim pass for each node before its engines' creates (reported with theirs in the arena's `made`), and an engine
that cannot make its slice refusing them all (below SHRINK_FLOOR of it)."""

__extra_import_path__ = ["."]

import ctypes
import os
import threading

import numpy as np
import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

xxhash = pytest.importorskip("xxhash")
pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import (  # noqa: E402
    GroupSpec,
    PoolLayout,
    RegionSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import Grains  # noqa: E402

MIB = 1 << 20
SEG = 4 * MIB  # 8 grains per segment here
FA = 0
DEVICES_BY_NUMA = {"0": [0, 1], "1": [2, 3]}


def fa_layout() -> PoolLayout:
    return PoolLayout(
        32,
        (
            GroupSpec(
                FA,
                None,
                (RegionSpec(MIB // 2, MIB // 2, "e4m3"), RegionSpec(MIB // 2, MIB // 2, "e4m3")),
            ),
        ),
    ).check()


def socket_path(name: str) -> str:
    return f"/tmp/kvps-{os.getpid()}-{name}.sock"


def engines(path, layout, drivers):
    """Fake engines, one per GPU of `drivers` ({device: its process's driver stand-in}), each attaching from its own
    thread (a MoverLink blocks until the mover answers). Returns ({device: link}, {device: error}, threads)."""
    links, errors = {}, {}

    def run(device):
        try:
            links[device] = km.MoverLink(
                path,
                fingerprint=layout.fingerprint(),
                rank=device,
                role="ctx",
                device=device,
                driver=drivers[device],
            )
        except Exception as exc:  # noqa: BLE001 - the test reads it
            errors[device] = exc

    threads = [threading.Thread(target=run, args=(d,), daemon=True) for d in drivers]
    for t in threads:
        t.start()
    return links, errors, threads


@pytest.fixture
def mover_driver(monkeypatch):
    """The mover's own driver stand-in (arena.CuMemDriver() wherever the mover makes or maps an arena)."""
    drv = FakeCuMemDriver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv)
    return drv


def config(numa_bytes):
    return {
        "machine": "m0",
        "arena": "cumem",
        "engine_slices": True,
        "segment_bytes": SEG,
        "numa_bytes": {str(n): b for n, b in numa_bytes.items()},
        "devices_by_numa": DEVICES_BY_NUMA,
    }


def test_each_numa_node_share_is_split_over_the_engines_on_it_and_numbered_by_bus_id():
    here = [
        {"device": 3, "numa": 1, "bus_id": "0000:41:00.0"},
        {"device": 0, "numa": 0, "bus_id": "0000:01:00.0"},
        {"device": 1, "numa": 0, "bus_id": "0000:02:00.0"},
        {"device": 2, "numa": 1, "bus_id": "0000:40:00.0"},
    ]
    requests, own = km.plan_slices({0: 5 * SEG, 1: 4 * SEG, 2: 2 * SEG}, here, SEG)
    # (engine, numa, segments, card): the first card on a node takes the remainder; no engine on node 2
    assert requests == [(1, 0, 3, 0), (2, 0, 2, 1), (3, 1, 2, 2), (0, 1, 2, 3)] and own == {
        2: 2 * SEG
    }
    no_bus = [{"device": 5, "numa": 0, "bus_id": None}, {"device": 4, "numa": 0, "bus_id": None}]
    assert km.plan_slices({0: 2 * SEG}, no_bus, SEG) == ([(1, 0, 1, 4), (0, 0, 1, 5)], {})


def test_engines_make_their_slices_in_their_own_gpu_context_and_get_back_one_arena(mover_driver):
    layout = fa_layout()
    path = socket_path("slices")
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    drivers = {d: FakeCuMemDriver() for d in range(4)}  # GPU d on NUMA d // 2
    links, errors, threads = engines(path, layout, drivers)
    arena = mover = view = None
    try:
        assert server.wait_attached(4, 30)[1] is False
        arena, _ = km._arena_from_config(config({0: 5 * SEG, 1: 4 * SEG}), "m0", server)
        desc = arena.describe()
        assert desc["slices"] == 4 and arena.segments(0) == 5 and arena.segments(1) == 4
        assert desc["forward"] == {
            0: [0, 0, 0, 1, 1],
            1: [2, 2, 3, 3],
        }  # every segment names the GPU that made it
        for d, drv in drivers.items():  # made in the engine's own GPU context, on its GPU's node
            assert {(c[2], c[4]) for c in drv.calls if c[0] == "create"} == {(d // 2, d)}
        assert not [
            c for c in mover_driver.calls if c[0] in ("use", "create")
        ]  # the mover made none, no context
        # one reclaim pass a node by the mover, for the node's whole plan, before any engine made its slice
        assert mover_driver.reclaims == [(0, 5 * SEG), (1, 4 * SEG)]
        for n in (0, 1):
            made = arena.made[n]
            assert (
                made["reclaim"][0]["by"] == "mover" and len(made["reclaim"]) == 1 + 2
            )  # + each engine's own pass
            assert (made["planned_bytes"], made["created_share"], made["shrunk"]) == (
                arena.nbytes(n),
                1.0,
                False,
            )
        mover = km.Mover(arena, layout, threads=1)
        assert server.start(mover) == 4
        for t in threads:
            t.join(30)
        assert (
            not errors
            and sorted(links) == [0, 1, 2, 3]
            and all(link.slice for link in links.values())
        )
        # engine 0 maps the machine's arena and writes a page into the segment engine 1 made; the mover signs it
        view = links[0].import_arena(cpu_access=True, driver=FakeCuMemDriver())
        page = (
            np.random.default_rng(3).integers(0, 0x7F, MIB, dtype=np.uint8).tobytes()
        )  # finite e4m3
        ctypes.memmove(view.address(Grains("m0", 0, 3, 0, 2)), page, MIB)
        assert ctypes.string_at(links[1].slice.address(Grains("m0", 0, 0, 0, 1)), 64) == page[:64]
        got, done = [], threading.Event()
        links[2].post(
            {"kind": "sign", "group": FA, "pages": [[[0, 3, 0, 2]]]},
            on_result=lambda op, fields, payload: (got.append((op, payload)), done.set()),
        )
        assert done.wait(30) and got[0][0] == "sig"
        assert km.unpack_sigs(got[0][1]) == [xxhash.xxh3_64_intdigest(page)]
    finally:
        if view is not None:
            view.close()
        for link in links.values():
            link.close()
        server.close()
        if mover is not None:
            mover.close()
        if arena is not None:
            arena.close()
    assert all(not drv.handles for drv in drivers.values())  # every engine gave its handles back


def test_a_node_no_engine_is_on_is_made_by_the_mover_and_said_so(mover_driver, capsys):
    layout = fa_layout()
    path = socket_path("own")
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    drivers = {d: FakeCuMemDriver() for d in (0, 1)}  # both on NUMA 0
    links, errors, threads = engines(path, layout, drivers)
    arena = None
    try:
        assert server.wait_attached(2, 30)[1] is False
        arena, _ = km._arena_from_config(config({0: 2 * SEG, 1: 2 * SEG}), "m0", server)
        assert arena.describe()["forward"] == {
            0: [0, 1],
            1: [2, 3],
        }  # node 1: the mover's, by devices_by_numa
        assert arena.describe()["slices"] == 3 and arena.nbytes() == 4 * SEG
        assert "no engine on NUMA [1]" in capsys.readouterr().err
        assert {c[2] for c in mover_driver.calls if c[0] == "create"} == {1}
    finally:
        server.close()  # the held engines are refused: this test needs no answer
        for t in threads:
            t.join(30)
        if arena is not None:
            arena.close()
    assert not links and all("closed" in str(e) for e in errors.values())


def test_an_engine_that_cannot_make_its_slice_refuses_them_all_and_every_slice_is_given_back(
    mover_driver,
):
    layout = fa_layout()
    path = socket_path("short")
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    drivers = {d: FakeCuMemDriver() for d in (0, 1)}
    drivers[1].fail_create = True  # its node is out of memory
    links, errors, threads = engines(path, layout, drivers)
    try:
        assert server.wait_attached(2, 30)[1] is False
        with pytest.raises(km.MoverError, match="OUT_OF_MEMORY"):
            km._arena_from_config(config({0: 4 * SEG}), "m0", server)
        assert server.refuse_held("an engine could not make its slice") == 2
        for t in threads:
            t.join(30)
    finally:
        server.close()
    assert not links and all("could not make its slice" in str(e) for e in errors.values())
    assert (
        not drivers[0].handles and not mover_driver.handles
    )  # engine 0's slice went back, nothing was kept


def test_an_engine_that_names_no_gpu_refuses_them_all():
    layout = fa_layout()
    path = socket_path("where")
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    links, errors = {}, {}

    def run():
        try:
            links[0] = km.MoverLink(
                path, fingerprint=layout.fingerprint(), rank=0, driver=FakeCuMemDriver()
            )
        except Exception as exc:  # noqa: BLE001
            errors[0] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        assert server.wait_attached(1, 30)[1] is False
        with pytest.raises(
            km.MoverError, match="names no GPU"
        ):  # no CUDA context on its attaching thread
            server.whereabouts(30)
    finally:
        server.close()
        t.join(30)
    assert not links and "closed" in str(errors[0])
