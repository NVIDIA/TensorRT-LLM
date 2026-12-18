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
"""Process B of the M1 GPU smoke test (test_kv_pool_gpu_smoke.py), and the definitions both processes share.

B is an engine "of another machine": it maps this machine's arena by its FABRIC handles on its own GPU, the way
remote.RemoteArenas maps every other machine's, never by the POSIX FDs the mover hands to local engines. It copies the
pages process A wrote back into its own device memory, checks them against the writer's signatures, writes them into
a check area through the same mapping and has the mover verify that, and reads windows at the high offsets A wrote.
With a `device_arena` section it maps A's device arena (A's HBM) by FABRIC instead and reads its pages. It loads the
kv_pool package from its directory, as the mover does (no tensorrt_llm import).

    python3 kv_pool_gpu_smoke_peer.py SPEC.json OUT.json
    python3 kv_pool_gpu_smoke_peer.py --cpu-probe SPEC.json OUT.json   (no CUDA context: can the CPU read HBM?)

Importing this module has no side effects (the test takes the shapes and the grain plan from it).
"""

import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from typing import Dict, List, Sequence

import numpy as np

FA, WIN = 1, 0  # ours: layer group 0 is a window group
TPB, WINDOW_TOKENS = 32, 128
GRAIN = 512 << 10
FA_REGION_BYTES, FA_REGION_COUNT = (
    32 << 10,
    32,
)  # a full-attention page: 32 regions of 32 KiB, 1 MiB
FA_PAGE = FA_REGION_BYTES * FA_REGION_COUNT
E4M3_BYTES, BF16_BYTES = (
    3014656,
    655360,
)  # a window page: 46 target layers e4m3 + 5 drafter layers BF16
WIN_PAGE = E4M3_BYTES + BF16_BYTES  # 3,670,016 B = 7 grains
FA_PAGES = 614  # 614 pages x 32 regions = 19,648 copies: one generation step's batch call at the 100k point
WIN_PAGES = 84  # one window snapshot


def layout_doc() -> dict:
    """The pool layout of the smoke test (mover.layout_from_doc reads it): passes layout.check_muse_spark."""
    return {
        "tpb": TPB,
        "groups": [
            [
                WIN,
                WINDOW_TOKENS,
                [[E4M3_BYTES, E4M3_BYTES, "e4m3"], [BF16_BYTES, BF16_BYTES, "bf16"]],
            ],
            [FA, None, [[FA_REGION_BYTES, FA_REGION_BYTES, "e4m3"]] * FA_REGION_COUNT],
        ],
    }


def fa_runs(first: int, n: int, numa: int = 0, segment: int = 0) -> List[list]:
    """n full-attention pages, two adjacent grains each from grain `first`: [[[numa, segment, offset, 2]], ...]."""
    return [[[numa, segment, first + 2 * i, 2]] for i in range(n)]


def win_runs(first: int, n: int, numa: int, split_first: int = 2048) -> List[list]:
    """n window pages of 7 grains from grain `first` of segment 0; every fourth page split 4 + 3 into segment 1 (the
    free list had no 7 grains in a row: the BF16 region straddles the two runs)."""
    out = []
    for i in range(n):
        if i % 4 == 3:
            out.append([[numa, 0, first + 7 * i, 4], [numa, 1, split_first + 3 * i, 3]])
        else:
            out.append([[numa, 0, first + 7 * i, 7]])
    return out


class DeviceKV:
    """A layer group's pages on one GPU: region r of slot i at base[r] + size[r] * i, one tensor per region (the KV
    cache layout's (base, stride, size) per region)."""

    def __init__(self, torch, device: int, region_bytes: Sequence[int], slots: int):
        self.sizes = [int(n) for n in region_bytes]
        self.slots = int(slots)
        self.regions = [
            torch.zeros(self.slots * n, dtype=torch.uint8, device=f"cuda:{device}")
            for n in self.sizes
        ]

    def bases(self):
        """(base, stride, size) of each region, for gen_side.CopyTemplate."""
        return [(int(t.data_ptr()), n, n) for t, n in zip(self.regions, self.sizes)]

    def spans(self, slot: int):
        """(address, bytes) of each region of one page, in region order (remote.page_copies)."""
        return [(int(t.data_ptr()) + n * int(slot), n) for t, n in zip(self.regions, self.sizes)]

    def host(self) -> List[np.ndarray]:
        return [t.cpu().numpy() for t in self.regions]


def page_hashes(
    xxhash, host: Sequence[np.ndarray], sizes: Sequence[int], slots: Sequence[int]
) -> List[int]:
    """xxh3_64 of each page's bytes (its regions back to back): what the mover's signatures must equal."""
    out = []
    for i in slots:
        h = xxhash.xxh3_64()
        for arr, n in zip(host, sizes):
            h.update(memoryview(arr[i * n : (i + 1) * n]))
        out.append(h.intdigest())
    return out


def load_pool(pkg_dir: str):
    """The kv_pool package from its directory, as package `kv_pool` (relative imports only: no tensorrt_llm)."""
    spec = importlib.util.spec_from_file_location(
        "kv_pool", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["kv_pool"] = pkg
    spec.loader.exec_module(pkg)
    from kv_pool import arena, gen_side, mover, protocol, remote

    return arena, gen_side, mover, protocol, remote


def _wait_result(link, header: dict, payload: bytes, timeout: float = 120.0):
    got, done = [], threading.Event()
    link.post(
        header, payload, on_result=lambda op, fields, p: (got.append((op, fields)), done.set())
    )
    if not done.wait(timeout):
        raise TimeoutError(f"no answer from the mover to {header.get('kind')} in {timeout} s")
    return got[0]


def read_device_arena(spec: Dict) -> Dict:
    """Map a device arena (another process's HBM) by FABRIC on this GPU, copy its pages here, hash them."""
    arena, gen_side, _mover, protocol, _remote = load_pool(spec["kv_pool_dir"])
    import torch
    import xxhash

    dev, part = int(spec["device"]), spec["device_arena"]
    torch.cuda.set_device(dev)
    stream = torch.cuda.Stream(device=dev)
    engine = gen_side.DriverBatchCopy()
    started = time.perf_counter()
    mapped = arena.import_export(part["export"], device=dev)
    out = {
        "import_ms": round(1e3 * (time.perf_counter() - started), 2),
        "kind": type(mapped).__name__,
        "import_by": mapped.import_handle_kind,
    }
    try:
        n = len(part["pages"])
        local = torch.empty(n * FA_PAGE, dtype=torch.uint8, device=f"cuda:{dev}")
        srcs = np.asarray(
            [mapped.address(protocol.Grains(part["export"]["machine"], *r)) for r in part["pages"]],
            np.int64,
        )
        dsts = int(local.data_ptr()) + np.arange(n, dtype=np.int64) * FA_PAGE
        t0 = time.perf_counter()
        engine.copy(dsts, srcs, np.full(n, FA_PAGE, np.int64), int(stream.cuda_stream))
        stream.synchronize()
        out["gbps"] = round(n * FA_PAGE / (time.perf_counter() - t0) / 1e9, 2)
        host = local.cpu().numpy()
        got = [xxhash.xxh3_64_intdigest(host[i * FA_PAGE : (i + 1) * FA_PAGE]) for i in range(n)]
        out["mismatch"] = [i for i, (a, b) in enumerate(zip(got, part["sigs"])) if a != int(b, 16)]
        out["ok"] = not out["mismatch"] and out["import_by"] == "fabric"
        return out
    finally:
        mapped.close()


def run(spec: Dict) -> Dict:
    if "device_arena" in spec:
        return read_device_arena(spec)
    arena, gen_side, mover, protocol, remote = load_pool(spec["kv_pool_dir"])
    import torch
    import xxhash

    dev = int(spec["device"])
    torch.cuda.set_device(dev)
    stream = torch.cuda.Stream(device=dev)
    out: Dict = {"device": dev, "gbps": {}, "ms": {}}
    engine = gen_side.DriverBatchCopy()
    why = engine.self_test(dev)
    if why is not None:
        raise RuntimeError(f"the driver batch copy failed its self-test on GPU {dev}: {why}")
    link = mover.MoverLink(
        spec["socket"], fingerprint=spec["fingerprint"], rank=1, role="smoke-peer-fabric"
    )
    for rows in link.export[
        "numa"
    ].values():  # the POSIX FDs are for this machine's engines: not used here
        for row in rows:
            if row.get("fd") is not None:
                os.close(int(row["fd"]))
                row["fd"] = None
    started = time.perf_counter()
    mapped = arena.import_export(link.export, handle="fabric", device=dev)
    out["ms"]["import"] = round(1e3 * (time.perf_counter() - started), 2)
    out["import_by"] = mapped.import_handle_kind
    machine = link.machine
    G = protocol.Grains
    copier = remote.BatchCopier(
        int(stream.cuda_stream),
        engine=engine,
        events=remote.CudaEvents(),
        batch_pages=1024,
        max_inflight=2,
    )
    try:
        fa = DeviceKV(torch, dev, [FA_REGION_BYTES] * FA_REGION_COUNT, len(spec["fa_pages"]))
        win = DeviceKV(torch, dev, [E4M3_BYTES, BF16_BYTES], len(spec["win_pages"]))

        def fa_plan(kv: DeviceKV, pages):
            grains = np.asarray(
                [
                    [mapped.address(G(machine, *runs[0][:3], 2)) + k * GRAIN for k in (0, 1)]
                    for runs in pages
                ],
                dtype=np.int64,
            )
            template = gen_side.CopyTemplate.of(kv.bases())
            to_host = template.plan(np.arange(len(pages)), grains)
            return to_host, (np.arange(len(pages)) + 1) * template.copies_per_page

        def win_plan(kv: DeviceKV, pages, to_host: bool):
            d, s, z, ends = remote.plan_copies(
                [
                    (kv.spans(i), mapped.spans([G(machine, *r) for r in runs]))
                    for i, runs in enumerate(pages)
                ],
                to_host=to_host,
            )
            return (d, s, z), ends

        def timed(name: str, copies, ends, nbytes: int) -> None:
            t0 = time.perf_counter()
            ticket = copier.submit(*copies, page_ends=ends)
            issue = time.perf_counter() - t0
            copier.wait(ticket)
            total = time.perf_counter() - t0
            out["gbps"][name] = round(nbytes / total / 1e9, 2)
            out["ms"][name + "_issue"] = round(1e3 * issue, 3)

        # arena -> this GPU (H2D through the FABRIC mapping): the generation template's copies the other way round
        (d, s, z), ends = fa_plan(fa, spec["fa_pages"])
        timed("fa_h2d_fabric", (s, d, z), ends, len(spec["fa_pages"]) * FA_PAGE)
        copies, ends = win_plan(win, spec["win_pages"], to_host=False)
        timed("win_h2d_fabric", copies, ends, len(spec["win_pages"]) * WIN_PAGE)
        torch.cuda.synchronize(dev)
        got_fa = page_hashes(xxhash, fa.host(), fa.sizes, range(fa.slots))
        got_win = page_hashes(xxhash, win.host(), win.sizes, range(win.slots))
        want_fa = [int(h, 16) for h in spec["fa_sigs"]]
        want_win = [int(h, 16) for h in spec["win_sigs"]]
        out["fa_mismatch"] = [i for i, (a, b) in enumerate(zip(got_fa, want_fa)) if a != b]
        out["win_mismatch"] = [i for i, (a, b) in enumerate(zip(got_win, want_win)) if a != b]
        # this GPU -> a check area (D2H through the FABRIC mapping), verified by the mover against the signatures
        (d, s, z), ends = fa_plan(fa, spec["fa_check"])
        timed("fa_d2h_fabric", (d, s, z), ends, len(spec["fa_check"]) * FA_PAGE)
        copies, ends = win_plan(win, spec["win_check"], to_host=True)
        timed("win_d2h_fabric", copies, ends, len(spec["win_check"]) * WIN_PAGE)
        pack = mover.pack_sigs
        out["verified"] = {}
        for name, group, pages, sigs in (
            ("fa", FA, spec["fa_check"], want_fa),
            ("win", WIN, spec["win_check"], want_win),
        ):
            op, fields = _wait_result(
                link,
                {"kind": "readback", "group": group, "pages": pages, "rid": "peer"},
                pack(sigs),
            )
            out["verified"][name] = {
                "op": op,
                "ok": fields.get("ok"),
                "mismatch": fields.get("mismatch"),
                "error": fields.get("error"),
            }
        # windows at the high offsets A wrote through its own mapping
        out["probes"] = []
        for numa, offset, nbytes, want in spec["probes"]:
            scratch = torch.empty(int(nbytes), dtype=torch.uint8, device=f"cuda:{dev}")
            engine.copy(
                np.asarray([scratch.data_ptr()], np.int64),
                np.asarray([mapped.base(int(numa), 0) + int(offset)], np.int64),
                np.asarray([int(nbytes)], np.int64),
                int(stream.cuda_stream),
            )
            stream.synchronize()
            got = xxhash.xxh3_64_intdigest(scratch.cpu().numpy().tobytes())
            out["probes"].append([int(numa), int(offset), got == int(want, 16)])
        out["tensorrt_llm"] = any(name.split(".")[0] == "tensorrt_llm" for name in sys.modules)
        out["ok"] = (
            not out["fa_mismatch"]
            and not out["win_mismatch"]
            and out["import_by"] == "fabric"
            and all(v["ok"] for v in out["verified"].values())
            and all(p[2] for p in out["probes"])
        )
        return out
    finally:
        copier.drain()
        stream.synchronize()
        link.close()
        mapped.close()


def cpu_probe(spec: Dict) -> Dict:
    """Map a device arena with CPU access only, in a process without any CUDA context (as the mover runs), and read
    one page by CPU. Whether that works decides who can check a device arena's landings: the mover itself, or the
    writer through a read-back into its host check area."""
    arena, _gen_side, _mover, protocol, _remote = load_pool(spec["kv_pool_dir"])
    import ctypes

    import xxhash

    out: Dict = {"mapped": False, "equal": None}
    mapped = arena.import_export(spec["export"], cpu_access=True)  # device None: no context is made
    try:
        out["mapped"] = True
        address = mapped.address(protocol.Grains(spec["export"]["machine"], *spec["page"]))
        out["equal"] = xxhash.xxh3_64_intdigest(
            ctypes.string_at(address, int(spec["bytes"]))
        ) == int(spec["sig"], 16)
        return out
    finally:
        mapped.close()


def main(argv: Sequence[str]) -> int:
    probe = argv[1] == "--cpu-probe"
    spec_path, out_path = argv[2:4] if probe else argv[1:3]
    with open(spec_path) as f:
        spec = json.load(f)
    try:
        result = cpu_probe(spec) if probe else run(spec)
    except Exception:  # noqa: BLE001 - reported to the test, which fails on it
        result = {"ok": False, "error": traceback.format_exc()}
    with open(out_path, "w") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
