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
"""GPU smoke test of the unified KV pool's data plane on one GB300 node:
real cuMem host-NUMA memory, real driver batch copies, three processes.

- The mover (kv_pool/mover.py, started by path, no tensorrt_llm import, no CUDA context) allocates the arena on every
  host NUMA node (cuMemCreate HOST_NUMA, FABRIC + POSIX FD; 2 x 16 GiB a node so that 2^34 is inside), runs the CPU
  half of the selftest and serves its UNIX socket.
- Process A (this pytest process, GPU 0) attaches, imports the arena by the POSIX FDs the mover passed (SCM_RIGHTS)
  with its GPU and the CPU, runs the copy-engine half of the selftest at 2^32 / 2^33 / 2^34 on every node, writes
  pages into the arena with remote.BatchCopier over the driver batch copy (gen_side.DriverBatchCopy) at generation
  scale -- 614 full-attention pages of 32 regions, 19,648 copies, in one call; an 84-page window snapshot -- has the
  mover sign them by CPU, and copies them back.
- Process B (kv_pool_gpu_smoke_peer.py, GPU 1) maps the arena by its FABRIC handles, as another machine would,
  copies the pages into its own memory, checks them against the signatures, writes them into a check area that the
  mover verifies, and reads the high-offset windows A wrote.
Also: a "page writable" event 0.25 s late before the direct copy from the arena into KV pages, with an
arm that does not wait (it must show the race); the mover's checks on real pages (per-region scan, one flipped bit).
Throughput is printed (THROUGHPUT lines; $KVPOOL_SMOKE_OUT/throughput.jsonl), never gated. And (g) the reference
arm's CUDA pieces (TRTLLM_KV_POOL_REFERENCE: the store's pinned staging, copy-on-save ring and save threads next to
the pool, one pass put, a load compared with the store's copy) on this GPU without a model.

Skips cleanly without a GPU, cuda-python, the CUDA 13 driver batch copy, host-NUMA ids or FABRIC handles, or host
memory for the arena (the CPU suite stays green). On a GPU node every skip is a failed smoke.
"""

__extra_import_path__ = ["."]

import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the GPU smoke test needs a CUDA device", allow_module_level=True)
xxhash = pytest.importorskip("xxhash")
try:
    from cuda.bindings import driver as cu
except ImportError:
    try:
        from cuda import cuda as cu
    except ImportError:
        pytest.skip("the GPU smoke test needs cuda-python", allow_module_level=True)

import kv_pool_gpu_smoke_peer as peer  # noqa: E402
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from dataplane_fakes import load_kv_pool  # noqa: E402

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side as kg  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import MUSE_WINDOW_REGIONS  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

SEG = 16 << 30
SEGMENTS = int(
    os.environ.get("KVPOOL_SMOKE_SEGMENTS", "2")
)  # a node: 2 x 16 GiB holds the 2^34 probe
OFFSETS = ka.SELFTEST_OFFSETS
SLEEP_CYCLES = (
    500_000_000  # ~0.25 s at ~2 GHz: the "page writable" event fires after every copy was issued
)
GARBAGE = 0xEE  # what the pages' previous user writes last
PROBE = 32 << 10
#: First grain of each case in segment 0 of its node (window pages split their last 3 grains into segment 1 from
#: *_SPLIT): disjoint even when both groups share a node, and clear of every selftest window (grains 0, 8191, 8192,
#: 16383, 16384 of segment 0; grain 0 of segment 1).
FA_DATA, FA_CHECK = 1024, 3072  # 614 pages x 2 grains: [1024, 2252), [3072, 4300)
WIN_DATA, WIN_CHECK, WIN_SPLIT = 4400, 5000, 2048  # 84 pages x 7 grains: [4400, 4988), [5000, 5588)
LATE_SRC, LATE_CHECK = 5700, 5900  # 64 pages x 2 grains
SCAN_WIN, SCAN_FA, SCAN_SPLIT = 6100, 6200, 2400  # 8 window pages, 8 full-attention pages


def _attr(dev, name: str) -> int:
    attr = getattr(cu.CUdevice_attribute, name, None)
    if attr is None:
        pytest.skip(f"this cuda-python has no {name}")
    err, value = cu.cuDeviceGetAttribute(attr, dev)
    if err != cu.CUresult.CUDA_SUCCESS:
        pytest.skip(f"{name}: {err}")
    return int(value)


def _node_free_bytes(node: int) -> int:
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            for line in f:
                if "MemFree:" in line:
                    return int(line.split()[-2]) << 10
    except OSError:
        pass
    return 0


def _devices_by_numa():
    """{host NUMA node: [GPUs]} from CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID; skips if the driver lacks what the arena
    needs (host-NUMA ids, FABRIC handles) or the CUDA 13 driver batch copy."""
    (err,) = cu.cuInit(0)
    if err != cu.CUresult.CUDA_SUCCESS:
        pytest.skip(f"cuInit: {err}")
    try:
        ctypes.CDLL("libcuda.so.1").cuMemcpyBatchAsync_v2  # noqa: B018 - the symbol DriverBatchCopy calls
    except (OSError, AttributeError):
        pytest.skip("the driver has no cuMemcpyBatchAsync_v2 (CUDA 13)")
    out = {}
    for i in range(torch.cuda.device_count()):
        err, dev = cu.cuDeviceGet(i)
        if _attr(dev, "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED") != 1:
            pytest.skip(f"GPU {i} cannot export FABRIC handles")
        numa = _attr(dev, "CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID")
        if numa < 0:
            pytest.skip(f"GPU {i} has no host NUMA node")
        out.setdefault(numa, []).append(i)
    return out


def _rows_with(path: Path, keys, proc, timeout: float):
    """The first JSON line holding each of `keys`, in that order (the mover prints `listening`, then its started
    line with the `selftest`, then `serving`)."""
    deadline = time.monotonic() + timeout
    while True:
        exited = proc.poll() is not None  # before the read: then it read all there will be
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        found = [next((r for r in rows if key in r), None) for key in keys]
        if all(r is not None for r in found):
            return found
        if exited or time.monotonic() > deadline:
            raise AssertionError(f"the mover wrote {path.read_text()[-4000:]!r} (rc {proc.poll()})")
        time.sleep(0.2)


def record(rig, what: str, **values) -> None:
    row = {"what": what, **values}
    print("THROUGHPUT " + json.dumps(row), flush=True)
    with open(rig.out / "throughput.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    nodes = _devices_by_numa()
    need = SEGMENTS * SEG + (16 << 30)
    for numa in nodes:
        if _node_free_bytes(numa) < need:
            pytest.skip(
                f"NUMA {numa} has less than {need >> 30} GiB free for a {SEGMENTS} x 16 GiB arena"
            )
    out = Path(os.environ.get("KVPOOL_SMOKE_OUT") or tmp_path_factory.mktemp("kvpool_smoke"))
    out.mkdir(parents=True, exist_ok=True)
    layout = km.layout_from_doc(peer.layout_doc()).check_muse_spark()
    sock = f"/tmp/kvpm-smoke-{os.getpid()}.sock"
    cfg = {
        "machine": "smoke0",
        "arena": "cumem",
        "segment_bytes": SEG,
        "numa_bytes": {str(n): SEGMENTS * SEG for n in nodes},
        "devices_by_numa": {str(n): gpus for n, gpus in nodes.items()},
        "layout": peer.layout_doc(),
        "socket": sock,
        "threads": 8,
        "cpus": "auto",
        "engines": 0,
    }  # no wait: its one engine attaches after
    (out / "mover.json").write_text(json.dumps(cfg))
    mover_py = os.path.join(os.path.dirname(km.__file__), "mover.py")
    with open(out / "mover.out", "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-B", mover_py, "--config", str(out / "mover.json"), "--no-directory"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    link = arena = None
    try:
        started, serving = _rows_with(out / "mover.out", ("selftest", "serving"), proc, timeout=900)
        torch.cuda.set_device(0)
        link = km.MoverLink(sock, fingerprint=layout.fingerprint(), rank=0, role="smoke-a")
        arena = link.import_arena(
            device=0, cpu_access=True
        )  # by the POSIX FDs: this machine's engine
        engine = kg.DriverBatchCopy()
        why = engine.self_test(0)
        assert why is None, f"the driver batch copy failed its self-test: {why}"
        yield SimpleNamespace(
            out=out,
            nodes=nodes,
            layout=layout,
            proc=proc,
            started=started,
            serving=serving,
            link=link,
            arena=arena,
            engine=engine,
            machine=link.machine,
            sock=sock,
            shared={},
        )
    finally:
        if link is not None:
            link.close()
        if arena is not None:
            torch.cuda.synchronize()
            arena.close()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def copier_on(rig, stream) -> kr.BatchCopier:
    """remote.BatchCopier over the driver batch copy, one batch per submit at generation scale."""
    return kr.BatchCopier(
        int(stream.cuda_stream),
        engine=rig.engine,
        events=kr.CudaEvents(),
        batch_pages=1024,
        max_inflight=2,
    )


def post(rig, header: dict, payload: bytes = b"", timeout: float = 300.0):
    got, done = [], threading.Event()
    rig.link.post(
        header, payload, on_result=lambda op, fields, p: (got.append((op, fields, p)), done.set())
    )
    assert done.wait(timeout), f"no answer from the mover to {header['kind']} in {timeout} s"
    return got[0]


def fa_copies(rig, kv: peer.DeviceKV, pages):
    """(dsts, srcs, sizes) device -> grains of `pages`, and the page ends: gen_side.CopyTemplate's plan."""
    grains = np.asarray(
        [
            [
                rig.arena.address(Grains(rig.machine, *runs[0][:3], 2)) + k * GRAIN_BYTES
                for k in (0, 1)
            ]
            for runs in pages
        ],
        dtype=np.int64,
    )
    template = kg.CopyTemplate.of(kv.bases())
    return template.plan(np.arange(len(pages)), grains), (
        np.arange(len(pages)) + 1
    ) * template.copies_per_page


def win_copies(rig, kv: peer.DeviceKV, pages, to_host: bool):
    d, s, z, ends = kr.plan_copies(
        [
            (kv.spans(i), rig.arena.spans([Grains(rig.machine, *r) for r in runs]))
            for i, runs in enumerate(pages)
        ],
        to_host=to_host,
    )
    return (d, s, z), ends


def fill_fa(kv: peer.DeviceKV) -> None:
    for t in kv.regions:
        t.random_(0, 0x7F)  # finite e4m3: no byte is 0x7F or 0xFF


def fill_win(kv: peer.DeviceKV) -> None:
    kv.regions[0].random_(0, 0x7F)
    kv.regions[1].view(torch.bfloat16).normal_()  # finite BF16


def timed(copier, copies, ends):
    """(issue s, total s) of one submit: the issue is the caller's time in submit, the total until every copy ran."""
    t0 = time.perf_counter()
    ticket = copier.submit(*copies, page_ends=ends)
    issue = time.perf_counter() - t0
    copier.wait(ticket)
    return issue, time.perf_counter() - t0


def win_node(rig) -> int:
    return max(rig.nodes)  # the window pages on the second node when there is one


# ---------------------------------------------------------------------------------------------------------------


def test_the_mover_holds_the_arena_without_tensorrt_llm_or_a_cuda_context(rig):
    started, serving = rig.started, rig.serving
    assert started["tensorrt_llm"] is False and serving["tensorrt_llm"] is False  # (g)
    desc = started["arena"]
    assert (
        desc["kind"] == "cumem"
        and desc["posix_fd"]
        and desc["context_device"] is None
        and not desc["device"]
    )
    report = started["selftest"]  # the mover's CPU half at every node's 2^32 / 2^33 / 2^34
    assert report["ok"] and not report["copy_engine"] and report["skipped"] == []
    assert sorted((p["numa"], p["offset"]) for p in report["probes"]) == sorted(
        (n, o) for n in rig.nodes for o in OFFSETS
    )
    try:  # informational: whether the mover takes GPU memory
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        listed = any(
            line.split(",")[0].strip() == str(started["pid"]) for line in apps.splitlines()
        )
        record(rig, "mover_gpu_memory", pid=started["pid"], listed_by_nvidia_smi=listed)
    except (OSError, subprocess.TimeoutExpired):
        pass


def test_an_engine_selftests_through_its_mapping_at_2_32_2_33_2_34_on_every_node(rig):
    """(c): CPU and copy engine of process A, through the arena it imported by POSIX FD; nothing may land at the same
    offset modulo 2^32."""
    report = rig.arena.selftest(strict=False)
    assert report["copy_engine"] and report["skipped"] == []
    assert sorted((p["numa"], p["offset"]) for p in report["probes"]) == sorted(
        (n, o) for n in rig.nodes for o in OFFSETS
    )
    bad = [
        p
        for p in report["probes"]
        if not (p["cpu"] and p["copy_read"] and p["copy_write"] and p["wrap"])
    ]
    assert report["ok"] and bad == []


def test_generation_scale_batches_into_the_arena_are_signed_by_the_mover_and_come_back_byte_exact(
    rig,
):
    """(a, b): A's driver batch call of 19,648 copies (614 full-attention pages) and an 84-page window snapshot into
    the arena; the mover's CPU signatures equal the device bytes' xxh3; copied back, every byte is equal."""
    stream = torch.cuda.Stream(device=0)
    copier = copier_on(rig, stream)
    fa = peer.DeviceKV(torch, 0, [peer.FA_REGION_BYTES] * peer.FA_REGION_COUNT, peer.FA_PAGES)
    win = peer.DeviceKV(torch, 0, [n for n, _ in MUSE_WINDOW_REGIONS], peer.WIN_PAGES)
    fill_fa(fa)
    fill_win(win)
    torch.cuda.synchronize()
    assert (
        rig.arena.import_handle_kind == "posix_fd"
    )  # this machine's engine: the FDs the mover passed
    fa_pages = peer.fa_runs(FA_DATA, peer.FA_PAGES)
    win_pages = peer.win_runs(WIN_DATA, peer.WIN_PAGES, numa=win_node(rig), split_first=WIN_SPLIT)
    (d, s, z), ends = fa_copies(rig, fa, fa_pages)
    assert len(z) == peer.FA_PAGES * peer.FA_REGION_COUNT == 19648
    best = min((timed(copier, (d, s, z), ends) for _ in range(3)), key=lambda t: t[1])
    t0 = time.perf_counter()
    rig.engine.copy(
        d, s, z, int(stream.cuda_stream)
    )  # the same plan as one raw driver call: numpy arrays as they are
    raw_issue = time.perf_counter() - t0
    stream.synchronize()
    record(
        rig,
        "fa_d2h_posix_fd",
        gbps=round(peer.FA_PAGES * peer.FA_PAGE / best[1] / 1e9, 2),
        copies=len(z),
        submit_issue_ms=round(1e3 * best[0], 3),
        raw_driver_issue_ms=round(1e3 * raw_issue, 3),
    )
    wcopies, wends = win_copies(rig, win, win_pages, to_host=True)
    best = min((timed(copier, wcopies, wends) for _ in range(3)), key=lambda t: t[1])
    record(
        rig,
        "win_d2h_posix_fd",
        gbps=round(peer.WIN_PAGES * peer.WIN_PAGE / best[1] / 1e9, 2),
        copies=len(wcopies[2]),
        submit_issue_ms=round(1e3 * best[0], 3),
    )
    fa_sigs = peer.page_hashes(xxhash, fa.host(), fa.sizes, range(fa.slots))
    win_sigs = peer.page_hashes(xxhash, win.host(), win.sizes, range(win.slots))
    for name, group, pages, sigs in (
        ("fa", peer.FA, fa_pages, fa_sigs),
        ("win", peer.WIN, win_pages, win_sigs),
    ):
        op, fields, payload = post(
            rig, {"kind": "sign", "group": group, "pages": pages, "rid": f"gen-{name}"}
        )
        assert op == ("sig" if group == peer.FA else "win_landed") and fields["ok"], fields
        assert km.unpack_sigs(payload) == sigs  # the mover read by CPU what the copy engine wrote
        record(
            rig,
            f"mover_sign_{name}",
            pages=len(pages),
            elapsed_ms=round(1e3 * fields["elapsed_s"], 2),
            gbps_per_busy_core=round(fields["bytes"] / max(fields["busy_s"], 1e-9) / 1e9, 2),
            pass_impl=(rig.started.get("pass") or {}).get("impl"),
        )
    back_fa = peer.DeviceKV(torch, 0, fa.sizes, fa.slots)
    back_win = peer.DeviceKV(torch, 0, win.sizes, win.slots)
    (d, s, z), ends = fa_copies(rig, back_fa, fa_pages)
    issue, total = timed(
        copier, (s, d, z), ends
    )  # grains -> device: the template's copies the other way round
    record(
        rig,
        "fa_h2d_posix_fd",
        gbps=round(peer.FA_PAGES * peer.FA_PAGE / total / 1e9, 2),
        submit_issue_ms=round(1e3 * issue, 3),
    )
    wcopies, wends = win_copies(rig, back_win, win_pages, to_host=False)
    issue, total = timed(copier, wcopies, wends)
    record(
        rig,
        "win_h2d_posix_fd",
        gbps=round(peer.WIN_PAGES * peer.WIN_PAGE / total / 1e9, 2),
        submit_issue_ms=round(1e3 * issue, 3),
    )
    torch.cuda.synchronize()
    assert all(
        torch.equal(a, b)
        for a, b in zip(fa.regions + win.regions, back_fa.regions + back_win.regions)
    )
    rig.shared.update(fa_pages=fa_pages, win_pages=win_pages, fa_sigs=fa_sigs, win_sigs=win_sigs)


def test_another_machine_maps_the_arena_by_fabric_and_reads_it_byte_exact(rig):
    """(a, b): process B on GPU 1 imports the FABRIC handles, copies A's pages into its memory (equal to the
    writer's signatures), writes them into a check area the mover verifies, and reads the high-offset windows."""
    if torch.cuda.device_count() < 2:
        pytest.skip("the FABRIC peer needs a second GPU")
    if "fa_sigs" not in rig.shared:
        pytest.skip("needs the pages of the generation-scale test")
    probes = []
    for numa in sorted(rig.nodes):
        assert rig.arena.base(numa, 1) == rig.arena.base(numa, 0) + SEG  # one VA run per node
        for p in OFFSETS:
            data = np.random.default_rng(p + numa).integers(0, 256, PROBE, dtype=np.uint8).tobytes()
            ctypes.memmove(
                rig.arena.base(numa, 0) + p - PROBE // 2, data, PROBE
            )  # A's CPU, through its mapping
            probes.append([numa, p - PROBE // 2, PROBE, f"{xxhash.xxh3_64_intdigest(data):016x}"])
    spec = {
        "kv_pool_dir": os.path.dirname(km.__file__),
        "socket": rig.sock,
        "fingerprint": rig.layout.fingerprint(),
        "device": 1,
        "fa_pages": rig.shared["fa_pages"],
        "win_pages": rig.shared["win_pages"],
        "fa_sigs": [f"{h:016x}" for h in rig.shared["fa_sigs"]],
        "win_sigs": [f"{h:016x}" for h in rig.shared["win_sigs"]],
        "fa_check": peer.fa_runs(FA_CHECK, peer.FA_PAGES),
        "win_check": [[[win_node(rig), 0, WIN_CHECK + 7 * i, 7]] for i in range(peer.WIN_PAGES)],
        "probes": probes,
    }
    (rig.out / "peer_spec.json").write_text(json.dumps(spec))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            peer.__file__,
            str(rig.out / "peer_spec.json"),
            str(rig.out / "peer_out.json"),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    got = json.loads((rig.out / "peer_out.json").read_text())
    assert "error" not in got, got.get("error")
    record(
        rig,
        "peer_fabric",
        gpu=1,
        import_ms=got["ms"]["import"],
        **got["gbps"],
        fa_h2d_issue_ms=got["ms"]["fa_h2d_fabric_issue"],
    )
    assert got["import_by"] == "fabric" and got["fa_mismatch"] == [] and got["win_mismatch"] == []
    assert all(v["op"] == "verified" and v["ok"] for v in got["verified"].values()), got["verified"]
    assert (
        [p[2] for p in got["probes"]] == [True] * len(probes)
        and got["ok"]
        and got["tensorrt_llm"] is False
    )


def test_a_device_arena_is_exported_and_another_process_reads_it_byte_exact(rig):
    """A rank's spare HBM in the pool: A allocates a device arena on GPU 0 in its own context (cuMemCreate DEVICE, a
    FABRIC handle), writes 64 pages into it with its copy engine; process B on GPU 1 maps the FABRIC handle, as a
    reader on any machine does, and reads every page byte for byte. Recorded, not gated: whether a process with no
    CUDA context (as the mover) can read HBM by CPU through an import."""
    if torch.cuda.device_count() < 2:
        pytest.skip("the FABRIC reader needs a second GPU")
    n = 64
    arena = ka.CuMemDeviceArena.create(rig.machine, 0, 1 << 30, owner_name="smoke-a")
    try:
        loc = ka.device_location(0)
        pages = [[loc, 0, 7 + 2 * i, 2] for i in range(n)]
        src = torch.empty(n * peer.FA_PAGE, dtype=torch.uint8, device="cuda:0")
        src.random_(0, 256)
        stream = torch.cuda.Stream(device=0)
        torch.cuda.synchronize()
        rig.engine.copy(
            np.asarray([arena.address(Grains(rig.machine, *r)) for r in pages], np.int64),
            int(src.data_ptr()) + np.arange(n, dtype=np.int64) * peer.FA_PAGE,
            np.full(n, peer.FA_PAGE, np.int64),
            int(stream.cuda_stream),
        )
        stream.synchronize()
        host = src.cpu().numpy()
        sigs = [
            f"{xxhash.xxh3_64_intdigest(host[i * peer.FA_PAGE : (i + 1) * peer.FA_PAGE]):016x}"
            for i in range(n)
        ]
        export = arena.export()
        assert (
            export["kind"] == "cumem_device" and export["device"] == 0 and export["location"] == loc
        )
        assert export["posix_fd"] is False and len(export["numa"][str(loc)]) == 1
        spec = {
            "kv_pool_dir": os.path.dirname(km.__file__),
            "device": 1,
            "device_arena": {"export": export, "pages": pages, "sigs": sigs},
        }
        (rig.out / "peer_device_spec.json").write_text(json.dumps(spec))
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                peer.__file__,
                str(rig.out / "peer_device_spec.json"),
                str(rig.out / "peer_device_out.json"),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        got = json.loads((rig.out / "peer_device_out.json").read_text())
        assert "error" not in got, got.get("error")
        record(
            rig,
            "device_arena_fabric_read",
            from_gpu=0,
            to_gpu=1,
            pages=n,
            gbps=got["gbps"],
            import_ms=got["import_ms"],
        )
        assert got["ok"] and got["import_by"] == "fabric" and got["mismatch"] == [], got
        probe = {
            "kv_pool_dir": os.path.dirname(km.__file__),
            "export": export,
            "page": pages[0],
            "bytes": peer.FA_PAGE,
            "sig": sigs[0],
        }
        (rig.out / "cpu_probe_spec.json").write_text(json.dumps(probe))
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                peer.__file__,
                "--cpu-probe",
                str(rig.out / "cpu_probe_spec.json"),
                str(rig.out / "cpu_probe_out.json"),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        try:
            seen = json.loads((rig.out / "cpu_probe_out.json").read_text())
        except (OSError, ValueError):
            seen = {"crashed": done.returncode, "stderr": done.stderr[-300:]}
        record(rig, "device_arena_cpu_read_without_context", **seen)
    finally:
        torch.cuda.synchronize()
        arena.close()


@pytest.mark.parametrize("waits", [True, False], ids=["waits", "does-not-wait"])
def test_a_load_behind_a_late_page_writable_event(rig, waits):
    """(d): the KV pages' previous user writes them last 0.25 s from now; the load (grains -> pages, then the read-back
    into the check area) is queued behind that "page writable" event and must land on top of it, byte for byte.
    The arm that does not wait is the control: the late write lands after the copies and every page differs -- while
    the read-back, which ran before that write, still matches: only the event protects the pages."""
    n = 64
    pages = peer.fa_runs(LATE_SRC, n)
    check = peer.fa_runs(LATE_CHECK, n)
    rng = np.random.default_rng(64)
    src = rng.integers(0, 0x7F, (n, peer.FA_PAGE), dtype=np.uint8)
    for i, runs in enumerate(pages):  # the source pages, written by A's CPU through its mapping
        rig.arena.view(Grains(rig.machine, *runs[0]))[: peer.FA_PAGE] = src[i].tobytes()
    sigs = [xxhash.xxh3_64_intdigest(src[i].tobytes()) for i in range(n)]
    kv = peer.DeviceKV(torch, 0, [peer.FA_REGION_BYTES] * peer.FA_REGION_COUNT, n)
    torch.cuda.synchronize()
    loader, blocker = torch.cuda.Stream(device=0), torch.cuda.Stream(device=0)
    copier = copier_on(rig, loader)
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(SLEEP_CYCLES)
        for t in kv.regions:
            t.fill_(GARBAGE)  # the previous user's last write
    ready = torch.cuda.Event()
    ready.record(blocker)
    if waits:
        loader.wait_event(ready)
    (d, s, z), ends = fa_copies(rig, kv, pages)
    load = copier.submit(s, d, z, page_ends=ends)  # grains -> pages
    verdict, told = [], threading.Event()

    def read_back_done(
        ticket,
    ):  # only after the read-back's copies ran: the mover may read the check area
        rig.link.post(
            {"kind": "readback", "group": peer.FA, "pages": check, "rid": "late"},
            km.pack_sigs(sigs),
            on_result=lambda op, fields, p: (verdict.append((op, fields)), told.set()),
        )

    (cd, cs, cz), cends = fa_copies(rig, kv, check)
    back = copier.submit(cd, cs, cz, page_ends=cends, then=read_back_done)  # pages -> check area
    pending_at_return = not ready.query()
    copier.wait(load)
    copier.wait(back)
    torch.cuda.synchronize()
    assert pending_at_return  # the CPU never waited: the copies were queued behind the event
    host = kv.host()
    got = [
        np.concatenate(
            [
                host[r][i * peer.FA_REGION_BYTES : (i + 1) * peer.FA_REGION_BYTES]
                for r in range(peer.FA_REGION_COUNT)
            ]
        )
        for i in range(n)
    ]
    differ = [i for i in range(n) if not np.array_equal(got[i], src[i])]
    assert told.wait(120) and verdict[0][0] == "verified"
    if waits:
        assert differ == [] and verdict[0][1]["ok"]
    else:
        assert differ == list(range(n))  # the control catches the race
        assert all((g == GARBAGE).all() for g in got)
        assert verdict[0][1][
            "ok"
        ]  # the read-back ran before the late write: it cannot replace the wait


def test_the_mover_checks_real_pages_per_region_and_catches_one_flipped_bit(rig):
    """(e): window pages (e4m3 + BF16 regions) with a NaN in one page's e4m3 region, an Inf in another's BF16
    region, and finite BF16 values whose bytes are 0x7F / 0xFF everywhere else: the scan counts exactly the two, per
    region. Full-attention pages land clean; one bit flipped by the copy engine is refused at landing and read-back."""
    stream = torch.cuda.Stream(device=0)
    copier = copier_on(rig, stream)
    win = peer.DeviceKV(torch, 0, [n for n, _ in MUSE_WINDOW_REGIONS], 8)
    win.regions[0].random_(0, 0x7F)
    trap = np.resize(
        np.array([0x3F7F, 0xFF7F, 0x40FF, 0xC07F], dtype="<u2"), 8 * peer.BF16_BYTES // 2
    )
    win.regions[1].copy_(torch.from_numpy(trap.view(np.uint8).copy()).to("cuda:0"))
    win.regions[0][3 * peer.E4M3_BYTES + 1000] = 0x7F  # page 3: an e4m3 NaN
    win.regions[1][5 * peer.BF16_BYTES + 20 : 5 * peer.BF16_BYTES + 22] = torch.tensor(
        [0x80, 0x7F], dtype=torch.uint8
    )
    win_pages = peer.win_runs(
        SCAN_WIN, 8, numa=win_node(rig), split_first=SCAN_SPLIT
    )  # page 3: two runs
    copies, ends = win_copies(rig, win, win_pages, to_host=True)
    copier.wait(copier.submit(*copies, page_ends=ends))
    op, fields, payload = post(
        rig, {"kind": "sign", "group": peer.WIN, "pages": win_pages, "rid": "scan"}
    )
    assert op == "win_landed" and not fields["ok"] and fields["bad"] == [3, 5]
    assert fields["regions"] == [
        ["e4m3", 1],
        ["bf16", 1],
    ]  # no false NaN from the BF16 bytes 0x7F / 0xFF
    assert km.unpack_sigs(payload) == peer.page_hashes(xxhash, win.host(), win.sizes, range(8))
    fa = peer.DeviceKV(torch, 0, [peer.FA_REGION_BYTES] * peer.FA_REGION_COUNT, 8)
    fill_fa(fa)
    fa_pages = peer.fa_runs(SCAN_FA, 8)
    (d, s, z), ends = fa_copies(rig, fa, fa_pages)
    copier.wait(copier.submit(d, s, z, page_ends=ends))
    want = km.pack_sigs(peer.page_hashes(xxhash, fa.host(), fa.sizes, range(8)))
    assert post(rig, {"kind": "land", "group": peer.FA, "pages": fa_pages, "rid": "bit"}, want)[1][
        "ok"
    ]
    at = rig.arena.address(Grains(rig.machine, *fa_pages[2][0])) + 12345
    flipped = torch.tensor(
        [ctypes.string_at(at, 1)[0] ^ 0x80], dtype=torch.uint8, device="cuda:0"
    )  # sign bit:
    # a finite e4m3 byte (< 0x7F) stays finite, so only the signature can see it
    rig.engine.copy(
        np.asarray([at], np.int64),
        np.asarray([flipped.data_ptr()], np.int64),
        np.asarray([1], np.int64),
        int(stream.cuda_stream),
    )  # one bit, by the copy engine
    stream.synchronize()
    for kind, answer in (("land", "landed"), ("readback", "verified")):
        op, fields, _ = post(
            rig, {"kind": kind, "group": peer.FA, "pages": fa_pages, "rid": "bit"}, want
        )
        assert (
            op == answer
            and not fields["ok"]
            and fields["mismatch"] == [2]
            and fields["nonfinite"] == 0
        )


def test_throughput_of_the_mover_pass_on_this_cpu(rig):
    """(f): GB/s of the mover's pass on this CPU, by path in its own process, printed and not gated: the raw pass
    (1 MiB pages of one region) and the real check path (bench_path: Mover sign and readback tasks over Muse Spark
    pages -- full attention 32 regions of 32 KiB, window e4m3 + BF16 -- in an arena on each NUMA node, its threads
    bound to that node, every node at once), each on the C pass and on the numpy fallback it would fall back to."""
    mover_py = os.path.join(os.path.dirname(km.__file__), "mover.py")
    record(rig, "mover_pass", **(rig.started.get("pass") or {}))
    for element in ("e4m3", "bf16"):
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                mover_py,
                "--bench",
                "--bench-mib",
                "1024",
                "--threads",
                "1,4,12",
                "--element",
                element,
                "--impl",
                "c,numpy",
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        for line in done.stdout.splitlines():
            if line.startswith("{"):
                record(rig, "mover_bench", **json.loads(line))
    # threads per NUMA node: 3 and 6 are the gen and ctx movers' core budgets (6 and 12 a machine), 8 a larger ctx one
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            mover_py,
            "--bench-path",
            "--pages",
            "1024",
            "--threads",
            "1,3,4,6,8,12",
        ],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    for line in done.stdout.splitlines():
        if line.startswith("{"):
            record(rig, "mover_bench_path", **json.loads(line))
