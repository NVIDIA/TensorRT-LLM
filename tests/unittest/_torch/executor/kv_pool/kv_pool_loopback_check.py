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
"""Does a NIC loopback RDMA READ work on this node -- this node's NIC reading this node's GPU into this node's host
arena -- on the pool's NIXL / UCX rc path? (A generation machine's mover lands its
pulls of its own GPUs in its own arena.)

Two processes on one node, each side made the way the pool makes it:
- the generation side (this process): a KV cache manager v2 pool on GPU `--device` (the image's C++ manager, its
  cuMem pieces), filled with a pattern, registered by gen_side.NixlGenSource as a generation rank registers its pool
  (gen_side.pool_spans): tensorrt_llm's transfer agent, UCX rc (UCX_TLS rc,cuda_copy,self) on the VF rails with the
  RoCE GID index, from TRTLLM_KV_POOL_GEN_SOURCE_UCX_NET_DEVICES / _GID_INDEX as on a generation rank;
- the mover side (a child process, `--mover SPEC OUT`): no CUDA context and no tensorrt_llm, the kv_pool package
  loaded from its directory as the mover loads it; a cuMem host arena on the GPU's host NUMA node
  (arena.create_arena, the mover's backend; one 2 GiB segment, enough for the pad), a pad of it registered by
  mover.make_gen_source (NIXL
  Python, UCX_TLS rc,self: no CUDA transport, the gate's net devices and GID index) and NixlPullSource.read of the
  generation side's pages: an RDMA READ by this node's NIC from this node's GPU into this node's host memory.
At 4 MiB, 64 MiB and 1 GiB (1 MiB pages, one request each, distinct pages per size), each size read `--repeats` times
into a pad cleared first; every byte is compared with the pattern; each read is timed from its post to its completion
(the mover's own polling). UCX's protocol selection (UCX_PROTO_INFO in the mover side) names the transport and the
devices the reads went over; a read that went over anything but rc fails the check.

    python3 kv_pool_loopback_check.py [--device 0] [--sizes 4M,64M,1G] [--repeats 3] [--net-devices ...]
                                      [--gid-index 3] [--timeout-s 60] [--pool-gib 0]

Prints exactly one line on stdout, `loopback READ: PASS ...` or `loopback READ: FAIL at <step>: ...` (the step that
failed: pool, pattern, register, arena, pad, connect, read <size> or compare <size> -- so a failure to make memory is
never read as a failed READ; everything else goes to stderr); exit status 0 on PASS, 1 on FAIL. Runs inside the gate
image with this tree's kv_pool, as the GPU smoke does.
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAGE = 1 << 20  # one full-attention page, one RDMA request
MIB = 1 << 20
SEED, STEP = (
    0x0123456789ABCDEF,
    0x9E3779B97F4A7C15,
)  # word w of the pool holds w * STEP + SEED (mod 2^64)
CHUNK_WORDS = 8 << 20  # 64 MiB of pattern at a time
FA_GROUP = 1
INSTANCE, RANK = "loopback", 0
MOVER_TLS, GEN_TLS = "rc,self", "rc,cuda_copy,self"
#: what a transport token of UCX_PROTO_INFO looks like: <transport>/<device>
TRANSPORT_RE = re.compile(
    r"\b((?:rc|dc|ud)_(?:mlx5|verbs)|cuda_ipc|cuda_copy|gdr_copy|tcp|sysv|posix|cma|knem|"
    r"xpmem|self)/([A-Za-z0-9_.:-]+)"
)
NIC_TRANSPORTS = ("rc_mlx5", "rc_verbs")


def log(msg: str) -> None:
    print(f"[loopback] {msg}", file=sys.stderr, flush=True)


def pattern(first_word: int, words: int) -> np.ndarray:
    """Words [first_word, first_word + words) of the pool's pattern."""
    w = np.arange(first_word, first_word + words, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return w * np.uint64(STEP) + np.uint64(SEED)


def parse_size(text: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([KMG]?)i?B?\s*", text, re.IGNORECASE)
    if not m:
        raise ValueError(f"size {text!r}: like 4M, 64M, 1G")
    return int(m.group(1)) << {"": 0, "K": 10, "M": 20, "G": 30}[m.group(2).upper()]


def plan(sizes: Sequence[int]) -> List[Tuple[int, int]]:
    """(first page, pages) of each size: distinct pages, so no read can pass by finding an earlier read's bytes."""
    out, at = [], 0
    for size in sizes:
        if size <= 0 or size % PAGE:
            raise ValueError(f"size {size} B: a positive multiple of the {PAGE >> 20} MiB page")
        out.append((at, size // PAGE))
        at += size // PAGE
    return out


def transports(text: str) -> List[str]:
    """The transport/device pairs UCX_PROTO_INFO printed for remote memory reads (every pair it printed, if its
    tables carry no read section)."""
    lines = text.splitlines()
    picked, in_read = [], False
    for line in lines:
        low = line.lower()
        if "+---" in line:
            continue
        if "|" in line and ("ucp_get" in low or "remote memory read" in low or "rma get" in low):
            in_read = True
            continue
        if "|" in line and (
            "ucp_put" in low
            or "remote memory write" in low
            or "ucp_am" in low
            or "tag" in low
            or "stream" in low
            or "atomic" in low
        ):
            in_read = False
        if in_read:
            picked += [f"{t}/{d}" for t, d in TRANSPORT_RE.findall(line)]
    if not picked:
        picked = [f"{t}/{d}" for t, d in TRANSPORT_RE.findall(text)]
    return sorted(set(picked))


def gbps(nbytes: int, seconds: float) -> float:
    return nbytes / seconds / 1e9 if seconds > 0 else float("inf")


def label(nbytes: int) -> str:
    return f"{nbytes >> 30}GiB" if nbytes % (1 << 30) == 0 else f"{nbytes >> 20}MiB"


# ---------------------------------------------------------------------------------------------------------------
# the mover side (a child process: no CUDA context, no tensorrt_llm)


def load_pool(pkg_dir: str):
    """The kv_pool package from its directory, as package `kv_pool` (relative imports only: no tensorrt_llm), as the
    mover runs it."""
    spec = importlib.util.spec_from_file_location(
        "kv_pool", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["kv_pool"] = pkg
    spec.loader.exec_module(pkg)
    from kv_pool import arena, mover, protocol

    return arena, mover, protocol


def mover_side(spec: Dict, *, nixl=None, driver=None, progress: Optional[Dict] = None) -> Dict:
    """Read the generation side's pages into a pad of this node's host arena, every byte checked. `nixl` / `driver`:
    stand-ins (the CPU test of this script); otherwise NIXL Python and the cuMem driver. `progress["step"]`: the step
    under way (what a failure is reported at)."""
    progress = progress if progress is not None else {}
    progress["step"] = "load"
    pool_arena, mover, protocol = load_pool(spec["kv_pool_dir"])
    if nixl is None and "tensorrt_llm" in sys.modules:
        raise RuntimeError("the mover side imported tensorrt_llm")
    numa, device, seg = int(spec["numa"]), int(spec["device"]), int(spec["segment_bytes"])
    pad_bytes = max(n for _, n in spec["plan"]) * PAGE
    machine = spec.get("machine") or "loopback0"
    out: Dict = {"numa": numa, "reads": {}, "ok": False}
    started = time.perf_counter()
    options = {"segment_bytes": seg, "devices_by_numa": {numa: [device]}, "device_access": False}
    if driver is not None:
        options["driver"] = driver
    progress["step"] = "arena"
    arena = pool_arena.create_arena(machine, {numa: seg}, kind="cumem", **options)
    source = None
    try:
        out["arena_s"] = round(time.perf_counter() - started, 2)
        out["arena_kind"] = getattr(arena, "kind", type(arena).__name__)
        grains = -(-pad_bytes // protocol.GRAIN_BYTES)
        pad = [numa, 0, 0, grains]
        cfg = {
            "kind": "nixl",
            "ucx_tls": MOVER_TLS,
            "net_devices": spec["net_devices"],
            "gid_index": spec["gid_index"],
            "threads": 4,
        }
        started = time.perf_counter()
        progress["step"] = "pad"
        source = mover.make_gen_source(
            cfg,
            arena,
            [pad],
            fa_group=FA_GROUP,
            name=f"kvpool-loopback-mover-{os.getpid()}",
            nixl=nixl,
        )
        progress["step"] = "connect"
        source.connect({f"{INSTANCE}/{RANK}": spec["gen_source"]})
        out["connect_s"] = round(time.perf_counter() - started, 2)
        if source.counts.get("connected") != 1:
            raise RuntimeError(
                f"the mover's NIXL agent did not connect to the generation side: {source.counts}"
            )
        view = np.frombuffer(arena.view(protocol.Grains(machine, *pad)), dtype=np.uint64)
        base = arena.address(protocol.Grains(machine, *pad))
        for first, pages in spec["plan"]:
            size = pages * PAGE
            dsts = [[(base + i * PAGE, PAGE)] for i in range(pages)]
            times, bad = [], 0
            for _ in range(int(spec["repeats"])):
                view[: size // 8] = 0
                progress["step"] = f"read {label(size)}"
                t0 = time.perf_counter()
                source.read(
                    INSTANCE,
                    RANK,
                    0,
                    list(range(first, first + pages)),
                    dsts,
                    float(spec["timeout_s"]),
                )
                times.append(time.perf_counter() - t0)
                progress["step"] = f"compare {label(size)}"
                for w0 in range(
                    0, size // 8, CHUNK_WORDS
                ):  # every byte, against the pattern of its source pages
                    n = min(CHUNK_WORDS, size // 8 - w0)
                    got = view[w0 : w0 + n]
                    want = pattern(first * PAGE // 8 + w0, n)
                    bad += int(np.count_nonzero(got != want))
            times.sort()
            out["reads"][str(size)] = {
                "pages": pages,
                "seconds": [round(t, 6) for t in times],
                "gbps_median": round(gbps(size, times[len(times) // 2]), 2),
                "gbps_best": round(gbps(size, times[0]), 2),
                "bad_words": bad,
            }
            log(f"{label(size)}: {out['reads'][str(size)]}")
        out["counts"] = dict(source.counts)
        out["ok"] = all(r["bad_words"] == 0 for r in out["reads"].values())
        progress["step"] = "compare"
        return out
    finally:
        if source is not None:
            source.close()  # its registration of the pad goes before the pad does
        arena.close()


def mover_main(spec_path: str, out_path: str) -> int:
    progress: Dict = {}
    try:
        result = mover_side(json.load(open(spec_path)), progress=progress)
    except Exception as exc:  # noqa: BLE001 - reported to the generation side, which prints the verdict
        traceback.print_exc()
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "step": progress.get("step", "start"),
        }
    with open(out_path, "w") as f:
        json.dump(result, f)
    return 0  # main's caller ends the process at once (no library teardown after the answer)


# ---------------------------------------------------------------------------------------------------------------
# the generation side (this process)


def gen_side(a, progress: Dict) -> Tuple[bool, str]:
    progress["step"] = "pool"
    import torch
    from cuda.bindings import driver as cu

    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as pool_arena
    from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side as kv_gen
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        GpuCacheTierConfig,
        KVCacheManager,
        KVCacheManagerConfig,
    )

    sizes = [parse_size(s) for s in a.sizes.split(",") if s.strip()]
    steps = plan(sizes)
    need = sum(n for _, n in steps) * PAGE
    dev = int(a.device)
    torch.cuda.set_device(dev)
    torch.empty(1, device=f"cuda:{dev}")
    numa = pool_arena.CuMemDriver().host_numa(dev)
    net = (
        a.net_devices
        or os.environ.get(kv_gen.GEN_SOURCE_DEVICES_ENV, "").strip()
        or kv_gen.VF_RAILS
    )
    gid = str(a.gid_index or os.environ.get(kv_gen.GEN_SOURCE_GID_ENV, "").strip() or "3")
    facts = (
        f"GPU {dev} -> host arena NUMA {numa}; UCX_TLS mover {MOVER_TLS} / gen {GEN_TLS}, GID {gid}, "
        f"devices {net}; {PAGE >> 20} MiB requests, {a.repeats} reads a size, every byte checked"
    )
    quota = max(int(a.pool_gib * (1 << 30)), need + 64 * MIB)
    started = time.perf_counter()
    manager = KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(quota=quota)],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE)])
            ],
        )
    )
    source = None
    try:
        spans = kv_gen.pool_spans(manager, dev)
        if len(spans) != 1 or spans[0][1] < need:
            return False, f"the KV cache manager's pool is not one span of {need} B: {spans}"
        base = int(spans[0][0])
        progress["step"] = "pattern"
        for w0 in range(0, need // 8, CHUNK_WORDS):  # the pattern, 64 MiB at a time
            chunk = pattern(w0, min(CHUNK_WORDS, need // 8 - w0))
            (err,) = cu.cuMemcpyHtoD(base + 8 * w0, chunk.ctypes.data, chunk.nbytes)
            if err != cu.CUresult.CUDA_SUCCESS:
                return False, f"cuMemcpyHtoD into the pool failed: {err}"
        torch.cuda.synchronize()
        log(
            f"pool of {spans[0][1] / (1 << 30):.2f} GiB on GPU {dev} at {base:#x}, {need >> 20} MiB of pattern, "
            f"{time.perf_counter() - started:.1f} s"
        )
        progress["step"] = "register"
        source = kv_gen.NixlGenSource(
            name=f"kvpool-loopback-gen-{os.getpid()}",
            rank=0,
            world=1,
            spans=spans,
            regions={FA_GROUP: [[base, PAGE, PAGE]]},
            page_bytes=PAGE,
            net_devices=net,
            gid_index=gid,
            threads=False,
        )
        desc = source.describe(timeout_s=float(a.timeout_s))
        if desc is None:
            return False, f"the generation side's NIXL registration failed: {source.error}; {facts}"
        log(f"generation side registered in {desc.get('register_s')} s")
        progress["step"] = "mover"
        with tempfile.TemporaryDirectory(prefix="kvpool-loopback-") as tmp:
            spec = {
                "kv_pool_dir": os.path.dirname(kv_gen.__file__),
                "gen_source": desc,
                "device": dev,
                "numa": numa,
                "plan": steps,
                "repeats": int(a.repeats),
                "timeout_s": float(a.timeout_s),
                "net_devices": net,
                "gid_index": gid,
                "segment_bytes": int(a.segment_gib * (1 << 30)),
            }
            spec_path, out_path, log_path = (
                os.path.join(tmp, n) for n in ("spec.json", "out.json", "mover.log")
            )
            json.dump(spec, open(spec_path, "w"))
            # the job's environment, as the mover gets it (make_gen_source sets UCX_TLS / _NET_DEVICES / _IB_GID_INDEX),
            # plus UCX's protocol tables
            env = dict(os.environ, UCX_PROTO_INFO="y", PYTHONDONTWRITEBYTECODE="1")
            with open(log_path, "w") as child_log:
                try:
                    done = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            os.path.abspath(__file__),
                            "--mover",
                            spec_path,
                            out_path,
                        ],
                        stdout=child_log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        timeout=float(a.deadline_s),
                    )
                except subprocess.TimeoutExpired:
                    return False, f"the mover side did not finish in {a.deadline_s:g} s; {facts}"
            text = open(log_path, errors="replace").read()
            sys.stderr.write(text)
            if done.returncode != 0 or not os.path.exists(out_path):
                return False, f"the mover side exited {done.returncode}; {facts}"
            result = json.load(open(out_path))
        used = transports(text)
        reads = result.get("reads") or {}
        rates = ", ".join(f"{label(int(s))} {r['gbps_median']:.2f} GB/s" for s, r in reads.items())
        where = f"transport {'+'.join(used) if used else 'not printed by UCX (mover UCX_TLS ' + MOVER_TLS + ')'}"
        if not result.get("ok"):
            progress["step"] = result.get("step") or "compare"
            bad = {label(int(s)): r["bad_words"] for s, r in reads.items() if r.get("bad_words")}
            why = result.get("error") or f"bytes differ from the pattern (words per size: {bad})"
            return False, f"{why}; {rates}; {where}; {facts}"
        off_nic = [
            u for u in used if u.split("/")[0] not in NIC_TRANSPORTS and u.split("/")[0] != "self"
        ]
        if off_nic:
            return (
                False,
                f"the reads went over {'+'.join(off_nic)}, not the NIC; {rates}; {where}; {facts}",
            )
        return True, f"{rates}; {where}; arena {result.get('arena_kind')}; {facts}"
    finally:
        if source is not None:
            source.close()  # its registration of the pool goes before the pool does
        manager.shutdown()


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "--mover":
        return mover_main(argv[1], argv[2])
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", "0") or 0))
    p.add_argument("--sizes", default="4M,64M,1G")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--net-devices",
        default="",
        help="UCX_NET_DEVICES of both agents (default: the gen source's)",
    )
    p.add_argument(
        "--gid-index",
        default="",
        help="UCX_IB_GID_INDEX of both agents (default: the gen source's, 3)",
    )
    p.add_argument(
        "--timeout-s", type=float, default=60.0, help="a registration's or one read's deadline"
    )
    p.add_argument(
        "--deadline-s", type=float, default=300.0, help="the mover side's whole deadline"
    )
    p.add_argument(
        "--pool-gib",
        type=float,
        default=0.0,
        help="the GPU pool's quota (default: just what is read; a "
        "larger pool has larger cuMem pieces, as a generation rank's)",
    )
    p.add_argument(
        "--segment-gib",
        type=float,
        default=2.0,
        help="the host arena's one segment (2 GiB: enough for the "
        "1 GiB pad, and far less to ask of the node than the mover's 16 GiB ones)",
    )
    a = p.parse_args(argv)
    real_stdout = os.dup(1)
    os.dup2(2, 1)  # everything but the verdict to stderr, the C++ libraries' prints included
    progress: Dict = {}
    try:
        ok, text = gen_side(a, progress)
    except Exception as exc:  # noqa: BLE001 - the verdict line says what failed
        traceback.print_exc()
        ok, text = False, f"{type(exc).__name__}: {exc}"
    sys.stdout.flush()
    os.dup2(real_stdout, 1)
    verdict = "PASS" if ok else f"FAIL at {progress.get('step', 'start')}:"
    line = f"loopback READ: {verdict} {' '.join(text.split())}"
    os.write(1, (line + "\n").encode())
    return 0 if ok else 1


FINALIZE_WATCHDOG_S = 15.0


def _finalize_mpi(code: int) -> None:
    """MPI_Finalize if tensorrt_llm brought MPI up (its PMIx client, under srun): an exit without it makes slurmstepd
    log a PMIx error and kill the step, though the step's status stays COMPLETED. A watchdog ends the process
    with the verdict's status if the call has not returned in FINALIZE_WATCHDOG_S (with NIXL / UCX endpoints still open
    it may hang)."""
    mpi4py = sys.modules.get("mpi4py.MPI")
    if mpi4py is None:
        return

    def give_up() -> None:
        log(f"MPI_Finalize did not return in {FINALIZE_WATCHDOG_S:g} s: exiting without it")
        sys.stderr.flush()
        os._exit(code)

    watchdog = threading.Timer(FINALIZE_WATCHDOG_S, give_up)
    watchdog.daemon = True
    watchdog.start()
    try:
        if mpi4py.Is_initialized() and not mpi4py.Is_finalized():
            mpi4py.Finalize()
    except Exception as exc:  # noqa: BLE001 - the verdict is already out
        log(f"MPI_Finalize failed: {type(exc).__name__}: {exc}")
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    _finalize_mpi(code)
    os._exit(
        code
    )  # the verdict is out: no NIXL / UCX / CUDA teardown may hang or change the status
