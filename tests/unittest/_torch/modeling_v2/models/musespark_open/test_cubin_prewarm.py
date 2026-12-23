# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FlashInfer artifact prewarm of the sm107 targets (``musespark_open/cubin_prewarm.py``).

Ranks are threads over a fake artifact server: a cold shared directory is fetched by rank 0 alone,
per-node directories by one rank per directory, one at a time, a warm directory by nobody; a
failure on any rank raises the same error on every rank, never on one rank alone; the prewarmed
set is the image cubin package's set (copied, not downloaded) or, without one, the manifest, the
headers and the BF16 sm107a batched-GEMM cubins; the lazy-fetch watcher
returns FlashInfer's result unchanged; and the three sm107 targets run the prewarm first in
``load_weights``."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir()
)
_PKG = _REPO / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"


def _load():
    # By path: the module imports nothing from tensorrt_llm or flashinfer at import time.
    spec = importlib.util.spec_from_file_location("_ms_cubin_prewarm", _PKG / "cubin_prewarm.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve the module's annotations through it
    spec.loader.exec_module(mod)
    return mod


CP = _load()

BASE = "8ec29a98/batched_gemm-x/"
GOOD = [
    "Bmm_Bfloat16_Bfloat16Bfloat16_Fp32_t128x8x64_s5_swiGlu_dynB_sm107a.cubin",
    "Bmm_Bfloat16_Bfloat16Bfloat16_Fp32_t128x16x64_s5_dynB_sm107a.cubin",
]
SKIP = [
    "Bmm_Bfloat16_Bfloat16Bfloat16_Fp32_t128x8x64_s5_swiGlu_dynB_sm100f.cubin",
    "Bmm_Bfloat16_E2m1E2m1_Fp32_t128x8x256_s4_dynB_sm107a.cubin",
    "Bmm_E4m3_E4m3E4m3_Fp32_t128x8x128_s4_sm107a.cubin",
]
HEADERS = ["include/flashinferMetaInfo.h", "include/trtllmGen_bmm_export/BatchedGemmEnums.h"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Remote:
    """The artifact server: path -> bytes, with a log of (fetching root, path)."""

    def __init__(self, fail=()):
        files = {BASE + n: f"cubin {n}".encode() for n in GOOD + SKIP}
        files.update({BASE + h: f"header {h}".encode() for h in HEADERS})
        manifest = "".join(f"{_sha(d)}  {p[len(BASE) :]}\n" for p, d in files.items())
        self.manifest_sha = _sha(manifest.encode())
        files[BASE + "checksums.txt"] = manifest.encode()
        self.files = files
        self.fail = set(fail)
        self.log = []
        self.lock = threading.Lock()


def _store(remote, root, seed=None):
    def fetch(artifact, sha, session=None):
        with remote.lock:
            remote.log.append((root, artifact))
        if artifact in remote.fail or artifact not in remote.files:
            return b""
        dest = Path(root) / artifact
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(remote.files[artifact])
        return remote.files[artifact]

    return CP.Store(root=str(root), seed_root=str(seed) if seed else None, fetch=fetch)


def _seed(remote, top, rels):
    """An image cubin package at ``top`` holding ``rels`` (relative to the artifact package)."""
    for rel in rels:
        dest = Path(top) / BASE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(remote.files[BASE + rel])
    return top


def _package(remote, loads, fail_load_on=None):
    def load():
        rank = threading.current_thread().name
        loads.append(rank)
        if fail_load_on is not None and rank == fail_load_on:
            raise OSError("module load failed")

    return CP.Package("bmm", BASE, remote.manifest_sha, CP.BMM_BF16_SM107, load)


def _run(n, roots, remote, fail_load_on=None, seed=None):
    """Run ``agree`` on ``n`` thread ranks; rank r uses directory ``roots[r]``. Returns per-rank
    results (stats dict or the raised exception) and the module-load log."""
    barrier = threading.Barrier(n, timeout=20)
    slots, lock = {}, threading.Lock()
    loads, results = [], [None] * n

    def make_allgather(rank):
        calls = [0]

        def allgather(value):
            key = calls[0]
            calls[0] += 1
            with lock:
                slots.setdefault(key, [None] * n)[rank] = value
            barrier.wait()
            out = list(slots[key])
            barrier.wait()
            return out

        return allgather

    package = _package(remote, loads, fail_load_on)

    def body(rank):
        try:
            results[rank] = CP.agree(
                rank,
                make_allgather(rank),
                _store(remote, roots[rank], seed),
                [package],
                host=f"h{rank}",
            )
        except Exception as error:
            results[rank] = error

    threads = [threading.Thread(target=body, args=(r,), name=str(r)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    return results, loads


def _fetched(remote):
    return [(Path(root).name, a) for root, a in remote.log]


def test_wanted_is_manifest_headers_and_bf16_sm107a_cubins():
    remote = Remote()
    pkg = _package(remote, [])
    got = [a for a, _ in CP.wanted(pkg, remote.files[BASE + "checksums.txt"].decode())]
    assert got == [BASE + h for h in HEADERS] + [BASE + c for c in GOOD]


def test_cold_shared_dir_rank0_fetches_alone(tmp_path):
    remote = Remote()
    root = tmp_path / "shared"
    results, loads = _run(8, [root] * 8, remote)
    assert all(isinstance(r, dict) for r in results), results
    assert results[0]["rank0_fetched"] == 1 + len(HEADERS) + len(GOOD)
    assert results[0]["files"] == 1 + len(HEADERS) + len(GOOD)
    assert results[0]["fillers"] == 1
    fetched = _fetched(remote)
    assert len(fetched) == len(set(fetched)) == 1 + len(HEADERS) + len(GOOD)
    assert not any(BASE + s == a for _, a in fetched for s in SKIP)
    # rank 0 loads in its fetch, then every rank loads
    assert sorted(loads) == sorted(["0"] + [str(r) for r in range(8)])


def test_per_node_dirs_one_fetcher_per_dir(tmp_path):
    remote = Remote()
    roots = [tmp_path / f"node{r // 4}" for r in range(12)]
    results, _ = _run(12, roots, remote)
    assert all(isinstance(r, dict) for r in results), results
    assert results[0]["fillers"] == 3
    per_dir = {}
    for d, a in _fetched(remote):
        per_dir.setdefault(d, []).append(a)
    assert sorted(per_dir) == ["node0", "node1", "node2"]
    for files in per_dir.values():
        assert len(files) == len(set(files)) == 1 + len(HEADERS) + len(GOOD)


def test_warm_dir_downloads_nothing(tmp_path):
    remote = Remote()
    root = tmp_path / "warm"
    _run(4, [root] * 4, remote)
    remote.log.clear()
    results, _ = _run(4, [root] * 4, remote)
    assert all(isinstance(r, dict) for r in results), results
    assert results[0]["rank0_fetched"] == 0 and results[0]["fillers"] == 1
    assert remote.log == []


def test_corrupt_file_is_refetched(tmp_path):
    remote = Remote()
    root = tmp_path / "d"
    _run(2, [root] * 2, remote)
    (root / BASE / GOOD[0]).write_bytes(b"truncated")
    remote.log.clear()
    results, _ = _run(2, [root] * 2, remote)
    assert all(isinstance(r, dict) for r in results), results
    assert _fetched(remote) == [("d", BASE + GOOD[0])]


def test_image_set_is_copied_not_downloaded(tmp_path):
    remote = Remote()
    rels = ["checksums.txt", HEADERS[0], GOOD[0], SKIP[0]]
    seed = _seed(remote, tmp_path / "image", rels)
    results, _ = _run(4, [tmp_path / "cold"] * 4, remote, seed=seed)
    assert all(isinstance(r, dict) for r in results), results
    # the image's set (any arch / dtype it holds) is the prewarmed set, copied: no download
    assert results[0]["files"] == len(rels)
    assert (results[0]["rank0_copied"], results[0]["rank0_fetched"]) == (len(rels), 0)
    assert remote.log == []
    for rel in rels:
        assert (tmp_path / "cold" / BASE / rel).read_bytes() == remote.files[BASE + rel]
    assert not (tmp_path / "cold" / BASE / GOOD[1]).exists()  # not in the image set


def test_image_dir_as_the_cubin_dir_is_a_noop(tmp_path):
    remote = Remote()
    seed = _seed(remote, tmp_path / "image", ["checksums.txt", HEADERS[0], GOOD[0]])
    results, _ = _run(4, [seed] * 4, remote, seed=seed)
    assert all(isinstance(r, dict) for r in results), results
    assert (results[0]["rank0_copied"], results[0]["rank0_fetched"]) == (0, 0)
    assert remote.log == []


def test_corrupt_image_file_is_downloaded(tmp_path):
    remote = Remote()
    seed = _seed(remote, tmp_path / "image", ["checksums.txt", GOOD[0], GOOD[1]])
    (seed / BASE / GOOD[1]).write_bytes(b"bad")
    results, _ = _run(2, [tmp_path / "cold"] * 2, remote, seed=seed)
    assert all(isinstance(r, dict) for r in results), results
    assert (results[0]["rank0_copied"], results[0]["rank0_fetched"]) == (2, 1)
    assert _fetched(remote) == [("cold", BASE + GOOD[1])]


def test_files_only_package_loads_nothing(tmp_path):
    remote = Remote()
    store = _store(remote, tmp_path / "d")
    pkg = CP.Package("fmha", BASE, remote.manifest_sha, None, None)
    stats = CP.agree(0, lambda v: [v], store, [pkg], host="h")
    assert stats["files"] == 1 + len(HEADERS)


def _same_error_everywhere(results, *needles):
    assert all(isinstance(r, RuntimeError) for r in results), results
    assert len({str(r) for r in results}) == 1
    for needle in needles:
        assert needle in str(results[0])


def test_unfetchable_file_raises_on_every_rank(tmp_path):
    remote = Remote(fail={BASE + GOOD[1]})
    results, _ = _run(4, [tmp_path / "d"] * 4, remote)
    _same_error_everywhere(results, "rank 0 fetch failed on rank 0 (h0)", GOOD[1])


def test_unfetchable_file_on_a_second_node_raises_on_every_rank(tmp_path):
    remote = Remote()
    roots = [tmp_path / f"node{r // 2}" for r in range(4)]
    _run(2, roots[:2], remote)  # node0 warm
    remote.fail = {BASE + GOOD[0]}
    results, _ = _run(4, roots, remote)
    _same_error_everywhere(results, "rank 2's fetch", "(h2)", GOOD[0])


def test_module_load_failure_on_one_rank_raises_on_every_rank(tmp_path):
    remote = Remote()
    results, _ = _run(4, [tmp_path / "d"] * 4, remote, fail_load_on="3")
    _same_error_everywhere(results, "module load failed on rank 3 (h3)", "OSError")


def test_rank0_module_load_failure_raises_on_every_rank(tmp_path):
    remote = Remote()
    results, _ = _run(4, [tmp_path / "d"] * 4, remote, fail_load_on="0")
    _same_error_everywhere(results, "rank 0 fetch failed on rank 0", "OSError")


def test_single_process_allgather_object(tmp_path):
    remote = Remote()
    store = _store(remote, tmp_path / "d")
    stats = CP.agree(0, lambda v: v, store, [_package(remote, [])], host="h")
    assert stats["files"] == 1 + len(HEADERS) + len(GOOD)


def test_watch_lazy_fetches_logs_once_and_returns_unchanged(tmp_path, monkeypatch):
    calls, logged = [], []
    (tmp_path / "have.cubin").write_bytes(b"x")

    def get_artifact(file_name, sha256, session=None):
        calls.append(file_name)
        return b"data:" + file_name.encode()

    cl = types.SimpleNamespace(get_artifact=get_artifact)
    env = types.SimpleNamespace(FLASHINFER_CUBIN_DIR=tmp_path)
    jit = types.ModuleType("flashinfer.jit")
    jit.cubin_loader, jit.env = cl, env
    fi = types.ModuleType("flashinfer")
    fi.jit = jit
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setitem(sys.modules, "flashinfer.jit", jit)
    monkeypatch.setattr(CP, "_watch_seen", set())
    assert CP.watch_lazy_fetches(logged.append)
    assert not CP.watch_lazy_fetches(logged.append)  # idempotent
    assert cl.get_artifact("have.cubin", "s") == b"data:have.cubin"
    assert cl.get_artifact("new.cubin", "s") == b"data:new.cubin"
    assert cl.get_artifact("new.cubin", "s") == b"data:new.cubin"
    assert calls == ["have.cubin", "new.cubin", "new.cubin"]
    assert logged == [f"{CP.TAG}: lazy fetch after prewarm: new.cubin"]


@pytest.mark.parametrize(
    "target, call",
    [
        ("tep", "_cubin_prewarm.prewarm(self.model_config.mapping)"),
        ("pp", "_cubin_prewarm.prewarm(self.model_config.mapping)"),
        ("dep", "_cubin_prewarm.prewarm(self.model_config.mapping, attention_fmha=True)"),
    ],
)
def test_targets_prewarm_first_in_load_weights(target, call):
    src = (_PKG / f"muse_spark_open_816b_a42b_nvfp4__sm_107__{target}" / "modeling.py").read_text()
    body = src[src.index("    def load_weights(self, weights, weight_mapper=None):") :]
    body = body[: body.index("\n    def ", 1)]
    assert body.count(call) == 1
    assert body.index(call) < body.index("_weights.load(self, weights, weight_mapper")
    assert os.path.basename(str(_PKG / "cubin_prewarm.py")) == "cubin_prewarm.py"
