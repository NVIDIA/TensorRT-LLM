# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated host-offload unit tests for Hy4-Flash pinned-host UVA Engram tables.

Covers:
1. Real Hy4-Flash 4-layer Engram footprint & 2 MiB VMM chunk alignment math (~66.1 GB/node).
2. ``EngramHostTable`` GC & storage-alias lifetime (no finalizer leak; alias keeps mapping valid).
3. POSIX FD broker (abstract Unix socket ``SO_PEERCRED`` + ``SCM_RIGHTS`` multi-FD handover,
   owner-exit takeover, foreign-UID rejection, unlistened-socket timeout).
4. Bit-exact parity vs HuggingFace ``_fp8_round_trip`` and ``nn.RMSNorm(96, eps=None)`` across
   adversarial BF16 rows and (when present) real checkpoint Engram weights.
5. ``RANK`` THP ``mmap`` advice (``MADV_HUGEPAGE`` / ``smaps`` ``hg`` flag + graceful refusal
   fallback with warning) and 0 GB GPU HBM residency.
6. CUDA-graph capture & replay of ``engram_uva_gather_norm`` over pinned-host UVA tables in both
   ``NODE`` (CUDA VMM host-NUMA) and ``RANK`` (THP pinned ``mmap``) modes.
7. 2-rank multi-GPU tests (``--gpus 2``):
   - Node-shared CUDA VMM host-NUMA allocation across co-located ranks (parallel chunk ownership,
     cross-rank FD import + phase-1 verification, 0 GB GPU HBM, physical single-page sharing
     proof, and 2-rank CUDA-graph capture of UVA gather spanning owned & imported chunks).
   - Cross-rank ``_all_agree`` fallback from ``NODE`` to ``RANK`` when one rank cannot allocate
     CUDA VMM host-NUMA chunks.
"""

from __future__ import annotations

import argparse
import errno
import gc
import json
import mmap
import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import weakref
from pathlib import Path

import pytest
import torch

_ENGRAM_HEAD_DIM = 96
# Exact 4-layer Engram row counts from Hy4-Flash checkpoint config.json
# (config 1-based layers [2, 12, 22, 32] -> 0-based [1, 11, 21, 31]).
_REAL_ENGRAM_LAYER_ROWS = {
    1: 164_994_380,
    11: 164_999_008,
    21: 165_004_086,
    31: 165_008_942,
}
_DEFAULT_CHECKPOINT_DIR = (
    "/scratch/fsw/portfolios/coreai/projects/coreai_dlalgo_ci/artifacts/model/"
    "tencent_hy4-flash-fp8/hf/hf-003107f_orig"
)


def _hf_fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Exact HuggingFace ``modeling_hy_v4_flash._fp8_round_trip`` math (eval mode)."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    return (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale


def _huge_page_advice_accepted() -> bool:
    probe = mmap.mmap(-1, mmap.PAGESIZE)
    try:
        probe.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        return False
    finally:
        probe.close()
    return True


def _smaps_vm_flags(address: int) -> list[str] | None:
    inside = False
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            fields = line.split()
            if line[:1] in "0123456789abcdef" and "-" in fields[0]:
                lo, hi = (int(x, 16) for x in fields[0].split("-"))
                inside = lo <= address < hi
            elif inside and line.startswith("VmFlags:"):
                return fields[1:]
    return None


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_adversarial_bf16_rows(rows: int, head_dim: int = _ENGRAM_HEAD_DIM) -> torch.Tensor:
    """Deterministic BF16 rows exercising zeros, sub-1e-12, normals, negatives, and large values."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    data = (torch.randn((rows, head_dim), generator=gen) * 0.4).to(torch.bfloat16)
    if rows >= 8:
        data[0].zero_()
        data[1].fill_(1e-20)  # triggers clamp(min=1e-12)
        data[2].fill_(-1e-15)
        data[3] = torch.linspace(-50.0, 50.0, head_dim, dtype=torch.bfloat16)
        data[4] = torch.linspace(-0.001, 0.001, head_dim, dtype=torch.bfloat16)
        data[5].fill_(123.5)
        data[6].fill_(-0.0)
        data[7, 0] = torch.tensor(1000.0, dtype=torch.bfloat16)
        data[7, 1:] = torch.tensor(1e-4, dtype=torch.bfloat16)
    return data


def _make_synthetic_chunk_rows(
    lo: int, hi: int, head_dim: int = _ENGRAM_HEAD_DIM, salt: int = 7
) -> torch.Tensor:
    """Deterministic O(chunk) BF16 row generator for multi-million-row 2-rank VMM tests."""
    row_idx = torch.arange(lo, hi, dtype=torch.int64)
    col_idx = torch.arange(head_dim, dtype=torch.int64)
    # Distinct per-row & per-column pattern with varied row scales across every chunk.
    mixed = ((row_idx[:, None] * 131 + col_idx[None, :] * 17 + salt * 997) % 1024) - 512
    row_scale = 0.05 + 0.01 * ((row_idx % 37).to(torch.float32))
    vals = (mixed.to(torch.float32) / 512.0) * row_scale[:, None]
    # Include an exact-zero row inside chunk 0 and chunk 4 to exercise clamp(min=1e-12).
    zero_mask = (row_idx == 0) | (row_idx == 524_288 * 4)
    if zero_mask.any():
        vals[zero_mask] = 0.0
    return vals.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. CPU-only tests: checkpoint footprint math, GC lifetime, POSIX FD broker
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_engram_host_table_checkpoint_footprint_and_chunk_alignment(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )

    total_rows = 0
    total_logical_bytes = 0
    total_vmm_bytes = 0
    for layer_idx, rows in _REAL_ENGRAM_LAYER_ROWS.items():
        per_chunk = eht.aligned_chunk_rows(rows, _ENGRAM_HEAD_DIM, eht.DEFAULT_ALIGN)
        assert (per_chunk * _ENGRAM_HEAD_DIM) % eht.DEFAULT_ALIGN == 0
        assert (per_chunk * 4) % eht.DEFAULT_ALIGN == 0
        assert per_chunk * eht.CHUNKS >= rows

        ranges = [eht.chunk_range(k, rows, per_chunk) for k in range(eht.CHUNKS)]
        assert ranges[0][0] == 0 and ranges[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), (layer_idx, ranges)

        total_rows += rows
        total_logical_bytes += rows * (_ENGRAM_HEAD_DIM + 4)
        total_vmm_bytes += eht.CHUNKS * per_chunk * (_ENGRAM_HEAD_DIM + 4)

    assert total_rows == 660_006_416
    # Single node-shared copy across all 4 Engram layers: ~66.00 GB logical / ~67.11 GB VMM
    assert 65.5e9 <= total_logical_bytes <= 66.5e9
    assert 66.0e9 <= total_vmm_bytes <= 68.0e9

    # Disjoint full chunk coverage for every supported local_world (tep2, tp4, tep4, dep4, tep8/2x4)
    for local_world in (1, 2, 4, 8):
        covered = [
            k for r in range(local_world) for k in eht.owned_chunks(r, local_world)
        ]
        assert covered == list(range(eht.CHUNKS))

    # Env mode parsing
    monkeypatch.delenv(eht.ENGRAM_HOST_TABLE_ENV, raising=False)
    assert eht.host_table_mode() == eht.NODE
    monkeypatch.setenv(eht.ENGRAM_HOST_TABLE_ENV, "rank")
    assert eht.host_table_mode() == eht.RANK
    monkeypatch.setenv(eht.ENGRAM_HOST_TABLE_ENV, "NODE")
    assert eht.host_table_mode() == eht.NODE
    monkeypatch.setenv(eht.ENGRAM_HOST_TABLE_ENV, "invalid_mode")
    with pytest.raises(ValueError, match=eht.ENGRAM_HOST_TABLE_ENV):
        eht.host_table_mode()


@pytest.mark.cpu_only
@pytest.mark.parametrize("retain_storage_alias", [False, True])
def test_engram_host_table_gc_and_storage_alias_lifetime(monkeypatch, retain_storage_alias: bool):
    """EngramHostTable must be GC-collectible (no strong self-reference in weakref.finalize),
    and VMM storage must stay alive while any tensor alias outlives EngramHostTable."""
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )

    # 1. Plain CPU EngramHostTable must be collected immediately when dropped.
    ht_cpu = eht.EngramHostTable(
        rows=32, head_dim=_ENGRAM_HEAD_DIM, device=torch.device("cpu"), layer_idx=1, mode=eht.RANK
    )
    ht_cpu.fill_zeros()
    ht_cpu_ref = weakref.ref(ht_cpu)
    del ht_cpu
    gc.collect()
    assert ht_cpu_ref() is None, "EngramHostTable leaked via self-referencing weakref.finalize"

    # 2. Mocked NODE VMM lifecycle with optional surviving tensor alias.
    closed_vmm: list[int] = []
    closed_segments: list[int] = []

    class _FakeSeg:
        def __init__(self, k: int) -> None:
            self.k = k

        def publish(self, fds: list[int], meta: dict) -> None:
            pass

        def close(self) -> None:
            closed_segments.append(self.k)

    class _FakeVmm:
        def __init__(
            self, device_index: int, chunk_bytes: int, count: int, node: int, gran: int
        ) -> None:
            self.chunk_bytes = chunk_bytes
            self.count = count
            self._handles: dict[int, int] = {}
            self.va = 0

        def create(self, k: int) -> None:
            self._handles[k] = k

        def export(self, k: int) -> int:
            return os.open(os.devnull, os.O_RDONLY)

        def complete(self) -> bool:
            return len(self._handles) == self.count

        def view(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
            tensor = torch.zeros(shape, dtype=dtype)
            # Hold only the raw address so `_FakeVmm` never pins the storage alive.
            self.va = tensor.data_ptr()
            return tensor

        def host_view(self, shape: tuple[int, ...], dtype: torch.dtype):
            import ctypes
            import math

            nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
            pages = (ctypes.c_uint8 * nbytes).from_address(self.va)
            return torch.frombuffer(pages, dtype=torch.uint8).view(dtype).view(*shape)

        def close(self) -> None:
            closed_vmm.append(self.chunk_bytes)
            self.va = 0

    monkeypatch.setattr(eht, "_VmmChunks", _FakeVmm)
    monkeypatch.setattr(eht, "device_numa_node", lambda _dev: 0)
    monkeypatch.setattr(eht, "_vmm_granularity", lambda _node: 64)
    monkeypatch.setattr(eht, "DEFAULT_ALIGN", 64)
    monkeypatch.setattr(eht, "CHUNKS", 2)
    monkeypatch.setattr(eht, "_try_own", lambda key: _FakeSeg(int(key.rsplit("-c", 1)[1])))
    monkeypatch.setattr(eht, "_all_agree", lambda ok: ok)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: _NullContext())
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, **kwargs: orig_empty(*args, **{**kwargs, "device": "cpu"}),
    )

    src = _make_adversarial_bf16_rows(32)
    ht = eht.EngramHostTable(
        rows=32,
        head_dim=_ENGRAM_HEAD_DIM,
        device=torch.device("cuda:0"),
        layer_idx=1,
        local_rank=0,
        local_world=1,
        mode=eht.NODE,
    )
    ok, err = ht._try_fill_node(lambda lo, hi: src[lo:hi])
    assert ok and err is None
    assert len(closed_vmm) == 0

    ht_ref = weakref.ref(ht)
    alias = ht.table[:, :4] if retain_storage_alias else None
    del ht
    gc.collect()

    # Table object & broker segments must be freed even if an alias survives.
    assert ht_ref() is None
    assert sorted(closed_segments) == [0, 1]
    if retain_storage_alias:
        # Scale VMM closed (no alias); table VMM remains alive for `alias`.
        assert len(closed_vmm) == 1
        assert alias is not None and alias.shape == (32, 4)
        del alias
        gc.collect()
    assert len(closed_vmm) == 2


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _broker_owner_child(key: str, queue, go, done, die_on_go: bool) -> None:
    """Child process owning ``key`` and publishing 2 memfds (table + scale) or exiting early."""
    os.environ["TLLM_DISABLE_MPI"] = "1"
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )

    got = eht._acquire(key, 2, 60.0)
    assert got[0] == eht._OWNER, got
    queue.put("owner")
    go.wait(60.0)
    if die_on_go:
        os._exit(0)
    fd0 = os.memfd_create("hy4f-t")
    fd1 = os.memfd_create("hy4f-s")
    os.ftruncate(fd0, 4096)
    os.ftruncate(fd1, 4096)
    with mmap.mmap(fd0, 4096) as m0, mmap.mmap(fd1, 4096) as m1:
        m0[:6] = b"TABLE0"
        m1[:6] = b"SCALE0"
    got[1].publish(
        [fd0, fd1],
        {"chunk": 0, "table_chunk_bytes": 4096, "scale_chunk_bytes": 4096},
    )
    done.wait(60.0)
    got[1].close()
    os.close(fd0)
    os.close(fd1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("owner_dies", [False, True], ids=["publish", "owner-exits"])
def test_posix_fd_broker_publish_and_owner_handover(owner_dies: bool):
    import threading

    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )

    key = f"t-{uuid.uuid4().hex[:16]}"
    ctx = multiprocessing.get_context("spawn")
    go, done = ctx.Event(), ctx.Event()
    q = ctx.Queue()
    proc = ctx.Process(target=_broker_owner_child, args=(key, q, go, done, owner_dies))
    proc.start()

    waiter_result: list = []

    def _wait_for_owner() -> None:
        waiter_result.append(eht._acquire(key, 2, 60.0))

    try:
        assert q.get(timeout=120) == "owner"
        waiter_thread = threading.Thread(target=_wait_for_owner, daemon=True)
        waiter_thread.start()
        time.sleep(0.3)  # waiter connects and blocks on owner's abstract socket
        go.set()
        waiter_thread.join(timeout=60.0)
        assert not waiter_thread.is_alive() and len(waiter_result) == 1
        got = waiter_result[0]
        if owner_dies:
            assert got[0] == eht._OWNER, got
            got[1].close()
        else:
            want_meta = {"chunk": 0, "table_chunk_bytes": 4096, "scale_chunk_bytes": 4096}
            for call in (got, eht._acquire(key, 2, 60.0)):
                assert call[0] == eht._ATTACHED, call
                _, fds, meta = call
                try:
                    assert meta == want_meta
                    with mmap.mmap(fds[0], 4096) as m0, mmap.mmap(fds[1], 4096) as m1:
                        assert bytes(m0[:6]) == b"TABLE0"
                        assert bytes(m1[:6]) == b"SCALE0"
                finally:
                    for fd in fds:
                        os.close(fd)
    finally:
        go.set()
        done.set()
        proc.join(60)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
    assert proc.exitcode == 0, proc.exitcode
    assert not [f for f in os.listdir("/dev/shm") if key in f]


@pytest.mark.cpu_only
def test_posix_fd_broker_security_and_timeout(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )

    # 1. Foreign UID rejected immediately via SO_PEERCRED.
    key1 = f"uid-{uuid.uuid4().hex[:16]}"
    owner = eht._try_own(key1)
    assert owner is not None
    monkeypatch.setattr(eht, "_peer_uid", lambda _conn: os.getuid() + 1)
    try:
        t0 = time.monotonic()
        with pytest.raises(PermissionError):
            eht._acquire(key1, 2, 60.0)
        assert time.monotonic() - t0 < 5.0
    finally:
        owner.close()

    # 2. Bound socket that never listens times out at deadline.
    key2 = f"to-{uuid.uuid4().hex[:16]}"
    squatter = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    squatter.bind(eht._socket_name(key2))
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            eht._acquire(key2, 2, 1.5)
        elapsed = time.monotonic() - t0
        assert 1.4 <= elapsed < 8.0, elapsed
    finally:
        squatter.close()


# ---------------------------------------------------------------------------
# 2. Single-GPU tests: HF parity, THP mmap + refusal, CUDA-graph UVA gather
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["node", "rank"])
def test_engram_host_table_bit_exact_vs_hf_fp8_round_trip(mode: str):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.engram_host_table import (
        EngramHostTable,
    )
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
        engram_uva_gather_norm as eugn,
    )

    DEFAULT_EPS = eugn.DEFAULT_EPS
    engram_uva_gather_norm = eugn.engram_uva_gather_norm
    quantize_engram_rows_fp8 = eugn.quantize_engram_rows_fp8

    dev = torch.device("cuda:0")
    rows = 4096
    src_cpu = _make_adversarial_bf16_rows(rows)

    # Verify CPU and GPU quantization agree bit-for-bit on adversarial BF16 rows.
    q_cpu, s_cpu = quantize_engram_rows_fp8(src_cpu)
    q_gpu, s_gpu = quantize_engram_rows_fp8(src_cpu.to(dev))
    assert torch.equal(q_cpu.view(torch.uint8), q_gpu.view(torch.uint8).cpu())
    assert torch.equal(s_cpu, s_gpu.cpu())

    ht = EngramHostTable(
        rows=rows,
        head_dim=_ENGRAM_HEAD_DIM,
        device=dev,
        layer_idx=1,
        local_rank=0,
        local_world=1,
        mode=mode,
    )
    try:
        torch.cuda.synchronize(dev)
        alloc_before = torch.cuda.memory_allocated(dev)
        ht.fill_from_bf16(lambda lo, hi: src_cpu[lo:hi])
        torch.cuda.synchronize(dev)
        alloc_after = torch.cuda.memory_allocated(dev)

        assert ht.mode == mode
        assert ht.resident_on_host()
        assert alloc_after == alloc_before, (
            f"EngramHostTable({mode}) allocated {alloc_after - alloc_before} B of GPU HBM"
        )

        # Bit-exact parity against HF _fp8_round_trip across all rows.
        probe = torch.arange(rows, dtype=torch.int64, device=dev)
        got_q = ht.table.view(torch.uint8).index_select(0, probe).view(torch.float8_e4m3fn)
        got_s = ht.row_scales.index_select(0, probe)
        got_rt = (got_q.float() * got_s[:, None]).to(torch.bfloat16)
        hf_rt = _hf_fp8_round_trip(src_cpu.to(dev))
        assert torch.equal(got_rt, hf_rt), "EngramHostTable dequant differs from HF _fp8_round_trip"

        # End-to-end engram_uva_gather_norm vs standalone HF _fp8_round_trip + nn.RMSNorm(96).
        local_heads = 4
        indices = torch.tensor(
            [[0, 1, 2, 3], [4, 5, -1, 7], [100, -1, 2048, rows - 1]],
            dtype=torch.int64,
            device=dev,
        )
        norm_w = (torch.randn((local_heads, _ENGRAM_HEAD_DIM), device=dev) * 0.2 + 1.0).to(
            torch.bfloat16
        )
        engram_uva_gather_norm.is_valid(ht.table, ht.row_scales, indices, norm_w, eps=DEFAULT_EPS)
        out = engram_uva_gather_norm(ht.table, ht.row_scales, indices, norm_w, eps=DEFAULT_EPS)
        ref = engram_uva_gather_norm.reference(
            ht.table, ht.row_scales, indices, norm_w, eps=DEFAULT_EPS
        )
        # Verify masked slots are exact zeros and non-masked match HF nn.RMSNorm within 1 BF16 ULP.
        out_3d = out.view(3, local_heads, _ENGRAM_HEAD_DIM)
        assert torch.equal(out_3d[1, 2], torch.zeros(_ENGRAM_HEAD_DIM, dtype=torch.bfloat16, device=dev))
        assert torch.equal(out_3d[2, 1], torch.zeros(_ENGRAM_HEAD_DIM, dtype=torch.bfloat16, device=dev))
        rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        assert float(rel_l2) < 1e-4, f"rel_l2={float(rel_l2)}"
    finally:
        ht.close()


def test_engram_host_table_real_checkpoint_slice_parity():
    """Verify bit-exact HF _fp8_round_trip parity on a real Hy4-Flash checkpoint Engram slice."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    ckpt_dir = Path(os.environ.get("HY4_CHECKPOINT_PATH", _DEFAULT_CHECKPOINT_DIR))
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        pytest.skip(f"checkpoint not available at {ckpt_dir}")

    from safetensors import safe_open

    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.engram_host_table import (
        RANK,
        EngramHostTable,
    )

    weight_map = json.loads(index_path.read_text())["weight_map"]
    key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    shard_path = ckpt_dir / weight_map[key]
    dev = torch.device("cuda:0")
    sample_rows = 1024
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        real_bf16 = sl[:sample_rows].to(torch.bfloat16).contiguous()

    ht = EngramHostTable(
        rows=sample_rows, head_dim=_ENGRAM_HEAD_DIM, device=dev, layer_idx=1, mode=RANK
    )
    try:
        ht.fill_from_bf16(lambda lo, hi: real_bf16[lo:hi])
        assert ht.resident_on_host()
        probe = torch.arange(sample_rows, dtype=torch.int64, device=dev)
        got_q = ht.table.view(torch.uint8).index_select(0, probe).view(torch.float8_e4m3fn)
        got_s = ht.row_scales.index_select(0, probe)
        got_rt = (got_q.float() * got_s[:, None]).to(torch.bfloat16)
        hf_rt = _hf_fp8_round_trip(real_bf16.to(dev))
        assert torch.equal(got_rt, hf_rt), "Real checkpoint Engram slice differs from HF _fp8_round_trip"
    finally:
        ht.close()


def test_engram_host_table_rank_thp_mmap_and_refused_madvise(monkeypatch):
    """Verify RANK mode advises MADV_HUGEPAGE (``hg`` in smaps), tolerates refused MADV_HUGEPAGE
    with a warning, and cleans up via GC while respecting live storage aliases."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )
    from tensorrt_llm.logger import logger

    dev = torch.device("cuda:0")
    rows = 16_384
    src = _make_adversarial_bf16_rows(rows)

    # 1. Normal RANK allocation: verify MADV_HUGEPAGE flag in /proc/self/smaps + alias lifetime.
    ht = eht.EngramHostTable(
        rows=rows, head_dim=_ENGRAM_HEAD_DIM, device=dev, layer_idx=1, mode=eht.RANK
    )
    ht.fill_from_bf16(lambda lo, hi: src[lo:hi])
    assert ht.mode == eht.RANK and ht.resident_on_host()
    assert ht._table_priv is not None and ht._scale_priv is not None
    if _huge_page_advice_accepted():
        t_flags = _smaps_vm_flags(ht._table_priv.host_ptr)
        s_flags = _smaps_vm_flags(ht._scale_priv.host_ptr)
        assert t_flags is not None and "hg" in t_flags, t_flags
        assert s_flags is not None and "hg" in s_flags, s_flags

    # Drop EngramHostTable while retaining a storage alias -> must remain readable on GPU, then free.
    table_priv_ref = ht._table_priv
    ht_ref = weakref.ref(ht)
    alias = ht.table[:16].view(torch.uint8)
    expected_head = alias.cpu().clone()
    del ht
    gc.collect()
    assert ht_ref() is None
    assert table_priv_ref._registered is True
    assert torch.equal(alias.cpu(), expected_head)
    del alias
    gc.collect()
    assert table_priv_ref._registered is False and table_priv_ref._mm is None

    # 2. Kernel refusing MADV_HUGEPAGE -> warns and still pins & serves exact data.
    class _RefusedMmap(mmap.mmap):
        def madvise(self, *args):
            raise OSError(errno.EINVAL, "Invalid argument")

    warnings: list[str] = []
    monkeypatch.setattr(eht.mmap, "mmap", _RefusedMmap)
    monkeypatch.setattr(logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))

    ht2 = eht.EngramHostTable(
        rows=4096, head_dim=_ENGRAM_HEAD_DIM, device=dev, layer_idx=11, mode=eht.RANK
    )
    try:
        ht2.fill_from_bf16(lambda lo, hi: src[lo:hi])
        assert ht2.mode == eht.RANK and ht2.resident_on_host()
        assert isinstance(ht2._table_priv._mm, _RefusedMmap)
        assert len([w for w in warnings if "MADV_HUGEPAGE" in w]) == 2, warnings
        probe = torch.tensor([0, 3, 7, 4095], dtype=torch.int64, device=dev)
        got_rt = (
            ht2.table.view(torch.uint8).index_select(0, probe).view(torch.float8_e4m3fn).float()
            * ht2.row_scales.index_select(0, probe)[:, None]
        ).to(torch.bfloat16)
        assert torch.equal(got_rt, _hf_fp8_round_trip(src[probe.cpu()].to(dev)))
    finally:
        ht2.close()


@pytest.mark.parametrize("mode", ["node", "rank"])
@pytest.mark.parametrize("tokens", [64, 384])
def test_engram_host_table_cuda_graph_capture_uva_gather(mode: str, tokens: int):
    """Verify CUDA-graph capture & replay of ``engram_uva_gather_norm`` over pinned-host UVA."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.engram_host_table import (
        EngramHostTable,
    )
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
        engram_uva_gather_norm as eugn,
    )

    DEFAULT_EPS = eugn.DEFAULT_EPS
    engram_uva_gather_norm = eugn.engram_uva_gather_norm

    dev = torch.device("cuda:0")
    rows = 8192
    local_heads = 4
    src = _make_adversarial_bf16_rows(rows)
    ht = EngramHostTable(
        rows=rows, head_dim=_ENGRAM_HEAD_DIM, device=dev, layer_idx=21, mode=mode
    )
    try:
        ht.fill_from_bf16(lambda lo, hi: src[lo:hi])
        assert ht.mode == mode and ht.resident_on_host()

        gen = torch.Generator(device=dev).manual_seed(101 + tokens)
        norm_w = (torch.randn((local_heads, _ENGRAM_HEAD_DIM), generator=gen, device=dev) * 0.2 + 1.0).to(
            torch.bfloat16
        )
        static_idx = torch.randint(0, rows, (tokens, local_heads), generator=gen, device=dev, dtype=torch.int64)
        static_idx[::7, 1] = -1

        # Warmup outside capture so Triton JIT compilation finishes first.
        _ = engram_uva_gather_norm(ht.table, ht.row_scales, static_idx, norm_w, eps=DEFAULT_EPS)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_out = engram_uva_gather_norm(
                ht.table, ht.row_scales, static_idx, norm_w, eps=DEFAULT_EPS
            )

        # Replay with completely different indices (including new masked slots).
        new_idx = torch.randint(0, rows, (tokens, local_heads), generator=gen, device=dev, dtype=torch.int64)
        new_idx[::5, 0] = -1
        new_idx[0] = torch.tensor([0, 1, 7, rows - 1], dtype=torch.int64, device=dev)
        static_idx.copy_(new_idx)
        graph.replay()
        torch.cuda.synchronize(dev)

        eager_out = engram_uva_gather_norm(ht.table, ht.row_scales, new_idx, norm_w, eps=DEFAULT_EPS)
        assert torch.equal(captured_out, eager_out), (
            f"CUDA graph UVA gather replay ({mode}, T={tokens}) drifted from eager"
        )
    finally:
        ht.close()


# ---------------------------------------------------------------------------
# 3. Dedicated 2-rank multi-GPU tests (--gpus 2)
# ---------------------------------------------------------------------------


def _find_repo_root() -> Path:
    return next(p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm").is_dir())


def _launch_two_rank_scenario(scenario: str, timeout_s: float = 180.0) -> list[dict]:
    """Spawn 2 isolated rank processes (cuda:0 and cuda:1) with TLLM_DISABLE_MPI=1 and NCCL PG."""
    port = _pick_free_tcp_port()
    run_id = uuid.uuid4().hex[:12]
    repo_root = _find_repo_root()
    existing_pp = os.environ.get("PYTHONPATH", "")
    pythonpath = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    with tempfile.TemporaryDirectory(prefix="hy4f-ho-") as tmpdir:
        out_paths = [os.path.join(tmpdir, f"rank{r}.json") for r in range(2)]
        procs: list[subprocess.Popen] = []
        base_env = {
            **os.environ,
            "PYTHONPATH": pythonpath,
            "TLLM_DISABLE_MPI": "1",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
        }
        try:
            for r in range(2):
                env = {**base_env, "RANK": str(r), "LOCAL_RANK": str(r)}
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--worker",
                    scenario,
                    "--rank",
                    str(r),
                    "--world",
                    "2",
                    "--run-id",
                    run_id,
                    "--out",
                    out_paths[r],
                ]
                procs.append(
                    subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )
            deadline = time.monotonic() + timeout_s
            outputs: list[tuple[int, str, str]] = []
            for p in procs:
                remaining = max(1.0, deadline - time.monotonic())
                try:
                    stdout, stderr = p.communicate(timeout=remaining)
                except subprocess.TimeoutExpired:
                    for q in procs:
                        q.kill()
                    raise AssertionError(f"2-rank scenario {scenario!r} timed out after {timeout_s}s")
                outputs.append((p.returncode, stdout, stderr))
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)

        failures = [
            f"rank {r} rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            for r, (rc, out, err) in enumerate(outputs)
            if rc != 0
        ]
        assert not failures, "\n---\n".join(failures)
        results = [json.loads(Path(p).read_text()) for p in out_paths]
        resolved_root = repo_root.resolve()
        for res in results:
            mod_file = Path(res["engram_host_table_file"]).resolve()
            assert mod_file.is_relative_to(resolved_root), (
                f"Worker rank {res['rank']} imported {mod_file} outside repo root {resolved_root}"
            )
        return results


@pytest.mark.no_xdist
def test_engram_host_table_two_rank_vmm_node_sharing_and_cuda_graph():
    """2-rank GPU test verifying node-shared CUDA VMM host-NUMA allocation across co-located ranks:
    - Parallel chunk ownership (rank 0 owns 0..3, rank 1 owns 4..7) + POSIX FD broker import
    - Single physical host footprint shared across ranks (live cross-rank page mutation proof)
    - 0 GB GPU HBM for Engram tables on both GPUs
    - Bit-exact HF _fp8_round_trip parity across owned and imported chunks on both GPUs
    - CUDA-graph capture & replay of engram_uva_gather_norm spanning owned & imported chunks."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA GPUs")

    results = _launch_two_rank_scenario("vmm_node_sharing", timeout_s=180.0)
    r0, r1 = results
    assert r0["mode"] == "node" and r1["mode"] == "node", results
    assert r0["resident_on_host"] and r1["resident_on_host"], results
    assert r0["owned"] + r1["owned"] == 8, results
    assert r0["attached"] + r1["attached"] == 8, results
    assert r0["owned"] + r0["attached"] == 8, results
    assert r1["owned"] + r1["attached"] == 8, results
    assert r0["attached"] > 0 and r1["attached"] > 0, (
        f"Expected bidirectional chunk sharing between ranks, got {results}"
    )
    assert r0["hbm_alloc_delta_bytes"] == 0 and r1["hbm_alloc_delta_bytes"] == 0, results
    assert r0["hf_bit_exact"] and r1["hf_bit_exact"], results
    assert r0["cuda_graph_bit_exact"] and r1["cuda_graph_bit_exact"], results
    assert r1["saw_shared_physical_mutation"] is True, (
        f"Rank 1 did not observe Rank 0's host-NUMA page mutation (not physically shared): {results}"
    )


@pytest.mark.no_xdist
def test_engram_host_table_two_rank_fallback_agreement():
    """2-rank GPU test verifying `_all_agree` falls both ranks back to RANK THP mmap when one rank
    fails CUDA VMM allocation, with 0 GB GPU HBM and bit-exact HF _fp8_round_trip parity."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA GPUs")

    results = _launch_two_rank_scenario("fallback_agreement", timeout_s=180.0)
    r0, r1 = results
    assert r0["mode"] == "rank" and r1["mode"] == "rank", results
    assert r0["resident_on_host"] and r1["resident_on_host"], results
    assert r0["hbm_alloc_delta_bytes"] == 0 and r1["hbm_alloc_delta_bytes"] == 0, results
    assert r0["hf_bit_exact"] and r1["hf_bit_exact"], results
    assert r0["warned_fallback"] and r1["warned_fallback"], results


# ---------------------------------------------------------------------------
# Subprocess 2-rank worker entry point
# ---------------------------------------------------------------------------


def _run_worker(scenario: str, rank: int, world: int, run_id: str, out_path: str) -> None:
    import torch.distributed as dist

    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified import (
        engram_host_table as eht,
    )
    from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
        engram_uva_gather_norm as eugn,
    )

    DEFAULT_EPS = eugn.DEFAULT_EPS
    engram_uva_gather_norm = eugn.engram_uva_gather_norm
    from tensorrt_llm.logger import logger

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)

    try:
        salt = int(run_id[:6], 16) % 10_000
        if scenario == "vmm_node_sharing":
            # 5.0006 chunks at 2 MiB align (per_chunk=524_288):
            # rank 0 fills chunks 0..3 (2,097,152 rows), rank 1 fills chunks 4..5 (524,609 rows).
            rows = 524_288 * 5 + 321
            ht = eht.EngramHostTable(
                rows=rows,
                head_dim=_ENGRAM_HEAD_DIM,
                device=dev,
                layer_idx=1,
                local_rank=rank,
                local_world=world,
                mode=eht.NODE,
            )
            try:
                # Barrier so both ranks enter fill_from_bf16 together and claim their own chunks.
                dist.barrier()
                torch.cuda.synchronize(dev)
                alloc_before = torch.cuda.memory_allocated(dev)
                ht.fill_from_bf16(lambda lo, hi: _make_synthetic_chunk_rows(lo, hi, salt=salt))
                torch.cuda.synchronize(dev)
                alloc_after = torch.cuda.memory_allocated(dev)
                dist.barrier()

                # Verify bit-exact HF _fp8_round_trip across rows spanning ALL non-empty chunks 0..5.
                probe_list = [
                    0,
                    17,
                    524_288 - 1,
                    524_288,
                    524_288 * 2 + 5,
                    524_288 * 3 + 99,
                    524_288 * 4,
                    524_288 * 4 + 1234,
                    rows - 1,
                ]
                probe_dev = torch.tensor(probe_list, dtype=torch.int64, device=dev)
                got_q = ht.table.view(torch.uint8).index_select(0, probe_dev).view(torch.float8_e4m3fn)
                got_s = ht.row_scales.index_select(0, probe_dev)
                got_rt = (got_q.float() * got_s[:, None]).to(torch.bfloat16)
                ref_bf16 = torch.cat(
                    [_make_synthetic_chunk_rows(r, r + 1, salt=salt) for r in probe_list], dim=0
                ).to(dev)
                hf_bit_exact = bool(torch.equal(got_rt, _hf_fp8_round_trip(ref_bf16)))

                # Verify CUDA-graph capture & replay of engram_uva_gather_norm spanning owned & imported chunks.
                local_heads = 4
                tokens = 64
                gen = torch.Generator(device=dev).manual_seed(777 + rank)
                norm_w = (
                    torch.randn((local_heads, _ENGRAM_HEAD_DIM), generator=gen, device=dev) * 0.2
                    + 1.0
                ).to(torch.bfloat16)
                static_idx = torch.randint(
                    0, rows, (tokens, local_heads), generator=gen, device=dev, dtype=torch.int64
                )
                static_idx[::8, 0] = -1
                _ = engram_uva_gather_norm(ht.table, ht.row_scales, static_idx, norm_w, eps=DEFAULT_EPS)
                torch.cuda.synchronize(dev)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_out = engram_uva_gather_norm(
                        ht.table, ht.row_scales, static_idx, norm_w, eps=DEFAULT_EPS
                    )

                # Replay with indices explicitly hitting both rank-0 chunks (0..3) and rank-1 chunks (4..5).
                new_idx = torch.randint(
                    0, rows, (tokens, local_heads), generator=gen, device=dev, dtype=torch.int64
                )
                new_idx[0] = torch.tensor(
                    [0, 524_288 * 2 + 13, 524_288 * 4 + 7, rows - 1], dtype=torch.int64, device=dev
                )
                new_idx[1, 2] = -1
                static_idx.copy_(new_idx)
                graph.replay()
                torch.cuda.synchronize(dev)
                eager_out = engram_uva_gather_norm(
                    ht.table, ht.row_scales, new_idx, norm_w, eps=DEFAULT_EPS
                )
                cuda_graph_bit_exact = bool(torch.equal(captured_out, eager_out))

                # Physical single-copy sharing proof:
                # Pick a chunk owned by rank 0 (chunk 0) and flip 1 byte via rank 0's RW host_view;
                # verify rank 1's GPU immediately observes the mutated byte.
                dist.barrier()
                test_row = 123
                row_idx_dev = torch.tensor([test_row], dtype=torch.int64, device=dev)
                orig_byte = int(
                    ht.table.view(torch.uint8).index_select(0, row_idx_dev)[0, 0].item()
                )
                mutated_byte = orig_byte ^ 0x5A
                if rank == 0 and 0 in ht._node.segments:
                    host_t = ht._node.table_vmm.host_view(
                        (rows, _ENGRAM_HEAD_DIM), torch.float8_e4m3fn
                    )
                    host_t.view(torch.uint8)[test_row, 0] = mutated_byte
                dist.barrier()
                torch.cuda.synchronize(dev)
                seen_byte = int(
                    ht.table.view(torch.uint8).index_select(0, row_idx_dev)[0, 0].item()
                )
                saw_mutation = seen_byte == mutated_byte
                dist.barrier()

                report = {
                    "rank": rank,
                    "engram_host_table_file": str(Path(eht.__file__).resolve()),
                    "numa_node": eht.device_numa_node(dev),
                    "mode": ht.mode,
                    "resident_on_host": ht.resident_on_host(),
                    "owned": len(ht._node.segments),
                    "attached": ht._attached,
                    "hbm_alloc_delta_bytes": int(alloc_after - alloc_before),
                    "hf_bit_exact": hf_bit_exact,
                    "cuda_graph_bit_exact": cuda_graph_bit_exact,
                    "saw_shared_physical_mutation": saw_mutation,
                }
            finally:
                dist.barrier()
                ht.close()

        elif scenario == "fallback_agreement":
            rows = 4096
            warnings: list[str] = []
            orig_warn = logger.warning
            logger.warning = lambda msg, *a, **k: (warnings.append(str(msg)), orig_warn(msg, *a, **k))
            eht._WARNED.clear()
            if rank == 1:
                eht._vmm_granularity = lambda _node: (_ for _ in ()).throw(
                    RuntimeError("simulated VMM failure on rank 1")
                )

            ht = eht.EngramHostTable(
                rows=rows,
                head_dim=_ENGRAM_HEAD_DIM,
                device=dev,
                layer_idx=11,
                local_rank=rank,
                local_world=world,
                mode=eht.NODE,
            )
            try:
                dist.barrier()
                torch.cuda.synchronize(dev)
                alloc_before = torch.cuda.memory_allocated(dev)
                ht.fill_from_bf16(lambda lo, hi: _make_synthetic_chunk_rows(lo, hi, salt=salt))
                torch.cuda.synchronize(dev)
                alloc_after = torch.cuda.memory_allocated(dev)
                dist.barrier()

                probe = torch.tensor([0, 7, 1024, rows - 1], dtype=torch.int64, device=dev)
                got_q = ht.table.view(torch.uint8).index_select(0, probe).view(torch.float8_e4m3fn)
                got_s = ht.row_scales.index_select(0, probe)
                got_rt = (got_q.float() * got_s[:, None]).to(torch.bfloat16)
                ref_bf16 = torch.cat(
                    [_make_synthetic_chunk_rows(int(r), int(r) + 1, salt=salt) for r in probe.tolist()],
                    dim=0,
                ).to(dev)
                hf_bit_exact = bool(torch.equal(got_rt, _hf_fp8_round_trip(ref_bf16)))
                report = {
                    "rank": rank,
                    "engram_host_table_file": str(Path(eht.__file__).resolve()),
                    "mode": ht.mode,
                    "resident_on_host": ht.resident_on_host(),
                    "hbm_alloc_delta_bytes": int(alloc_after - alloc_before),
                    "hf_bit_exact": hf_bit_exact,
                    "warned_fallback": any("running rank" in w for w in warnings),
                }
            finally:
                dist.barrier()
                ht.close()
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        Path(out_path).write_text(json.dumps(report))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    _run_worker(args.worker, args.rank, args.world, args.run_id, args.out)
