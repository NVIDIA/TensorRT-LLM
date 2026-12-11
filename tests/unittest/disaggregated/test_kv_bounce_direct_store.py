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
"""Tests for the opt-in direct store (TRTLLM_KV_BOUNCE_DIRECT_STORE).

The CPU tests check the switches, the chunk plan derived from the handle probe, the export payload
round trip and the address translation. The GPU tests check that the capped copy lands exactly the
bytes of the bounce path (gather into a contiguous region, then scatter), and that a pool exported
through its fabric handles and mapped again receives, bit for bit, the pool content the bounce path
produces.
"""

import struct

import numpy as np
import pytest

try:
    from tensorrt_llm._torch.disaggregation.native.bounce import direct_store as ds
    from tensorrt_llm._torch.disaggregation.native.bounce import gather_scatter as bgs

    _HAVE_CUDA_BINDINGS = True
except ImportError:  # pragma: no cover - CPU-only env without CUDA bindings
    _HAVE_CUDA_BINDINGS = False

needs_bindings = pytest.mark.skipif(not _HAVE_CUDA_BINDINGS, reason="needs the CUDA bindings")

_ENV = "TRTLLM_KV_BOUNCE_DIRECT_STORE"
_CTAS_ENV = "TRTLLM_KV_BOUNCE_DIRECT_STORE_CTAS"
_MIB = 1024 * 1024

# ---------------------------------------------------------------------------
# knobs
# ---------------------------------------------------------------------------


@needs_bindings
@pytest.mark.parametrize("raw, expected", [(None, False), ("", False), ("0", False), ("1", True)])
def test_direct_store_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, raw)
    assert ds.direct_store_from_env() is expected


@needs_bindings
@pytest.mark.parametrize("raw", ["2", "true", "on"])
def test_direct_store_rejects_bad_value(monkeypatch, raw):
    monkeypatch.setenv(_ENV, raw)
    with pytest.raises(ValueError, match=_ENV):
        ds.direct_store_from_env()


@needs_bindings
def test_direct_store_ctas(monkeypatch):
    monkeypatch.delenv(_CTAS_ENV, raising=False)
    assert ds.direct_store_ctas_from_env() == ds.DEFAULT_CTAS
    monkeypatch.setenv(_CTAS_ENV, "32")
    assert ds.direct_store_ctas_from_env() == 32
    for bad in ("0", "-4", "x"):
        monkeypatch.setenv(_CTAS_ENV, bad)
        with pytest.raises(ValueError, match=_CTAS_ENV):
            ds.direct_store_ctas_from_env()


# ---------------------------------------------------------------------------
# chunk plan, payload, translation
# ---------------------------------------------------------------------------


@needs_bindings
def test_plan_chunks_aligned_and_offset():
    # 16-step chunks; the range starts 4 steps into chunk A and ends 6 steps into chunk D
    handles = [1] * 12 + [2] * 16 + [3] * 16 + [4] * 6
    chunk, first, starts = ds.plan_chunks(handles)
    assert (chunk, first, starts) == (16, 4, [0, 12, 28, 44])
    chunk, first, starts = ds.plan_chunks([7] * 16 + [8] * 16 + [9] * 16)
    assert (chunk, first, starts) == (16, 0, [0, 16, 32])


@needs_bindings
@pytest.mark.parametrize(
    "handles",
    [
        [1] * 16,  # one run: the chunk size and offset are unknowable
        [1] * 8 + [2] * 8,  # two runs: same
        [1] * 16 + [2] * 8 + [3] * 16,  # uneven inner run
        [1] * 20 + [2] * 16 + [3] * 16,  # edge run longer than a chunk
        [1] * 16 + [2] * 16 + [1] * 16,  # one allocation at two places
    ],
)
def test_plan_chunks_rejects(handles):
    with pytest.raises(ValueError):
        ds.plan_chunks(handles)


@needs_bindings
def test_payload_round_trip_and_rejects():
    blobs = [bytes([i]) * 64 for i in range(3)]
    payload = b"".join(
        [
            struct.pack("<II", 1, 1),
            struct.pack("<QQQQI", 0x10000000, 80 * _MIB, 32 * _MIB, 8 * _MIB, 3),
            *blobs,
        ]
    )
    (base, size, chunk, first, got) = ds.parse_pool_handles(payload)[0]
    assert (base, size, chunk, first, got) == (0x10000000, 80 * _MIB, 32 * _MIB, 8 * _MIB, blobs)
    with pytest.raises(ValueError, match="trailing"):
        ds.parse_pool_handles(payload + b"x")
    with pytest.raises(ValueError, match="version"):
        ds.parse_pool_handles(struct.pack("<II", 9, 0))
    too_big = payload.replace(struct.pack("<Q", 80 * _MIB), struct.pack("<Q", 96 * _MIB), 1)
    with pytest.raises(ValueError, match="exceeds"):
        ds.parse_pool_handles(too_big)


@needs_bindings
def test_translate():
    pools = ds.PeerPools.__new__(ds.PeerPools)
    pools._bases = np.array([0x1000, 0x9000], dtype=np.int64)
    pools._ends = np.array([0x5000, 0xA000], dtype=np.int64)
    pools._local = np.array([0x100000, 0x200000], dtype=np.int64)
    pools._reservations = []
    got = pools.translate(np.array([0x1000, 0x4F00, 0x9100]), np.array([256, 256, 256]))
    assert got.tolist() == [0x100000, 0x103F00, 0x200100]
    assert pools.translate(np.array([0x4F80]), np.array([256])) is None  # crosses the end
    assert pools.translate(np.array([0x800]), np.array([16])) is None  # below every pool
    assert pools.translate(np.array([0x6000]), np.array([16])) is None  # in the gap
    assert pools.translate(np.array([], dtype=np.int64), np.array([])).size == 0


# ---------------------------------------------------------------------------
# GPU: bitwise against the bounce path
# ---------------------------------------------------------------------------


def _gpu():
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    if not _HAVE_CUDA_BINDINGS or not torch.cuda.is_available():
        return None
    return torch


def _fragments(rng, n_frags, pool_bytes, frag_choices):
    """Disjoint destination fragments in a pool, sizes mixed and 16-byte aligned."""
    sizes = rng.choice(frag_choices, size=n_frags).astype(np.int64)
    slot = int(max(frag_choices))
    slots = rng.choice(pool_bytes // slot, size=n_frags, replace=False).astype(np.int64)
    return slots * slot, sizes


@pytest.mark.skipif(_gpu() is None, reason="needs a GPU")
@pytest.mark.parametrize("num_programs", [1, 7, 64])
def test_capped_copy_matches_bounce_path(num_programs):
    torch = _gpu()
    rng = np.random.default_rng(num_programs)
    pool_bytes = 64 * _MIB
    src_pool = torch.randint(0, 256, (pool_bytes,), dtype=torch.uint8, device="cuda")
    dst_direct = torch.zeros(pool_bytes, dtype=torch.uint8, device="cuda")
    dst_bounce = torch.zeros(pool_bytes, dtype=torch.uint8, device="cuda")
    src_off, sizes = _fragments(rng, 3000, pool_bytes, [16, 2048, 4096, 8192, 8208])
    dst_off, _ = _fragments(rng, 3000, pool_bytes, [8208])
    stream = torch.cuda.current_stream().cuda_stream
    src = src_pool.data_ptr() + src_off
    # bounce path: gather into one contiguous region, scatter it out
    region = torch.empty(int(sizes.sum()), dtype=torch.uint8, device="cuda")
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    bgs.gather_contiguous(region.data_ptr(), src, sizes, offsets, stream=stream)
    torch.cuda.synchronize()
    bgs.scatter_contiguous(
        region.data_ptr(), dst_bounce.data_ptr() + dst_off, sizes, offsets, stream=stream
    )
    torch.cuda.synchronize()
    bgs.copy_fragments_capped(
        dst_direct.data_ptr() + dst_off, src, sizes, stream, num_programs=num_programs
    )
    torch.cuda.synchronize()
    assert torch.equal(dst_direct, dst_bounce)
    assert int(dst_bounce.ne(0).sum()) > 0


@pytest.mark.skipif(_gpu() is None, reason="needs a GPU")
def test_exported_pool_receives_bounce_path_bytes():
    """An exported pool written through its re-imported mapping holds the bounce path's bytes.

    The pool is a fabric region built like a cache pool; the range starts and ends inside a chunk.
    """
    torch = _gpu()
    from tensorrt_llm._torch.disaggregation.native.bounce.buffer import Buffer

    chunk = 32 * _MIB
    try:
        pool = Buffer(6 * chunk, chunk, name="direct_store_test_pool")
    except Exception as e:  # noqa: BLE001 - a GPU without fabric VMM cannot run this test
        pytest.skip(f"fabric VMM unavailable: {e}")
    reference = torch.zeros(pool.size, dtype=torch.uint8, device="cuda")
    try:
        # register a range that starts and ends inside a chunk, as a pool inside a larger region
        base = pool.base_ptr + 8 * _MIB
        size = pool.size - 8 * _MIB - 6 * _MIB
        try:
            payload = ds.export_pool_handles([(base, size)])
        except RuntimeError as e:
            pytest.skip(f"fabric export unavailable: {e}")
        peer = ds.PeerPools(payload, torch.cuda.current_device())
        try:
            rng = np.random.default_rng(3)
            src_pool = torch.randint(0, 256, (16 * _MIB,), dtype=torch.uint8, device="cuda")
            src_off, sizes = _fragments(rng, 1500, 16 * _MIB, [4096, 8192])
            dst_off, _ = _fragments(rng, 1500, size, [8192])
            src = src_pool.data_ptr() + src_off
            stream = torch.cuda.current_stream().cuda_stream
            # the receiver-side addresses, as the writer computes them
            dst_remote = base + dst_off
            local = peer.translate(dst_remote, sizes)
            assert local is not None
            assert peer.translate(np.array([base + size]), np.array([16])) is None
            # direct store through the mapping
            bgs.copy_fragments_capped(local, src, sizes, stream, num_programs=16)
            torch.cuda.synchronize()
            # bounce path into a plain buffer at the same offsets
            region = torch.empty(int(sizes.sum()), dtype=torch.uint8, device="cuda")
            offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
            bgs.gather_contiguous(region.data_ptr(), src, sizes, offsets, stream=stream)
            torch.cuda.synchronize()
            bgs.scatter_contiguous(
                region.data_ptr(),
                reference.data_ptr() + 8 * _MIB + dst_off,
                sizes,
                offsets,
                stream=stream,
                tuned=True,
            )
            torch.cuda.synchronize()
            # read the pool back through its own (owner) address
            owner_view = torch.empty(pool.size, dtype=torch.uint8, device="cuda")
            from cuda.bindings import runtime as cudart

            from tensorrt_llm._utils import CUASSERT

            CUASSERT(
                cudart.cudaMemcpy(
                    owner_view.data_ptr(),
                    pool.base_ptr,
                    pool.size,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                )
            )
            torch.cuda.synchronize()
            window = slice(8 * _MIB, 8 * _MIB + size)
            assert torch.equal(owner_view[window], reference[window])
        finally:
            peer.close()
    finally:
        pool.close()
