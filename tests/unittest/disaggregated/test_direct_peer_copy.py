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
"""Direct peer copy of the C++ NIXL transfer agent between two processes on two GPUs.

The receiver allocates its registered memory the way KVCacheManagerV2 does: physical chunks with
an exportable handle type (FABRIC where the device supports it, else POSIX file descriptors),
mapped back to back in one reservation. Its agent exports that memory in its AgentDesc. The sender
loads the AgentDesc, waits until the agent mapped the peer, and writes a descriptor list with odd
sizes and descriptors that cross chunk boundaries. Each case forces one copy method. The receiver
checks every byte of the region, and the sender checks from the agent statistics that the write
took the direct path with that method.
"""

import multiprocessing as mp
import os
import random
import time

import numpy as np
import pytest
from utils.util import skip_single_gpu

_N_CHUNKS = 4
_SRC_BYTES = 4 << 20
_PEER_READY_TIMEOUT_S = 120.0
_CHILD_TIMEOUT_S = 180.0


def _driver():
    from cuda.bindings import driver

    return driver


def _check(result):
    cuda = _driver()
    err = result[0] if isinstance(result, tuple) else result
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    if isinstance(result, tuple):
        return result[1] if len(result) == 2 else result[1:]
    return None


def _exportable_chunk_prop(device: int):
    """An allocation property whose handles the device can export and import, or None.

    FABRIC comes first, as in KVCacheManagerV2; POSIX file descriptors serve GPUs on one host.
    A FABRIC handle is also imported once, which fails without an IMEX channel.
    """
    cuda = _driver()
    handle_types = cuda.CUmemAllocationHandleType
    for handle_type in (
        handle_types.CU_MEM_HANDLE_TYPE_FABRIC,
        handle_types.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
    ):
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device
        prop.requestedHandleTypes = handle_type
        err, granularity = cuda.cuMemGetAllocationGranularity(
            prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            continue
        err, handle = cuda.cuMemCreate(granularity, prop, 0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            continue
        try:
            err, shareable = cuda.cuMemExportToShareableHandle(handle, handle_type, 0)
            if err != cuda.CUresult.CUDA_SUCCESS:
                continue
            if handle_type == handle_types.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR:
                os.close(int(shareable))
            else:
                err, imported = cuda.cuMemImportFromShareableHandle(shareable.getPtr(), handle_type)
                if err != cuda.CUresult.CUDA_SUCCESS:
                    continue
                cuda.cuMemRelease(imported)
            return prop, max(int(granularity), 2 << 20), handle_type.name
        finally:
            cuda.cuMemRelease(handle)
    return None


def _alloc_region(prop, chunk: int, device: int) -> tuple[int, int]:
    """Map ``_N_CHUNKS`` separate physical chunks back to back in one reservation, zeroed."""
    cuda = _driver()
    size = _N_CHUNKS * chunk
    va = int(_check(cuda.cuMemAddressReserve(size, chunk, 0, 0)))
    access = cuda.CUmemAccessDesc()
    access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    for i in range(_N_CHUNKS):
        handle = _check(cuda.cuMemCreate(chunk, prop, 0))
        _check(cuda.cuMemMap(va + i * chunk, chunk, 0, handle, 0))
        _check(cuda.cuMemRelease(handle))
    _check(cuda.cuMemSetAccess(va, size, [access], 1))
    _check(cuda.cuMemsetD8(va, 0, size))
    return va, size


def _plan(seed: int, va: int, size: int, chunk: int) -> list[tuple[int, int, int]]:
    """Descriptors ``(src_offset, dst_address, length)`` with non-overlapping destinations.

    Head-slice sizes, sizes that are not a multiple of 16 bytes, and large descriptors, with
    about a quarter placed across a chunk boundary.
    """
    rng = random.Random(seed)
    sizes = [8192, 8192, 8192, 16384, 4608, 1000, 7, 1, 65536, 300000, 1 << 20]
    descs = []
    cursor = 0
    while True:
        length = rng.choice(sizes)
        start = cursor + rng.choice([0, 0, 16, 4096, 12345])
        if rng.random() < 0.25:
            start = max(start, (start // chunk + 1) * chunk - length // 2)
        if start + length > size:
            break
        descs.append((rng.randrange(0, _SRC_BYTES - length), va + start, length))
        cursor = start + length
    rng.shuffle(descs)
    return descs


def _direct_peer_copy_config(copy_method: str):
    from tensorrt_llm.llmapi.llm_args import DirectPeerCopyConfig

    return DirectPeerCopyConfig(enable=True, copy_method=copy_method)


def _receiver(conn, device: str, copy_method: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import torch

    from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import BindingsNixlTransferAgent
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import AgentDesc

    agent = None
    try:
        torch.cuda.set_device(0)
        torch.zeros(1, device="cuda")
        exportable = _exportable_chunk_prop(0)
        if exportable is None:
            conn.send(("skip", "the device exports neither FABRIC nor POSIX_FD handles"))
            return
        prop, chunk, handle_type = exportable
        va, size = _alloc_region(prop, chunk, 0)
        agent = BindingsNixlTransferAgent(
            "rx", num_threads=1, direct_peer_copy=_direct_peer_copy_config(copy_method)
        )
        if not agent.direct_peer_copy_enabled:
            conn.send(("skip", "the receiver agent cannot serve direct peer copy"))
            return
        agent.register_memory(RegMemoryDescs("VRAM", [(va, size, 0, "kv_pool")]))
        desc = agent.get_local_agent_desc()
        assert AgentDesc.deserialize(desc).direct_peer_copy_export, "no direct peer copy export"
        conn.send(("ready", desc, va, size, chunk, handle_type))
        msg = conn.recv()
        assert msg[0] == "verify", msg
        _, descs, src = msg
        cuda = _driver()
        host = np.empty(size, dtype=np.uint8)
        _check(cuda.cuMemcpyDtoH(host.ctypes.data, va, size))
        expect = np.zeros(size, dtype=np.uint8)
        for src_off, dst, length in descs:
            expect[dst - va : dst - va + length] = src[src_off : src_off + length]
        conn.send(("result", int(np.count_nonzero(host != expect))))
        # The receiver leaves first, as a generation worker does.
        assert conn.recv()[0] == "bye"
    except Exception as e:  # Report to the parent instead of leaving it waiting.
        conn.send(("error", repr(e)))
    finally:
        if agent is not None:
            agent.shutdown()


def _stat_delta(after: dict, before: dict, key: str) -> int:
    return after[key] - before[key]


def _sender(conn, device: str, copy_method: str, rx_desc, va, size, chunk) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import torch

    from tensorrt_llm._torch.disaggregation.base.agent import (
        MemoryDescs,
        MemoryType,
        RegMemoryDescs,
        TransferOp,
        TransferRequest,
    )
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import BindingsNixlTransferAgent

    agent = None
    try:
        torch.cuda.set_device(0)
        gen = torch.Generator(device="cpu").manual_seed(1234)
        src_host = torch.randint(0, 256, (_SRC_BYTES,), dtype=torch.uint8, generator=gen)
        src = src_host.cuda()
        agent = BindingsNixlTransferAgent(
            "tx", num_threads=1, direct_peer_copy=_direct_peer_copy_config(copy_method)
        )
        if not agent.direct_peer_copy_enabled:
            conn.send(("skip", "the sender agent cannot serve direct peer copy"))
            return
        agent.register_memory(RegMemoryDescs("VRAM", [(src.data_ptr(), _SRC_BYTES, 0, "src")]))
        agent.load_remote_agent("rx", rx_desc)
        # The agent maps the peer in the background after the load.
        deadline = time.monotonic() + _PEER_READY_TIMEOUT_S
        while not agent.direct_peer_copy_peer_ready("rx"):
            stats = agent.direct_peer_copy_stats()
            if set(stats["import_failures"]) == {"posix_fd_no_nvlink"}:
                conn.send(("skip", "NVLink does not connect the two GPUs"))
                return
            if stats["import_failures"] or time.monotonic() > deadline:
                raise AssertionError(f"the sender did not map the receiver: {stats}")
            time.sleep(0.01)

        descs = _plan(5678, va, size, chunk)
        base = src.data_ptr()
        request = TransferRequest(
            TransferOp.WRITE,
            MemoryDescs(MemoryType.VRAM, [(base + s, n, 0) for s, _, n in descs]),
            MemoryDescs(MemoryType.VRAM, [(d, n, 0) for _, d, n in descs]),
            "rx",
            None,
        )
        before = agent.direct_peer_copy_stats()
        ok = agent.submit_transfer_requests(request).wait()
        after = agent.direct_peer_copy_stats()
        conn.send(("done", ok, before, after, descs, src_host.numpy()))
        assert conn.recv()[0] == "bye"
    except Exception as e:  # Report to the parent instead of leaving it waiting.
        conn.send(("error", repr(e)))
    finally:
        if agent is not None:
            agent.shutdown()


def _expect(conn, kind: str):
    if not conn.poll(_CHILD_TIMEOUT_S):
        raise AssertionError(f"no '{kind}' from the child process within {_CHILD_TIMEOUT_S} s")
    msg = conn.recv()
    if msg[0] == "error":
        raise AssertionError(f"child process failed: {msg[1]}")
    if msg[0] == "skip":
        pytest.skip(msg[1])
    assert msg[0] == kind, msg
    return msg


@skip_single_gpu
@pytest.mark.gpu2
@pytest.mark.parametrize("copy_method", ["sm_kernel", "copy_engine"])
def test_direct_peer_copy_writes_every_byte_on_the_direct_path(
    copy_method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("GPU 0 cannot access GPU 1")
    # A deterministic UCX config for the NIXL backend, as in test_agent.py. The spawned processes
    # inherit it.
    monkeypatch.setenv("UCX_TLS", "^ib,gdr_copy")
    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "1")
    ctx = mp.get_context("spawn")
    rx_conn, rx_child = ctx.Pipe()
    tx_conn, tx_child = ctx.Pipe()
    rx = ctx.Process(target=_receiver, args=(rx_child, "1", copy_method))
    rx.start()
    tx = None
    try:
        _, rx_desc, va, size, chunk, handle_type = _expect(rx_conn, "ready")
        tx = ctx.Process(
            target=_sender, args=(tx_child, "0", copy_method, rx_desc, va, size, chunk)
        )
        tx.start()
        _, ok, before, after, descs, src = _expect(tx_conn, "done")
        assert ok, f"the write failed ({handle_type})"
        rx_conn.send(("verify", descs, src))
        _, bad = _expect(rx_conn, "result")
        assert bad == 0, f"{bad} bytes differ from the descriptors' sources ({handle_type})"

        # The whole request took the forced copy method: one submission of all its bytes.
        total = sum(length for _, _, length in descs)
        other = "copy_engine" if copy_method == "sm_kernel" else "sm_kernel"
        assert _stat_delta(after, before, f"{copy_method}_submits") == 1, after
        assert _stat_delta(after, before, f"{copy_method}_bytes") == total, after
        assert _stat_delta(after, before, f"{other}_submits") == 0, after
        assert after["fallbacks"] == before["fallbacks"], after
        assert after["mapped_peers"] == 1, after
        # The plan reaches the kernel paths for odd sizes and for chunk-crossing descriptors.
        assert any(length % 16 for _, _, length in descs)
        assert any(
            (dst - va) // chunk != (dst - va + length - 1) // chunk for _, dst, length in descs
        )
    finally:
        for conn in (tx_conn, rx_conn):
            conn.send(("bye",))
        for p in (tx, rx):
            if p is not None:
                p.join(timeout=_CHILD_TIMEOUT_S)
                if p.is_alive():
                    p.kill()
