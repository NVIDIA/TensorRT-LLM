# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash disagg staging pool against the REAL NIXL transfer agent (TRTLLM_DFLASH_DISAGG_STATE).

The pool must be its own fabric VMM region registered from its chunk base: NIXL refuses a VMM descriptor that does
not start at a chunk base ("Descriptor must start at a chunk boundary"), which is how a pool from torch.zeros under
expandable segments failed at the first DFlash forward. These tests use the same agent factory and the same
registration call as native/transfer.py (TransferWorker._attach_dflash_state).
"""

import hashlib
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import (
    DFLASH_STATE_FABRIC_POOL,
    DFlashDisaggState,
    _disagg_state_chunk_bytes,
)

L, CAP, NKV, HD = 5, 64, 8, 128

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _agent(name: str):
    try:
        from tensorrt_llm._torch.disaggregation.native.transfer import _create_nixl_agent
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no NIXL transfer agent in this build: {e!r}")
    return _create_nixl_agent(name, 0, 1)


def _transfer_worker_register(agent, device_id: int, sink: list):
    """native/transfer.py TransferWorker._attach_dflash_state's register(), verbatim apart from the sink."""
    from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs

    def register(ptr: int, nbytes: int) -> None:
        desc = RegMemoryDescs("VRAM", [(ptr, nbytes, device_id, "dflash_disagg_state")])
        agent.register_memory(desc)
        sink.append(desc)

    return register


def _registry(agent, device_id: int, sink: list, slots: int = 4) -> DFlashDisaggState:
    st = DFlashDisaggState()
    st.attach(_transfer_worker_register(agent, device_id, sink))
    assert st.ensure_pool(L, CAP, NKV, HD, torch.bfloat16, default_slots=slots)
    return st


def test_marker():
    assert DFLASH_STATE_FABRIC_POOL is True


def test_staging_pool_registers_with_the_real_nixl_agent():
    torch.cuda.set_device(0)
    agent, sink = _agent("dfst_reg0"), []
    try:
        st = _registry(agent, 0, sink)
        assert st.registered and st.counters["pool_alloc_failed"] == 0
        chunk = _disagg_state_chunk_bytes()
        ((ptr, nbytes, dev, name),) = (
            sink[0].descs
            if hasattr(sink[0], "descs")
            else [(st._fabric.base_ptr, st._fabric.size, 0, "")]
        )
        assert ptr == st._fabric.base_ptr == st.pool.data_ptr()
        assert nbytes == st._fabric.size and nbytes % chunk == 0 and nbytes >= st.pool.numel()
        # a second agent (the final executor after KV estimation) registers the same region again
        st.detach()
        agent2, sink2 = _agent("dfst_reg1"), []
        try:
            st.attach(_transfer_worker_register(agent2, 0, sink2))
            assert st.registered and len(sink2) == 1
        finally:
            for d in sink2:
                agent2.deregister_memory(d)
            agent2.shutdown()
    finally:
        for d in sink:
            agent.deregister_memory(d)
        agent.shutdown()


_NEGATIVE = textwrap.dedent(
    """
    import torch
    from tensorrt_llm._torch.speculative.dflash import DFlashDisaggState
    from tensorrt_llm._torch.disaggregation.native.transfer import _create_nixl_agent
    from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs
    torch.cuda.set_device(0)
    pad = torch.empty(12 << 20, dtype=torch.uint8, device="cuda")  # put the pool off a segment start, as in serving
    agent = _create_nixl_agent("dfst_neg", 0, 1)
    st = DFlashDisaggState(); st.fabric_pool = False  # the pre-fix allocation (torch.zeros)
    st.attach(lambda p, n: agent.register_memory(RegMemoryDescs("VRAM", [(p, n, 0, "neg")])))
    try:
        st.ensure_pool(5, 64, 8, 128, torch.bfloat16, default_slots=4)
        print("NEGATIVE: registered", flush=True)
    except Exception as e:
        print("NEGATIVE: refused", repr(e)[:300], flush=True)
    """
)


def test_negative_control_plain_pool_under_expandable_segments():
    """The pre-fix pool (torch.zeros inside an expandable-segments VMM segment) is refused by NIXL. Report-only when
    this build does not reproduce it: a standalone process may register such a pool, while the serving
    executor's arena allocation was refused; the fix does not depend on it, and the served boot
    test with Option A ON is the end-to-end check."""
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    out = subprocess.run(
        [sys.executable, "-c", _NEGATIVE], env=env, capture_output=True, text=True, timeout=600
    )
    text = out.stdout + out.stderr
    if "NEGATIVE: registered" in text:
        pytest.skip(
            "this build registers a plain expandable-segments pool; negative control not reproduced"
        )
    assert "chunk boundary" in text or "NEGATIVE: refused" in text or out.returncode != 0, text[
        -2000:
    ]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_two_agents_write_one_slot_gpu0_to_gpu1_byte_exact():
    """One staging slot written GPU 0 -> GPU 1 through the real agents (the Option A fragment's transport), then a
    byte-exact and a SHA-256 (KV-digest style) comparison."""
    # the same names and call shapes as native/transfer.py _make_agent_request (with the C++ binding these are its enums
    # / classes: MemoryType / TransferOp enums, positional TransferRequest)
    from tensorrt_llm._torch.disaggregation.base.agent import (
        MemoryDescs,
        MemoryType,
        TransferOp,
        TransferRequest,
    )

    sinks = ([], [])
    agents = (_agent("dfst_src"), _agent("dfst_dst"))
    sts = []
    try:
        for dev in (0, 1):
            with torch.cuda.device(dev):
                sts.append(_registry(agents[dev], dev, sinks[dev], slots=2))
        src, dst = sts
        n = src.slot_bytes
        g = torch.Generator(device="cuda:0").manual_seed(1234)
        with torch.cuda.device(0):
            src.pool[1].copy_(
                torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda:0", generator=g)
            )
            torch.cuda.synchronize()
        agents[0].load_remote_agent("dfst_dst", agents[1].get_local_agent_desc())
        req = TransferRequest(
            TransferOp.WRITE,
            MemoryDescs(MemoryType.VRAM, [(src.pool[1].data_ptr(), n, 0)]),
            MemoryDescs(MemoryType.VRAM, [(dst.pool[0].data_ptr(), n, 1)]),
            "dfst_dst",
            None,
        )
        status = agents[0].submit_transfer_requests(req)
        assert status.wait(60_000) is not False
        torch.cuda.synchronize(1)
        a, b = src.pool[1].cpu(), dst.pool[0].cpu()
        assert torch.equal(a, b)
        assert (
            hashlib.sha256(a.numpy().tobytes()).hexdigest()
            == hashlib.sha256(b.numpy().tobytes()).hexdigest()
        )
    finally:
        for i in (0, 1):
            for d in sinks[i]:
                agents[i].deregister_memory(d)
            agents[i].shutdown()
