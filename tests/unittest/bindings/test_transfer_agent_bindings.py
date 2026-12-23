# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import ipaddress
import os
import socket
import subprocess
import sys
import textwrap

import numpy as np
import pytest

_RETAINED_IN_PROGRESS_TRANSFER_ROOTS: list[object] = []

# Try to import the transfer agent binding module
try:
    import tensorrt_llm.tensorrt_llm_transfer_agent_binding as tab

    HAS_TRANSFER_AGENT = True
    # Check which backends are available (compile-time flags)
    HAS_NIXL = getattr(tab, "NIXL_ENABLED", False)
    HAS_MOONCAKE = getattr(tab, "MOONCAKE_ENABLED", False)
except ImportError:
    HAS_TRANSFER_AGENT = False
    HAS_NIXL = False
    HAS_MOONCAKE = False


def _run_in_ucx_subprocess(script: str, env_overrides: dict[str, str] | None = None) -> None:
    """Run a UCX-specific NIXL test in an isolated child process.

    Keeps the native backend selector's std::call_once cache and UCX_TLS overrides from leaking
    into the parent pytest process (which may run under TRTLLM_NIXL_KVCACHE_BACKEND=LIBFABRIC or
    IB transports). Deliberately does NOT clear UCX_NET_DEVICES (cluster images pin it to a
    bindable NIC).
    """
    env = dict(os.environ)
    env["TRTLLM_NIXL_KVCACHE_BACKEND"] = "UCX"
    env["UCX_TLS"] = "^ib,gdr_copy"
    if env_overrides:
        env.update(env_overrides)
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, (
        f"UCX subprocess failed (rc={res.returncode}):\n"
        f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
    )


def _host_has_routable_ipv4():
    """Whether this host has an IPv4 address that is not loopback.

    Without one there is nothing for the agent to prefer, and the IPv6 fallback
    is the correct answer rather than a regression.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return not probe.getsockname()[0].startswith("127.")
    except OSError:
        return False


def _is_mooncake_runtime_available():
    """Check if Mooncake runtime libraries are actually available.

    HAS_MOONCAKE only indicates compile-time support. At runtime,
    DynLibLoader::dlopen searches: LD_LIBRARY_PATH -> RUNPATH -> system paths.
    We mirror this by trying the library name first (covers LD_LIBRARY_PATH
    and dev builds), then falling back to the bundled path (installed wheels).
    """
    if not HAS_MOONCAKE:
        return False

    import ctypes
    import os

    wrapper_name = "libtensorrt_llm_mooncake_wrapper.so"

    # 1) Try by name: finds via LD_LIBRARY_PATH / system paths (dev workflow)
    try:
        ctypes.CDLL(wrapper_name)
        return True
    except OSError:
        pass

    # 2) Fallback: try bundled path (installed wheel)
    try:
        binding_dir = os.path.dirname(tab.__file__)
        wrapper_path = os.path.join(binding_dir, "libs", wrapper_name)
        ctypes.CDLL(wrapper_path)
        return True
    except (OSError, AttributeError, TypeError):
        pass

    return False


HAS_MOONCAKE_RUNTIME = _is_mooncake_runtime_available()

# Try to import torch for functional tests
try:
    import torch

    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False

pytestmark = pytest.mark.skipif(
    not HAS_TRANSFER_AGENT,
    reason="Transfer agent bindings not available (tensorrt_llm_transfer_agent_binding)",
)

# =============================================================================
# Common Tests (independent of backend)
# =============================================================================


@pytest.mark.cpu_only
def test_memory_type_enum():
    """Test MemoryType enum values."""
    assert tab.MemoryType.DRAM is not None
    assert tab.MemoryType.VRAM is not None
    assert tab.MemoryType.BLK is not None
    assert tab.MemoryType.OBJ is not None
    assert tab.MemoryType.FILE is not None

    # Verify they are distinct
    assert tab.MemoryType.DRAM != tab.MemoryType.VRAM
    assert tab.MemoryType.VRAM != tab.MemoryType.BLK


@pytest.mark.cpu_only
def test_transfer_op_enum():
    """Test TransferOp enum values."""
    assert tab.TransferOp.READ is not None
    assert tab.TransferOp.WRITE is not None
    assert tab.TransferOp.READ != tab.TransferOp.WRITE


@pytest.mark.cpu_only
def test_transfer_state_enum():
    """Test TransferState enum values."""
    assert tab.TransferState.IN_PROGRESS is not None
    assert tab.TransferState.SUCCESS is not None
    assert tab.TransferState.FAILURE is not None

    # Verify they are distinct
    assert tab.TransferState.IN_PROGRESS != tab.TransferState.SUCCESS
    assert tab.TransferState.SUCCESS != tab.TransferState.FAILURE
    assert tab.TransferState.IN_PROGRESS != tab.TransferState.FAILURE


@pytest.mark.cpu_only
def test_memory_desc():
    """Test MemoryDesc class."""
    addr = 0x1000
    length = 4096
    device_id = 0

    desc = tab.MemoryDesc(addr, length, device_id)

    assert desc.addr == addr
    assert desc.len == length
    assert desc.device_id == device_id


@pytest.mark.cpu_only
def test_memory_desc_different_values():
    """Test MemoryDesc with different values."""
    test_cases = [
        (0x0, 1, 0),
        (0xFFFFFFFF, 65536, 1),
        (0x12345678, 1024, 7),
    ]

    for addr, length, device_id in test_cases:
        desc = tab.MemoryDesc(addr, length, device_id)
        assert desc.addr == addr
        assert desc.len == length
        assert desc.device_id == device_id


@pytest.mark.cpu_only
def test_memory_descs():
    """Test MemoryDescs class."""
    desc1 = tab.MemoryDesc(0x1000, 4096, 0)
    desc2 = tab.MemoryDesc(0x2000, 8192, 0)

    descs = tab.MemoryDescs(tab.MemoryType.VRAM, [desc1, desc2])

    assert descs.type == tab.MemoryType.VRAM
    assert len(descs.descs) == 2
    assert descs.descs[0].addr == 0x1000
    assert descs.descs[1].addr == 0x2000


@pytest.mark.cpu_only
def test_memory_descs_from_readonly_arrays():
    """Test MemoryDescs construction from read-only arrays."""
    addrs = np.array([0x1000, 0x2000], dtype=np.int64)
    sizes = np.array([4096, 8192], dtype=np.int64)
    device_ids = np.array([0, 1], dtype=np.int32)
    addrs.flags.writeable = False
    sizes.flags.writeable = False
    device_ids.flags.writeable = False

    descs = tab.MemoryDescs.from_arrays(tab.MemoryType.VRAM, addrs, sizes, device_ids)

    assert [(desc.addr, desc.len, desc.device_id) for desc in descs.descs] == [
        (0x1000, 4096, 0),
        (0x2000, 8192, 1),
    ]


@pytest.mark.cpu_only
def test_memory_descs_from_readonly_arrays_uniform_device():
    """Test uniform-device MemoryDescs construction from read-only arrays."""
    addrs = np.array([0x1000, 0x2000], dtype=np.int64)
    sizes = np.array([4096, 8192], dtype=np.int64)
    addrs.flags.writeable = False
    sizes.flags.writeable = False

    descs = tab.MemoryDescs.from_arrays_uniform_device(tab.MemoryType.VRAM, addrs, sizes, 2)

    assert [(desc.addr, desc.len, desc.device_id) for desc in descs.descs] == [
        (0x1000, 4096, 2),
        (0x2000, 8192, 2),
    ]


@pytest.mark.cpu_only
def test_memory_descs_empty():
    """Test MemoryDescs with empty list."""
    descs = tab.MemoryDescs(tab.MemoryType.DRAM, [])
    assert descs.type == tab.MemoryType.DRAM
    assert len(descs.descs) == 0


@pytest.mark.cpu_only
def test_agent_desc_from_string():
    """Test AgentDesc from string."""
    test_data = "test_agent_descriptor"
    desc = tab.AgentDesc(test_data)
    assert desc.backend_agent_desc == test_data.encode()


@pytest.mark.cpu_only
def test_agent_desc_from_bytes():
    """Test AgentDesc from bytes."""
    test_data = b"test_binary_data\x00\x01\x02"
    desc = tab.AgentDesc(test_data)
    assert desc.backend_agent_desc == test_data


@pytest.mark.cpu_only
def test_agent_desc_serialize_returns_bytes():
    """Test that AgentDesc.serialize() returns bytes."""
    desc = tab.AgentDesc("some_blob")
    serialized = desc.serialize()
    assert isinstance(serialized, bytes)
    assert len(serialized) > 0


@pytest.mark.cpu_only
def test_agent_desc_serialize_deserialize_no_regions():
    """Test AgentDesc serialize/deserialize roundtrip without VMM regions."""
    original_blob = b"nixl_metadata_blob_content"
    desc = tab.AgentDesc(original_blob)
    serialized = desc.serialize()

    restored = tab.AgentDesc.deserialize(serialized)
    assert restored.backend_agent_desc == original_blob


@pytest.mark.cpu_only
def test_agent_desc_serialize_deserialize_roundtrip_string():
    """Test AgentDesc serialize/deserialize roundtrip with string input."""
    original_blob = "string_blob_data"
    desc = tab.AgentDesc(original_blob)
    serialized = desc.serialize()

    restored = tab.AgentDesc.deserialize(serialized)
    assert restored.backend_agent_desc == original_blob.encode()


@pytest.mark.cpu_only
def test_agent_desc_serialize_deserialize_binary_blob():
    """Test AgentDesc serialize/deserialize with binary data containing null bytes."""
    # NIXL blobs can contain arbitrary binary data including null bytes
    original_blob = bytes(range(256))
    desc = tab.AgentDesc(original_blob)
    serialized = desc.serialize()

    restored = tab.AgentDesc.deserialize(serialized)
    assert restored.backend_agent_desc == original_blob


@pytest.mark.cpu_only
def test_agent_desc_deserialize_accepts_bytes():
    """Test that AgentDesc.deserialize() accepts bytes input."""
    desc = tab.AgentDesc(b"test_data")
    serialized = desc.serialize()

    # deserialize should accept bytes
    restored = tab.AgentDesc.deserialize(serialized)
    assert restored.backend_agent_desc == b"test_data"


@pytest.mark.cpu_only
def test_agent_desc_serialize_deserialize_empty_blob():
    """Test AgentDesc serialize/deserialize with empty backend blob."""
    desc = tab.AgentDesc(b"")
    serialized = desc.serialize()

    restored = tab.AgentDesc.deserialize(serialized)
    assert restored.backend_agent_desc == b""


@pytest.mark.cpu_only
def test_base_agent_config_default():
    """Test BaseAgentConfig with default values."""
    config = tab.BaseAgentConfig()
    # Default values should be set
    assert config is not None
    assert config.rank is None
    assert config.world_size is None
    assert config.progress_thread_delay_us == 0
    assert config.num_workers == 0
    assert config.enable_numa_affinity is False
    assert config.numa_node is None


@pytest.mark.cpu_only
def test_base_agent_config_custom():
    """Test BaseAgentConfig with custom values."""
    name = "test_agent"
    use_prog_thread = True
    multi_thread = False
    use_listen_thread = True
    enable_telemetry = True
    backend_params = {"key1": "value1", "key2": "value2"}
    rank = 2
    world_size = 4
    progress_thread_delay_us = 2000
    num_workers = 4
    enable_numa_affinity = True
    numa_node = 1

    config = tab.BaseAgentConfig(
        name=name,
        use_prog_thread=use_prog_thread,
        multi_thread=multi_thread,
        use_listen_thread=use_listen_thread,
        enable_telemetry=enable_telemetry,
        backend_params=backend_params,
        rank=rank,
        world_size=world_size,
        progress_thread_delay_us=progress_thread_delay_us,
        num_workers=num_workers,
        enable_numa_affinity=enable_numa_affinity,
        numa_node=numa_node,
    )

    assert config.name == name
    assert config.use_prog_thread == use_prog_thread
    assert config.multi_thread == multi_thread
    assert config.use_listen_thread == use_listen_thread
    assert config.enable_telemetry == enable_telemetry
    assert config.backend_params == backend_params
    assert config.rank == rank
    assert config.world_size == world_size
    assert config.progress_thread_delay_us == progress_thread_delay_us
    assert config.num_workers == num_workers
    assert config.enable_numa_affinity == enable_numa_affinity
    assert config.numa_node == numa_node


@pytest.mark.cpu_only
def test_base_agent_config_readwrite():
    """Test BaseAgentConfig read/write properties."""
    config = tab.BaseAgentConfig()

    config.name = "modified_name"
    assert config.name == "modified_name"

    config.use_prog_thread = False
    assert config.use_prog_thread is False

    config.multi_thread = True
    assert config.multi_thread is True

    config.use_listen_thread = True
    assert config.use_listen_thread is True

    config.enable_telemetry = True
    assert config.enable_telemetry is True

    config.backend_params = {"test_key": "test_value"}
    assert config.backend_params == {"test_key": "test_value"}

    config.rank = 1
    assert config.rank == 1

    config.world_size = 2
    assert config.world_size == 2

    config.progress_thread_delay_us = 1500
    assert config.progress_thread_delay_us == 1500

    config.num_workers = 3
    assert config.num_workers == 3

    config.enable_numa_affinity = True
    assert config.enable_numa_affinity is True

    config.numa_node = 0
    assert config.numa_node == 0


@pytest.mark.cpu_only
def test_transfer_request():
    """Test TransferRequest class."""
    src_desc = tab.MemoryDesc(0x1000, 4096, 0)
    dst_desc = tab.MemoryDesc(0x2000, 4096, 1)

    src_descs = tab.MemoryDescs(tab.MemoryType.VRAM, [src_desc])
    dst_descs = tab.MemoryDescs(tab.MemoryType.VRAM, [dst_desc])

    remote_name = "remote_agent"

    request = tab.TransferRequest(tab.TransferOp.WRITE, src_descs, dst_descs, remote_name)

    assert request.op == tab.TransferOp.WRITE
    assert request.remote_name == remote_name
    assert request.src_descs.type == tab.MemoryType.VRAM
    assert request.dst_descs.type == tab.MemoryType.VRAM


@pytest.mark.cpu_only
def test_transfer_request_read_op():
    """Test TransferRequest with READ operation."""
    src_desc = tab.MemoryDesc(0x3000, 2048, 0)
    dst_desc = tab.MemoryDesc(0x4000, 2048, 0)

    src_descs = tab.MemoryDescs(tab.MemoryType.DRAM, [src_desc])
    dst_descs = tab.MemoryDescs(tab.MemoryType.DRAM, [dst_desc])

    request = tab.TransferRequest(tab.TransferOp.READ, src_descs, dst_descs, "another_remote")

    assert request.op == tab.TransferOp.READ
    assert request.remote_name == "another_remote"


@pytest.mark.cpu_only
def test_backend_availability_flags():
    """Test that backend availability flags are exposed."""
    # These should always be defined (either True or False)
    assert hasattr(tab, "NIXL_ENABLED")
    assert hasattr(tab, "MOONCAKE_ENABLED")
    assert isinstance(tab.NIXL_ENABLED, bool)
    assert isinstance(tab.MOONCAKE_ENABLED, bool)


# =============================================================================
# NIXL-specific Tests
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.skipif(not HAS_NIXL, reason="NIXL backend not available")
class TestNixlTransferAgent:
    """Test cases for NixlTransferAgent."""

    def test_nixl_transfer_agent_class_exists(self):
        """Test that NixlTransferAgent class exists."""
        assert hasattr(tab, "NixlTransferAgent")

    def test_nixl_transfer_status_class_exists(self):
        """Test that NixlTransferStatus class exists."""
        assert hasattr(tab, "NixlTransferStatus")

    def test_nixl_transfer_agent_is_base_subclass(self):
        """Test that NixlTransferAgent is a subclass of BaseTransferAgent."""
        assert issubclass(tab.NixlTransferAgent, tab.BaseTransferAgent)

    def test_nixl_transfer_status_is_base_subclass(self):
        """Test that NixlTransferStatus is a subclass of TransferStatus."""
        assert issubclass(tab.NixlTransferStatus, tab.TransferStatus)

    def test_nixl_transfer_agent_has_required_methods(self):
        """Test that NixlTransferAgent has all required methods."""
        required_methods = [
            "register_memory",
            "deregister_memory",
            "load_remote_agent",
            "load_remote_agent_by_connection",
            "get_local_agent_desc",
            "get_local_connection_info",
            "invalidate_remote_agent",
            "submit_transfer_requests",
            "notify_sync_message",
            "get_notified_sync_messages",
            "check_remote_descs",
            "bounce_arena_bytes",
            "bounce_exec_device_bytes",
            "bounce_device_id",
        ]
        for method in required_methods:
            assert hasattr(tab.NixlTransferAgent, method), f"Missing method: {method}"

    def test_listening_agent_advertises_ipv4(self):
        """The advertised address must be IPv4 whenever the host has one.

        A listening agent advertises whatever getLocalIp picked, and that address
        goes straight into a UCX TCP bind. An IPv6 address a NIC merely carries
        is not necessarily bindable -- a ULA with no scope id fails with "Cannot
        assign requested address" and takes the UCX backend down -- so IPv4 must
        win on any host that has one.
        """
        if not _host_has_routable_ipv4():
            pytest.skip("host has no routable IPv4 address")

        config = tab.BaseAgentConfig(
            name="agent_ipv4_pref",
            use_prog_thread=False,
            use_listen_thread=True,
        )
        agent = tab.NixlTransferAgent(config)
        try:
            connection_info = agent.get_local_connection_info()
        finally:
            agent.shutdown()

        assert connection_info, "a listening agent must advertise an address"
        # getLocalIp brackets IPv6 literals, so anything bracketed is IPv6.
        host = connection_info.rsplit(":", 1)[0]
        assert not host.startswith("["), f"expected an IPv4 address, got IPv6 {connection_info!r}"
        ipaddress.IPv4Address(host)

    def test_parse_cpu_list(self) -> None:
        """Test Linux sysfs cpulist parser used for NUMA affinity."""
        assert tab.NixlTransferAgent.parse_cpu_list("0-3,8,10-12\n") == [0, 1, 2, 3, 8, 10, 11, 12]
        assert tab.NixlTransferAgent.parse_cpu_list(" 4 ") == [4]
        assert tab.NixlTransferAgent.parse_cpu_list("2-4,3-5") == [2, 3, 4, 5]
        for bad in ("", "   ", "5-2", "-1", "0,", ",0", "0-1-2", "abc", "0,abc"):
            assert tab.NixlTransferAgent.parse_cpu_list(bad) == []

    def test_role_isolated_delay_workers_and_numa_affinity(self) -> None:
        """Agents in one process keep isolated progress delays, worker counts, and NUMA affinity."""
        _run_in_ucx_subprocess(
            """
            import contextlib
            import glob
            import os
            import tensorrt_llm.tensorrt_llm_transfer_agent_binding as tab

            # Values above INT_MAX would turn negative when NIXL/UCX casts to int for poll().
            try:
                tab.NixlTransferAgent(
                    tab.BaseAgentConfig(
                        name="agent_overflow_delay",
                        use_prog_thread=True,
                        progress_thread_delay_us=(1 << 31),
                    )
                )
            except RuntimeError as exc:
                assert "progressThreadDelayUs" in str(exc), str(exc)
            else:
                raise AssertionError("Expected RuntimeError for progressThreadDelayUs > INT_MAX")

            caller_affinity_before = (
                os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
            )

            # Pick a NUMA node that overlaps but strictly narrows the caller's CPU mask so
            # affinity narrowing, spawned-thread inheritance, and caller restoration are exercised.
            narrowing_node = None
            narrowing_overlap = set()
            if caller_affinity_before:
                for path in sorted(glob.glob("/sys/devices/system/node/node*/cpulist")):
                    node_name = os.path.basename(os.path.dirname(path))
                    if not node_name.startswith("node") or not node_name[4:].isdigit():
                        continue
                    try:
                        with open(path) as f:
                            node_cpus = set(tab.NixlTransferAgent.parse_cpu_list(f.read()))
                    except OSError:
                        continue
                    overlap = caller_affinity_before & node_cpus
                    if overlap and len(overlap) < len(caller_affinity_before):
                        narrowing_node = int(node_name[4:])
                        narrowing_overlap = overlap
                        break

            disagg_cfg = tab.BaseAgentConfig(
                name="agent_disagg_role",
                use_prog_thread=True,
                use_listen_thread=False,
                progress_thread_delay_us=2000,
                num_workers=10,
                backend_params={"num_threads": "8"},
                enable_numa_affinity=True,
                numa_node=narrowing_node,
            )
            remote_kv_cfg = tab.BaseAgentConfig(
                name="agent_remote_kv_role",
                use_prog_thread=True,
                use_listen_thread=False,
                progress_thread_delay_us=0,
                backend_params={"num_workers": "invalid", "num_threads": "8"},
                enable_numa_affinity=False,
            )

            with contextlib.ExitStack() as stack:
                tids_before = (
                    set(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else set()
                )
                disagg_agent = tab.NixlTransferAgent(disagg_cfg)
                stack.callback(disagg_agent.shutdown)

                if narrowing_node is not None:
                    assert disagg_agent.numa_node == narrowing_node
                    assert os.sched_getaffinity(0) == caller_affinity_before
                    if os.path.isdir("/proc/self/task"):
                        new_tids = [
                            int(t)
                            for t in (set(os.listdir("/proc/self/task")) - tids_before)
                            if t.isdigit()
                        ]
                        assert new_tids, "expected NIXL progress/worker threads to be spawned"
                        observed_tids = 0
                        for tid in new_tids:
                            try:
                                assert os.sched_getaffinity(tid) <= narrowing_overlap
                                observed_tids += 1
                            except ProcessLookupError:
                                pass
                        assert observed_tids >= 1, "expected at least one live NIXL thread to observe"

                remote_kv_agent = tab.NixlTransferAgent(remote_kv_cfg)
                stack.callback(remote_kv_agent.shutdown)

                assert disagg_agent.progress_thread_delay_us == 2000
                # 10 total workers - 8 dedicated num_threads workers = 2 effective shared UCX workers.
                assert disagg_agent.num_workers == 2
                assert remote_kv_agent.progress_thread_delay_us == 0
                # Invalid num_workers falls back to 1 shared worker (9 total - 8 dedicated).
                assert remote_kv_agent.num_workers == 1
                assert remote_kv_agent.numa_node is None
            """
        )

    def test_dram_coalesced_transfer(self) -> None:
        """Contiguous multi-page DRAM transfers coalesce safely and honor peer reload replacement."""
        if not HAS_TORCH:
            pytest.skip("PyTorch required for DRAM tensor allocation")

        _run_in_ucx_subprocess(
            """
            import contextlib
            import torch
            import tensorrt_llm.tensorrt_llm_transfer_agent_binding as tab

            num_pages = 16
            page_elems = 1024
            src = torch.arange(num_pages * page_elems, dtype=torch.int32)
            dst = torch.zeros_like(src)
            page_bytes = page_elems * src.element_size()

            cfg_a = tab.BaseAgentConfig(
                name="dram_coal_a", use_prog_thread=True, progress_thread_delay_us=0, num_workers=1
            )
            cfg_b = tab.BaseAgentConfig(
                name="dram_coal_b",
                use_prog_thread=True,
                progress_thread_delay_us=2000,
                num_workers=2,
            )
            src_reg = tab.MemoryDescs(
                tab.MemoryType.DRAM, [tab.MemoryDesc(src.data_ptr(), src.nbytes, 0)]
            )
            dst_reg = tab.MemoryDescs(
                tab.MemoryType.DRAM, [tab.MemoryDesc(dst.data_ptr(), dst.nbytes, 0)]
            )

            transfer_in_flight = False
            body_ok = False

            def _deregister_memory(agent, reg):
                if transfer_in_flight:
                    return
                if body_ok:
                    agent.deregister_memory(reg)
                    return
                try:
                    agent.deregister_memory(reg)
                except RuntimeError:
                    pass

            with contextlib.ExitStack() as stack:
                agent_a = tab.NixlTransferAgent(cfg_a)
                stack.callback(agent_a.shutdown)
                agent_b = tab.NixlTransferAgent(cfg_b)
                stack.callback(agent_b.shutdown)

                agent_a.register_memory(src_reg)
                stack.callback(_deregister_memory, agent_a, src_reg)
                agent_b.register_memory(dst_reg)
                stack.callback(_deregister_memory, agent_b, dst_reg)

                # Exercise the full wire serialization/deserialization path for the optional DRAM table.
                peer_desc = tab.AgentDesc.deserialize(agent_b.get_local_agent_desc().serialize())
                agent_a.load_remote_agent("dram_coal_b", peer_desc)

                order = list(range(num_pages - 1, -1, -1))
                src_descs = tab.MemoryDescs(
                    tab.MemoryType.DRAM,
                    [tab.MemoryDesc(src.data_ptr() + i * page_bytes, page_bytes, 0) for i in order],
                )
                dst_descs = tab.MemoryDescs(
                    tab.MemoryType.DRAM,
                    [tab.MemoryDesc(dst.data_ptr() + i * page_bytes, page_bytes, 0) for i in order],
                )
                req = tab.TransferRequest(tab.TransferOp.WRITE, src_descs, dst_descs, "dram_coal_b")
                transfer_in_flight = True
                status = agent_a.submit_transfer_requests(req)
                state = status.wait(timeout_ms=5000)
                if state != tab.TransferState.IN_PROGRESS:
                    transfer_in_flight = False
                    status.release()
                assert state == tab.TransferState.SUCCESS
                assert agent_a.last_submitted_desc_count == 1
                assert torch.equal(src, dst)

                # Reload the same peer with a backend-only descriptor (no DRAM region table):
                # stale DRAM bounds must be erased so the transfer falls back to uncoalesced spans.
                dst.zero_()
                agent_a.load_remote_agent(
                    "dram_coal_b", tab.AgentDesc(peer_desc.backend_agent_desc)
                )
                src_descs_2 = tab.MemoryDescs(
                    tab.MemoryType.DRAM,
                    [tab.MemoryDesc(src.data_ptr() + i * page_bytes, page_bytes, 0) for i in order],
                )
                dst_descs_2 = tab.MemoryDescs(
                    tab.MemoryType.DRAM,
                    [tab.MemoryDesc(dst.data_ptr() + i * page_bytes, page_bytes, 0) for i in order],
                )
                req_2 = tab.TransferRequest(
                    tab.TransferOp.WRITE, src_descs_2, dst_descs_2, "dram_coal_b"
                )
                transfer_in_flight = True
                status_2 = agent_a.submit_transfer_requests(req_2)
                state_2 = status_2.wait(timeout_ms=5000)
                if state_2 != tab.TransferState.IN_PROGRESS:
                    transfer_in_flight = False
                    status_2.release()
                assert state_2 == tab.TransferState.SUCCESS
                assert agent_a.last_submitted_desc_count == num_pages
                assert torch.equal(src, dst)
                body_ok = True
            """,
            env_overrides={"TRTLLM_NIXL_DISABLE_COALESCE": "0"},
        )


# =============================================================================
# Mooncake-specific Tests
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.skipif(not HAS_MOONCAKE, reason="Mooncake backend not available")
class TestMooncakeTransferAgent:
    """Test cases for Mooncake transfer agent via make_transfer_agent factory.

    Note: MooncakeTransferAgent/MooncakeTransferStatus are not directly exposed
    as nanobind classes to avoid a hard load-time dependency on libtransfer_engine.so.
    Instead, agents are created via the make_transfer_agent("mooncake", ...) factory
    which uses dlopen for lazy loading.
    """

    def test_mooncake_enabled_flag(self):
        """Test that MOONCAKE_ENABLED flag is set."""
        assert tab.MOONCAKE_ENABLED is True

    def test_make_transfer_agent_factory_exists(self):
        """Test that the make_transfer_agent factory function exists."""
        assert hasattr(tab, "make_transfer_agent")


# =============================================================================
# Functional Tests - Data Transfer Validation
# =============================================================================


def _create_memory_descs_from_tensor(tensor, memory_type):
    """Helper to create MemoryDescs from a torch tensor."""
    addr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    device_id = tensor.device.index if tensor.is_cuda else 0
    desc = tab.MemoryDesc(addr, size, device_id)
    return tab.MemoryDescs(memory_type, [desc])


@pytest.mark.skipif(
    not (HAS_TORCH and HAS_CUDA),
    reason="Torch with CUDA support required for functional tests",
)
@pytest.mark.skipif(not HAS_NIXL, reason="NIXL backend not available")
class TestNixlFunctionalTransfer:
    """Functional tests for NIXL data transfer between two agents."""

    def test_nixl_write_transfer_gpu_tensor(self):
        """Test WRITE transfer of GPU tensor data between two NIXL agents."""
        device = torch.device("cuda:0")

        # Create source tensor with known data pattern
        src_tensor = torch.arange(1024, dtype=torch.float32, device=device)

        # Create destination tensor (zeros)
        dst_tensor = torch.zeros(1024, dtype=torch.float32, device=device)

        # Verify initial state
        assert not torch.equal(src_tensor, dst_tensor)

        # Create two agents
        config_a = tab.BaseAgentConfig(
            name="agent_a",
            use_prog_thread=True,
            use_listen_thread=False,
        )
        config_b = tab.BaseAgentConfig(
            name="agent_b",
            use_prog_thread=True,
            use_listen_thread=False,
        )

        agent_a = tab.NixlTransferAgent(config_a)
        agent_b = tab.NixlTransferAgent(config_b)

        # Register memory regions
        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        # Exchange agent descriptors
        agent_a_desc = agent_a.get_local_agent_desc()
        agent_b_desc = agent_b.get_local_agent_desc()

        agent_a.load_remote_agent("agent_b", agent_b_desc)
        agent_b.load_remote_agent("agent_a", agent_a_desc)

        # Create transfer request: agent_a writes src_tensor to agent_b's dst_tensor
        request = tab.TransferRequest(
            tab.TransferOp.WRITE,
            src_descs,  # local source
            dst_descs,  # remote destination
            "agent_b",  # remote agent name
        )

        # Submit transfer and wait for completion
        status = agent_a.submit_transfer_requests(request)
        result = status.wait(timeout_ms=5000)

        assert result == tab.TransferState.SUCCESS, f"Transfer failed with state: {result}"

        # Synchronize CUDA to ensure transfer is complete
        torch.cuda.synchronize()

        # Verify data was transferred correctly
        assert torch.equal(src_tensor, dst_tensor), "Data mismatch after transfer"

        # Cleanup
        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_nixl_write_transfer_multiple_chunks(self):
        """Test WRITE transfer with multiple memory chunks."""
        device = torch.device("cuda:0")

        # Create multiple source tensors
        src_tensors = [
            torch.arange(i * 256, (i + 1) * 256, dtype=torch.float32, device=device)
            for i in range(4)
        ]

        # Create corresponding destination tensors
        dst_tensors = [torch.zeros(256, dtype=torch.float32, device=device) for _ in range(4)]

        # Create agents
        config_a = tab.BaseAgentConfig(
            name="agent_a", use_prog_thread=True, use_listen_thread=False
        )
        config_b = tab.BaseAgentConfig(
            name="agent_b", use_prog_thread=True, use_listen_thread=False
        )

        agent_a = tab.NixlTransferAgent(config_a)
        agent_b = tab.NixlTransferAgent(config_b)

        # Create memory descriptors for all chunks
        src_memory_descs = []
        dst_memory_descs = []
        for src, dst in zip(src_tensors, dst_tensors):
            src_memory_descs.append(
                tab.MemoryDesc(src.data_ptr(), src.numel() * src.element_size(), 0)
            )
            dst_memory_descs.append(
                tab.MemoryDesc(dst.data_ptr(), dst.numel() * dst.element_size(), 0)
            )

        src_descs = tab.MemoryDescs(tab.MemoryType.VRAM, src_memory_descs)
        dst_descs = tab.MemoryDescs(tab.MemoryType.VRAM, dst_memory_descs)

        # Register memory
        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        # Exchange agent info
        agent_a.load_remote_agent("agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("agent_a", agent_a.get_local_agent_desc())

        # Transfer
        request = tab.TransferRequest(tab.TransferOp.WRITE, src_descs, dst_descs, "agent_b")
        status = agent_a.submit_transfer_requests(request)
        result = status.wait(timeout_ms=5000)

        assert result == tab.TransferState.SUCCESS

        torch.cuda.synchronize()

        # Verify all chunks
        for i, (src, dst) in enumerate(zip(src_tensors, dst_tensors)):
            assert torch.equal(src, dst), f"Data mismatch in chunk {i}"

        # Cleanup
        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_nixl_wait_in_progress_on_zero_timeout(self):
        """Test that wait(timeout_ms=0) returns IN_PROGRESS for a large in-flight transfer."""
        device = torch.device("cuda:0")

        # Use a large tensor to maximize chance of catching transfer in-flight
        num_elements = 10_000_000
        src_tensor = torch.arange(num_elements, dtype=torch.float32, device=device)
        dst_tensor = torch.zeros(num_elements, dtype=torch.float32, device=device)

        config_a = tab.BaseAgentConfig(
            name="agent_a", use_prog_thread=True, use_listen_thread=False
        )
        config_b = tab.BaseAgentConfig(
            name="agent_b", use_prog_thread=True, use_listen_thread=False
        )

        agent_a = tab.NixlTransferAgent(config_a)
        agent_b = tab.NixlTransferAgent(config_b)

        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        agent_a.load_remote_agent("agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("agent_a", agent_a.get_local_agent_desc())

        request = tab.TransferRequest(tab.TransferOp.WRITE, src_descs, dst_descs, "agent_b")
        status = agent_a.submit_transfer_requests(request)

        # With timeout_ms=0, wait checks status once and returns immediately.
        # Either IN_PROGRESS (transfer still running) or SUCCESS (transfer
        # already completed by the progress thread on a fast loopback path)
        # is a valid non-blocking observation; FAILURE would indicate a bug.
        result = status.wait(timeout_ms=0)
        assert result in (tab.TransferState.IN_PROGRESS, tab.TransferState.SUCCESS)

        # Wait for the transfer to actually finish before cleanup
        final_result = status.wait(timeout_ms=5000)
        assert final_result == tab.TransferState.SUCCESS

        torch.cuda.synchronize()
        assert torch.equal(src_tensor, dst_tensor)

        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_nixl_wait_failure_on_invalidated_remote(self):
        """Test that submitting a transfer to an invalidated remote agent causes FAILURE."""
        device = torch.device("cuda:0")

        src_tensor = torch.arange(1024, dtype=torch.float32, device=device)
        dst_tensor = torch.zeros(1024, dtype=torch.float32, device=device)

        config_a = tab.BaseAgentConfig(
            name="agent_a", use_prog_thread=True, use_listen_thread=False
        )
        config_b = tab.BaseAgentConfig(
            name="agent_b", use_prog_thread=True, use_listen_thread=False
        )

        agent_a = tab.NixlTransferAgent(config_a)
        agent_b = tab.NixlTransferAgent(config_b)

        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        agent_a.load_remote_agent("agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("agent_a", agent_a.get_local_agent_desc())

        # Invalidate the remote agent before submitting
        agent_a.invalidate_remote_agent("agent_b")

        request = tab.TransferRequest(tab.TransferOp.WRITE, src_descs, dst_descs, "agent_b")

        # Backend may either raise on submit or return a failed status
        try:
            status = agent_a.submit_transfer_requests(request)
        except Exception:
            pass  # Raising is acceptable behavior
        else:
            # If no exception, the transfer should fail when waited on
            result = status.wait(timeout_ms=5000)
            assert result == tab.TransferState.FAILURE, (
                f"Expected FAILURE after invalidation, got {result}"
            )

        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_nixl_write_succeeds_after_invalidate_and_reload_same_descriptor(self):
        """Test that invalidating and reloading the same peer descriptor restores WRITE."""
        device = torch.device("cuda:0")

        src_tensor = torch.arange(1024, dtype=torch.float32, device=device)
        dst_tensor = torch.zeros(1024, dtype=torch.float32, device=device)

        config_a = tab.BaseAgentConfig(
            name="agent_a_reload", use_prog_thread=True, use_listen_thread=False
        )
        config_b = tab.BaseAgentConfig(
            name="agent_b_reload", use_prog_thread=True, use_listen_thread=False
        )

        agent_a = tab.NixlTransferAgent(config_a)
        agent_b = tab.NixlTransferAgent(config_b)

        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)
        active_statuses = []
        try:
            agent_a.register_memory(src_descs)
            agent_b.register_memory(dst_descs)

            peer_desc = tab.AgentDesc.deserialize(agent_b.get_local_agent_desc().serialize())
            agent_a.load_remote_agent("agent_b_reload", peer_desc)

            req1 = tab.TransferRequest(
                tab.TransferOp.WRITE,
                _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM),
                _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM),
                "agent_b_reload",
            )
            torch.cuda.synchronize()
            status1 = agent_a.submit_transfer_requests(req1)
            active_statuses.append(status1)
            assert status1.wait(timeout_ms=5000) == tab.TransferState.SUCCESS
            assert status1.release()
            active_statuses.pop()
            torch.cuda.synchronize()
            assert torch.equal(src_tensor, dst_tensor)

            agent_a.invalidate_remote_agent("agent_b_reload")
            agent_a.load_remote_agent("agent_b_reload", peer_desc)

            src_tensor.add_(100.0)
            dst_tensor.zero_()
            torch.cuda.synchronize()

            req2 = tab.TransferRequest(
                tab.TransferOp.WRITE,
                _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM),
                _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM),
                "agent_b_reload",
            )
            status2 = agent_a.submit_transfer_requests(req2)
            active_statuses.append(status2)
            assert status2.wait(timeout_ms=5000) == tab.TransferState.SUCCESS
            assert status2.release()
            active_statuses.pop()
            torch.cuda.synchronize()
            assert torch.equal(src_tensor, dst_tensor)
        finally:
            all_retired = True
            for status in active_statuses:
                try:
                    if status.wait(timeout_ms=5000) == tab.TransferState.IN_PROGRESS:
                        all_retired = False
                    elif not status.release():
                        all_retired = False
                except RuntimeError:
                    all_retired = False
            if all_retired:
                agent_a.deregister_memory(src_descs)
                agent_b.deregister_memory(dst_descs)
                agent_a.shutdown()
                agent_b.shutdown()
            else:
                _RETAINED_IN_PROGRESS_TRANSFER_ROOTS.append(
                    (
                        agent_a,
                        agent_b,
                        src_tensor,
                        dst_tensor,
                        src_descs,
                        dst_descs,
                        list(active_statuses),
                    )
                )
                if sys.exc_info()[0] is None:
                    pytest.fail("NIXL transfer failed to retire during cleanup")


@pytest.mark.skipif(
    not (HAS_TORCH and HAS_CUDA),
    reason="Torch with CUDA support required for functional tests",
)
@pytest.mark.skipif(
    not HAS_MOONCAKE_RUNTIME,
    reason="Mooncake runtime libraries not available (libtransfer_engine.so)",
)
class TestMooncakeFunctionalTransfer:
    """Functional tests for Mooncake data transfer between two agents."""

    def test_mooncake_write_transfer_gpu_tensor(self):
        """Test WRITE transfer of GPU tensor data between two Mooncake agents."""
        device = torch.device("cuda:0")

        # Create source tensor with known data pattern
        src_tensor = torch.arange(1024, dtype=torch.float32, device=device)

        # Create destination tensor (zeros)
        dst_tensor = torch.zeros(1024, dtype=torch.float32, device=device)

        # Verify initial state
        assert not torch.equal(src_tensor, dst_tensor)

        # Create two agents via factory (uses dlopen for lazy loading)
        config_a = tab.BaseAgentConfig(name="mooncake_agent_a", use_prog_thread=True)
        config_b = tab.BaseAgentConfig(name="mooncake_agent_b", use_prog_thread=True)
        agent_a = tab.make_transfer_agent("mooncake", config_a)
        agent_b = tab.make_transfer_agent("mooncake", config_b)
        # Register memory regions
        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)
        agent_a_desc = agent_a.get_local_agent_desc()

        agent_b_desc = agent_b.get_local_agent_desc()

        agent_a.load_remote_agent("mooncake_agent_b", agent_b_desc)
        agent_b.load_remote_agent("mooncake_agent_a", agent_a_desc)

        request = tab.TransferRequest(
            tab.TransferOp.WRITE,
            src_descs,  # local source
            dst_descs,  # remote destination
            "mooncake_agent_b",  # remote agent name
        )

        # # Submit transfer and wait for completion
        status = agent_a.submit_transfer_requests(request)

        result = status.wait()
        assert result == tab.TransferState.SUCCESS, f"Transfer failed with state: {result}"

        # Synchronize CUDA to ensure transfer is complete
        torch.cuda.synchronize()

        # Verify data was transferred correctly
        assert torch.equal(src_tensor, dst_tensor), "Data mismatch after transfer"

        # Cleanup
        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_mooncake_write_transfer_multiple_chunks(self):
        """Test WRITE transfer with multiple memory chunks."""
        device = torch.device("cuda:0")

        # Create multiple source tensors
        src_tensors = [
            torch.arange(i * 256, (i + 1) * 256, dtype=torch.float32, device=device)
            for i in range(4)
        ]

        # Create corresponding destination tensors
        dst_tensors = [torch.zeros(256, dtype=torch.float32, device=device) for _ in range(4)]

        # Create agents via factory (uses dlopen for lazy loading)
        config_a = tab.BaseAgentConfig(name="mooncake_agent_a", use_prog_thread=True)
        config_b = tab.BaseAgentConfig(name="mooncake_agent_b", use_prog_thread=True)

        agent_a = tab.make_transfer_agent("mooncake", config_a)
        agent_b = tab.make_transfer_agent("mooncake", config_b)

        # Create memory descriptors for all chunks
        src_memory_descs = []
        dst_memory_descs = []
        for src, dst in zip(src_tensors, dst_tensors):
            src_memory_descs.append(
                tab.MemoryDesc(src.data_ptr(), src.numel() * src.element_size(), 0)
            )
            dst_memory_descs.append(
                tab.MemoryDesc(dst.data_ptr(), dst.numel() * dst.element_size(), 0)
            )

        src_descs = tab.MemoryDescs(tab.MemoryType.VRAM, src_memory_descs)
        dst_descs = tab.MemoryDescs(tab.MemoryType.VRAM, dst_memory_descs)

        # Register memory
        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        # Exchange agent info
        agent_a.load_remote_agent("mooncake_agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("mooncake_agent_a", agent_a.get_local_agent_desc())

        # Transfer
        request = tab.TransferRequest(
            tab.TransferOp.WRITE, src_descs, dst_descs, "mooncake_agent_b"
        )
        status = agent_a.submit_transfer_requests(request)
        result = status.wait(timeout_ms=5000)

        assert result == tab.TransferState.SUCCESS

        torch.cuda.synchronize()

        # Verify all chunks
        for i, (src, dst) in enumerate(zip(src_tensors, dst_tensors)):
            assert torch.equal(src, dst), f"Data mismatch in chunk {i}"

        # Cleanup
        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    def test_mooncake_wait_in_progress_on_zero_timeout(self):
        """Test that wait(timeout_ms=0) returns IN_PROGRESS for a large in-flight transfer."""
        device = torch.device("cuda:0")

        num_elements = 10_000_000
        src_tensor = torch.arange(num_elements, dtype=torch.float32, device=device)
        dst_tensor = torch.zeros(num_elements, dtype=torch.float32, device=device)

        config_a = tab.BaseAgentConfig(name="mooncake_agent_a", use_prog_thread=True)
        config_b = tab.BaseAgentConfig(name="mooncake_agent_b", use_prog_thread=True)

        agent_a = tab.make_transfer_agent("mooncake", config_a)
        agent_b = tab.make_transfer_agent("mooncake", config_b)

        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        agent_a.load_remote_agent("mooncake_agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("mooncake_agent_a", agent_a.get_local_agent_desc())

        request = tab.TransferRequest(
            tab.TransferOp.WRITE, src_descs, dst_descs, "mooncake_agent_b"
        )
        status = agent_a.submit_transfer_requests(request)

        # Zero-timeout poll must not block; a fast device may already be done, so accept either.
        result = status.wait(timeout_ms=0)
        assert result in (tab.TransferState.IN_PROGRESS, tab.TransferState.SUCCESS)

        final_result = status.wait(timeout_ms=5000)
        assert final_result == tab.TransferState.SUCCESS

        torch.cuda.synchronize()
        assert torch.equal(src_tensor, dst_tensor)

        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)

    @pytest.mark.skip(reason="Mooncake invalidateRemoteAgent is not yet implemented")
    def test_mooncake_wait_failure_on_invalidated_remote(self):
        """Test that submitting a transfer to an invalidated remote agent causes FAILURE."""
        device = torch.device("cuda:0")

        src_tensor = torch.arange(1024, dtype=torch.float32, device=device)
        dst_tensor = torch.zeros(1024, dtype=torch.float32, device=device)

        config_a = tab.BaseAgentConfig(name="mooncake_agent_a", use_prog_thread=True)
        config_b = tab.BaseAgentConfig(name="mooncake_agent_b", use_prog_thread=True)

        agent_a = tab.make_transfer_agent("mooncake", config_a)
        agent_b = tab.make_transfer_agent("mooncake", config_b)

        src_descs = _create_memory_descs_from_tensor(src_tensor, tab.MemoryType.VRAM)
        dst_descs = _create_memory_descs_from_tensor(dst_tensor, tab.MemoryType.VRAM)

        agent_a.register_memory(src_descs)
        agent_b.register_memory(dst_descs)

        agent_a.load_remote_agent("mooncake_agent_b", agent_b.get_local_agent_desc())
        agent_b.load_remote_agent("mooncake_agent_a", agent_a.get_local_agent_desc())

        agent_a.invalidate_remote_agent("mooncake_agent_b")

        request = tab.TransferRequest(
            tab.TransferOp.WRITE, src_descs, dst_descs, "mooncake_agent_b"
        )

        # Backend may either raise on submit or return a failed status
        try:
            status = agent_a.submit_transfer_requests(request)
        except Exception:
            pass  # Raising is acceptable behavior
        else:
            # If no exception, the transfer should fail when waited on
            result = status.wait(timeout_ms=5000)
            assert result == tab.TransferState.FAILURE, (
                f"Expected FAILURE after invalidation, got {result}"
            )

        agent_a.deregister_memory(src_descs)
        agent_b.deregister_memory(dst_descs)
