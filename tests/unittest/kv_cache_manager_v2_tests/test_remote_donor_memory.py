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
"""The remote-level donor makes all of its memory resident before it publishes it. Linux only, no GPU."""

import contextlib
import ctypes
import errno
import gc
import mmap
import os
import shutil
import sys
import tempfile
import types
import unittest
import weakref
from unittest import mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory, remote_donor

_SIZE = 96 << 20


# Host-only (no GPU): runs in the CPU stages.
pytestmark = pytest.mark.cpu_only


def _resident_bytes(address: int, size: int) -> int:
    """Bytes of [address, address + size) in memory, page by page with mincore(2).

    /proc/self/smaps is not exact here: the kernel may merge the test mapping with a neighbouring anonymous one.
    """
    page = mmap.PAGESIZE
    pages = (size + page - 1) // page
    vec = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int
    if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vec) != 0:
        raise OSError(ctypes.get_errno(), "mincore failed")
    return sum(v & 1 for v in vec) * page


@unittest.skipUnless(sys.platform.startswith("linux"), "uses mincore(2)")
class TestPopulate(unittest.TestCase):
    def _region(self):
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | remote_donor._MAP_NORESERVE
        region = mmap.mmap(-1, _SIZE, flags=flags)
        self.addCleanup(region.close)
        return region, ctypes.addressof(ctypes.c_char.from_buffer(region))

    def test_every_page_is_resident(self):
        region, address = self._region()
        self.assertEqual(_resident_bytes(address, _SIZE), 0)
        host_memory.populate(region, address, _SIZE)
        self.assertEqual(_resident_bytes(address, _SIZE), _SIZE)

    def test_fallback_without_madv_populate_write(self):
        region, address = self._region()
        self.assertEqual(_resident_bytes(address, _SIZE), 0)
        # A kernel without MADV_POPULATE_WRITE (EINVAL) takes the zero-fill path.
        with mock.patch.object(
            host_memory, "madvise_range", side_effect=OSError(errno.EINVAL, "EINVAL")
        ):
            host_memory.populate(region, address, _SIZE)
        self.assertEqual(_resident_bytes(address, _SIZE), _SIZE)


class _RecordingTransport(remote_donor.DonorTransport):
    """Publishes without memory and counts releases."""

    kind = "test"

    def __init__(self):
        self.releases = 0

    def start(self, donor):
        donor._publish([], ["segment 0 0"], "test")

    def release_unowned(self):
        self.releases += 1


class TestUnclosedDonor(unittest.TestCase):
    """A donor nobody closed frees its transport's memory too, not just its files: the process may live on."""

    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="kvcm2_unclosed_")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def _started(self, transport):
        donor = remote_donor.RemoteMemDonor(self.directory, 1 << 20, transport, chunk_bytes=1 << 20)
        donor.start()
        self.assertTrue(os.path.exists(donor._path("ready")))
        return donor

    def test_a_collected_donor_releases_its_transport(self):
        transport = _RecordingTransport()
        donor = self._started(transport)
        ready, failed = donor._path("ready"), donor._path("failed")
        del donor
        gc.collect()
        self.assertEqual(transport.releases, 1)
        self.assertFalse(os.path.exists(ready))
        self.assertTrue(os.path.exists(failed))

    def test_a_closed_donor_releases_once(self):
        transport = _RecordingTransport()
        donor = self._started(transport)
        donor.close()
        del donor
        gc.collect()
        self.assertEqual(transport.releases, 1)

    def test_the_finalizer_does_not_keep_the_donor_alive(self):
        donor = self._started(_RecordingTransport())
        ref = weakref.ref(donor)
        del donor
        gc.collect()
        self.assertIsNone(ref())


class TestAgentDonorPlacement(unittest.TestCase):
    """Regression coverage for {SIBLING_GPU} rail resolution and auto-NUMA derivation."""

    def test_sibling_gpu_token_resolves_to_same_socket_rail(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}, clear=False):
            self.assertEqual(
                remote_donor.resolve_ucx_devices("rdma_vf_rail{SIBLING_GPU}:1", device=0),
                "rdma_vf_rail3:1",
            )
            self.assertEqual(
                remote_donor.resolve_ucx_devices("rdma_vf_rail{SIBLING_GPU}:1", device=1),
                "rdma_vf_rail2:1",
            )
            self.assertEqual(
                remote_donor.resolve_ucx_devices(
                    "rdma_vf_rail{GPU}:1,rdma_vf_rail{SIBLING_GPU}:1", device=1
                ),
                "rdma_vf_rail3:1,rdma_vf_rail2:1",
            )
        with self.assertRaises(ValueError):
            remote_donor.resolve_ucx_devices("rdma_vf_rail{RANK}:1", device=0)
        with self.assertRaises(ValueError):
            remote_donor.resolve_ucx_devices("rdma_vf_railGPU}:1", device=0)

    def test_auto_numa_resolves_gpu_node_and_degrades_gracefully(self):
        explicit = remote_donor.RemoteMemDonor(
            "/tmp", 1 << 20, _RecordingTransport(), chunk_bytes=1 << 20, numa_node=1, device=0
        )
        self.assertEqual(remote_donor._resolve_donor_numa_node(explicit), 1)

        auto = remote_donor.RemoteMemDonor(
            "/tmp", 1 << 20, _RecordingTransport(), chunk_bytes=1 << 20, device=2
        )
        for single_or_none in ([0], []):
            with mock.patch.object(remote_donor, "host_numa_nodes", return_value=single_or_none):
                self.assertIsNone(remote_donor._resolve_donor_numa_node(auto))

        fake_drv = types.SimpleNamespace(
            CUresult=types.SimpleNamespace(CUDA_SUCCESS=0),
            CUdevice_attribute=types.SimpleNamespace(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=134),
            cuDeviceGet=lambda ordinal: (0, ordinal),
            cuDeviceGetAttribute=lambda _attr, dev: (0, dev // 2),
        )
        fake_bindings = types.ModuleType("cuda.bindings")
        setattr(fake_bindings, "driver", fake_drv)
        fake_cuda = types.ModuleType("cuda")
        setattr(fake_cuda, "bindings", fake_bindings)
        fake_modules = {
            "cuda": fake_cuda,
            "cuda.bindings": fake_bindings,
            "cuda.bindings.driver": fake_drv,
        }
        with (
            mock.patch.object(remote_donor, "host_numa_nodes", return_value=[0, 1]),
            mock.patch.object(remote_donor, "_donor_thread_cuda", contextlib.nullcontext),
            mock.patch.dict(sys.modules, fake_modules),
        ):
            self.assertEqual(remote_donor._resolve_donor_numa_node(auto), 1)
            for err, node in ((1, 0), (0, -1), (0, 99)):
                with mock.patch.object(fake_drv, "cuDeviceGetAttribute", return_value=(err, node)):
                    self.assertIsNone(remote_donor._resolve_donor_numa_node(auto))
            with mock.patch.object(fake_drv, "cuDeviceGet", side_effect=RuntimeError("no cuda")):
                self.assertIsNone(remote_donor._resolve_donor_numa_node(auto))
            with mock.patch.object(fake_drv, "CUdevice_attribute", types.SimpleNamespace()):
                self.assertIsNone(remote_donor._resolve_donor_numa_node(auto))

    @unittest.skipUnless(sys.platform.startswith("linux"), "uses Linux mmap flags")
    def test_agent_transport_binds_resolved_numa_before_populate(self):
        directory = tempfile.mkdtemp(prefix="kvcm2_agent_numa_")
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)

        class _Config:
            def __init__(self):
                self.backend_params = {}

        class _FakeAgent:
            def __init__(self, _config):
                pass

            def register_memory(self, descs):
                pass

            def deregister_memory(self, descs):
                pass

            def get_local_agent_desc(self):
                return types.SimpleNamespace(serialize=lambda: b"desc")

        binding = types.ModuleType("tensorrt_llm.tensorrt_llm_transfer_agent_binding")
        setattr(binding, "BaseAgentConfig", _Config)
        setattr(binding, "NixlTransferAgent", _FakeAgent)
        setattr(binding, "MemoryDesc", lambda *args: args)
        setattr(binding, "MemoryDescs", lambda *args: args)
        setattr(binding, "MemoryType", types.SimpleNamespace(DRAM="DRAM"))

        # Independent Linux <linux/mempolicy.h> UAPI constants.
        mpol_default, mpol_preferred, mpol_bind, mpol_interleave, mpol_local = 0, 1, 2, 3, 4
        mpol_preferred_many = 5
        mpol_f_relative_nodes = 1 << 14
        mpol_f_mems_allowed = 4

        size = 2 << 20
        cases = (
            (1, None, (1, mpol_bind)),
            (None, 1, (1, mpol_preferred)),
            (None, None, None),
        )
        for explicit_numa, resolved_node, expected_mbind in cases:
            calls = []

            def record_mbind(address, nbytes, node, mode):
                calls.append(("mbind", address, nbytes, node, mode))
                return True

            def record_populate(_region, address, nbytes):
                calls.append(("populate", address, nbytes))

            transport = remote_donor.AgentDonorTransport()
            donor = remote_donor.RemoteMemDonor(
                directory, size, transport, chunk_bytes=size, numa_node=explicit_numa, device=2
            )
            with (
                mock.patch.dict(sys.modules, {binding.__name__: binding}),
                mock.patch.object(remote_donor, "_donor_thread_cuda", contextlib.nullcontext),
                mock.patch.object(
                    remote_donor, "_resolve_donor_numa_node", return_value=resolved_node
                ),
                mock.patch.object(remote_donor, "launcher_allows_auto_numa", return_value=True),
                mock.patch.object(remote_donor, "mbind_numa_node", side_effect=record_mbind),
                mock.patch.object(remote_donor, "populate", side_effect=record_populate),
            ):
                donor.start()
                mapped_address = transport._address
                donor.close()

            expected = [("populate", mapped_address, size)]
            if expected_mbind is not None:
                node, mode = expected_mbind
                expected.insert(0, ("mbind", mapped_address, size, node, mode))
            self.assertEqual(calls, expected)

        self.assertFalse(host_memory.mbind_numa_node(0, size, -1, mpol_preferred))
        bits_per_long = ctypes.sizeof(ctypes.c_ulong) * 8

        def make_fake_libnuma(
            policy_mode: int,
            policy_bits: int = 0,
            allowed_bits: int = 0b11,
            allowed_rc: int = 0,
            mbind_rc: int = 0,
            mbind_log: list | None = None,
        ):
            def fake_get_mempolicy(mode_ptr, mask, maxnode, _addr, flags):
                self.assertEqual(maxnode.value, len(mask) * bits_per_long)
                if flags.value == mpol_f_mems_allowed:
                    if allowed_rc != 0:
                        return allowed_rc
                    mask[0] = allowed_bits
                else:
                    mode_ptr[0] = policy_mode
                    mask[0] = policy_bits
                return 0

            def fake_mbind(addr, nbytes, mode, mask, maxnode, flags):
                if mbind_log is not None:
                    mbind_log.append(
                        (addr.value, nbytes.value, mode.value, mask[0], maxnode.value, flags.value)
                    )
                return mbind_rc

            return types.SimpleNamespace(
                numa_available=lambda: 0,
                numa_max_possible_node=lambda: 1023,
                get_mempolicy=fake_get_mempolicy,
                mbind=fake_mbind,
            )

        # Launcher policy precedence with GPU local to node 1 on a 2-node host [0, 1]:
        # - default policy -> prefers node 1 before populate
        # - default policy with cpuset excluding node 1 -> preserves launcher policy (skips mbind)
        # - default policy with failed allowed-node query -> skips mbind, falls back to first touch
        # - --membind=0 -> preserves launcher policy (stays on node 0, skips mbind)
        # - --interleave=0,1 -> preserves launcher interleaving (skips mbind)
        # - --membind=0,1 on [0, 1] -> prefers node 1 within full-host bind set
        # - default policy with mbind=-1 -> falls back to first touch without reporting numa=
        # - explicit numa_node=1 with mbind=-1 -> falls back to first touch without reporting numa=
        precedence_cases = (
            (None, mpol_default, 0, 0b11, 0, 0, mpol_preferred, "numa=1"),
            (None, mpol_default, 0, 0b01, 0, 0, None, "preserving process NUMA policy"),
            (None, mpol_default, 0, 0b11, -1, 0, None, "NUMA preference unavailable"),
            (None, mpol_bind, 1 << 0, 0b11, 0, 0, None, "preserving process NUMA policy"),
            (None, mpol_interleave, 0b11, 0b11, 0, 0, None, "preserving process NUMA policy"),
            (None, mpol_bind, 0b11, 0b11, 0, 0, mpol_preferred, "numa=1"),
            (None, mpol_default, 0, 0b11, 0, -1, mpol_preferred, "NUMA preference unavailable"),
            (1, mpol_default, 0, 0b11, 0, -1, mpol_bind, "NUMA binding unavailable"),
        )
        for (
            explicit_numa,
            policy_mode,
            policy_bits,
            allowed_bits,
            allowed_rc,
            mbind_rc,
            expected_mode,
            expected_log,
        ) in precedence_cases:
            mbind_calls: list = []
            pop_calls: list = []
            logs: list[str] = []
            fake_libnuma = make_fake_libnuma(
                policy_mode,
                policy_bits,
                allowed_bits=allowed_bits,
                allowed_rc=allowed_rc,
                mbind_rc=mbind_rc,
                mbind_log=mbind_calls,
            )
            transport = remote_donor.AgentDonorTransport()
            donor = remote_donor.RemoteMemDonor(
                directory, size, transport, chunk_bytes=size, numa_node=explicit_numa, device=2
            )
            with (
                mock.patch.dict(sys.modules, {binding.__name__: binding}),
                mock.patch.object(remote_donor, "_donor_thread_cuda", contextlib.nullcontext),
                mock.patch.object(remote_donor, "host_numa_nodes", return_value=[0, 1]),
                mock.patch.object(remote_donor, "_resolve_donor_numa_node", return_value=1),
                mock.patch.object(host_memory.ctypes, "CDLL", return_value=fake_libnuma),
                mock.patch.object(
                    remote_donor,
                    "populate",
                    side_effect=lambda _r, addr, nbytes: pop_calls.append((addr, nbytes)),
                ),
                mock.patch.object(remote_donor, "_log", side_effect=logs.append),
            ):
                donor.start()
                ready_exists = os.path.exists(donor._path("ready"))
                mapped_address = transport._address
                donor.close()

            self.assertTrue(ready_exists)
            self.assertEqual(pop_calls, [(mapped_address, size)])
            if expected_mode is not None:
                self.assertEqual(
                    mbind_calls,
                    [(mapped_address, size, expected_mode, 1 << 1, bits_per_long + 1, 0)],
                )
            else:
                self.assertEqual(mbind_calls, [])
            self.assertTrue(any(expected_log in msg for msg in logs), logs)
            if expected_mode is None or mbind_rc != 0:
                self.assertFalse(any("numa=" in msg for msg in logs), logs)

        # Partial --membind / --preferred-many, single-node --membind, --preferred, --localalloc
        # (both MPOL_LOCAL on Linux >= 5.14 and empty-mask MPOL_PREFERRED on older kernels), and
        # relative masks are preserved; --membind / --preferred-many covering all cpuset-allowed
        # host nodes (full host or multi-tenant cpuset.mems=0,1 on a 4-node host) allow auto-NUMA.
        for policy_mode, policy_bits, allowed_bits, host_nodes, expected_allow in (
            (mpol_default, 0, 0b11, [0, 1], True),
            (mpol_default, 0, 0b01, [0, 1], False),
            (mpol_bind, 0b11, 0b1111, [0, 1, 2, 3], False),
            (mpol_bind, 0b11, 0b11, [0, 1, 2, 3], True),
            (mpol_bind | mpol_f_relative_nodes, 0b11, 0b11, [0, 1], False),
            (mpol_bind, 1 << 1, 0b11, [0, 1], False),
            (mpol_preferred_many, 0b11, 0b1111, [0, 1, 2, 3], False),
            (mpol_preferred_many, 0b11, 0b11, [0, 1, 2, 3], True),
            (mpol_preferred_many, 0b11, 0b11, [0, 1], True),
            (mpol_preferred, 1 << 0, 0b11, [0, 1], False),
            (mpol_local, 0, 0b11, [0, 1], False),
            (mpol_preferred, 0, 0b11, [0, 1], False),
        ):
            fake_libnuma = make_fake_libnuma(policy_mode, policy_bits, allowed_bits=allowed_bits)
            with mock.patch.object(host_memory.ctypes, "CDLL", return_value=fake_libnuma):
                self.assertIs(host_memory.launcher_allows_auto_numa(1, host_nodes), expected_allow)
                self.assertIs(
                    host_memory.launcher_allows_auto_numa(1, host_nodes, allow_full_mask=False),
                    policy_mode == mpol_default and expected_allow,
                )

        # Disabled auto-NUMA preference skips lookup, policy check, and mbind entirely.
        pop_calls = []
        logs = []
        transport = remote_donor.AgentDonorTransport()
        donor = remote_donor.RemoteMemDonor(
            directory,
            size,
            transport,
            chunk_bytes=size,
            device=2,
            prefer_gpu_numa_node=False,
        )
        with (
            mock.patch.dict(sys.modules, {binding.__name__: binding}),
            mock.patch.object(remote_donor, "_donor_thread_cuda", contextlib.nullcontext),
            mock.patch.object(remote_donor, "_resolve_donor_numa_node") as mock_resolve,
            mock.patch.object(remote_donor, "launcher_allows_auto_numa") as mock_allow,
            mock.patch.object(remote_donor, "mbind_numa_node") as mock_mbind,
            mock.patch.object(
                remote_donor,
                "populate",
                side_effect=lambda _r, addr, nbytes: pop_calls.append((addr, nbytes)),
            ),
            mock.patch.object(remote_donor, "_log", side_effect=logs.append),
        ):
            donor.start()
            ready_exists = os.path.exists(donor._path("ready"))
            mapped_address = transport._address
            donor.close()

        self.assertTrue(ready_exists)
        self.assertEqual(pop_calls, [(mapped_address, size)])
        mock_resolve.assert_not_called()
        mock_allow.assert_not_called()
        mock_mbind.assert_not_called()
        self.assertTrue(any("NUMA preference disabled" in msg for msg in logs), logs)
        self.assertFalse(any("numa=" in msg for msg in logs), logs)


if __name__ == "__main__":
    unittest.main()
