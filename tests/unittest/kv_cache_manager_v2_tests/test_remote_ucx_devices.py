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
"""UCX device selection and NIXL backend parameters for remote cache."""

import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import pytest

from tensorrt_llm._torch.disaggregation.nixl import ucx_devices
from tensorrt_llm._torch.disaggregation.nixl.ucx_devices import resolve_nixl_ucx_device_list
from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import make_donor


@pytest.mark.cpu_only
def test_ucx_device_list_uses_physical_gpu():
    nvml = mock.Mock()
    nvml.nvmlDeviceGetIndex.return_value = 3
    cuda_core = mock.Mock()
    cuda_core.Device.return_value.pci_bus_id = "0000:41:00.0"
    with mock.patch.dict(sys.modules, {"cuda.core": cuda_core, "pynvml": nvml}):
        devices = {0: "mlx5_0", 3: "mlx5_7:1,mlx5_2"}
        assert resolve_nixl_ucx_device_list(devices, cuda_ordinal=0) == "mlx5_7, mlx5_2"
        cuda_core.Device.assert_called_once_with(0)
        nvml.nvmlDeviceGetHandleByPciBusId.assert_called_once_with("0000:41:00.0")
        with pytest.raises(ValueError, match="physical GPU 3"):
            resolve_nixl_ucx_device_list({0: "mlx5_0"}, cuda_ordinal=0)


@pytest.mark.cpu_only
def test_ucx_device_list_rejects_invalid_strings():
    for devices in ("mlx5_0:2", "mlx5_0:1,", ":1", "rail{GPU}:1", "rail{SIBLING_GPU}"):
        with pytest.raises(ValueError, match="ucx_devices"):
            resolve_nixl_ucx_device_list(devices)


class TestNixlUcxBackendParams(unittest.TestCase):
    # Not cpu_only: the NIXL donor registers its memory with a CUDA context current.
    def test_the_donor_agent_gets_the_device_list(self):
        """The donor's NIXL agent is created with `device_list` in its backend parameters."""
        configs = []

        class _Config:
            def __init__(self):
                self.backend_params = {}

        class _Agent:
            def __init__(self, config):
                configs.append(config)

            def register_memory(self, descs):
                pass

            def deregister_memory(self, descs):
                pass

            def get_local_agent_desc(self):
                return types.SimpleNamespace(serialize=lambda: b"desc")

        binding = types.ModuleType("tensorrt_llm.tensorrt_llm_transfer_agent_binding")
        binding.BaseAgentConfig = _Config
        binding.NixlTransferAgent = _Agent
        binding.MemoryDesc = lambda *args: args
        binding.MemoryDescs = lambda *args: args
        binding.MemoryType = types.SimpleNamespace(DRAM="DRAM")
        directory = tempfile.mkdtemp(prefix="kvcm2_ucx_devices_")
        try:
            donor = make_donor(
                directory,
                4 << 20,
                transport="nixl",
                chunk_bytes=2 << 20,
                device=0,
                ucx_devices={3: "mlx5_0:1,mlx5_3:1"},
            )
            with (
                mock.patch.dict(sys.modules, {binding.__name__: binding}),
                mock.patch("torch.cuda.current_device", return_value=1),
                mock.patch.object(ucx_devices, "_nvml_gpu_index", return_value=3) as nvml,
            ):
                donor.start()
                donor.close()
            nvml.assert_called_once_with(0)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].backend_params, {"device_list": "mlx5_0, mlx5_3"})

    @pytest.mark.cpu_only
    def test_the_remote_level_agent_gets_the_device_list(self):
        """The remote level's tier carries `device_list` to its NIXL agent's backend parameters."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig

        manager = object.__new__(KVCacheManagerV2)
        manager.is_draft = False
        directory = tempfile.mkdtemp(prefix="kvcm2_ucx_devices_")
        try:
            tiers = []
            config = RemoteCacheConfig(
                directory=directory,
                level={"size": 1 << 30},
                transport={"kind": "nixl", "ucx_devices": {2: "mlx5_0:1,mlx5_3:1"}},
            )
            with (
                mock.patch("torch.cuda.current_device", return_value=0),
                mock.patch.object(ucx_devices, "_nvml_gpu_index", return_value=2) as nvml,
            ):
                manager._add_remote_level(config, tiers)
            nvml.assert_called_once_with(0)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertEqual(len(tiers), 1)
        self.assertEqual(tiers[0].transfer.backend_params, {"device_list": "mlx5_0, mlx5_3"})


if __name__ == "__main__":
    unittest.main()
