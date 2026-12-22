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

from tensorrt_llm._torch.disaggregation.nixl import ucx_device_selection
from tensorrt_llm._torch.disaggregation.nixl.ucx_device_selection import (
    resolve_nixl_ucx_device_list,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import make_donor


@pytest.mark.cpu_only
def test_ucx_device_list_follows_nvidia_smi_index_of_current_device():
    nvml = mock.Mock()
    nvml.nvmlDeviceGetIndex.return_value = 3
    properties = types.SimpleNamespace(pci_domain_id=2, pci_bus_id=0x41, pci_device_id=3)
    devices = {0: "mlx5_0", 3: "mlx5_7:1,mlx5_2"}
    with (
        mock.patch.dict(sys.modules, {"pynvml": nvml}),
        mock.patch("torch.cuda.current_device", return_value=1),
        mock.patch("torch.cuda.get_device_properties", return_value=properties) as get_properties,
    ):
        assert resolve_nixl_ucx_device_list(devices) == "mlx5_7, mlx5_2"
        get_properties.assert_called_once_with(1)
        nvml.nvmlDeviceGetHandleByPciBusId.assert_called_once_with("2:41:3")
        with pytest.raises(ValueError, match="nvidia-smi index 3"):
            resolve_nixl_ucx_device_list({0: "mlx5_0"})
    assert nvml.nvmlShutdown.call_count == 2
    with pytest.raises(ValueError, match="ucx_devices"):
        resolve_nixl_ucx_device_list("rail{GPU}:1")


def _nvidia_smi_index_by_uuid(cuda_ordinal):
    import pynvml
    import torch

    pynvml.nvmlInit()
    try:
        uuid = f"GPU-{torch.cuda.get_device_properties(cuda_ordinal).uuid}"
        return pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByUUID(uuid))
    finally:
        pynvml.nvmlShutdown()


class TestNixlAgentDeviceList(unittest.TestCase):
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
                ucx_devices={_nvidia_smi_index_by_uuid(0): "mlx5_0:1,mlx5_3:1"},
            )
            with (
                mock.patch.dict(sys.modules, {binding.__name__: binding}),
                mock.patch("torch.cuda.current_device", return_value=1),
            ):
                donor.start()
                donor.close()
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
                mock.patch("torch.cuda.current_device", return_value=1),
                mock.patch.object(
                    ucx_device_selection, "_nvidia_smi_index", return_value=2
                ) as nvidia_smi_index,
            ):
                manager._add_remote_level(config, tiers)
            nvidia_smi_index.assert_called_once_with(1)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertEqual(len(tiers), 1)
        self.assertEqual(tiers[0].transfer.backend_params, {"device_list": "mlx5_0, mlx5_3"})

    @pytest.mark.cpu_only
    def test_a_rank_without_a_remote_level_does_not_select_devices(self):
        """A rank without a remote level does not look up its GPU for a remote cache reader."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig

        manager = object.__new__(KVCacheManagerV2)
        manager.is_draft = False
        manager.mapping = types.SimpleNamespace(rank=0)
        manager._remote_donor = None
        directory = tempfile.mkdtemp(prefix="kvcm2_ucx_devices_")
        try:
            tiers = []
            config = RemoteCacheConfig(
                directory=directory,
                donor={"size": 1 << 30, "ranks": [1]},
                transport={"kind": "nixl", "ucx_devices": {5: "mlx5_0"}},
            )
            with mock.patch.object(ucx_device_selection, "_nvidia_smi_index") as nvidia_smi_index:
                manager._add_remote_level(config, tiers)
            nvidia_smi_index.assert_not_called()
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertEqual(tiers, [])


if __name__ == "__main__":
    unittest.main()
