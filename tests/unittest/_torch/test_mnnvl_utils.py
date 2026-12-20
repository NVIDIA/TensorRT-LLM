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

from types import SimpleNamespace
from unittest.mock import patch

import pynvml
import pytest
import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import DeepEPLowLatency


@pytest.fixture(autouse=True)
def nvml_cuda_mapping(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=str(i)))
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: int(uuid.removeprefix("GPU-"))
    )
    monkeypatch.setattr(pynvml, "nvmlDeviceGetIndex", lambda handle: handle)


def test_reordered_device_queries_its_own_links_and_skips_its_physical_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid="GPU-1")
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA H200")
    monkeypatch.setattr(MnnvlMemory, "_ensure_nvml_initialized", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: 2)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda i: i)
    peers = []
    monkeypatch.setattr(
        pynvml,
        "nvmlDeviceGetTopologyCommonAncestor",
        lambda a, b: peers.append((a, b)) or pynvml.NVML_TOPOLOGY_NODE,
    )
    assert not MnnvlMemory._is_pcie_nvl_sku(0)
    assert peers == [(1, 0)]
    monkeypatch.setattr(pynvml, "NVML_NVLINK_MAX_LINKS", 1)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetNvLinkCapability", lambda *args: True)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetNvLinkState", lambda handle, link: handle == 0)
    assert not MnnvlMemory.support_nvlink(0)


def setup_function() -> None:
    MnnvlMemory._is_pcie_nvl_sku.cache_clear()
    MnnvlMemory.support_nvlink.cache_clear()


def teardown_function() -> None:
    MnnvlMemory._is_pcie_nvl_sku.cache_clear()
    MnnvlMemory.support_nvlink.cache_clear()


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA H200 NVL",
)
def test_pcie_nvl_sku_detected_by_name(mock_get_device_name) -> None:
    with patch.object(MnnvlMemory, "_ensure_nvml_initialized") as mock_initialize:
        assert MnnvlMemory._is_pcie_nvl_sku(0)

    mock_initialize.assert_not_called()


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA H200",
)
@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetCount", return_value=8)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch.object(MnnvlMemory, "support_nvlink", return_value=True)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetP2PStatus",
    return_value=pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
)
def test_split_nvlink_topology_detected(
    mock_get_p2p_status,
    mock_support_nvlink,
    mock_get_handle,
    mock_get_count,
    mock_initialize,
    mock_get_device_name,
) -> None:
    def common_ancestor(_self_handle: int, peer_handle: int) -> int:
        if peer_handle >= 4:
            return pynvml.NVML_TOPOLOGY_SYSTEM
        return pynvml.NVML_TOPOLOGY_NODE

    with patch(
        "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetTopologyCommonAncestor",
        side_effect=common_ancestor,
    ):
        assert MnnvlMemory._is_pcie_nvl_sku(0)

    mock_get_p2p_status.assert_called_once_with(0, 4, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
    mock_support_nvlink.assert_called_once_with(0, need_all_up=False)


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA H200",
)
@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetCount", return_value=2)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch.object(MnnvlMemory, "support_nvlink", return_value=False)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetP2PStatus",
    return_value=pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetTopologyCommonAncestor",
    return_value=pynvml.NVML_TOPOLOGY_SYSTEM,
)
def test_pcie_hopper_with_system_peers_is_not_split_nvlink(
    mock_common_ancestor,
    mock_get_p2p_status,
    mock_support_nvlink,
    mock_get_handle,
    mock_get_count,
    mock_initialize,
    mock_get_device_name,
) -> None:
    assert not MnnvlMemory._is_pcie_nvl_sku(0)
    mock_support_nvlink.assert_called_once_with(0, need_all_up=False)
    mock_get_p2p_status.assert_called_once_with(0, 1, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
    mock_common_ancestor.assert_called_once_with(0, 1)


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA H200",
)
@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetCount", return_value=2)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch.object(MnnvlMemory, "support_nvlink")
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetP2PStatus",
    return_value=pynvml.NVML_P2P_STATUS_OK,
)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetTopologyCommonAncestor",
    return_value=pynvml.NVML_TOPOLOGY_SYSTEM,
)
def test_dual_socket_hgx_with_system_peers_is_not_split_nvlink(
    mock_common_ancestor,
    mock_get_p2p_status,
    mock_support_nvlink,
    mock_get_handle,
    mock_get_count,
    mock_initialize,
    mock_get_device_name,
) -> None:
    assert not MnnvlMemory._is_pcie_nvl_sku(0)
    mock_get_p2p_status.assert_called_once_with(0, 1, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
    mock_support_nvlink.assert_not_called()
    mock_common_ancestor.assert_called_once_with(0, 1)


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA H200",
)
@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetCount", return_value=8)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetTopologyCommonAncestor",
    return_value=pynvml.NVML_TOPOLOGY_NODE,
)
@patch.object(MnnvlMemory, "support_nvlink", return_value=True)
def test_nvswitch_topology_remains_supported(
    mock_support_nvlink,
    mock_common_ancestor,
    mock_get_handle,
    mock_get_count,
    mock_initialize,
    mock_get_device_name,
) -> None:
    assert not MnnvlMemory._is_pcie_nvl_sku(0)
    mock_support_nvlink.assert_not_called()


@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
    return_value="NVIDIA B200 NVL",
)
@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
def test_b200_does_not_use_hopper_topology_fallback(mock_initialize, mock_get_device_name) -> None:
    assert not MnnvlMemory._is_pcie_nvl_sku(0)
    mock_initialize.assert_not_called()


def test_topology_probe_initializes_nvml() -> None:
    with (
        patch(
            "tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.get_device_name",
            return_value="NVIDIA H200",
        ),
        patch(
            "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetCount",
            # pyrefly: ignore [missing-attribute]
            side_effect=[pynvml.NVMLError_Uninitialized(), 1],
        ),
        patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlInit") as mock_nvml_init,
        patch(
            "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
            return_value=0,
        ),
    ):
        assert not MnnvlMemory._is_pcie_nvl_sku(0)

    mock_nvml_init.assert_called_once_with()


@patch("tensorrt_llm._torch.distributed.mnnvl_memory.is_sm_120f", return_value=False)
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.current_device", return_value=0)
@patch.object(MnnvlMemory, "_is_pcie_nvl_sku", return_value=True)
@patch.object(MnnvlMemory, "support_nvlink")
def test_supports_mnnvl_rejects_split_topology(
    mock_support_nvlink, mock_is_pcie_nvl_sku, mock_current_device, mock_is_sm_120f
) -> None:
    assert not MnnvlMemory.supports_mnnvl()
    mock_support_nvlink.assert_not_called()


@patch("tensorrt_llm._torch.distributed.mnnvl_memory.is_sm_120f", return_value=False)
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.torch.cuda.current_device", return_value=0)
@patch.object(MnnvlMemory, "_is_pcie_nvl_sku", return_value=False)
@patch.object(MnnvlMemory, "support_nvlink", return_value=True)
def test_supports_mnnvl_accepts_full_fabric(
    mock_support_nvlink, mock_is_pcie_nvl_sku, mock_current_device, mock_is_sm_120f
) -> None:
    assert MnnvlMemory.supports_mnnvl()
    mock_support_nvlink.assert_called_once_with(0, True)


@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.NVML_NVLINK_MAX_LINKS", 36)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkCapability",
    return_value=True,
)
def test_support_nvlink_ignores_indices_past_the_gpu_link_count(
    mock_capability, mock_get_handle, mock_initialize
) -> None:
    """A GPU with fewer links than the probe bound still counts as fully up.

    NVML answers the capability query for every index below
    NVML_NVLINK_MAX_LINKS and only the state query rejects the surplus, so the
    indices the GPU does not have must not enter the up/total ratio.
    """
    physical_links = 18

    def link_state(handle, link_idx):
        if link_idx >= physical_links:
            # pyrefly: ignore [missing-attribute]
            raise pynvml.NVMLError_NotSupported()
        return True

    with patch(
        "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkState",
        side_effect=link_state,
    ):
        assert MnnvlMemory.support_nvlink(0, True)


@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.NVML_NVLINK_MAX_LINKS", 36)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkCapability",
    return_value=True,
)
def test_support_nvlink_rejects_a_down_link_inside_the_gpu_range(
    mock_capability, mock_get_handle, mock_initialize
) -> None:
    """A link the GPU does have but that reports down keeps the fabric unsupported."""
    physical_links = 18

    def link_state(handle, link_idx):
        if link_idx >= physical_links:
            # pyrefly: ignore [missing-attribute]
            raise pynvml.NVMLError_NotSupported()
        return link_idx != 3

    with patch(
        "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkState",
        side_effect=link_state,
    ):
        assert not MnnvlMemory.support_nvlink(0, True)


@patch.object(MnnvlMemory, "_ensure_nvml_initialized")
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetHandleByIndex",
    side_effect=lambda index: index,
)
@patch("tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.NVML_NVLINK_MAX_LINKS", 36)
@patch(
    "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkCapability",
    return_value=True,
)
def test_support_nvlink_keeps_probing_after_a_rejected_index(
    mock_capability, mock_get_handle, mock_initialize
) -> None:
    """A rejected index must not end the probe: a later down link still counts."""
    rejected_link = 3
    down_link = 7
    physical_links = 18

    def link_state(handle, link_idx):
        if link_idx == rejected_link or link_idx >= physical_links:
            # pyrefly: ignore [missing-attribute]
            raise pynvml.NVMLError_NotSupported()
        return link_idx != down_link

    with patch(
        "tensorrt_llm._torch.distributed.mnnvl_memory.pynvml.nvmlDeviceGetNvLinkState",
        side_effect=link_state,
    ):
        assert not MnnvlMemory.support_nvlink(0, True)


@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.deep_ep_installed",
    True,
)
@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.is_sm_120f",
    return_value=False,
)
@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.torch.cuda.current_device",
    return_value=0,
)
@patch.object(MnnvlMemory, "_is_pcie_nvl_sku", return_value=True)
def test_deep_ep_low_latency_rejects_split_topology(
    mock_is_pcie_nvl_sku, mock_current_device, mock_is_sm_120f
) -> None:
    with patch(
        "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.get_sm_version",
        return_value=100,
    ):
        assert not DeepEPLowLatency.is_platform_supported()


@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.deep_ep_installed",
    True,
)
@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.is_sm_120f",
    return_value=False,
)
@patch(
    "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.torch.cuda.current_device",
    return_value=0,
)
@patch.object(MnnvlMemory, "_is_pcie_nvl_sku", return_value=False)
@patch.object(MnnvlMemory, "supports_mnnvl")
def test_deep_ep_low_latency_accepts_b200_without_mnnvl_probe(
    mock_supports_mnnvl, mock_is_pcie_nvl_sku, mock_current_device, mock_is_sm_120f
) -> None:
    with patch(
        "tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency.get_sm_version",
        return_value=100,
    ):
        assert DeepEPLowLatency.is_platform_supported()
    mock_supports_mnnvl.assert_not_called()
