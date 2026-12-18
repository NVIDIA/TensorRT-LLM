# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.inputs.multimodal import MultimodalParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "original",
    [torch.arange(12).reshape(3, 4).T, torch.empty((0, 3)), torch.tensor(2, dtype=torch.bfloat16)],
    ids=["strided", "empty", "scalar"],
)
def test_bytes_roundtrip_has_no_ipc_dependency(original):
    expected = original.clone()
    with patch(
        "tensorrt_llm._torch.shared_tensor.shared_tensor.reductions.reduce_tensor",
        side_effect=AssertionError("IPC must not be used"),
    ):
        payload = SharedTensorContainer.from_tensor_bytes(original).dump_to_dict()
    assert set(payload) == {"method_key", "tensor_size", "dtype", "data"}
    payload = json.loads(json.dumps(payload))
    original.zero_()
    restored = SharedTensorContainer.from_dict(payload).get_local_view()
    torch.testing.assert_close(restored, expected)
    params = MultimodalParams(multimodal_data={"mrope_config": {"mrope_position_deltas": payload}})
    params.to_tensor("multimodal_data")
    assert torch.equal(params.multimodal_data["mrope_config"]["mrope_position_deltas"], restored)


def test_bytes_rejects_empty_nonempty_tensor():
    payload = SharedTensorContainer.from_tensor_bytes(torch.ones(3)).dump_to_dict()
    payload["data"] = ""
    with pytest.raises(RuntimeError):
        SharedTensorContainer.from_dict(payload).get_local_view()


def test_releasing_bytes_skips_tensor_rebuild():
    payload = SharedTensorContainer.from_tensor_bytes(torch.ones(3)).dump_to_dict()
    with patch.object(SharedTensorContainer, "from_dict") as rebuild:
        SharedTensorContainer.release_dict(payload)
    rebuild.assert_not_called()
