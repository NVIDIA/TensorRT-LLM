# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-27B-NVFP4 target's admission hook (`modeling.py` `validate_request`), on the
CPU: the target serves text only."""

from types import SimpleNamespace

import pytest
import torch
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import (
    _llm_args,
    _model_config,
    _qwen38_config,
)

from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _on_sm120(monkeypatch):
    """Route as if this were an RTX PRO 6000 Blackwell, wherever the test runs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))


@pytest.mark.parametrize(
    "data, refused",
    [
        (None, False),
        ({"mrope_config": {"mrope_position_ids": torch.zeros(3, 1, 4)}}, False),
        ({"image": {"pixel_values": torch.zeros(4, 8)}}, True),
        ({"video": {"pixel_values_videos": torch.zeros(4, 8)}}, True),
        ({"multimodal_embedding": torch.zeros(4, 8)}, True),
    ],
    ids=["text", "text-with-mrope", "image", "video", "embedding"],
)
def test_admission_refuses_only_media_requests(data, refused):
    """Media fails at admission as that request's own error, not inside a shared step."""
    config = _model_config(_qwen38_config())
    target = modeling_v2_resolve(config, _llm_args("require"))
    request = SimpleNamespace(py_multimodal_data=data)
    if refused:
        with pytest.raises(ValueError, match="text only"):
            target.validate_request(None, request)
    else:
        target.validate_request(None, request)
