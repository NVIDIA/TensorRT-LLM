# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-27B-NVFP4 target's recurrent-state pool geometry (`state_pool.py`) and its
declaration to the engine, on the CPU with synthetic configs."""

import pytest
import torch
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import (
    _llm_args,
    _model_config,
    _qwen38_config,
)

from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (  # noqa: E501
    state_pool,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _on_sm120(monkeypatch):
    """Route as if this were an RTX PRO 6000 Blackwell, wherever the test runs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))


def test_state_pool_rows_hold_two_code_bytes_per_element_and_the_row_scales():
    # 128 value rows of int16 codes = 256 byte rows, then 128 fp32 scales = 4 rows.
    assert state_pool.q8_state_rows(128, 128) == 260
    assert state_pool.q8_state_rows(64, 128) == 130
    # The scales must fill whole rows.
    with pytest.raises(AssertionError):
        state_pool.q8_state_rows(100, 128)


@pytest.mark.parametrize("composite", [False, True])
def test_claimed_target_declares_recurrent_pool_geometry(composite):
    from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        MambaRole,
        resolve_mamba_base_geometry,
    )
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_mamba_ssm_cache_dtype

    config = _model_config(_qwen38_config())
    target = modeling_v2_resolve(config, _llm_args("require"))
    config.modeling_v2_target = target
    text = config.pretrained_config.text_config
    text.architectures = ["Qwen3_5ForCausalLM"]
    if not composite:
        config.pretrained_config = text
    validate_and_set_mamba_ssm_cache_dtype(config, "int8")
    spec = config.get_recurrent_state_spec()
    assert spec is not None
    ssm_plane = spec.planes_for_role(MambaRole.SSM_STATE)[0]
    assert ssm_plane.dtype == torch.int8
    assert ssm_plane.shape == (48, 260, 128)
    assert ssm_plane.logical_shape == (48, 128, 128)
    assert ssm_plane.encoding == state_pool.Q8_STATE_ENCODING

    geometry = resolve_mamba_base_geometry(spec, Mapping())
    assert geometry.ssm_state_dtype == torch.int8
    assert geometry.ssm_state_shape == (48, 260, 128)
    assert geometry.ssm_state_encoding == state_pool.Q8_STATE_ENCODING
    assert geometry.base_state_bytes_per_layer == 10240 * 3 * 2 + 48 * 260 * 128

    params = extract_mamba_kv_cache_params(config)
    assert params.ssm_state_encoding == state_pool.Q8_STATE_ENCODING
    assert params.ssm_state_storage_shape == (260, 128)
    assert params.get_states_bytes_per_layer(Mapping()) == 10240 * 3 * 2 + 48 * 260 * 128

    # Non-int8 dtypes leave the declaration unchanged.
    validate_and_set_mamba_ssm_cache_dtype(config, "bfloat16")
    bf16_spec = config.get_recurrent_state_spec()
    assert bf16_spec is not None
    bf16_ssm = bf16_spec.planes_for_role(MambaRole.SSM_STATE)[0]
    assert bf16_ssm.dtype == torch.bfloat16
    assert bf16_ssm.shape == (48, 128, 128)
    assert bf16_ssm.encoding is None
    assert bf16_ssm.logical_shape is None
