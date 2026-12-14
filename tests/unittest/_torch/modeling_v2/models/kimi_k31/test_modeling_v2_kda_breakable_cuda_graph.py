# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelEngine's breakable CUDA graph check on the Kimi K3.1 targets' KDA layers.

With ``prefill_cuda_graph_backend: breakable``, ModelEngine calls ``validate_breakable_cuda_graph`` on every layer in
the model's ``kda_layers`` registry before any capture. Each target's KDA layer registers itself there: the check
rejects it until ``finalize_decode_weights`` has built the fused decode weights and accepts it after. CPU only, no GPU
required.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

# The L0 CPU stages run `pytest -m cpu_only` and collect only files that carry
# this marker.
pytestmark = pytest.mark.cpu_only

#: The targets whose KDA layer registers itself in the model extra attributes' ``kda_layers``.
_KDA_LAYER_CLASSES = {
    "kimi_k31_pro_mxfp4__sm_103__dep": "K31KDALinearAttention",
    "kimi_k31_pro_mxfp4__sm_103__tep": "K31KDALinearAttention",
    "kimi_k31_pro_mxfp4__sm_10x__default": "K31KdaLayer",
    "kimi_k31_pro_nvfp4__sm_10x__default": "K31KdaLayer",
}


def _kda_layer(target: str, extra_attrs: dict, monkeypatch):
    """The target's KDA layer 0 on meta weights, registered in ``extra_attrs``."""
    modeling = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.kimi_k31.{target}.modeling"
    )
    # The layer's fork / join events need no device until they are recorded.
    monkeypatch.setattr(torch.cuda, "Event", lambda *args, **kwargs: None)
    cfg = SimpleNamespace(
        hidden_size=256,
        rms_norm_eps=1e-5,
        linear_attn_config=dict(
            num_heads=4,
            head_dim=128,
            short_conv_kernel_size=4,
            use_full_rank_gate=True,
            gate_lower_bound=-5.0,
        ),
    )
    layer_class = getattr(modeling, _KDA_LAYER_CLASSES[target])
    with MetaInitMode():
        return layer_class(cfg, layer_idx=0, extra_attrs=extra_attrs)


def _engine(extra_attrs: dict) -> ModelEngine:
    """A ModelEngine with what its breakable CUDA graph check reads: a text model's extra attributes and the
    configured prefill CUDA graph backend."""
    engine = object.__new__(ModelEngine)
    engine.model = SimpleNamespace(model_config=SimpleNamespace(extra_attrs=extra_attrs))
    engine.input_processor = None
    engine.llm_args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE, disable_mm_encoder=False
    )
    return engine


@pytest.mark.parametrize("target", _KDA_LAYER_CLASSES)
def test_engine_checks_registered_kda_layer(target, monkeypatch) -> None:
    extra_attrs = {}
    layer = _kda_layer(target, extra_attrs, monkeypatch)
    assert extra_attrs["kda_layers"][layer.layer_idx_str]() is layer
    engine = _engine(extra_attrs)

    with pytest.raises(ValueError, match="finalize_decode_weights"):
        engine._validate_breakable_cuda_graph_compatibility()
    # The other backends do not check the layers.
    for backend in (PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.PIECEWISE):
        engine.llm_args.prefill_cuda_graph_backend = backend
        engine._validate_breakable_cuda_graph_compatibility()

    # What finalize_decode_weights builds on the GPU after the weight load.
    layer._qkvg_proj_weight = torch.empty(1)
    layer._bfa_proj_weight = torch.empty(1)
    engine.llm_args.prefill_cuda_graph_backend = PrefillCudaGraphBackend.BREAKABLE
    engine._validate_breakable_cuda_graph_compatibility()
