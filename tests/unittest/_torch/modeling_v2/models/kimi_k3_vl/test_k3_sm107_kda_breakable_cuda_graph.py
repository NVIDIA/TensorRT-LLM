# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelEngine's breakable CUDA graph check on the Kimi K3 SM107 targets' KDA layers.

With ``prefill_cuda_graph_backend: breakable``, ModelEngine calls ``validate_breakable_cuda_graph`` on every layer in
the model's ``kda_layers`` registry before any capture. Each target's KDA layer registers itself there: the check
rejects it until ``finalize_decode_weights`` has built the fused projections and kernel constants and accepts it
after. CPU only, no GPU required.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import DecoderWarmup
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

# The L0 CPU stages run `pytest -m cpu_only` and collect only files that carry
# this marker.
pytestmark = pytest.mark.cpu_only

#: The targets whose KDA layer registers itself in the model extra attributes' ``kda_layers``.
_TARGETS = (
    "kimi_k3_nvfp4__sm_107__dep16",
    "kimi_k3_nvfp4__sm_107__helix8_moeep8",
    "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4",
    "kimi_k3_nvfp4__sm_107__tp1",
)


def _kda_layer(target: str, model_config: ModelConfig, monkeypatch):
    """The target's single-rank KDA layer 0 on meta weights, registered in ``model_config.extra_attrs``."""
    modeling = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.{target}.modeling"
    )
    # The layer's fork / join events need no device until they are recorded.
    monkeypatch.setattr(torch.cuda, "Event", lambda *args, **kwargs: None)
    cfg = SimpleNamespace(
        hidden_size=256,
        rms_norm_eps=1e-5,
        linear_attn_config={
            "num_heads": 4,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    with MetaInitMode():
        return modeling.K3KDALinearAttention(cfg, layer_idx=0, model_config=model_config)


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


@pytest.mark.parametrize("target", _TARGETS)
def test_engine_checks_registered_kda_layer(target, monkeypatch) -> None:
    model_config = ModelConfig(quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES))
    layer = _kda_layer(target, model_config, monkeypatch)
    assert model_config.extra_attrs["kda_layers"][layer.layer_idx_str]() is layer
    engine = _engine(model_config.extra_attrs)

    with pytest.raises(RuntimeError, match="finalize_decode_weights"):
        engine._validate_breakable_cuda_graph_compatibility()
    # The other backends do not check the layers.
    for backend in (PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.PIECEWISE):
        engine.llm_args.prefill_cuda_graph_backend = backend
        engine._validate_breakable_cuda_graph_compatibility()

    # What finalize_decode_weights builds on the GPU after the weight load.
    layer.qkvg_proj = torch.nn.Module()
    layer._bfa_proj_weight = torch.empty(1)
    layer._onorm_w_f32 = torch.empty(1)
    engine.llm_args.prefill_cuda_graph_backend = PrefillCudaGraphBackend.BREAKABLE
    engine._validate_breakable_cuda_graph_compatibility()

    warmup = object.__new__(DecoderWarmup)
    warmup.model = engine.model
    warmup._config = engine.llm_args
    cache = SimpleNamespace(is_context_only_cache=False)
    warmup._validate_breakable_cuda_graph_decode(cache)

    def reject_decode() -> None:
        raise ValueError("unsupported test decode")

    monkeypatch.setattr(layer, "validate_breakable_cuda_graph_decode", reject_decode, raising=False)
    with pytest.raises(ValueError, match="unsupported test decode"):
        warmup._validate_breakable_cuda_graph_decode(cache)
