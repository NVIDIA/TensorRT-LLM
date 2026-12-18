# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Inkling 2 route: the eager baseline and the features the target serves are
admitted, each other deployment is refused with the condition it lacks, and the target's model
defaults and feature declarations complete the deployment the route sees."""

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import pytest
from transformers import PretrainedConfig

from tensorrt_llm._torch.configs import Inkling2Config
from tensorrt_llm._torch.model_config import ModelConfig, _mirror_text_subconfig_attrs
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.inkling2 import routing
from tensorrt_llm._torch.pyexecutor.engine.model_setup import resolve_max_seq_len
from tensorrt_llm.llmapi import llm_utils
from tensorrt_llm.llmapi.llm_args import (
    BaseSparseAttentionConfig,
    CacheTransceiverConfig,
    CudaGraphConfig,
    KvCacheConfig,
    KvCacheConnectorConfig,
    LoraConfig,
    MambaStateConfig,
    MTPDecodingConfig,
    MultimodalConfig,
    MultimodalEncoderCudaGraphConfig,
    RocketSparseAttentionConfig,
    SkipSoftmaxAttentionConfig,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_TEP4 = dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4)
_TARGET = "ModelingV2Inkling2SmallNvfp4Sm103Tep4"
#: The eager baseline: no CUDA graphs, no overlap scheduler, no chunked prefill.
_EAGER = dict(
    max_seq_len=32768,
    cuda_graph_config=None,
    disable_overlap_scheduler=True,
    enable_chunked_prefill=False,
    kv_cache_config=KvCacheConfig(enable_block_reuse=False),
)
#: The released checkpoint's expert format per layer, as `hf_quant_config.json` names them.
_RELEASED_FORMATS = ["nvfp4"] * 40 + ["mxfp8"] * 8


def _pretrained(**text_overrides: Any) -> Inkling2Config:
    """The released config, mirrored onto the top level as `ModelConfig.from_pretrained` does."""
    config = Inkling2Config(text_config=text_overrides)
    _mirror_text_subconfig_attrs(config)
    return config


def _model_config(
    pretrained: Optional[PretrainedConfig] = None,
    spec_config: Optional[MTPDecodingConfig] = None,
    sparse_attention_config: Optional[BaseSparseAttentionConfig] = None,
    **mapping: Any,
) -> ModelConfig:
    return ModelConfig(
        pretrained_config=pretrained if pretrained is not None else _pretrained(),
        mapping=Mapping(**{**_TEP4, **mapping}),
        spec_config=spec_config,
        quant_config=QuantConfig(),
        sparse_attention_config=sparse_attention_config,
    )


def _route(
    model_config: Optional[ModelConfig] = None,
    capability: Tuple[int, int] = _SM103,
    **llm_args: Any,
) -> type:
    args = TorchLlmArgs(model="/tmp/dummy_model", **{**_EAGER, **llm_args})
    return routing.route(model_config or _model_config(), args, capability)


def _refusal(**kwargs: Any) -> str:
    with pytest.raises(NoTarget) as refused:
        _route(**kwargs)
    return str(refused.value)


def _lacks(message: str, condition: str) -> bool:
    """Whether `message` lists `condition` among the unmet ones."""
    return f"lacks: {condition}" in message or f"; {condition}" in message


def _from_checkpoint(tmp_path: Path, formats: Sequence[str]) -> ModelConfig:
    """The released config, loaded from a directory whose `hf_quant_config.json` names
    `formats[layer]` as each layer's expert format."""
    tensors: dict = {}
    for layer, compute_dtype in enumerate(formats):
        name = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
        tensors.setdefault(compute_dtype, []).append(name)
    groups = [dict(compute_dtype=dtype, tensors=names) for dtype, names in tensors.items()]
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"model": {"parameter_groups": groups}})
    )
    pretrained = _pretrained()
    pretrained._name_or_path = str(tmp_path)
    return _model_config(pretrained)


@pytest.mark.parametrize("max_seq_len", [1, routing.MAX_SEQ_LEN])
def test_admits_the_eager_baseline(max_seq_len: int) -> None:
    assert _route(max_seq_len=max_seq_len).__name__ == _TARGET


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_resolves_the_eager_baseline_to_the_target(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The registered route and the checks `modeling_v2_resolve` runs on its target admit it."""
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: _SM103)
    pretrained = _pretrained()
    pretrained.architectures = ["Inkling2ForConditionalGeneration"]
    args = TorchLlmArgs(model="/tmp/dummy_model", modeling_v2=mode, **_EAGER)
    target = _router_index.modeling_v2_resolve(_model_config(pretrained), args)
    assert target is not None and target.__name__ == _TARGET


@pytest.mark.parametrize("kv_cache_manager", [True, "auto"])
def test_the_model_defaults_complete_a_deployment_that_leaves_them_unset(
    monkeypatch: pytest.MonkeyPatch, kv_cache_manager: Any
) -> None:
    """The loader's sequence for an architecture only modeling_v2 serves: resolve the target
    without the feature checks, apply its model defaults, resolve `auto`, then resolve again."""
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: _SM103)
    pretrained = _pretrained()
    pretrained.architectures = ["Inkling2ForConditionalGeneration"]
    model_config = _model_config(pretrained)
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=kv_cache_manager),
    )
    with _router_index.without_feature_checks():
        target = _router_index.modeling_v2_resolve(model_config, args)
    assert target is not None and target.__name__ == _TARGET
    applied = llm_utils.apply_model_defaults_to_llm_args(args, target.get_model_defaults(args))
    assert applied == {
        "kv_cache_config": {"enable_block_reuse": False},
        "max_seq_len": routing.MAX_SEQ_LEN,
    }
    assert llm_utils._resolve_kv_cache_manager_v2_auto(args, target, pretrained) is True
    assert args.kv_cache_config.use_kv_cache_manager_v2 is True
    assert _router_index.modeling_v2_resolve(model_config, args) is target


def test_the_model_defaults_keep_what_the_deployment_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit `enable_block_reuse: true` stays, and the deployment resolves to the target."""
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: _SM103)
    pretrained = _pretrained()
    pretrained.architectures = ["Inkling2ForConditionalGeneration"]
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        max_seq_len=4096,
        kv_cache_config=KvCacheConfig(enable_block_reuse=True),
    )
    target = routing.route(_model_config(), args, _SM103)
    assert target.__name__ == _TARGET
    assert llm_utils.apply_model_defaults_to_llm_args(args, target.get_model_defaults(args)) == {}
    assert args.max_seq_len == 4096 and args.kv_cache_config.enable_block_reuse
    assert _router_index.modeling_v2_resolve(_model_config(pretrained), args) is target


def test_an_explicit_none_max_seq_len_resolves_to_the_limit() -> None:
    """`trtllm-eval` and `LLM(max_seq_len=None)` set None explicitly, so the model default does not
    apply; the target caps the length the engine infers from the config (1,048,576 tokens)."""
    shell = object.__new__(_route(max_seq_len=None))
    shell.model_config = _model_config()
    assert resolve_max_seq_len(shell, None) == routing.MAX_SEQ_LEN


def test_admits_the_attention_backend_name_in_any_case() -> None:
    # The engine upper-cases it (`get_attention_backend`).
    assert _route(attn_backend="trtllm").__name__ == _TARGET


def test_admits_chunked_prefill() -> None:
    assert _route(enable_chunked_prefill=True, max_num_tokens=512).__name__ == _TARGET


def test_admits_decode_cuda_graphs_and_the_overlap_scheduler() -> None:
    graphs = CudaGraphConfig(batch_sizes=[1, 2, 4, 8])
    assert _route(cuda_graph_config=graphs, disable_overlap_scheduler=False).__name__ == _TARGET


def test_admits_a_deployment_without_the_vision_tower() -> None:
    assert _route(disable_mm_encoder=True).__name__ == _TARGET


@pytest.mark.parametrize(
    "option, value",
    [
        ("encoder_data_parallel_size", 2),
        ("encoder_cuda_graph", {"image": MultimodalEncoderCudaGraphConfig(max_batch_size=1)}),
        ("encoder_attention_backend", {"vision": "TRTLLM"}),
        ("vision_gpu_normalize", True),
        ("encoder_side_stream_max_ahead", 2),
        ("video_pruning_rate", 0.5),
    ],
)
def test_refuses_each_vision_encoder_option_naming_it(option: str, value: Any) -> None:
    # TP4 as the target runs, which an encoder data-parallel size must divide.
    message = _refusal(
        multimodal_config=MultimodalConfig(**{option: value}), tensor_parallel_size=4
    )
    assert _lacks(message, "no multimodal_config option of"), message
    assert f"(set: {option})" in message, message


@pytest.mark.parametrize("limit", ["encoder_max_batch_size", "encoder_max_num_tokens"])
def test_refuses_each_encoder_limit_naming_it(limit: str) -> None:
    """The tower runs inside the step, so no scheduler holds its work to a limit."""
    message = _refusal(**{limit: 4096})
    assert _lacks(message, "no encoder limit"), message
    assert f"(set: {limit})" in message, message


def test_admits_the_encoder_options_it_does_not_read() -> None:
    """The encoder cache and the item scheduling policy apply only to towers that implement them."""
    multimodal_config = MultimodalConfig(
        encoder_cache_max_bytes=0, encoder_scheduling_policy="DISABLED"
    )
    assert _route(multimodal_config=multimodal_config).__name__ == _TARGET


@pytest.mark.parametrize(
    "state_config",
    [
        MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
        MambaStateConfig(periodic_snapshot_interval=256),
        MambaStateConfig(),
    ],
    ids=["prompt_end_snapshots", "periodic_snapshots", "no_snapshot_policy"],
)
def test_admits_block_reuse(state_config: MambaStateConfig) -> None:
    kv_cache_config = KvCacheConfig(enable_block_reuse=True, mamba_state_config=state_config)
    assert _route(kv_cache_config=kv_cache_config).__name__ == _TARGET


@pytest.mark.parametrize(
    "kwargs, condition",
    [
        (dict(max_seq_len=0), "a max_seq_len of at most"),
        (dict(max_seq_len=routing.MAX_SEQ_LEN + 1), "a max_seq_len of at most"),
        (dict(capability=(10, 0)), "an sm_103 GPU"),
        (
            dict(model_config=_model_config(world_size=2, tp_size=2, moe_ep_size=2)),
            "attention TP4 with MoE EP4 on 4 ranks",
        ),
        (
            dict(model_config=_model_config(enable_attention_dp=True)),
            "no pipeline, context or attention-data parallelism",
        ),
        (
            dict(model_config=_model_config(spec_config=MTPDecodingConfig(max_draft_len=1))),
            "no speculative decoding",
        ),
        (
            dict(
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, enable_kv_pool_rebalance=True
                )
            ),
            "no KV cache pool rebalancing",
        ),
        (
            dict(
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, enable_swa_scratch_reuse=True
                )
            ),
            "no SWA scratch reuse",
        ),
        (
            dict(kv_cache_config=KvCacheConfig(enable_block_reuse=False, dtype="fp8")),
            "a BF16 KV cache",
        ),
        (
            # The loader rejects an explicit unquantized KV dtype, so the route names `auto`.
            dict(kv_cache_config=KvCacheConfig(enable_block_reuse=False, dtype="bfloat16")),
            "a BF16 KV cache (kv_cache_config.dtype auto",
        ),
        (
            dict(
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, use_kv_cache_manager_v2=False
                )
            ),
            "KV cache manager V2",
        ),
        (
            dict(kv_cache_config=KvCacheConfig(enable_block_reuse=False, pool_ratio=[0.25, 0.75])),
            "no kv_cache_config.pool_ratio",
        ),
        (
            dict(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL", transceiver_runtime="CPP"
                )
            ),
            "disaggregated serving only through the Python NIXL transceiver",
        ),
        (
            dict(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="UCX", transceiver_runtime="PYTHON"
                )
            ),
            "disaggregated serving only through the Python NIXL transceiver",
        ),
        (
            dict(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL", transceiver_runtime="PYTHON"
                ),
                kv_cache_config=KvCacheConfig(enable_block_reuse=True),
            ),
            "no KV cache block reuse in disaggregated serving",
        ),
        (
            dict(
                kv_connector_config=KvCacheConnectorConfig(
                    connector_module="connector",
                    connector_scheduler_class="Scheduler",
                    connector_worker_class="Worker",
                )
            ),
            "no KV cache connector",
        ),
        (dict(attn_backend="FLASHINFER"), "the TRTLLM attention backend"),
        (dict(prefill_cuda_graph_backend="piecewise"), "no prefill CUDA graphs"),
        (dict(prefill_cuda_graph_backend="breakable"), "no prefill CUDA graphs"),
        (dict(torch_compile_config=TorchCompileConfig()), "no torch.compile"),
        (dict(max_beam_width=2), "no beam search"),
        (dict(lora_config=LoraConfig()), "no LoRA"),
        (dict(enable_return_routed_experts=True), "no routed experts in the output"),
        (
            # Keeps the dense KV cache, so only the route stops it being ignored.
            dict(model_config=_model_config(sparse_attention_config=SkipSoftmaxAttentionConfig())),
            "no sparse attention",
        ),
        (
            dict(model_config=_model_config(sparse_attention_config=RocketSparseAttentionConfig())),
            "no sparse attention",
        ),
        (dict(mm_encoder_only=True), "not a vision-encoder-only engine"),
    ],
    ids=[
        "max_seq_len_zero",
        "max_seq_len_too_long",
        "sm_100",
        "tp2_ep2",
        "attention_dp",
        "speculative_decoding",
        "kv_pool_rebalance",
        "swa_scratch_reuse",
        "fp8_kv_cache",
        "explicit_bfloat16_kv_cache",
        "kv_cache_manager_v1",
        "pool_ratio",
        "cpp_transceiver",
        "ucx_transceiver",
        "block_reuse_behind_a_transceiver",
        "kv_cache_connector",
        "flashinfer_attention",
        "prefill_cuda_graphs_piecewise",
        "prefill_cuda_graphs_breakable",
        "torch_compile",
        "beam_search",
        "lora",
        "routed_experts",
        "skip_softmax_sparse_attention",
        "rocket_sparse_attention",
        "mm_encoder_only",
    ],
)
def test_refuses_each_other_deployment_naming_the_condition(kwargs: dict, condition: str) -> None:
    message = _refusal(**kwargs)
    assert _lacks(message, condition), message


@pytest.mark.parametrize(
    "transceiver",
    [
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON"),
        # `auto` adopts the target's preferred runtime, PYTHON.
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="auto"),
        # DEFAULT resolves to NIXL, and PYTHON is the default runtime.
        CacheTransceiverConfig(backend="DEFAULT"),
    ],
    ids=["nixl_python", "nixl_auto", "default"],
)
def test_admits_disaggregated_serving_through_the_python_nixl_transceiver(
    transceiver: CacheTransceiverConfig,
) -> None:
    assert _route(cache_transceiver_config=transceiver).__name__ == _TARGET


def test_admits_disaggregated_serving_that_leaves_block_reuse_unset() -> None:
    # Unset, `enable_block_reuse` reads true until the model defaults turn it off.
    transceiver = CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON")
    target = _route(cache_transceiver_config=transceiver, kv_cache_config=KvCacheConfig())
    assert target.__name__ == _TARGET


def test_the_target_prefers_the_python_transceiver() -> None:
    target = _route()
    assert target.get_preferred_transceiver_runtime() == "PYTHON"


def test_admits_the_released_expert_formats(tmp_path: Path) -> None:
    assert _route(model_config=_from_checkpoint(tmp_path, _RELEASED_FORMATS)).__name__ == _TARGET


@pytest.mark.parametrize(
    "formats",
    [["mxfp8"] * 48, ["nvfp4"] * 48, ["nvfp4"] * 40],
    ids=["all_mxfp8", "all_nvfp4", "bf16_tail"],
)
def test_refuses_other_expert_formats(tmp_path: Path, formats: Sequence[str]) -> None:
    message = _refusal(model_config=_from_checkpoint(tmp_path, formats))
    assert _lacks(message, "the released expert formats"), message


def test_refuses_an_unreadable_quant_config_naming_the_error(tmp_path: Path) -> None:
    # Layer 48 is past the decoder's last layer.
    message = _refusal(model_config=_from_checkpoint(tmp_path, _RELEASED_FORMATS + ["nvfp4"]))
    assert _lacks(message, "the released expert formats"), message
    assert "reading them failed: hf_quant_config.json names experts of layers [48]" in message


def test_refuses_an_explicit_kv_cache_window_smaller_than_the_models() -> None:
    # An explicit max_attention_window replaces the windows the KV cache derives from layer_types.
    kv_cache_config = KvCacheConfig(enable_block_reuse=False, max_attention_window=[512])
    assert "attention windows" in _refusal(kv_cache_config=kv_cache_config)


def test_admits_an_explicit_kv_cache_window_equal_to_the_models() -> None:
    # Every sixth layer full context (a window of max_seq_len), the others 1024: the release's.
    windows = [1024] * 5 + [_EAGER["max_seq_len"]]
    kv_cache_config = KvCacheConfig(enable_block_reuse=False, max_attention_window=windows)
    assert _route(kv_cache_config=kv_cache_config).__name__ == _TARGET


def test_refuses_a_kv_cache_window_the_model_does_not_apply() -> None:
    # Only the copy the KV cache reads changes; the model keeps the release's window.
    pretrained = _pretrained()
    pretrained.sliding_window = 512
    assert "attention windows" in _refusal(model_config=_model_config(pretrained))


def test_refuses_a_window_the_kv_cache_does_not_keep() -> None:
    # A field changed after loading (model_kwargs) reaches the text config, which the model
    # reads, but not the copy on the top-level config, which sizes the KV cache's windows.
    pretrained = _pretrained()
    pretrained.text_config.sliding_window_size = 2048
    assert "attention windows" in _refusal(model_config=_model_config(pretrained))


@pytest.mark.parametrize(
    "text_overrides",
    [dict(sliding_window_size=2048), dict(local_layer_ids=list(range(47)))],
    ids=["another_window", "another_layer_pattern"],
)
def test_refuses_windows_other_than_the_release(text_overrides: dict) -> None:
    pretrained = _pretrained(**text_overrides)
    assert "attention windows" in _refusal(model_config=_model_config(pretrained))


def test_refuses_windows_it_cannot_read_naming_the_error() -> None:
    pretrained = _pretrained(swa_num_key_value_heads=4)
    message = _refusal(model_config=_model_config(pretrained))
    assert "attention windows" in message, message
    assert "reading them failed: sliding-window layers with a different attention shape" in message


def test_refuses_a_config_without_the_fields_it_reads() -> None:
    """A config that names the expert count otherwise fails the shape fact, not with an error."""
    foreign = PretrainedConfig(num_hidden_layers=48, hidden_size=4608, num_experts=384)
    message = _refusal(model_config=_model_config(foreign))
    assert "Inkling-2-Small's shape" in message and "shape (48, 4608, None)" in message, message


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_a_declined_deployment_fails_in_auto_and_require(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """No built-in implementation exists, so `auto` raises the refusal too, naming the condition."""
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: _SM103)
    pretrained = _pretrained()
    pretrained.architectures = ["Inkling2ForConditionalGeneration"]
    args = TorchLlmArgs(
        model="/tmp/dummy_model", modeling_v2=mode, **{**_EAGER, "attn_backend": "FLASHINFER"}
    )
    with pytest.raises(ValueError, match="the TRTLLM attention backend") as refused:
        _router_index.modeling_v2_resolve(_model_config(pretrained), args)
    if mode == "auto":
        assert isinstance(refused.value, NoTarget)
        assert "has no built-in fallback" in str(refused.value)
